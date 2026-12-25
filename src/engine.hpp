// The executor: every buffer allocated at compile time, the decode step recorded ONCE into a command buffer.
// Per token: write {token, pos} into the host-visible Step buffer, one vkQueueSubmit, one fence wait, read logits.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "lower.hpp"
#include "vkrt.hpp"

namespace ovvk {

struct StepTiming {
    double write_us = 0, submit_us = 0, wait_us = 0, read_us = 0;
    uint64_t tokens = 0, submits = 0;
    uint64_t chunks = 0;  // prefill chunk runs (their tokens are counted in `tokens`)
    // greedy look-ahead (Engine::LookAhead): guesses served, guesses thrown away because the next token or position
    // differed, guesses dropped by a new prompt or a state reset; the fence wait of served guesses
    uint64_t la_hits = 0, la_misses = 0, la_drops = 0;
    double la_wait_us = 0;
};

// Greedy look-ahead (OV_VULKAN_LOOKAHEAD=N, N = 0..4, default 1; look_ahead_depth()). Every decode step that returns
// logits also computes their argmax on the GPU (argmax.comp) into a device buffer. Right after such a step for one
// token at position p, the engine submits a batch of N guessed steps for positions p + 1 .. p + N: each one's
// embedding reads the previous step's argmax from that device buffer (embed.comp -DDEV_TOKEN), so the chain never
// needs the host, and they run while GenAI samples in the guest. Each guess writes its logits and argmax into its own
// slot of the logits buffer.
// When GenAI's next request is the first guess (the argmax token at p + 1), the whole batch is waited for at once (one
// readback for N steps), the next batch (the N positions after it, chained from the batch's last argmax) is submitted
// at once, and the first guess's logits are returned. The next N - 1 requests are served from the host copy as long as
// each is the previous slot's argmax at the next position. Anything else waits out every guess on the GPU and throws
// all pending guesses away (the KV slots they wrote are past the request's position and are simply rewritten).
// Why batches: kwvk reads back host-visible GPU writes after a fence wait, by requests the host answers after all work
// submitted so far (unkernel vk/PROTOCOL.md "Fences at submit"; vk/icd/icd.c kw_readback). A readback of step n while
// steps n + 1 .. are queued waits for all of them, so each wait drains the queue: it should bring N steps, not one.
// N = 1 is the original look-ahead (one guess, waited at the next request). Up to 2N - 1 positions can be computed
// ahead of the last token GenAI chose; the slots are taken in turn, and there are 2N, so a new batch never overwrites
// logits not yet returned.
// Where one submit can be waited for while later ones run (WebGPU, Device::waits_one_by_one()) there are no batches: a
// request waits for its own guess only, and the engine then submits the one N positions on (default N = 2), so the GPU
// goes from step to step without waiting for the host to record the next one. A thrown-away guess is not waited for
// either, but the GPU still has to run it, so more than one is queued only after kDeepAfter hits in a row. Sampling GenAI's way is untouched: a hit returns exactly the logits the real step would
// have (the same programs, the same token).
// One state, owned by the engine (the infer request's mutex serializes it):
//   Off      - not built: OV_VULKAN_LOOKAHEAD=0, or a model with recurrent states (hybrid, Inkling), which a
//              thrown-away guess would corrupt. Never changes.
//   Ready    - no guess pending; the next single-token step may be followed by a batch.
//   InFlight - guesses pending (submitted on the GPU, or waited for and held on the host); the next request resolves
//              the first one (hit, miss or drop). Back to Ready when the last pending guess is served or all are
//              thrown away; to Paused on a second miss in a row.
//   Paused   - two misses in a row (sampling at temperature > 0 is guessing badly): no guesses until kResumeAfter
//              requests in a row were the token a guess would have used (the argmax is there anyway), or until the
//              next prompt (a multi-token request) or a state reset.
enum class LookAhead { Off, Ready, InFlight, Paused };
const char* to_string(LookAhead s);
// The most guessed steps per batch OV_VULKAN_LOOKAHEAD takes.
constexpr uint32_t kMaxLookAhead = 4;
// A guess that is right saves the host's part of a step, one that is wrong costs up to the GPU's part, so both of these
// ask for a run of right ones first.
constexpr int kDeepAfter = 8, kResumeAfter = 8;
// OV_VULKAN_LOOKAHEAD: "0" builds no look-ahead; unset or empty is 1 (2 without batches); "1" .. "4" is N; anything else
// is refused.
uint32_t look_ahead_depth();
inline bool look_ahead_wanted() { return look_ahead_depth() > 0; }

class Engine {
public:
    Engine(const Lowered& model, uint32_t n_ctx);
    ~Engine();

    // Runs the token at position `pos` (its KV slot; attention covers slots 0..pos, so slots > pos are stale and
    // simply overwritten later). With `logits` non-null, the final norm + lm_head run too and the vocab-size
    // logits are copied there; without, the shorter prefill program runs.
    void step(int32_t token, uint32_t pos, float* logits);

    // Batched prefill. chunk(): the most tokens one prefill run takes (0: this model has no prefill program, use
    // step()). prefill() runs `count` <= chunk() tokens at positions p0 .. p0 + count - 1 in one submit: their K/V go
    // into the cache and each attends causally to slots 0 .. its position. prefill_logits() then computes the final
    // norm + lm_head for one row of that chunk (one submit) and copies the vocab-size logits.
    uint32_t chunk() const { return m_chunk; }
    void prefill(const int32_t* tokens, uint32_t count, uint32_t p0);
    void prefill_logits(uint32_t row, float* logits);
    // true when any layer has int4 weights: their batched matmul is slower per token than int8's
    bool int4_weights() const { return m_int4; }
    // When a chunk beats one decode step per token: the caller runs a chunk only while at least min_batched() prompt
    // tokens remain and the chunk starts at position min_batched_pos() or later; anything else runs decode steps.
    int64_t min_batched() const { return m_min_batched; }
    int64_t min_batched_pos() const { return m_min_batched_pos; }

    // Hybrid models: the conv and recurrent states of the DeltaNet layers (f32, in the IR's layout: conv
    // [channels][conv_k], recurrent [nv][dk][dv]); Inkling: the 4 conv states of every slot (f32 [channels][conv_k - 1],
    // the IR's layout). reset_recurrent() zeroes all of them; read/write_state copy the one `sv` names (a Conv or
    // Recurrent StateVar of the lowered model).
    bool hybrid() const { return !m_recs.empty(); }
    void reset_recurrent();
    size_t state_floats(const StateVar& sv) const;
    // `bytes`: the caller's buffer size; anything but state_floats(sv) * 4 is refused
    void read_state(const StateVar& sv, float* dst, size_t bytes);
    void write_state(const StateVar& sv, const float* src, size_t bytes);

    // Greedy look-ahead (LookAhead above). la_resolve() runs before a request's tokens: with guesses pending it
    // returns true when the request is the first of them (one token, the expected token at its position) and copies
    // its logits to `logits` (when its batch is still on the GPU: waits for the batch, then submits the next one);
    // otherwise it waits out every guess and throws them all away (a miss: a different token or position; a drop when
    // `prompt`, a multi-token request or one after a state reset, which also ends a pause). la_after() runs after a
    // one-token step at `pos`: after a real step that returned logits, when Ready, it submits a batch from pos + 1
    // (never past n_ctx).
    LookAhead la_state() const { return m_la; }
    uint32_t la_depth() const { return m_la_depth; }
    bool la_resolve(bool prompt, int64_t n, int32_t token, uint32_t pos, float* logits);
    void la_after(uint32_t pos);

    uint32_t n_ctx() const { return m_n_ctx; }
    int64_t vocab() const { return m_hp.vocab; }
    const std::string& summary() const { return m_summary; }
    std::string device_name() const { return m_dev->description(); }
    StepTiming timing;  // accumulated over all steps

private:
    void build(const Lowered& model, uint32_t n_ctx);
    void build_ink(const InklingPlan& plan, uint32_t n_ctx);  // engine_ink.cpp
    void release();
    void run(vkrt::Program& prog, const vkrt::Step& st, float* logits);
    void copy_logits(float* logits);
    int32_t greedy_token();  // the argmax of the logits the last full decode step wrote (after its wait)
    void la_submit(uint32_t first, uint32_t n);  // `n` guesses from position `first` on, into the next slots
    uint32_t la_want() const;                    // how many guesses to have on the GPU
    void la_land(size_t n);                      // waits for the first `n` pending guesses
    void la_drop();                              // throws every pending guess away, after a wait where one is needed
    int32_t region_token(uint32_t region) const;  // the argmax a region holds; -1 when no embedding row has it

    HParams m_hp;
    uint32_t m_n_ctx = 0;
    std::unique_ptr<vkrt::Device> m_dev;
    std::deque<vkrt::Buffer> m_buffers;  // all but step/logits; a deque so Range pointers stay valid
    vkrt::Buffer m_step, m_logits;
    std::unique_ptr<vkrt::Program> m_full, m_prefill;    // split attention (positions >= kSplitFrom)
    std::unique_ptr<vkrt::Program> m_full1, m_prefill1;  // single-pass attention (positions below)
    // greedy look-ahead. m_logits holds a region of m_la_stride bytes for the real steps (region 0) and one per guess
    // slot (slot i -> region i + 1; 2N slots, or N + 1 without batches). In each region: the
    // logits, then from m_la_slot the argmax token. A slot's programs are m_full / m_full1 with the embedding reading
    // the previous step's argmax (a device buffer) and the lm_head + argmax writing its region; its own Step buffer
    // holds its position only.
    LookAhead m_la = LookAhead::Off;
    uint32_t m_la_depth = 0;  // N
    bool m_la_batches = true;  // a batch at a time; false: Device::waits_one_by_one()
    VkDeviceSize m_la_slot = 0, m_la_stride = 0;
    struct LaSlot {
        vkrt::Buffer step;
        std::unique_ptr<vkrt::Program> full, full1;
    };
    std::vector<LaSlot> m_la_slots;
    struct Guess {
        uint32_t pos, slot;
        vkrt::Program* prog;  // the program it was submitted on
    };
    std::deque<Guess> m_la_q;    // pending guesses by position; the first m_la_landed are waited for (on the host)
    size_t m_la_landed = 0;
    uint32_t m_la_next = 0;      // the slot of the next guess
    int32_t m_la_token = -1;     // the token the first pending guess was computed for (-1: nothing can match it), or,
                                 // while paused, would have been
    int m_la_right = 0;          // guesses in a row that were right, or, while paused, would have been
    bool m_la_last_hit = false;  // the last request was served by a guess (la_after then has nothing to do)
    int m_la_misses = 0;         // in a row
    // batched prefill: the chunk's token ids (host-visible), the chunk program and the one-row logits program
    uint32_t m_chunk = 0;
    bool m_int4 = false;
    int64_t m_min_batched = 0, m_min_batched_pos = 0;
    vkrt::Buffer m_ids;
    std::unique_ptr<vkrt::Program> m_pf_chunk, m_pf_logits;
    std::string m_summary;
    struct StateAt {
        const vkrt::Buffer* buf;
        VkDeviceSize off;  // bytes
        size_t floats;
    };
    // hybrid: one buffer per DeltaNet layer (conv + recurrent state); Inkling: one buffer of every conv state
    std::vector<const vkrt::Buffer*> m_recs;
    std::map<std::tuple<int, int, int>, StateAt> m_state_at;  // (layer or slot, StateVar::Kind, sub) -> its state
    const StateAt& state_at(const StateVar& sv) const;
    int64_t m_tokens = 0;  // valid token ids: 0 .. m_tokens - 1 (the embedding's rows)
};

// Decode steps at positions below this use the single-pass attention (one workgroup per query head); from here on the
// split attention. The split's extra dispatch and barrier per layer cost more than they save while the cache is short
// (measured in a browser, README "Measured performance").
constexpr uint32_t kSplitFrom = 256;

// When a batched prefill chunk beats one decode step per token (measured in a browser, README "Measured
// performance"). Qwen-style models: a chunk's matmuls cost about as much per 64-token tile as 64 decode steps, so a
// chunk wins only when it is nearly full: from about 225 tokens (int8), hence 240. A step's attention grows with its
// position and a chunk's much less, so deeper chunks win by more; int4 decode steps are cheaper (half the weight bytes)
// while int4 chunks are not, so an int4 chunk wins only from about position 1,000.
constexpr int64_t kMinBatched = 240;
constexpr int64_t kMinBatchedPosInt4 = 1024;
// Those two were measured on Qwen3-0.6B only. A decode step reads every weight once, so its cost grows with the
// weights (about 0.4-0.6 GB on Qwen3-0.6B, about 5 GB on Qwen3-8B int4: 30-55 ms per step in Brave on an M4 Max),
// while a chunk reads them once for all its tokens. From kBigModelWeightBytes of weights, chunks therefore run from the
// first prompt token and while kMinBatchedBig tokens remain (one full 64-token matmul tile). Qwen3-0.6B and
// Qwen3.5-0.8B (int8 or int4) stay below it and keep the rules above; Qwen3-4B int4 and larger are above it.
// Starting points, to be confirmed by measurement in a browser (README "Performance").
constexpr uint64_t kBigModelWeightBytes = uint64_t(1) << 30;
constexpr int64_t kMinBatchedBig = 64;

// When a non-Inkling model runs a batched prefill chunk: while at least min_n prompt tokens remain, from position
// min_pos on. override is OV_VULKAN_MIN_CHUNK (0: not set), which replaces min_n and drops min_pos for every model.
struct BatchRule {
    int64_t min_n, min_pos;
};
constexpr BatchRule batch_rule(uint64_t weight_bytes, bool any_int4, int64_t override) {
    if (override)
        return {override, 0};
    if (weight_bytes >= kBigModelWeightBytes)
        return {kMinBatchedBig, 0};
    return {kMinBatched, any_int4 ? kMinBatchedPosInt4 : 0};
}
static_assert(batch_rule(600ull << 20, false, 0).min_n == kMinBatched && batch_rule(600ull << 20, false, 0).min_pos == 0,
              "a small int8 model keeps the 0.6B rule");
static_assert(batch_rule(450ull << 20, true, 0).min_pos == kMinBatchedPosInt4, "a small int4 model keeps the 0.6B rule");
static_assert(batch_rule(5ull << 30, true, 0).min_pos == 0 && batch_rule(5ull << 30, true, 0).min_n == kMinBatchedBig,
              "a big int4 model chunks from the first token");
static_assert(batch_rule(5ull << 30, true, 7).min_n == 7 && batch_rule(450ull << 20, true, 7).min_pos == 0,
              "OV_VULKAN_MIN_CHUNK overrides both");
// Inkling-2: a chunk's cost follows the expert tiles its tokens make live, not its token count (Brave, M4 Max: a
// 33-token chunk ~40 ms per layer visit, as much as a full one, vs ~29 ms per one-token decode step for all 48
// visits), so a chunk wins from roughly 50-100 tokens. Starting point; OV_VULKAN_MIN_CHUNK overrides it (debug).
constexpr int64_t kMinBatchedInk = 64;
// Inkling-2 prompt tokens per chunk (pf_route.comp takes at most 512).
constexpr uint32_t kChunkInk = 512;

// Debug switches read from the environment (README "Usage"): OV_VULKAN_CHUNK=0 builds no batched prefill program
// (every prompt token one decode step, for A/B runs); OV_VULKAN_MIN_CHUNK=<n> (n >= 1) replaces Inkling's
// kMinBatchedInk, and for the other models kMinBatched (and drops kMinBatchedPosInt4).
bool chunk_disabled();
int64_t min_chunk_override();  // 0: not set

}  // namespace ovvk
