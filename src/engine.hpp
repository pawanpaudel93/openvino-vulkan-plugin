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

// Greedy look-ahead (OV_VULKAN_LOOKAHEAD, default 1; look_ahead_wanted()). Every decode step that returns logits
// also computes their argmax on the GPU (argmax.comp). Right after such a step for one token at position p, the
// engine submits the step for position p + 1 whose embedding reads that argmax from a device buffer (embed.comp
// -DDEV_TOKEN), so it runs while GenAI samples in the guest. When GenAI's next request is that token at p + 1, its
// logits are already computed (a hit); anything else waits the guess out and throws it away (its KV slot p + 1 is
// simply rewritten by the real step). Sampling GenAI's way is untouched: a hit returns exactly the logits the real
// step would have (the same program, the same token).
// One state, owned by the engine (the infer request's mutex serializes it):
//   Off      - not built: OV_VULKAN_LOOKAHEAD=0, or a model with recurrent states (hybrid, Inkling), which a
//              thrown-away guess would corrupt. Never changes.
//   Ready    - the next single-token step may be followed by a guess.
//   InFlight - a guess for (la_token(), la_pos()) is submitted; the next request resolves it (hit, miss or drop).
//   Paused   - two misses in a row (sampling at temperature > 0 is guessing badly): no guesses until the next
//              prompt (a multi-token request) or a state reset.
enum class LookAhead { Off, Ready, InFlight, Paused };
const char* to_string(LookAhead s);
// OV_VULKAN_LOOKAHEAD: "0" builds no look-ahead; unset, empty or "1" builds it; anything else is refused.
bool look_ahead_wanted();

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

    // Greedy look-ahead (LookAhead above). la_resolve() runs before a request's tokens: with a guess in flight it
    // returns true when the request is that guess (one token, `token` at `pos`) and copies its logits to `logits`;
    // otherwise it waits the guess out and throws it away (a miss: a different token or position; a drop when
    // `prompt`, a multi-token request or one after a state reset, which also ends a pause). la_after() runs after a
    // one-token step at `pos` that returned logits: it submits the guess for pos + 1 when Ready and pos + 1 < n_ctx.
    LookAhead la_state() const { return m_la; }
    bool la_resolve(bool prompt, int64_t n, int32_t token, uint32_t pos, float* logits);
    void la_after(uint32_t pos);
    uint32_t la_pos() const { return m_la_pos; }
    int32_t la_token() const { return m_la_token; }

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
    void la_finish(bool hit, float* logits);  // waits the guess in flight; a hit copies its logits

    HParams m_hp;
    uint32_t m_n_ctx = 0;
    std::unique_ptr<vkrt::Device> m_dev;
    std::deque<vkrt::Buffer> m_buffers;  // all but step/logits; a deque so Range pointers stay valid
    vkrt::Buffer m_step, m_logits;
    std::unique_ptr<vkrt::Program> m_full, m_prefill;    // split attention (positions >= kSplitFrom)
    std::unique_ptr<vkrt::Program> m_full1, m_prefill1;  // single-pass attention (positions below)
    // greedy look-ahead: the guess programs (m_full / m_full1 with the embedding reading m_tok), their own Step buffer
    // (its pos only), the argmax's device-local token and partials; the host's copy of the token is at m_la_slot
    // bytes into m_logits (right after the logits)
    LookAhead m_la = LookAhead::Off;
    std::unique_ptr<vkrt::Program> m_la_full, m_la_full1;
    vkrt::Program* m_la_prog = nullptr;  // the one in flight
    vkrt::Buffer m_step_la;
    VkDeviceSize m_la_slot = 0;
    uint32_t m_la_pos = 0;
    int32_t m_la_token = 0;
    int m_la_misses = 0;  // in a row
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
