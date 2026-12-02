// The executor: every buffer allocated at compile time, the decode step recorded ONCE into a command buffer.
// Per token: write {token, pos} into the host-visible Step buffer, one vkQueueSubmit, one fence wait, read logits.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "lower.hpp"
#include "vkrt.hpp"

namespace ovvk {

struct StepTiming {
    double write_us = 0, submit_us = 0, wait_us = 0, read_us = 0;
    uint64_t tokens = 0, submits = 0;
    uint64_t chunks = 0;  // prefill chunk runs (their tokens are counted in `tokens`)
};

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

    // Hybrid models: the conv and recurrent states of the DeltaNet layers (f32, in the IR's layout: conv
    // [channels][conv_k], recurrent [nv][dk][dv]). reset_recurrent() zeroes all of them; read/write_state copy one.
    bool hybrid() const { return !m_recs.empty(); }
    void reset_recurrent();
    size_t state_floats(int layer, bool conv) const;
    // `bytes`: the caller's buffer size; anything but state_floats(layer, conv) * 4 is refused
    void read_state(int layer, bool conv, float* dst, size_t bytes);
    void write_state(int layer, bool conv, const float* src, size_t bytes);

    uint32_t n_ctx() const { return m_n_ctx; }
    int64_t vocab() const { return m_hp.vocab; }
    const std::string& summary() const { return m_summary; }
    std::string device_name() const { return m_dev->description(); }
    StepTiming timing;  // accumulated over all steps

private:
    void build(const Lowered& model, uint32_t n_ctx);
    void release();
    void run(vkrt::Program& prog, const vkrt::Step& st, float* logits);

    HParams m_hp;
    uint32_t m_n_ctx = 0;
    std::unique_ptr<vkrt::Device> m_dev;
    std::deque<vkrt::Buffer> m_buffers;  // all but step/logits; a deque so Range pointers stay valid
    vkrt::Buffer m_step, m_logits;
    std::unique_ptr<vkrt::Program> m_full, m_prefill;    // split attention (positions >= kSplitFrom)
    std::unique_ptr<vkrt::Program> m_full1, m_prefill1;  // single-pass attention (positions below)
    // batched prefill: the chunk's token ids (host-visible), the chunk program and the one-row logits program
    uint32_t m_chunk = 0;
    bool m_int4 = false;
    vkrt::Buffer m_ids;
    std::unique_ptr<vkrt::Program> m_pf_chunk, m_pf_logits;
    std::string m_summary;
    struct RecAt {
        const vkrt::Buffer* buf;
        VkDeviceSize conv, rec;  // offsets of the conv and the recurrent state in `buf`
    };
    std::vector<const vkrt::Buffer*> m_recs;  // hybrid: one buffer per DeltaNet layer (conv + recurrent state)
    std::map<int, RecAt> m_rec_at;            // layer -> its states
    size_t m_conv_floats = 0, m_rec_floats = 0;
};

}  // namespace ovvk
