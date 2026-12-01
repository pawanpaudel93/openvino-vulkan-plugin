// The executor: every buffer allocated at compile time, the decode step recorded ONCE into a command buffer.
// Per token: write {token, pos} into the host-visible Step buffer, one vkQueueSubmit, one fence wait, read logits.
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "lower.hpp"
#include "vkrt.hpp"

namespace ovvk {

struct StepTiming {
    double write_us = 0, submit_us = 0, wait_us = 0, read_us = 0;
    uint64_t tokens = 0, submits = 0;
};

class Engine {
public:
    Engine(const Lowered& model, uint32_t n_ctx);
    ~Engine();

    // Runs the token at position `pos` (its KV slot; attention covers slots 0..pos, so slots > pos are stale and
    // simply overwritten later). With `logits` non-null, the final norm + lm_head run too and the vocab-size
    // logits are copied there; without, the shorter prefill program runs.
    void step(int32_t token, uint32_t pos, float* logits);

    uint32_t n_ctx() const { return m_n_ctx; }
    int64_t vocab() const { return m_hp.vocab; }
    const std::string& summary() const { return m_summary; }
    std::string device_name() const { return m_dev->description(); }
    StepTiming timing;  // accumulated over all steps

private:
    void build(const Lowered& model, uint32_t n_ctx);
    void release();

    HParams m_hp;
    uint32_t m_n_ctx = 0;
    std::unique_ptr<vkrt::Device> m_dev;
    std::deque<vkrt::Buffer> m_buffers;  // all but step/logits; a deque so Range pointers stay valid
    vkrt::Buffer m_step, m_logits;
    std::unique_ptr<vkrt::Program> m_full, m_prefill;
    std::string m_summary;
};

}  // namespace ovvk
