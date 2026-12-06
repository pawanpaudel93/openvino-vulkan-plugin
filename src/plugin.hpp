// VULKAN: an OpenVINO device plugin that runs decoder LLM IRs (Qwen3 family, int8/int4 weights, stateful) with its
// own Vulkan compute kernels. compile_model lowers the graph to a fixed set of fused ops (lower.hpp) and records the
// whole decode step into one command buffer (engine.hpp); infer() replays it once per token.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "engine.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/ivariable_state.hpp"

namespace ovvk {

constexpr const char* kDevice = "VULKAN";
constexpr const char* kNCtx = "VULKAN_N_CTX";
// Read-only compiled-model property: the greedy look-ahead's state and counts (Engine::LookAhead), as
// "<state> hits=<n> misses=<n> drops=<n>" (tests and debugging)
constexpr const char* kLookAhead = "VULKAN_LOOKAHEAD";

void log(const std::string& msg);
bool verbose();

struct Config {
    uint32_t n_ctx = 4096;
    // Returns false for keys VULKAN does not use; those are accepted and ignored.
    bool set(const std::string& key, const ov::Any& value);
};

class Plugin : public ov::IPlugin {
public:
    Plugin();
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties) const override;
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties,
                                                      const ov::SoPtr<ov::IRemoteContext>& context) const override;
    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name, const ov::AnyMap& arguments) const override;
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override;
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override;
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override;
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>& model,
                                    const ov::AnyMap& properties) const override;

private:
    Config m_cfg;
};

// The KV position of one infer request. The KV cache itself lives in the compiled model's Engine (one per compiled
// model, as GenAI uses one request); a request whose cache was taken over by another request fails clearly.
struct Session {
    uint64_t id = 0;
    uint32_t kv_len = 0;
    size_t n_variables = 0;  // KV variables (a trim must cover all of them)
    // KV trims requested through set_state, per variable name, applied at the next infer(). GenAI trims every
    // variable in turn (get_state, then set_state with a shorter copy), so each must see the untrimmed length.
    std::map<std::string, uint32_t> trimmed;
    // Hybrid models: the recurrent (conv and DeltaNet) states live in the engine like the KV cache. They are zeroed
    // before this request's next infer when `zero_recurrent` is set (a new request, reset(), taking the engine over
    // from another request); states handed to set_state are kept in `staged` and uploaded then too.
    bool zero_recurrent = true;
    std::map<std::string, std::vector<float>> staged;
    // state calls since the last infer (logged with OV_VULKAN_VERBOSE=1: what GenAI does between turns)
    size_t n_reset = 0, n_get = 0, n_set = 0;
    // a reset or set_state since the last infer: the next infer is a new prompt for the greedy look-ahead (it drops
    // any guess in flight and ends a pause; Engine::la_resolve)
    bool new_prompt = false;
};

class CompiledModel : public ov::ICompiledModel {
public:
    CompiledModel(const std::shared_ptr<const ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin,
                  const Config& cfg);
    void export_model(std::ostream&) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;
    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

    Config m_cfg;
    std::string m_name;
    bool m_last_only = false;
    bool m_hybrid = false;                       // Gated DeltaNet model: the recurrent states cannot be rewound
    bool m_pos_from_ids = false;                 // hybrid: the graph's RoPE reads position_ids (else the cached length)
    std::map<std::string, StateVar> m_state_of;  // hybrid: variable id -> what it holds
    int64_t m_vocab = 0;
    int64_t m_tokens = 0;                        // valid input ids: 0 .. m_tokens - 1 (the embedding's rows)
    int m_ids = -1, m_pos = -1, m_beam = -1, m_mask = -1;  // input indices; -1 = the model has no such input
    std::vector<ov::op::util::VariableInfo> m_variables;
    std::unique_ptr<Engine> m_engine;
    mutable std::mutex m_mu;        // one step at a time on the shared engine
    mutable uint64_t m_owner = 0;   // Session::id whose tokens the KV cache holds
    mutable uint64_t m_next_id = 1;
    mutable StepTiming m_la_logged;  // look-ahead counts at the last summary line (InferRequest::infer)

protected:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;
};

class VariableState : public ov::IVariableState {
public:
    // `cm` and `sv` are set for the recurrent (conv / DeltaNet) states of hybrid models, null for KV caches
    VariableState(const ov::op::util::VariableInfo& info, std::shared_ptr<Session> session,
                  const CompiledModel* cm = nullptr, const StateVar* sv = nullptr);
    void reset() override;
    void set_state(const ov::SoPtr<ov::ITensor>& state) override;
    ov::SoPtr<ov::ITensor> get_state() const override;

private:
    size_t seq_axis() const;                  // the sequence axis of this variable's KV shape
    ov::Shape shape(uint32_t seq_len) const;  // this variable's KV shape at a given cached length
    uint32_t cached_len() const;              // the length get_state reports (after any pending trim)

    ov::Shape recurrent_shape() const;        // a recurrent state's shape (batch 1)

    ov::op::util::VariableInfo m_info;
    std::shared_ptr<Session> m_session;
    const CompiledModel* m_cm = nullptr;
    const StateVar* m_sv = nullptr;
};

class InferRequest : public ov::ISyncInferRequest {
public:
    explicit InferRequest(const std::shared_ptr<const CompiledModel>& model);
    void infer() override;
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override { return {}; }

private:
    std::shared_ptr<const CompiledModel> m_model;
    std::shared_ptr<Session> m_session;
    std::vector<ov::SoPtr<ov::IVariableState>> m_states;
};

}  // namespace ovvk
