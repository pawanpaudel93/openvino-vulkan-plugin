#include "plugin.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <set>

#include "openvino/core/except.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"

namespace ovvk {

void log(const std::string& msg) {
    std::fprintf(stderr, "[VULKAN] %s\n", msg.c_str());
    std::fflush(stderr);
}

bool verbose() {
    static const bool v = [] {
        const char* e = std::getenv("OV_VULKAN_VERBOSE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return v;
}

bool Config::set(const std::string& key, const ov::Any& value) {
    if (key != kNCtx)
        return false;
    const std::string s = value.as<std::string>();
    unsigned long v = 0;
    try {
        v = std::stoul(s);
    } catch (const std::exception&) {
        OPENVINO_THROW("VULKAN: ", kNCtx, " must be a positive integer, got '", s, "'");
    }
    OPENVINO_ASSERT(v >= 16 && v <= 65536, "VULKAN: ", kNCtx, " out of range [16, 65536]: ", s);
    n_ctx = static_cast<uint32_t>(v);
    return true;
}

namespace {

// GenAI and Core pass generic keys (performance hints, cache dir, ...). They mean nothing here; say so once per key.
void note_ignored(const std::string& key) {
    static std::mutex mu;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(key).second)
        log("ignoring property " + key + " (not used by VULKAN)");
}

// The Vulkan device name, for FULL_DEVICE_NAME (created once: instance + device creation is not free).
std::string device_name() {
    static std::once_flag once;
    static std::string name;
    std::call_once(once, [] {
        try {
            vkrt::Device d;
            name = d.description();
        } catch (const std::exception& e) {
            name = std::string("no usable Vulkan device: ") + e.what();
        }
    });
    return name;
}

std::vector<int64_t> read_ints(const ov::SoPtr<ov::ITensor>& t, const char* what) {
    const size_t n = t->get_size();
    std::vector<int64_t> v(n);
    if (t->get_element_type() == ov::element::i64) {
        std::memcpy(v.data(), t->data(), n * 8);
    } else if (t->get_element_type() == ov::element::i32) {
        auto p = static_cast<const int32_t*>(t->data());
        for (size_t i = 0; i < n; ++i)
            v[i] = p[i];
    } else {
        OPENVINO_THROW("VULKAN: ", what, " must be i64 or i32, got ", t->get_element_type());
    }
    return v;
}

}  // namespace

// ---------------------------------------------------------------- Plugin

Plugin::Plugin() {
    set_device_name(kDevice);
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties) const {
    Config cfg = m_cfg;
    for (const auto& [k, v] : properties)
        if (!cfg.set(k, v))
            note_ignored(k);
    return std::make_shared<CompiledModel>(model, shared_from_this(), cfg);
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&,
                                                          const ov::SoPtr<ov::IRemoteContext>&) const {
    OPENVINO_THROW("VULKAN: remote contexts are not supported");
}

void Plugin::set_property(const ov::AnyMap& properties) {
    for (const auto& [k, v] : properties)
        if (!m_cfg.set(k, v))
            note_ignored(k);
}

ov::Any Plugin::get_property(const std::string& name, const ov::AnyMap&) const {
    if (name == ov::supported_properties.name()) {
        return std::vector<ov::PropertyName>{
            {ov::supported_properties.name(), ov::PropertyMutability::RO},
            {ov::available_devices.name(), ov::PropertyMutability::RO},
            {ov::device::full_name.name(), ov::PropertyMutability::RO},
            {ov::device::architecture.name(), ov::PropertyMutability::RO},
            {ov::device::type.name(), ov::PropertyMutability::RO},
            {ov::device::capabilities.name(), ov::PropertyMutability::RO},
            {ov::range_for_async_infer_requests.name(), ov::PropertyMutability::RO},
            {ov::optimal_number_of_infer_requests.name(), ov::PropertyMutability::RO},
            {ov::execution_devices.name(), ov::PropertyMutability::RO},
            {kNCtx, ov::PropertyMutability::RW},
        };
    }
    if (name == ov::internal::supported_properties.name())
        return std::vector<ov::PropertyName>{};
    if (name == ov::available_devices.name())
        return std::vector<std::string>{""};
    if (name == ov::device::full_name.name())
        return std::string("VULKAN (") + device_name() + ")";
    if (name == ov::device::architecture.name())
        return std::string("VULKAN");
    if (name == ov::device::type.name())
        return ov::device::Type::INTEGRATED;
    if (name == ov::device::capabilities.name())
        return std::vector<std::string>{ov::device::capability::FP32, ov::device::capability::INT8};
    if (name == ov::range_for_async_infer_requests.name())
        return std::tuple<unsigned int, unsigned int, unsigned int>{1, 1, 1};
    if (name == ov::optimal_number_of_infer_requests.name())
        return 1u;
    if (name == ov::execution_devices.name())
        return std::vector<std::string>{kDevice};
    if (name == kNCtx)
        return m_cfg.n_ctx;
    OPENVINO_THROW("VULKAN: unsupported property ", name);
}

ov::SoPtr<ov::IRemoteContext> Plugin::create_context(const ov::AnyMap&) const {
    OPENVINO_THROW("VULKAN: remote contexts are not supported");
}
ov::SoPtr<ov::IRemoteContext> Plugin::get_default_context(const ov::AnyMap&) const {
    OPENVINO_THROW("VULKAN: remote contexts are not supported");
}
std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream&, const ov::AnyMap&) const {
    OPENVINO_THROW("VULKAN: import_model is not supported");
}
std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream&, const ov::SoPtr<ov::IRemoteContext>&,
                                                         const ov::AnyMap&) const {
    OPENVINO_THROW("VULKAN: import_model is not supported");
}
std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor&, const ov::AnyMap&) const {
    OPENVINO_THROW("VULKAN: import_model is not supported");
}
std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor&, const ov::SoPtr<ov::IRemoteContext>&,
                                                         const ov::AnyMap&) const {
    OPENVINO_THROW("VULKAN: import_model is not supported");
}

ov::SupportedOpsMap Plugin::query_model(const std::shared_ptr<const ov::Model>& model, const ov::AnyMap&) const {
    // The graph is lowered as a whole, so support is all-or-nothing.
    ov::SupportedOpsMap res;
    try {
        lower(*model);
    } catch (const std::exception& e) {
        log(std::string("query_model: not supported: ") + e.what());
        return res;
    }
    for (const auto& op : model->get_ordered_ops())
        res[op->get_friendly_name()] = get_device_name();
    return res;
}

// ---------------------------------------------------------------- CompiledModel

CompiledModel::CompiledModel(const std::shared_ptr<const ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin, const Config& cfg)
    : ov::ICompiledModel(model, plugin), m_cfg(cfg), m_name(model->get_friendly_name()) {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < inputs().size(); ++i) {
        const auto& names = inputs()[i].get_names();
        if (names.count("input_ids"))
            m_ids = int(i);
        else if (names.count("position_ids"))
            m_pos = int(i);
        else if (names.count("beam_idx"))
            m_beam = int(i);
        else if (names.count("attention_mask"))
            m_mask = int(i);
    }
    OPENVINO_ASSERT(m_ids >= 0, "VULKAN: the model has no 'input_ids' input (embedding inputs are not supported)");
    OPENVINO_ASSERT(outputs().size() == 1 && outputs()[0].get_element_type() == ov::element::f32,
                    "VULKAN: expected one f32 logits output");
    for (const auto& v : model->get_variables())
        m_variables.push_back(v->get_info());

    const Lowered lw = lower(*model);
    m_vocab = lw.hp.vocab;
    m_tokens = lw.embed_rows ? lw.embed_rows : lw.hp.vocab;
    m_last_only = lw.last_only;
    m_hybrid = lw.hybrid;
    m_pos_from_ids = lw.positions_from_ids;
    for (const StateVar& sv : lw.states)
        m_state_of[sv.id] = sv;
    m_engine = std::make_unique<Engine>(lw, m_cfg.n_ctx);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char tail[96];
    std::snprintf(tail, sizeof tail, "; logits=%s; compiled in %.1f s", m_last_only ? "last position" : "every position",
                  secs);
    log("compiled '" + m_name + "': " + lw.summary + "; " + m_engine->summary() + tail);
}

void CompiledModel::export_model(std::ostream&) const {
    OPENVINO_THROW("VULKAN: export_model is not supported");
}

std::shared_ptr<const ov::Model> CompiledModel::get_runtime_model() const {
    OPENVINO_THROW("VULKAN: get_runtime_model is not supported (the model runs as fused Vulkan kernels)");
}

void CompiledModel::set_property(const ov::AnyMap& properties) {
    for (const auto& [k, v] : properties)
        note_ignored(k);
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    if (name == ov::supported_properties.name()) {
        return std::vector<ov::PropertyName>{
            {ov::supported_properties.name(), ov::PropertyMutability::RO},
            {ov::model_name.name(), ov::PropertyMutability::RO},
            {ov::optimal_number_of_infer_requests.name(), ov::PropertyMutability::RO},
            {ov::execution_devices.name(), ov::PropertyMutability::RO},
            {ov::loaded_from_cache.name(), ov::PropertyMutability::RO},
            {kNCtx, ov::PropertyMutability::RO},
            {kLookAhead, ov::PropertyMutability::RO},
        };
    }
    if (name == ov::model_name.name())
        return m_name;
    if (name == ov::optimal_number_of_infer_requests.name())
        return 1u;
    if (name == ov::execution_devices.name())
        return std::vector<std::string>{kDevice};
    if (name == ov::loaded_from_cache.name())
        return false;
    if (name == kNCtx)
        return m_cfg.n_ctx;
    if (name == kLookAhead) {
        std::lock_guard<std::mutex> lock(m_mu);
        const StepTiming& t = m_engine->timing;
        return std::string(to_string(m_engine->la_state())) + " hits=" + std::to_string(t.la_hits) +
               " misses=" + std::to_string(t.la_misses) + " drops=" + std::to_string(t.la_drops);
    }
    OPENVINO_THROW("VULKAN: unsupported compiled-model property ", name);
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

// ---------------------------------------------------------------- VariableState

VariableState::VariableState(const ov::op::util::VariableInfo& info, std::shared_ptr<Session> session,
                             const CompiledModel* cm, const StateVar* sv)
    : ov::IVariableState(info.variable_id), m_info(info), m_session(std::move(session)), m_cm(cm), m_sv(sv) {}

// The KV variables of the IR are one Vulkan KV cache (and, in hybrid models, the recurrent states one buffer next to
// it), so resetting any of them resets all.
void VariableState::reset() {
    m_session->kv_len = 0;
    m_session->trimmed.clear();
    m_session->zero_recurrent = true;
    m_session->staged.clear();
    m_session->new_prompt = true;
    ++m_session->n_reset;
}

ov::Shape VariableState::recurrent_shape() const {
    const ov::PartialShape& ps = m_info.data_shape;
    ov::Shape s(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) {
        OPENVINO_ASSERT(i == 0 || ps[i].is_static(), "VULKAN: recurrent state ", m_name, " has shape ", ps);
        s[i] = i == 0 ? 1 : size_t(ps[i].get_length());
    }
    return s;
}

// The variable's shape [batch, n_kv, seq, head_dim] as the model declares it, with batch 1 and the sequence axis (the
// one dynamic axis besides batch) set to seq_len.
size_t VariableState::seq_axis() const {
    const ov::PartialShape& ps = m_info.data_shape;
    OPENVINO_ASSERT(ps.rank().is_static() && ps.size() == 4, "VULKAN: variable ", m_name, " has shape ", ps,
                    ", expected a rank-4 KV cache");
    size_t axis = 0;
    for (size_t i = 1; i < 4; ++i)
        if (ps[i].is_dynamic()) {
            OPENVINO_ASSERT(axis == 0, "VULKAN: variable ", m_name, " has more than one dynamic axis: ", ps);
            axis = i;
        }
    OPENVINO_ASSERT(axis != 0, "VULKAN: variable ", m_name, " has no dynamic sequence axis: ", ps);
    return axis;
}

ov::Shape VariableState::shape(uint32_t seq_len) const {
    const ov::PartialShape& ps = m_info.data_shape;
    const size_t seq = seq_axis();
    ov::Shape s(4);
    for (size_t i = 0; i < 4; ++i)
        s[i] = i == seq ? seq_len : ps[i].is_static() ? size_t(ps[i].get_length()) : 1;  // dynamic batch -> 1
    return s;
}

uint32_t VariableState::cached_len() const {
    auto it = m_session->trimmed.find(m_name);
    return it != m_session->trimmed.end() ? it->second : m_session->kv_len;
}

// The KV cache lives on the GPU in f16 for all variables together, so get_state does not return its contents: it
// returns a zero-filled tensor of the right shape and current length. That is what GenAI's KV trim
// (utils::trim_kv_cache) needs: it reads the shape, copies a shorter prefix and hands it back to set_state.
ov::SoPtr<ov::ITensor> VariableState::get_state() const {
    ++m_session->n_get;
    if (m_sv) {
        // a recurrent state: its real contents (the staged copy, zeros after a reset, or the engine's)
        OPENVINO_ASSERT(m_info.data_type == ov::element::f32, "VULKAN: recurrent state ", m_name, " is not f32");
        auto t = ov::make_tensor(m_info.data_type, recurrent_shape());
        float* dst = static_cast<float*>(t->data());
        const size_t bytes = t->get_byte_size();
        const Session& s = *m_session;
        std::lock_guard<std::mutex> lock(m_cm->m_mu);
        const size_t want = m_cm->m_engine->state_floats(*m_sv) * 4;
        OPENVINO_ASSERT(bytes == want, "VULKAN: recurrent state ", m_name, " declares ", bytes, " bytes, the engine holds ",
                        want);
        if (auto it = s.staged.find(m_name); it != s.staged.end()) {
            OPENVINO_ASSERT(it->second.size() * 4 == bytes, "VULKAN: staged state ", m_name, " has the wrong size");
            std::memcpy(dst, it->second.data(), bytes);
        } else if (s.zero_recurrent || m_cm->m_owner != s.id) {
            std::memset(dst, 0, bytes);
        } else {
            m_cm->m_engine->read_state(*m_sv, dst, bytes);
        }
        return t;
    }
    auto t = ov::make_tensor(m_info.data_type, shape(cached_len()));
    std::memset(t->data(), 0, t->get_byte_size());
    return t;
}

// Only shortening is supported (a trim): the tensor must have this variable's shape with a sequence length no
// longer than the cached one. Its contents are not uploaded; the cached positions beyond the new length are dropped.
void VariableState::set_state(const ov::SoPtr<ov::ITensor>& state) {
    ++m_session->n_set;
    m_session->new_prompt = true;
    if (m_sv) {
        // a recurrent state: any contents of its exact shape, uploaded at the next infer
        const ov::Shape want = recurrent_shape();
        OPENVINO_ASSERT(state->get_element_type() == ov::element::f32 && state->get_shape() == want,
                        "VULKAN: set_state(", m_name, ") expects f32 ", want, ", got ", state->get_element_type(), " ",
                        state->get_shape());
        const size_t n = ov::shape_size(want);
        {
            std::lock_guard<std::mutex> lock(m_cm->m_mu);
            const size_t floats = m_cm->m_engine->state_floats(*m_sv);
            OPENVINO_ASSERT(n == floats && state->get_byte_size() == floats * 4, "VULKAN: set_state(", m_name,
                            ") got ", state->get_byte_size(), " bytes, the engine holds ", floats * 4);
        }
        const float* src = static_cast<const float*>(state->data());
        m_session->staged[m_name].assign(src, src + n);
        return;
    }
    const uint32_t len = cached_len();
    const size_t seq = seq_axis();
    const ov::Shape have = shape(len), got = state->get_shape();
    bool ok = got.size() == 4 && state->get_element_type() == m_info.data_type;
    for (size_t i = 0; ok && i < 4; ++i)
        ok = i == seq ? got[i] <= len : got[i] == have[i];
    OPENVINO_ASSERT(ok, "VULKAN: set_state(", m_name, ") supports only trimming the KV cache: expected ",
                    m_info.data_type, " ", have, " with a sequence length (axis ", seq, ") <= ", len, ", got ",
                    state->get_element_type(), " ", got);
    m_session->trimmed[m_name] = uint32_t(got[seq]);
    if (verbose())
        log("set_state(" + m_name + "): KV cache trimmed from " + std::to_string(len) + " to " +
            std::to_string(got[seq]) + " positions");
}

// ---------------------------------------------------------------- InferRequest

InferRequest::InferRequest(const std::shared_ptr<const CompiledModel>& model)
    : ov::ISyncInferRequest(model), m_model(model), m_session(std::make_shared<Session>()) {
    {
        std::lock_guard<std::mutex> lock(model->m_mu);
        m_session->id = model->m_next_id++;
    }
    for (const auto& port : get_inputs())
        allocate_tensor(port, [port](ov::SoPtr<ov::ITensor>& t) {
            const auto& ps = port.get_partial_shape();
            t = ov::make_tensor(port.get_element_type(), ps.is_dynamic() ? ov::Shape{0} : ps.to_shape());
        });
    for (const auto& port : get_outputs())
        allocate_tensor(port, [port](ov::SoPtr<ov::ITensor>& t) {
            t = ov::make_tensor(port.get_element_type(), ov::Shape{0, 0, 0});
        });
    for (const auto& v : model->m_variables) {
        auto it = model->m_state_of.find(v.variable_id);
        const bool rec = it != model->m_state_of.end() && (it->second.kind == StateVar::Kind::Conv ||
                                                           it->second.kind == StateVar::Kind::Recurrent);
        if (rec)
            m_states.emplace_back(std::make_shared<VariableState>(v, m_session, model.get(), &it->second));
        else
            m_states.emplace_back(std::make_shared<VariableState>(v, m_session));
        m_session->n_variables += !rec;
    }
}

std::vector<ov::SoPtr<ov::IVariableState>> InferRequest::query_state() const {
    return m_states;
}

void InferRequest::infer() {
    const auto t0 = std::chrono::steady_clock::now();
    const CompiledModel& cm = *m_model;
    const auto& in = get_inputs();
    const auto ids_t = get_tensor(in[cm.m_ids]);
    const auto& ids_shape = ids_t->get_shape();
    OPENVINO_ASSERT(ids_shape.size() == 2 && ids_shape[0] == 1, "VULKAN: input_ids must be [1, n] (batch 1), got ",
                    ids_shape);
    const std::vector<int64_t> ids = read_ints(ids_t, "input_ids");
    const int64_t n = int64_t(ids.size());
    OPENVINO_ASSERT(n > 0, "VULKAN: empty input_ids");
    // checked as int64, before the int32 cast below (4294967301 must not become token 5)
    for (int64_t id : ids)
        OPENVINO_ASSERT(id >= 0 && id < cm.m_tokens, "VULKAN: token id ", id, " out of range [0, ", cm.m_tokens, ")");

    Session& s = *m_session;
    if (!s.trimmed.empty()) {
        // a trim through set_state: GenAI shortens every KV variable by the same amount before the next infer
        const uint32_t len = s.trimmed.begin()->second;
        bool same = s.trimmed.size() == s.n_variables;
        for (const auto& [name, l] : s.trimmed)
            same &= l == len;
        OPENVINO_ASSERT(same, "VULKAN: set_state trimmed ", s.trimmed.size(), " of ", s.n_variables,
                        " KV variables, or to different lengths; all must be trimmed to the same length");
        // hybrid: the recurrent states summarise every cached token and cannot be shortened, so a trim is only
        // valid when the caller also sets all of them (a snapshot taken at that length)
        size_t n_rec = 0;
        for (const auto& [id, sv] : cm.m_state_of)
            n_rec += sv.kind == StateVar::Kind::Conv || sv.kind == StateVar::Kind::Recurrent;
        OPENVINO_ASSERT(!cm.m_hybrid || len >= s.kv_len || s.staged.size() == n_rec, "VULKAN: set_state trimmed the KV "
                        "cache from ", s.kv_len, " to ", len, " tokens but set ", s.staged.size(), " of ", n_rec,
                        " recurrent states; their contents cannot be trimmed, so set all of them with the trim");
        s.kv_len = std::min(s.kv_len, len);
        s.trimmed.clear();
    }
    int64_t p0 = s.kv_len;
    if (cm.m_hybrid && cm.m_pos_from_ids) {
        // the graph's RoPE reads position_ids, but the recurrent states always continue the cache: the positions
        // must be exactly the next ones (no rewind; a trim goes through set_state)
        OPENVINO_ASSERT(cm.m_pos >= 0, "VULKAN: the model's rotary positions read position_ids, but it is not an input");
        const auto pos = read_ints(get_tensor(in[cm.m_pos]), "position_ids");
        OPENVINO_ASSERT(int64_t(pos.size()) == n, "VULKAN: position_ids has ", pos.size(), " values for ", n,
                        " tokens");
        for (int64_t i = 0; i < n; ++i)
            OPENVINO_ASSERT(pos[size_t(i)] == p0 + i, "VULKAN: position_ids must continue the cache (", s.kv_len,
                            " positions) consecutively on this model (its recurrent states cannot rewind); got ",
                            pos[size_t(i)], " at ", i);
    } else if (cm.m_hybrid) {
        // the graph takes RoPE positions from the cached length (position_ids is not read), so the CPU plugin and
        // VULKAN both continue at the end of the cache whatever position_ids says
        if (verbose() && cm.m_pos >= 0) {
            const auto pos = read_ints(get_tensor(in[cm.m_pos]), "position_ids");
            if (!pos.empty() && pos[0] != p0)
                log("note: position_ids start at " + std::to_string(pos[0]) + ", the cache holds " +
                    std::to_string(p0) + " positions; the model continues at " + std::to_string(p0));
        }
    } else if (cm.m_pos >= 0) {
        const auto pos = read_ints(get_tensor(in[cm.m_pos]), "position_ids");
        OPENVINO_ASSERT(int64_t(pos.size()) == n, "VULKAN: position_ids has ", pos.size(), " values for ", n,
                        " tokens");
        p0 = pos[0];
        for (int64_t i = 1; i < n; ++i)
            OPENVINO_ASSERT(pos[i] == p0 + i, "VULKAN: position_ids must be consecutive (got ", pos[i], " at ", i,
                            " after ", p0, ")");
    }
    if (cm.m_beam >= 0)
        for (int64_t b : read_ints(get_tensor(in[cm.m_beam]), "beam_idx"))
            OPENVINO_ASSERT(b == 0, "VULKAN: beam_idx must be all zeros (batch 1, no beam search reordering)");
    if (cm.m_mask >= 0)
        for (int64_t m : read_ints(get_tensor(in[cm.m_mask]), "attention_mask"))
            OPENVINO_ASSERT(m == 1, "VULKAN: attention_mask must be all ones (no padding with batch 1)");
    OPENVINO_ASSERT(p0 >= 0 && p0 <= int64_t(s.kv_len), "VULKAN: position_ids start at ", p0, " but only ", s.kv_len,
                    " positions are cached (a gap cannot be filled)");
    OPENVINO_ASSERT(p0 + n <= int64_t(cm.m_engine->n_ctx()), "VULKAN: context full: ", p0, " cached + ", n,
                    " new tokens > n_ctx ", cm.m_engine->n_ctx(), " (set property ", kNCtx, ")");

    const bool last_only = cm.m_last_only;
    const int64_t V = cm.m_vocab;
    auto out = get_tensor(get_outputs()[0]);
    out->set_shape({1, size_t(last_only ? 1 : n), size_t(V)});
    float* dst = static_cast<float*>(out->data());

    std::lock_guard<std::mutex> lock(cm.m_mu);
    if (cm.m_owner != s.id) {
        // the engine's KV cache holds another request's tokens; only a request starting from 0 may take it over
        OPENVINO_ASSERT(p0 == 0, "VULKAN: the KV cache is held by another infer request of this compiled model; "
                                 "reset this request's state (one request per compiled model can keep context)");
        cm.m_owner = s.id;
        s.zero_recurrent = true;  // the recurrent states hold the other request's tokens
        s.new_prompt = true;      // and any look-ahead guess is the other request's
    }
    if (cm.m_hybrid) {
        if (s.zero_recurrent)
            cm.m_engine->reset_recurrent();
        s.zero_recurrent = false;
        for (const auto& [name, data] : s.staged) {
            const StateVar& sv = cm.m_state_of.at(name);
            cm.m_engine->write_state(sv, data.data(), data.size() * 4);
        }
        s.staged.clear();
    }
    // A position before the end of the cache means the caller rewound (GenAI trims history this way): the stale slots
    // are simply overwritten, since attention for position p reads slots 0..p only.
    s.kv_len = uint32_t(p0);
    Engine& e = *cm.m_engine;
    const StepTiming before = e.timing;
    // greedy look-ahead (engine.hpp): a guess in flight is this request (its logits are ready), or is thrown away
    const bool prompt = n > 1 || s.new_prompt;
    s.new_prompt = false;
    if (prompt && e.la_state() != LookAhead::Off) {
        // one line per prompt with the previous answer's counts (the playground's log; no per-token cost)
        const StepTiming& t = e.timing;
        const StepTiming& l = cm.m_la_logged;
        if (t.la_hits + t.la_misses + t.la_drops > l.la_hits + l.la_misses + l.la_drops) {
            char line[200];
            std::snprintf(line, sizeof line, "look-ahead since the last prompt: %llu hits, %llu misses (%s)",
                          (unsigned long long)(t.la_hits - l.la_hits), (unsigned long long)(t.la_misses - l.la_misses),
                          to_string(e.la_state()));
            log(line);
        }
    }
    const bool hit = e.la_resolve(prompt, n, int32_t(ids[0]), uint32_t(p0), dst);
    if (prompt)
        cm.m_la_logged = e.timing;
    // a chunk only while enough tokens remain and from the engine's start position (Engine::min_batched())
    const int64_t T = e.chunk();
    const int64_t min_n = e.min_batched(), min_pos = e.min_batched_pos();
    std::vector<int32_t> ids32;  // range-checked above; only a run long enough for a chunk needs them as int32
    if (T > 0 && n >= min_n)
        ids32.assign(ids.begin(), ids.end());
    if (hit)
        s.kv_len = uint32_t(p0 + 1);
    for (int64_t i = hit ? n : 0; i < n;) {
        if (T > 0 && n - i >= min_n && p0 + i >= min_pos) {
            // batched prefill: a chunk of up to T tokens, then the final norm + lm_head only for the rows whose logits
            // are returned (the last one when GenAI slices to the last position; every row otherwise)
            const uint32_t cnt = uint32_t(std::min(T, n - i));
            e.prefill(ids32.data() + i, cnt, uint32_t(p0 + i));
            s.kv_len = uint32_t(p0 + i + cnt);
            if (!last_only)
                for (uint32_t r = 0; r < cnt; ++r)
                    e.prefill_logits(r, dst + (i + r) * V);
            else if (i + cnt == n)
                e.prefill_logits(cnt - 1, dst);
            i += cnt;
        } else {
            // one decode step (a short prompt or remainder, positions below min_batched_pos(), every decode step)
            const bool want = !last_only || i == n - 1;
            e.step(int32_t(ids[size_t(i)]), uint32_t(p0 + i), want ? dst + (last_only ? 0 : i) * V : nullptr);
            s.kv_len = uint32_t(p0 + i + 1);
            ++i;
        }
    }
    if (n == 1)
        e.la_after(uint32_t(p0));  // the guess for p0 + 1 runs while GenAI samples (never after a prompt)
    if (verbose()) {
        if (s.n_reset || s.n_get || s.n_set)
            log("state calls before this infer: reset x" + std::to_string(s.n_reset) + ", get_state x" +
                std::to_string(s.n_get) + ", set_state x" + std::to_string(s.n_set));
        s.n_reset = s.n_get = s.n_set = 0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const StepTiming& t = e.timing;
        const double k = double(t.tokens - before.tokens);
        char line[640];
        int len = std::snprintf(line, sizeof line,
                                "infer: %lld tokens at pos %lld, %.1f ms (%.2f ms/token); per token: write %.1f us, "
                                "submit %.1f us, wait %.2f ms, readback %.1f us; %llu submits",
                                (long long)n, (long long)p0, ms, ms / k, (t.write_us - before.write_us) / k,
                                (t.submit_us - before.submit_us) / k, (t.wait_us - before.wait_us) / k / 1000.0,
                                (t.read_us - before.read_us) / k, (unsigned long long)(t.submits - before.submits));
        if (e.la_state() != LookAhead::Off && len > 0 && size_t(len) < sizeof line)
            len += std::snprintf(line + len, sizeof line - size_t(len),
                                 "; look-ahead %s, now %s (hits %llu, misses %llu, drops %llu)",
                                 hit ? "hit" : t.la_misses > before.la_misses ? "miss"
                                     : t.la_drops > before.la_drops         ? "dropped"
                                                                            : "none",
                                 to_string(e.la_state()), (unsigned long long)t.la_hits,
                                 (unsigned long long)t.la_misses, (unsigned long long)t.la_drops);
        if (const uint64_t c = t.chunks - before.chunks; c > 0 && len > 0 && size_t(len) < sizeof line) {
            // the same totals per prefill chunk (its share of the logits submits included)
            const double kc = double(c);
            std::snprintf(line + len, sizeof line - size_t(len),
                          "; batched prefill: %llu chunks of <= %lld tokens, %.1f ms/chunk; per chunk: write %.1f us, "
                          "submit %.1f us, wait %.2f ms, readback %.1f us",
                          (unsigned long long)c, (long long)T, ms / kc, (t.write_us - before.write_us) / kc,
                          (t.submit_us - before.submit_us) / kc, (t.wait_us - before.wait_us) / kc / 1000.0,
                          (t.read_us - before.read_us) / kc);
        }
        log(line);
    }
}

}  // namespace ovvk

static const ov::Version kVersion = {"2026.4.1-vulkan-0.1", "openvino_vulkan_plugin"};
OV_DEFINE_PLUGIN_CREATE_FUNCTION(ovvk::Plugin, kVersion)
