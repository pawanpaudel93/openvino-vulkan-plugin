// Weights are found by constant name, RMSNorm weights by tracing the graph to the projection they feed, and the
// hyperparameters come from the graph itself (no config.json).
#include "lower.hpp"

#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"

namespace ovvk {
namespace {

using ov::Node;
using ov::op::v0::Constant;

constexpr const char* kSuffix = "._openvino_orig_weight";
const char* const kProjs[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                              "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj"};

[[noreturn]] void fail(const std::string& msg) {
    OPENVINO_THROW("VULKAN: cannot lower this model: ", msg);
}

std::vector<Node*> producers(Node* n) {
    std::vector<Node*> r;
    for (size_t i = 0; i < n->get_input_size(); ++i)
        r.push_back(n->get_input_node_ptr(i));
    return r;
}

std::vector<Node*> consumers(Node* n) {
    std::vector<Node*> r;
    for (const auto& out : n->outputs())
        for (const auto& in : out.get_target_inputs())
            r.push_back(in.get_node());
    return r;
}

bool is(const Node* n, const char* type) {
    return std::strcmp(n->get_type_name(), type) == 0;
}

// "self.model.layers.N.<proj>" -> (N, proj); (-1, "") otherwise
std::pair<int, std::string> layer_of(const std::string& module) {
    const std::string pre = "self.model.layers.";
    if (module.rfind(pre, 0) != 0)
        return {-1, ""};
    const size_t dot = module.find('.', pre.size());
    if (dot == std::string::npos)
        return {-1, ""};
    return {std::stoi(module.substr(pre.size(), dot - pre.size())), module.substr(dot + 1)};
}

std::vector<float> floats(const Constant* c) {
    return c->cast_vector<float>();
}

// GenAI inserts a Slice/Gather of the last position in front of the lm_head MatMul; then the logits output holds one
// row per call, not one per input token.
bool logits_last_only(const ov::Model& model) {
    const auto& res = model.get_results().at(0);
    const auto& ps = res->get_output_partial_shape(0);
    if (ps.rank().is_static() && ps.size() == 3 && ps[1].is_static() && ps[1].get_length() == 1)
        return true;
    const Node* n = res->get_input_node_ptr(0);
    for (int i = 0; i < 6 && !is(n, "MatMul"); ++i) {
        if (n->get_input_size() == 0)
            return false;
        n = n->get_input_node_ptr(0);
    }
    if (!is(n, "MatMul"))
        return false;
    for (size_t in = 0; in < n->get_input_size(); ++in) {
        const Node* x = n->get_input_node_ptr(in);
        for (int i = 0; i < 4; ++i) {
            if (is(x, "Slice") || is(x, "StridedSlice") || is(x, "Gather") || is(x, "SliceScatter"))
                return true;
            if (!(is(x, "Convert") || is(x, "Reshape") || is(x, "Squeeze") || is(x, "Unsqueeze")) ||
                x->get_input_size() == 0)
                break;
            x = x->get_input_node_ptr(0);
        }
    }
    return false;
}

}  // namespace

Lowered lower(const ov::Model& model) {
    Lowered L;
    const auto ops = model.get_ordered_ops();
    L.n_graph_ops = ops.size();
    L.n_variables = model.get_variables().size();
    if (model.get_results().size() != 1)
        fail("expected one output (logits), the model has " + std::to_string(model.get_results().size()));

    std::unordered_map<std::string, const Constant*> by_name;
    std::map<std::string, size_t> type_count;
    for (const auto& op : ops) {
        ++type_count[op->get_type_name()];
        if (auto c = ov::as_type<const Constant>(op.get()))
            by_name[op->get_friendly_name()] = c;
    }

    // 1. quantized weights + scales, found by name. Per module either
    //    int8 per-row:  i8 [out, in]          + scale [out, 1]          (--weight-format int8 --sym, and int4's backup)
    //    int4 grouped:  i4 [out, groups, gs]  + scale [out, groups, 1]  (--weight-format int4 --sym --group-size gs)
    std::map<std::string, Linear> lin;                       // module -> weight
    std::unordered_map<const Node*, std::string> module_of;  // weight constant -> module
    for (const auto& [name, c] : by_name) {
        const size_t sl = std::strlen(kSuffix);
        if (name.size() <= sl || name.compare(name.size() - sl, sl, kSuffix) != 0)
            continue;
        const std::string module = name.substr(0, name.size() - sl);
        const auto et = c->get_element_type();
        if (et != ov::element::i8 && et != ov::element::i4)
            fail(module + ": weight is " + et.get_type_name() +
                 ", only symmetric int8 per-row and int4 per-group weights are supported (export with "
                 "--weight-format int8 --sym, or int4 --sym --group-size N)");
        auto s = by_name.find(name + "/scale");
        if (s == by_name.end())
            fail(module + ": no '/scale' constant (only symmetric scale-only weights are supported)");
        if (by_name.count(name + "/zero_point"))
            fail(module + ": has a zero point (asymmetric weights are not supported)");
        const auto ws = c->get_shape(), ss = s->second->get_shape();
        Linear l;
        l.module = module;
        l.w = static_cast<const int8_t*>(c->get_data_ptr());  // i4: two per byte, as OpenVINO stores them
        if (et == ov::element::i8) {
            if (ws.size() != 2 || ss != ov::Shape{ws[0], 1} || ws[1] % 16)
                fail(module + ": int8 weight " + ws.to_string() + " / scale " + ss.to_string() +
                     " is not per-row with a row length that is a multiple of 16");
            l.cols = uint32_t(ws[1]);
        } else {
            // the int4 kernels read 32 values (one uvec4) at a time, all inside one group
            if (ws.size() != 3 || ss != ov::Shape{ws[0], ws[1], 1} || ws[2] % 32)
                fail(module + ": int4 weight " + ws.to_string() + " / scale " + ss.to_string() +
                     " is not [out, groups, group_size] with a group size that is a multiple of 32");
            l.group = uint32_t(ws[2]);
            l.cols = uint32_t(ws[1] * ws[2]);
        }
        l.rows = uint32_t(ws[0]);  // after the rank checks above
        // a zero dimension passes the "multiple of 16/32" checks above but would divide by zero later
        if (l.rows == 0 || l.cols == 0 || (et != ov::element::i8 && l.group == 0))
            fail(module + ": weight " + ws.to_string() + " has an empty dimension");
        l.scale = floats(s->second);  // f16 -> f32 is exact; int4: [out][groups]
        lin[module] = std::move(l);
        module_of[c] = module;
    }
    if (!lin.count("self.model.embed_tokens"))
        fail("no 'self.model.embed_tokens._openvino_orig_weight' int8 constant (expects an optimum-intel export with "
             "--weight-format int8 --sym)");

    // the module whose int8 weight reaches MatMul `mm` (through its dequantize Convert/Multiply)
    auto matmul_module = [&](Node* mm) -> const std::string* {
        std::unordered_set<Node*> seen;
        std::vector<Node*> todo = producers(mm);
        while (!todo.empty()) {
            Node* x = todo.back();
            todo.pop_back();
            if (!seen.insert(x).second)
                continue;
            if (auto it = module_of.find(x); it != module_of.end())
                return &it->second;
            if (is(x, "Convert") || is(x, "Multiply") || is(x, "Reshape") || is(x, "Transpose"))
                for (Node* p : producers(x))
                    todo.push_back(p);
        }
        return nullptr;
    };
    // breadth-first: the first MatMul with a known weight reached from `start`
    auto search = [&](Node* start, const std::function<std::vector<Node*>(Node*)>& step,
                      int depth) -> const std::string* {
        std::vector<Node*> frontier{start};
        std::unordered_set<Node*> seen{start};
        for (int d = 0; d < depth; ++d) {
            std::vector<Node*> next;
            for (Node* x : frontier)
                for (Node* y : step(x)) {
                    if (!seen.insert(y).second)
                        continue;
                    if (is(y, "MatMul"))
                        if (auto m = matmul_module(y))
                            return m;
                    next.push_back(y);
                }
            frontier = std::move(next);
        }
        return nullptr;
    };

    HParams& hp = L.hp;
    L.embed = lin.at("self.model.embed_tokens");
    hp.hidden = L.embed.cols;
    hp.vocab = L.embed.rows;

    // 2. RMSNorm weights: unnamed f32/f16 constants [..., n] multiplied into the stream, placed by tracing
    std::map<std::string, std::vector<float>> norms;  // "<layer>.attn" / ".ffn" / ".q" / ".k" / "final"
    int64_t head_dim = 0;
    for (const auto& op : ops) {
        auto c = ov::as_type<const Constant>(op.get());
        if (!c || (c->get_element_type() != ov::element::f32 && c->get_element_type() != ov::element::f16))
            continue;
        const auto shape = c->get_shape();
        if (shape.empty() || shape.back() < 16 || ov::shape_size(shape) != shape.back())
            continue;
        std::vector<Node*> muls;
        for (Node* x : consumers(op.get()))
            if (is(x, "Multiply"))
                muls.push_back(x);
        if (muls.size() != 1)
            continue;
        std::string key;
        if (int64_t(shape.back()) == hp.hidden) {
            const std::string* mod = search(muls[0], consumers, 8);
            if (!mod)
                continue;
            if (*mod == "self.model.embed_tokens" || *mod == "self.lm_head") {
                key = "final";
            } else {
                auto [n, p] = layer_of(*mod);
                if (p == "self_attn.q_proj" || p == "self_attn.k_proj" || p == "self_attn.v_proj")
                    key = std::to_string(n) + ".attn";
                else if (p == "mlp.gate_proj" || p == "mlp.up_proj")
                    key = std::to_string(n) + ".ffn";
                else
                    continue;
            }
        } else {
            Node* self = op.get();
            auto up = [self](Node* x) {
                std::vector<Node*> r;
                for (Node* p : producers(x))
                    if (p != self)
                        r.push_back(p);
                return r;
            };
            const std::string* mod = search(muls[0], up, 8);
            if (!mod)
                continue;
            auto [n, p] = layer_of(*mod);
            if (p == "self_attn.q_proj")
                key = std::to_string(n) + ".q";
            else if (p == "self_attn.k_proj")
                key = std::to_string(n) + ".k";
            else
                continue;
            if (head_dim && head_dim != int64_t(shape.back()))
                fail("q_norm/k_norm lengths differ between layers");
            head_dim = int64_t(shape.back());
        }
        if (norms.count(key))
            fail("two constants map to the norm " + key);
        norms[key] = floats(c);
    }

    // 3. hyperparameters, from the weights and the graph (no config.json)
    for (const auto& [m, l] : lin) {
        auto [n, p] = layer_of(m);
        if (n >= 0 && p == "self_attn.q_proj")
            ++hp.layers;
    }
    if (hp.layers == 0)
        fail("no self.model.layers.N.self_attn.q_proj weights");
    if (!head_dim)
        fail("no q_norm/k_norm found (only Qwen3-style attention with per-head q/k RMSNorm is supported so far)");
    hp.head_dim = head_dim;
    auto get = [&](const std::string& m) -> const Linear& {
        auto it = lin.find(m);
        if (it == lin.end())
            fail("missing weight " + m);
        return it->second;
    };
    const Linear& q0 = get("self.model.layers.0.self_attn.q_proj");
    const Linear& k0 = get("self.model.layers.0.self_attn.k_proj");
    const Linear& g0 = get("self.model.layers.0.mlp.gate_proj");
    hp.n_head = q0.rows / head_dim;
    hp.n_kv = k0.rows / head_dim;
    hp.ffn = g0.rows;
    // checked here, before anything divides by them (n_head % n_kv below, per-head work splits in the engine)
    if (hp.n_head == 0 || hp.n_kv == 0 || hp.ffn == 0 || q0.rows % head_dim || k0.rows % head_dim)
        fail("q_proj/k_proj rows (" + std::to_string(q0.rows) + "/" + std::to_string(k0.rows) +
             ") are not non-zero multiples of head_dim " + std::to_string(head_dim) + ", or ffn is 0");

    std::vector<double> eps;
    for (const auto& op : ops) {
        if (!is(op.get(), "Add") || op->get_input_size() != 2)
            continue;
        Node* a = op->get_input_node_ptr(0);
        Node* b = op->get_input_node_ptr(1);
        if (is(b, "ReduceMean"))
            std::swap(a, b);
        auto c = ov::as_type<const Constant>(b);
        if (is(a, "ReduceMean") && c && ov::shape_size(c->get_shape()) == 1)
            eps.push_back(c->cast_vector<double>()[0]);
    }
    if (eps.empty())
        fail("no RMSNorm epsilon (an Add of ReduceMean and a scalar constant) found");
    for (double e : eps)
        if (std::fabs(e - eps[0]) > 1e-12)
            fail("RMSNorm epsilons differ between norms");
    hp.rms_eps = eps[0];

    // rotary inv_freq: the head_dim/2-element constant feeding Sin/Cos, inv_freq[k] = theta^(-2k/head_dim)
    for (const auto& op : ops) {
        if (!(is(op.get(), "Sin") || is(op.get(), "Cos")) || !L.inv_freq.empty())
            continue;
        std::deque<std::pair<Node*, int>> todo{{op.get(), 0}};
        std::unordered_set<Node*> seen;
        while (!todo.empty() && L.inv_freq.empty()) {
            auto [x, d] = todo.front();
            todo.pop_front();
            if (!seen.insert(x).second || d > 12)
                continue;
            auto c = ov::as_type<const Constant>(x);
            if (c && c->get_element_type().is_real() && ov::shape_size(c->get_shape()) == size_t(head_dim / 2)) {
                auto v = c->cast_vector<double>();
                const size_t k = v.size() - 1;
                if (v[0] == 1.0 && v[k] > 0 && v[k] < 1) {
                    L.inv_freq = floats(c);
                    hp.rope_theta = std::pow(v[k], -double(head_dim) / (2.0 * k));
                }
                continue;
            }
            for (Node* p : producers(x))
                todo.push_back({p, d + 1});
        }
    }
    if (L.inv_freq.empty())
        fail("no rotary inv_freq constant (head_dim/2 values feeding Sin/Cos) found");

    // attention: one SDPA per layer; its scale input (if any) must be a constant
    size_t n_sdpa = 0;
    for (const auto& op : ops) {
        if (!is(op.get(), "ScaledDotProductAttention"))
            continue;
        ++n_sdpa;
        float s = 1.0f / std::sqrt(float(head_dim));
        if (op->get_input_size() >= 5) {
            auto c = ov::as_type<const Constant>(op->get_input_node_ptr(4));
            if (!c || ov::shape_size(c->get_shape()) != 1)
                fail("the ScaledDotProductAttention scale is not a scalar constant");
            s = c->cast_vector<float>()[0];
        }
        if (L.attn_scale != 0 && std::fabs(L.attn_scale - s) > 1e-9f)
            fail("attention scales differ between layers");
        L.attn_scale = s;
    }
    if (n_sdpa != size_t(hp.layers))
        fail(std::to_string(n_sdpa) + " ScaledDotProductAttention ops for " + std::to_string(hp.layers) +
             " layers (expects the stateful SDPA export)");
    if (type_count["Swish"] != size_t(hp.layers))
        fail(std::to_string(type_count["Swish"]) + " Swish ops for " + std::to_string(hp.layers) +
             " layers (expects a SwiGLU MLP)");
    if (L.n_variables != size_t(2 * hp.layers))
        fail(std::to_string(L.n_variables) + " state variables for " + std::to_string(hp.layers) +
             " layers (expects a stateful model with one K and one V cache per layer)");

    // 4. assemble and check every layer
    L.layers.resize(size_t(hp.layers));
    for (int64_t i = 0; i < hp.layers; ++i) {
        Layer& ly = L.layers[size_t(i)];
        Linear* dst[] = {&ly.q, &ly.k, &ly.v, &ly.o, &ly.gate, &ly.up, &ly.down};
        for (int j = 0; j < 7; ++j) {
            *dst[j] = get("self.model.layers." + std::to_string(i) + "." + kProjs[j]);
        }
        const std::string n = std::to_string(i);
        for (auto [key, vec, len] : {std::tuple{n + ".attn", &ly.attn_norm, hp.hidden},
                                     std::tuple{n + ".ffn", &ly.ffn_norm, hp.hidden},
                                     std::tuple{n + ".q", &ly.q_norm, hp.head_dim},
                                     std::tuple{n + ".k", &ly.k_norm, hp.head_dim}}) {
            auto it = norms.find(key);
            if (it == norms.end())
                fail("layer " + n + ": norm weight '" + key + "' not found");
            if (int64_t(it->second.size()) != len)
                fail("layer " + n + ": norm '" + key + "' has length " + std::to_string(it->second.size()));
            *vec = it->second;
        }
        auto shape_is = [&](const Linear& l, int64_t r, int64_t c) {
            if (int64_t(l.rows) != r || int64_t(l.cols) != c)
                fail(l.module + " is [" + std::to_string(l.rows) + ", " + std::to_string(l.cols) + "], expected [" +
                     std::to_string(r) + ", " + std::to_string(c) + "]");
        };
        shape_is(ly.q, hp.n_head * hp.head_dim, hp.hidden);
        shape_is(ly.k, hp.n_kv * hp.head_dim, hp.hidden);
        shape_is(ly.v, hp.n_kv * hp.head_dim, hp.hidden);
        shape_is(ly.o, hp.hidden, hp.n_head * hp.head_dim);
        shape_is(ly.gate, hp.ffn, hp.hidden);
        shape_is(ly.up, hp.ffn, hp.hidden);
        shape_is(ly.down, hp.hidden, hp.ffn);
    }
    if (!norms.count("final"))
        fail("final norm weight not found");
    L.final_norm = norms["final"];
    const size_t expected = 7 * size_t(hp.layers) + 1 + lin.count("self.lm_head");
    if (lin.size() != expected)
        fail(std::to_string(lin.size()) + " int8 weights, expected " + std::to_string(expected) +
             " (unexpected extra modules)");

    // lm_head: the MatMul producing the logits must read the tied embedding or self.lm_head
    {
        const Node* n = model.get_results()[0]->get_input_node_ptr(0);
        for (int i = 0; i < 6 && !is(n, "MatMul") && n->get_input_size(); ++i)
            n = n->get_input_node_ptr(0);
        const std::string* m = is(n, "MatMul") ? matmul_module(const_cast<Node*>(n)) : nullptr;
        if (!m || (*m != "self.model.embed_tokens" && *m != "self.lm_head"))
            fail("the logits are not produced by an lm_head MatMul over the int8 embedding/lm_head weight");
        L.tied = *m == "self.model.embed_tokens";
        if (L.embed.group || get(*m).group)
            fail("the embedding/lm_head weight is int4; only int8 per-row is supported there");
        L.lm_head = get(*m);
        if (int64_t(L.lm_head.cols) != hp.hidden)
            fail("lm_head width differs from hidden size");
    }
    const auto& out = model.get_results()[0]->get_output_partial_shape(0);
    if (!(out.rank().is_static() && out.size() == 3 && out[2].is_static() && out[2].get_length() == L.lm_head.rows))
        fail("logits shape " + out.to_string() + " is not [batch, seq, " + std::to_string(L.lm_head.rows) + "]");
    hp.vocab = L.lm_head.rows;
    L.last_only = logits_last_only(model);

    // kernel constraints (shaders/*.comp)
    if (hp.head_dim % 2 || hp.head_dim > 256 || 256 % (hp.head_dim / 2))
        fail("head_dim " + std::to_string(hp.head_dim) + " unsupported by the attention kernel");
    if (hp.n_head % hp.n_kv)
        fail("n_head is not a multiple of n_kv");
    if (hp.hidden % 16 || hp.ffn % 16)
        fail("hidden/ffn sizes must be multiples of 16");

    size_t n_int4 = 0;
    std::string group_sizes;
    for (const auto& [m, l] : lin)
        if (l.group) {
            ++n_int4;
            const std::string g = std::to_string(l.group);
            if (group_sizes.find(g) == std::string::npos)
                group_sizes += (group_sizes.empty() ? "" : "/") + g;
        }
    if (group_sizes.empty())
        group_sizes = "-";
    std::ostringstream s;
    s << "hidden=" << hp.hidden << " layers=" << hp.layers << " heads=" << hp.n_head << "/" << hp.n_kv
      << " head_dim=" << hp.head_dim << " ffn=" << hp.ffn << " vocab=" << hp.vocab << " rms_eps=" << hp.rms_eps
      << " rope_theta=" << hp.rope_theta << " attn_scale=" << L.attn_scale << " tied_lm_head=" << (L.tied ? "yes" : "no")
      << "; matched " << L.n_graph_ops << " graph ops -> " << 7 * hp.layers + 1 << " linears (" << n_int4
      << " int4 group " << group_sizes << ", " << 7 * hp.layers + 1 - n_int4 << " int8 per-row), "
      << 4 * hp.layers + 1 << " norms, " << hp.layers << " SDPA, " << L.n_variables << " KV variables";
    L.summary = s.str();
    return L;
}

}  // namespace ovvk
