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
#include "openvino/op/matmul.hpp"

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

    const Node* inv_freq_node = nullptr;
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
                    inv_freq_node = c;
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
        // an untied lm_head shares the vocabulary with the embedding (token ids index both)
        if (L.lm_head.rows != L.embed.rows)
            fail("lm_head has " + std::to_string(L.lm_head.rows) + " rows, the embedding " +
                 std::to_string(L.embed.rows));
    }
    const auto& out = model.get_results()[0]->get_output_partial_shape(0);
    if (!(out.rank().is_static() && out.size() == 3 && out[2].is_static() && out[2].get_length() == L.lm_head.rows))
        fail("logits shape " + out.to_string() + " is not [batch, seq, " + std::to_string(L.lm_head.rows) + "]");
    hp.vocab = L.lm_head.rows;
    L.last_only = logits_last_only(model);

    // 5. wiring: names and counts above say which weights exist; these checks make sure the graph computes nothing
    // the fused kernels would skip (biases, scalings, other RoPE variants). Anything else fails here.
    {
        // ops seen in the supported exports (and GenAI's slice before the lm_head)
        static const std::unordered_set<std::string> kAllowed = {
            "Add", "Assign", "BitwiseAnd", "Broadcast", "Concat", "Constant", "Convert", "Cos", "Divide", "Gather",
            "LessEqual", "MatMul", "Multiply", "Parameter", "Power", "Range", "ReadValue", "ReduceMean",
            "ReduceProd", "Reshape", "Result", "ScaledDotProductAttention", "Select", "ShapeOf", "Sin", "Slice",
            "Split", "Sqrt", "Squeeze", "StridedSlice", "Swish", "Transpose", "Unsqueeze"};
        for (const auto& [t, n] : type_count)
            if (!kAllowed.count(t))
                fail("unsupported op type " + t + " (" + std::to_string(n) + "x) in the graph");

        // constant-only subgraphs (e.g. a bias or scale constant behind a Convert/Reshape)
        std::unordered_map<const Node*, bool> memo;
        std::function<bool(const Node*)> const_like = [&](const Node* n) -> bool {
            if (auto it = memo.find(n); it != memo.end())
                return it->second;
            bool c = ov::as_type<const Constant>(n) != nullptr;
            if (!c && n->get_input_size() > 0 && !is(n, "Parameter") && !is(n, "ReadValue") && !is(n, "ShapeOf")) {
                c = true;
                for (size_t i = 0; c && i < n->get_input_size(); ++i)
                    c = const_like(n->get_input_node_ptr(i));
            }
            return memo[n] = c;
        };
        auto skip_convert = [](const Node* n) {
            while (is(n, "Convert"))
                n = n->get_input_node_ptr(0);
            return n;
        };
        // (Power is not listed: RMSNorm squares its input with a constant exponent)
        auto arith = [](const Node* n) {
            return is(n, "Add") || is(n, "Multiply") || is(n, "Subtract") || is(n, "Divide");
        };
        // An elementwise op combining `n`'s output with a constant: a bias or a scale the kernels would skip.
        auto check_no_const_arith = [&](Node* n, const std::string& what) {
            for (Node* c : consumers(n)) {
                if (!arith(c))
                    continue;
                for (size_t i = 0; i < c->get_input_size(); ++i)
                    if (c->get_input_node_ptr(i) != n && const_like(c->get_input_node_ptr(i)))
                        fail(what + " feeds a " + c->get_type_name() + " with a constant (" + c->get_friendly_name() +
                             "): biases and extra scalings are not supported");
            }
        };

        // every linear: x * W^T with the weight on input 1, no constant added to or multiplied into its output
        std::map<std::string, Node*> mm_of;  // module -> its MatMul
        for (const auto& op : ops) {
            if (!is(op.get(), "MatMul"))
                continue;
            const std::string* m = matmul_module(op.get());
            if (!m)
                continue;
            auto mm = ov::as_type<const ov::op::v0::MatMul>(op.get());
            Node* w = op->get_input_node_ptr(1);
            const std::string* wm = module_of.count(w) ? &module_of.at(w) : matmul_module(w);
            const bool weight_on_1 = wm && *wm == *m;
            if (!mm || mm->get_transpose_a() || !mm->get_transpose_b() || !weight_on_1)
                fail(*m + ": MatMul is not x * W^T with the weight as input 1 (transpose_a=false, transpose_b=true)");
            if (mm_of.count(*m))
                fail(*m + ": its weight feeds more than one MatMul");
            mm_of[*m] = op.get();
            check_no_const_arith(op.get(), *m == "self.model.embed_tokens" ? "the lm_head (tied to the embedding)" : *m);
        }
        const std::string lm = L.tied ? "self.model.embed_tokens" : "self.lm_head";
        for (int64_t i = 0; i < hp.layers; ++i)
            for (const char* pj : kProjs)
                if (!mm_of.count("self.model.layers." + std::to_string(i) + "." + pj))
                    fail("no MatMul reads self.model.layers." + std::to_string(i) + "." + pj);
        if (!mm_of.count(lm))
            fail("no lm_head MatMul");

        // logits = the lm_head MatMul itself (optionally converted): no scaling or softcapping after it
        if (skip_convert(model.get_results()[0]->get_input_node_ptr(0)) != mm_of[lm])
            fail("the logits are not the lm_head MatMul's output (an op such as a scaling sits in between)");

        // the embedding gather, unscaled
        Node* gather = nullptr;
        for (const auto& op : ops) {
            const std::string* m = is(op.get(), "Gather") ? matmul_module(op.get()) : nullptr;
            if (m && *m == "self.model.embed_tokens")
                gather = op.get();
        }
        if (!gather)
            fail("no embedding Gather over the int8 embedding weight");
        check_no_const_arith(gather, "the embedding");

        // residual stream: x1 = x0 + o_proj(...), x2 = x1 + down_proj(...), layer after layer, from the embedding
        // to the final norm, with nothing (e.g. a scaling) in between
        auto residual_add = [&](Node* mm, const std::string& what) -> Node* {
            Node* add = nullptr;
            for (Node* c : consumers(mm))
                if (is(c, "Add"))
                    add = c;
            if (!add || consumers(mm).size() != 1)
                fail(what + ": its output is not added to the residual stream directly");
            return add;
        };
        auto other_input = [&](Node* add, Node* mine) {
            Node* a = add->get_input_node_ptr(0);
            return skip_convert(a == mine ? add->get_input_node_ptr(1) : a);
        };
        const Node* x = skip_convert(gather);
        for (int64_t i = 0; i < hp.layers; ++i) {
            const std::string pre = "self.model.layers." + std::to_string(i) + ".";
            Node* o = mm_of[pre + "self_attn.o_proj"];
            Node* a1 = residual_add(o, pre + "self_attn.o_proj");
            if (other_input(a1, o) != x)
                fail("layer " + std::to_string(i) + ": the attention residual add does not take the previous residual "
                     "stream directly (an extra op such as a scaling sits in between)");
            Node* d = mm_of[pre + "mlp.down_proj"];
            Node* a2 = residual_add(d, pre + "mlp.down_proj");
            if (other_input(a2, d) != a1)
                fail("layer " + std::to_string(i) + ": the MLP residual add does not take the attention residual sum "
                     "directly");
            check_no_const_arith(a1, "layer " + std::to_string(i) + "'s attention residual sum");
            check_no_const_arith(a2, "layer " + std::to_string(i) + "'s MLP residual sum");
            x = a2;
        }

        // RoPE: one Cos and one Sin of cat(freqs, freqs) (NeoX layout), freqs = positions x inv_freq (one MatMul,
        // nothing scaling it), and cos/sin used unscaled
        if (type_count["Cos"] != 1 || type_count["Sin"] != 1)
            fail("expected one Cos and one Sin (shared rotary embedding), found " +
                 std::to_string(type_count["Cos"]) + "/" + std::to_string(type_count["Sin"]));
        size_t n_rot = 0;
        for (const auto& op : ops) {
            if (!is(op.get(), "Cos") && !is(op.get(), "Sin"))
                continue;
            const Node* cat = op->get_input_node_ptr(0);
            if (!is(cat, "Concat") || cat->get_input_size() != 2 ||
                cat->input_value(0) != cat->input_value(1))
                fail("the rotary angles are not cat(freqs, freqs) (only NeoX/rotate_half RoPE is supported)");
            const Node* f = cat->get_input_node_ptr(0);
            while (is(f, "Transpose") || is(f, "Convert") || is(f, "Reshape") || is(f, "Unsqueeze"))
                f = f->get_input_node_ptr(0);
            if (!is(f, "MatMul"))
                fail("the rotary angles are not positions x inv_freq (" + std::string(f->get_type_name()) +
                     " in between)");
            bool has_inv = false, has_pos = false;
            for (size_t i = 0; i < 2; ++i) {
                const Node* in = f->get_input_node_ptr(i);
                if (const_like(in)) {
                    std::vector<const Node*> todo{in};
                    while (!todo.empty()) {
                        const Node* t = todo.back();
                        todo.pop_back();
                        has_inv |= t == inv_freq_node;
                        if (is(t, "Convert") || is(t, "Reshape") || is(t, "Unsqueeze") || is(t, "Broadcast"))
                            todo.push_back(t->get_input_node_ptr(0));
                    }
                } else {
                    // the positions themselves: the position_ids input through shape/type-only ops, no arithmetic
                    // (linear RoPE scaling would multiply here)
                    const Node* t = in;
                    while (is(t, "Convert") || is(t, "Unsqueeze") || is(t, "Reshape") || is(t, "Squeeze") ||
                           is(t, "Transpose") || is(t, "Broadcast"))
                        t = t->get_input_node_ptr(0);
                    has_pos = is(t, "Parameter");
                }
            }
            if (!has_inv || !has_pos)
                fail("the rotary angles are not positions x the inv_freq constant (scaled frequencies or positions)");
            // cos/sin go (through Unsqueeze/Convert) into Multiplies with q/k only
            std::vector<Node*> todo{op.get()};
            while (!todo.empty()) {
                Node* t = todo.back();
                todo.pop_back();
                for (Node* c : consumers(t)) {
                    if (is(c, "Unsqueeze") || is(c, "Convert") || is(c, "Reshape") || is(c, "Broadcast")) {
                        todo.push_back(c);
                        continue;
                    }
                    if (!is(c, "Multiply"))
                        fail(std::string(op->get_type_name()) + " of the rotary angles feeds a " + c->get_type_name() +
                             " (" + c->get_friendly_name() + "): only q/k * cos + rotate_half(q/k) * sin is supported");
                    Node* other = c->get_input_node_ptr(0) == t ? c->get_input_node_ptr(1) : c->get_input_node_ptr(0);
                    if (const_like(other))
                        fail("the rotary cos/sin are scaled by a constant (" + c->get_friendly_name() +
                             "): attention-factor RoPE variants are not supported");
                    if (is(op.get(), "Sin")) {
                        // rotate_half(x) = cat(-x[half:], x[:half]) with step-1 slices of the same x
                        auto slice_of = [&](const Node* sl, int64_t start, int64_t stop, const Node*& src) {
                            if (!is(sl, "Slice") || sl->get_input_size() < 4)
                                return false;
                            auto c1 = ov::as_type<const Constant>(sl->get_input_node_ptr(1));
                            auto c2 = ov::as_type<const Constant>(sl->get_input_node_ptr(2));
                            auto c3 = ov::as_type<const Constant>(sl->get_input_node_ptr(3));
                            if (!c1 || !c2 || !c3)
                                return false;
                            auto b = c1->cast_vector<int64_t>(), e = c2->cast_vector<int64_t>(),
                                 st = c3->cast_vector<int64_t>();
                            src = sl->get_input_node_ptr(0);
                            return b.size() == 1 && e.size() == 1 && st == std::vector<int64_t>{1} && b[0] == start &&
                                   (e[0] == stop || (stop < 0 && e[0] >= hp.head_dim));
                        };
                        const Node* r = other;
                        const Node *s0 = nullptr, *s1 = nullptr;
                        bool ok = is(r, "Concat") && r->get_input_size() == 2 && is(r->get_input_node_ptr(0), "Multiply");
                        if (ok) {
                            const Node* neg = r->get_input_node_ptr(0);
                            const Node* a = neg->get_input_node_ptr(0);
                            const Node* m1 = neg->get_input_node_ptr(1);
                            if (const_like(a))
                                std::swap(a, m1);
                            auto mc = ov::as_type<const Constant>(skip_convert(m1));
                            ok = mc && ov::shape_size(mc->get_shape()) == 1 && mc->cast_vector<double>()[0] == -1.0 &&
                                 slice_of(a, hp.head_dim / 2, -1, s0) &&
                                 slice_of(r->get_input_node_ptr(1), 0, hp.head_dim / 2, s1) && s0 == s1;
                        }
                        if (!ok)
                            fail("the rotary sin term is not rotate_half(x) * sin with rotate_half(x) = "
                                 "cat(-x[half:], x[:half]) (" + c->get_friendly_name() +
                                 "): only NeoX RoPE is supported");
                        ++n_rot;
                    }
                }
            }
        }
        if (n_rot != size_t(2 * hp.layers))
            fail(std::to_string(n_rot) + " rotary (q/k) applications for " + std::to_string(hp.layers) + " layers");
    }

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
