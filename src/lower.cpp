// Weights are found by constant name, RMSNorm weights by tracing the graph to the projection they feed, and the
// hyperparameters come from the graph itself (no config.json). lower_hybrid() handles Qwen3.5's Gated DeltaNet models.
#include "lower.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "f16.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"  // dev API: ov::util::get_constant_from_source
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/topk_base.hpp"
#include "transformations/rt_info/decompression.hpp"  // ov::is_decompression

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

// A constant's values as the graph uses them: a real-typed Constant, or a Convert of one to a real type. IRs saved with
// ov::save_model's default compress_to_fp16=true (and NNCF runs on them) store every f32 constant as f16 followed by a
// Convert to f32; f16 -> f32 is exact, so the values are those the graph computes. Integer constants (quantized
// weights, shapes) are returned only when they are not behind a Convert. Null otherwise.
std::shared_ptr<const Constant> const_value(const Node* n) {
    if (auto c = ov::as_type<const Constant>(n))
        return std::static_pointer_cast<const Constant>(c->shared_from_this());
    if (is(n, "Convert") && n->get_output_element_type(0).is_real())
        if (auto c = ov::as_type<const Constant>(n->get_input_node_ptr(0)); c && c->get_element_type().is_real())
            return std::make_shared<Constant>(ov::element::f32, c->get_shape(), c->cast_vector<float>());
    return nullptr;
}

using ModuleOf = std::unordered_map<const Node*, std::string>;

// An asymmetric weight's decompression, as NNCF builds it: Multiply(Subtract(Convert(w), Convert(zero_point)), scale)
// (each operand optionally behind a Convert). Returns the Subtract, or null when the chain is anything else.
Node* zero_point_subtract(Node* w, const Node* zp, const Node* scale) {
    auto skip_convert = [](Node* n) {
        while (is(n, "Convert"))
            n = n->get_input_node_ptr(0);
        return n;
    };
    const auto cw = consumers(w);
    if (cw.size() != 1 || !is(cw[0], "Convert"))
        return nullptr;
    const auto cs = consumers(cw[0]);
    if (cs.size() != 1 || !is(cs[0], "Subtract"))
        return nullptr;
    Node* sub = cs[0];
    if (sub->get_input_node_ptr(0) != cw[0] || skip_convert(sub->get_input_node_ptr(1)) != zp)
        return nullptr;
    const auto cm = consumers(sub);
    if (cm.size() != 1 || !is(cm[0], "Multiply"))
        return nullptr;
    Node* mul = cm[0];
    const Node* other = mul->get_input_node_ptr(0) == sub ? mul->get_input_node_ptr(1) : mul->get_input_node_ptr(0);
    return skip_convert(const_cast<Node*>(other)) == scale ? sub : nullptr;
}

// the module whose quantized weight reaches MatMul `mm` (through its dequantize Convert/Multiply; an asymmetric
// weight's zero-point Subtract is itself in `module_of`)
const std::string* matmul_module_of(Node* mm, const ModuleOf& module_of) {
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
}

// breadth-first: the first MatMul with a known weight reached from `start`
const std::string* search_module(Node* start, const std::function<std::vector<Node*>(Node*)>& step, int depth,
                                 const ModuleOf& module_of) {
    std::vector<Node*> frontier{start};
    std::unordered_set<Node*> seen{start};
    for (int d = 0; d < depth; ++d) {
        std::vector<Node*> next;
        for (Node* x : frontier)
            for (Node* y : step(x)) {
                if (!seen.insert(y).second)
                    continue;
                if (is(y, "MatMul"))
                    if (auto m = matmul_module_of(y, module_of))
                        return m;
                next.push_back(y);
            }
        frontier = std::move(next);
    }
    return nullptr;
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

// ---------------------------------------------------------------- hybrid (Qwen3.5) lowering

// The constant a constant-only subgraph evaluates to (OpenVINO's own constant folding, in the graph's element types).
//
// OpenVINO's folding skips Converts marked as decompression: the f16 -> f32 Convert of every constant in an IR saved with
// compress_to_fp16, and the weight-decompression chains NNCF also puts on small f32 constants that feed a MatMul
// (rotary inv_freq). Constant-only chains of a few elementwise and layout ops are evaluated here instead.
//
// widen_f32: evaluate the chain as the CPU plugin does, which (measured, below) is in f32: every real-typed value is
// computed in f32 (a Convert to f16 becomes a Convert to f32, f16 constants are widened first). The one exception
// measured is a Convert marked as decompression that feeds a (Group)Convolution's weights (CPU's KeepConstAndDecompression
// keeps it): what is above it is computed in the graph's types (f16 for NNCF's i8 -> f16 times an f16 scale) and only
// then widened. Measured against CPU on the Qwen3.5-0.8B exports:
//   - rotary inv_freq (marked or not, feeding the rotary MatMul): f16 rounding puts cos at position 4095 off CPU's by up
//     to 0.54, the f32 product agrees to 3e-8;
//   - conv weight, unmarked (int8 export): f16 rounding puts the first DeltaNet layers' states 2e-4 (relative) off CPU's,
//     f32 3.5e-6; marked (the 2-step exports): f32 is 2e-4 off, the f16 product agrees to 1.8e-6.
bool kept_decompression(const Node* n) {
    if (!is(n, "Convert") || !ov::is_decompression(std::const_pointer_cast<Node>(n->shared_from_this())))
        return false;
    for (const auto& in : n->output(0).get_target_inputs())
        if (in.get_index() == 1 && (is(in.get_node(), "Convolution") || is(in.get_node(), "GroupConvolution")))
            return true;
    return false;
}

std::shared_ptr<const Constant> const_eval(const ov::Output<Node>& out, int depth = 0, bool widen_f32 = false) {
    Node* n = out.get_node();
    if (widen_f32 && kept_decompression(n)) {
        auto c = const_eval(out, depth, false);
        if (!c || !c->get_element_type().is_real() || c->get_element_type() == ov::element::f32)
            return c;
        return std::make_shared<Constant>(ov::element::f32, c->get_shape(), c->cast_vector<float>());
    }
    if (widen_f32) {
        if (auto c = ov::as_type<const Constant>(n)) {
            if (!c->get_element_type().is_real() || c->get_element_type() == ov::element::f32)
                return std::static_pointer_cast<const Constant>(c->shared_from_this());
            return std::make_shared<Constant>(ov::element::f32, c->get_shape(), c->cast_vector<float>());
        }
    } else if (auto c = ov::util::get_constant_from_source(out)) {
        return c;
    }
    static const char* const kFoldable[] = {"Convert", "Multiply", "Subtract", "Add",       "Divide",  "Power",
                                            "Sqrt",    "Exp",      "Negative", "Reshape",  "Unsqueeze", "Squeeze",
                                            "Transpose"};
    bool foldable = false;
    for (const char* t : kFoldable)
        foldable |= is(n, t);
    if (depth > 8 || n->get_input_size() == 0 || !foldable)
        return nullptr;
    std::vector<std::shared_ptr<const Constant>> keep;
    ov::TensorVector ins, outs;
    for (size_t i = 0; i < n->get_input_size(); ++i) {
        auto c = const_eval(n->input_value(i), depth + 1, widen_f32);
        if (!c)
            return nullptr;
        keep.push_back(c);
        ins.emplace_back(c->get_element_type(), c->get_shape(), const_cast<void*>(c->get_data_ptr()));
    }
    for (size_t k = 0; k < n->get_output_size(); ++k) {
        if (n->get_output_partial_shape(k).is_dynamic())
            return nullptr;
        const auto et = n->get_output_element_type(k);
        outs.emplace_back(widen_f32 && et.is_real() ? ov::element::f32 : et, n->get_output_shape(k));
    }
    if (!n->evaluate(outs, ins))
        return nullptr;
    return std::make_shared<Constant>(outs.at(out.get_index()));
}

// A constant expression's values as the CPU plugin computes them (const_eval's widen_f32) when the chain is one
// const_eval evaluates itself, else OpenVINO's own folding.
std::vector<float> folded(const ov::Output<Node>& out, const std::string& what) {
    auto c = const_eval(out, 0, true);
    if (!c)
        c = const_eval(out);
    if (!c)
        fail(what + " is not a constant expression");
    return c->cast_vector<float>();
}

// "...layers.<n>...." in a friendly name -> n; -1 if none
int layer_in_name(const std::string& name) {
    const std::string key = "layers.";
    for (size_t at = name.find(key); at != std::string::npos; at = name.find(key, at + 1)) {
        size_t e = at + key.size();
        while (e < name.size() && std::isdigit(static_cast<unsigned char>(name[e])))
            ++e;
        if (e > at + key.size() && e < name.size() && name[e] == '.')
            return std::stoi(name.substr(at + key.size(), e - at - key.size()));
    }
    return -1;
}

// The one consumer of `n` (of type `type`) that uses its values; ShapeOf consumers (shape arithmetic) are ignored.
Node* only_consumer(Node* n, const char* type, const std::string& what) {
    std::vector<Node*> cs;
    for (Node* c : consumers(n))
        if (!is(c, "ShapeOf"))
            cs.push_back(c);
    if (cs.size() != 1 || !is(cs[0], type))
        fail(what + ": expected its output to feed exactly one " + type + " (found " + std::to_string(cs.size()) +
             " consumers" + (cs.empty() ? "" : ", the first a " + std::string(cs[0]->get_type_name())) + ")");
    return cs[0];
}

Node* consumer_of_type(Node* n, const char* type) {
    for (Node* c : consumers(n))
        if (is(c, type))
            return c;
    return nullptr;
}

// Upward breadth-first search from `start` (excluded) for `target`, through at most `depth` producers, never
// passing through nodes in `stop`. Returns the output port of `target` the path came through, or -1.
int reaches(Node* start, const Node* target, int depth, const std::unordered_set<const Node*>& stop = {}) {
    std::vector<Node*> frontier{start};
    std::unordered_set<Node*> seen{start};
    for (int d = 0; d < depth && !frontier.empty(); ++d) {
        std::vector<Node*> next;
        for (Node* x : frontier)
            for (size_t i = 0; i < x->get_input_size(); ++i) {
                Node* p = x->get_input_node_ptr(i);
                if (p == target)
                    return int(x->input_value(i).get_index());
                if (stop.count(p) || !seen.insert(p).second)
                    continue;
                next.push_back(p);
            }
        frontier = std::move(next);
    }
    return -1;
}

// The given rows of a quantized weight, as runs of consecutive source rows (nothing is copied).
Linear select_rows(const Linear& l, const std::vector<uint32_t>& rows, const std::string& module) {
    if (!l.runs.empty())
        fail(module + ": a row selection of a row selection");
    Linear r = l;
    r.module = module;
    r.rows = uint32_t(rows.size());
    r.runs.clear();
    for (uint32_t row : rows) {
        if (row >= l.rows)
            fail(module + ": row " + std::to_string(row) + " outside the " + std::to_string(l.rows) + " source rows");
        if (!r.runs.empty() && r.runs.back().src + r.runs.back().n == row)
            ++r.runs.back().n;
        else
            r.runs.push_back({row, 1});
    }
    return r;
}

// Qwen3_5ForCausalLM (text-only export by optimum-intel): layer i is a Gated DeltaNet ("linear_attn") or a gated
// softmax attention ("self_attn") layer, each followed by a SwiGLU MLP. Module names carry a doubled prefix
// (self.model.model.layers.N...). Every constant and wiring the fused kernels rely on is checked here; the reference
// for the math is transformers' modeling_qwen3_5.py (Qwen3_5GatedDeltaNet, Qwen3_5Attention, Qwen3_5RMSNormGated).
Lowered lower_hybrid(const ov::Model& model, const std::vector<std::shared_ptr<Node>>& ops,
                     std::map<std::string, size_t>& type_count, const std::map<std::string, Linear>& lin,
                     const ModuleOf& module_of, Lowered L) {
    const std::string P = "self.model.model.";
    L.hybrid = true;
    HParams& hp = L.hp;
    auto get = [&](const std::string& m) -> const Linear& {
        auto it = lin.find(m);
        if (it == lin.end())
            fail("missing weight " + m);
        return it->second;
    };
    auto matmul_module = [&](Node* mm) { return matmul_module_of(mm, module_of); };
    auto search = [&](Node* start, const std::function<std::vector<Node*>(Node*)>& step, int depth) {
        return search_module(start, step, depth, module_of);
    };
    auto layer_of_h = [&](const std::string& module) -> std::pair<int, std::string> {
        const std::string pre = P + "layers.";
        if (module.rfind(pre, 0) != 0)
            return {-1, ""};
        const size_t dot = module.find('.', pre.size());
        if (dot == std::string::npos)
            return {-1, ""};
        return {std::stoi(module.substr(pre.size(), dot - pre.size())), module.substr(dot + 1)};
    };
    const std::string embed_m = P + "embed_tokens";
    if (!lin.count(embed_m))
        fail("a linear_attn (Gated DeltaNet) model without the int8 constant '" + embed_m +
             "._openvino_orig_weight' (expects an optimum-intel Qwen3.5 export with --weight-format int8|int4)");
    L.embed = get(embed_m);
    hp.hidden = L.embed.cols;
    hp.vocab = L.embed.rows;
    auto is_lm_head = [](const std::string& m) { return m == "self.lm_head" || m == "self.model.lm_head"; };

    // ---- 1. layer kinds, from the weight names
    std::map<int, Mixer> kind;
    for (const auto& [m, l] : lin) {
        auto [n, p] = layer_of_h(m);
        if (n < 0)
            continue;
        Mixer k;
        if (p.rfind("linear_attn.", 0) == 0)
            k = Mixer::DeltaNet;
        else if (p.rfind("self_attn.", 0) == 0)
            k = Mixer::GatedAttention;
        else if (p.rfind("mlp.", 0) == 0)
            continue;
        else
            fail("unexpected weight " + m);
        if (kind.count(n) && kind[n] != k)
            fail("layer " + std::to_string(n) + " has both linear_attn and self_attn weights");
        kind[n] = k;
    }
    hp.layers = int64_t(kind.size());
    if (hp.layers == 0 || kind.rbegin()->first != hp.layers - 1)
        fail("the layers are not numbered 0.." + std::to_string(hp.layers - 1));
    size_t n_full = 0, n_lin = 0;
    for (const auto& [n, k] : kind)
        (k == Mixer::DeltaNet ? n_lin : n_full) += 1;
    if (n_full == 0 || n_lin == 0)
        fail("expected both linear_attn and self_attn layers");

    // ---- 2. norm weights: unnamed f32/f16 constants multiplied into the stream, placed by tracing
    std::map<std::string, std::vector<float>> norms;  // "<n>.attn" / ".ffn" / ".q" / ".k" / ".gnorm" / "final"
    for (const auto& op : ops) {
        // only vector-shaped values (checked before const_value widens an f16 constant to an f32 copy)
        if (op->get_output_size() != 1 || !(is(op.get(), "Constant") || is(op.get(), "Convert")))
            continue;
        const auto& ops0 = op->get_output_partial_shape(0);
        if (ops0.is_dynamic() || ov::shape_size(ops0.to_shape()) != (ops0.size() ? ops0.to_shape().back() : 1))
            continue;
        const auto cv = const_value(op.get());  // a Constant, or Convert(Constant f16) in fp16-compressed IRs
        const Constant* c = cv.get();
        if (!c || (c->get_element_type() != ov::element::f32 && c->get_element_type() != ov::element::f16))
            continue;
        const auto shape = c->get_shape();
        if (shape.empty() || shape.back() < 16 || ov::shape_size(shape) != shape.back())
            continue;
        std::vector<Node*> muls;
        for (Node* x : consumers(op.get()))
            if (is(x, "Multiply"))
                muls.push_back(x);
        if (muls.size() != 1 || consumers(op.get()).size() != 1)
            continue;
        std::string key;
        if (int64_t(shape.back()) == hp.hidden) {
            const std::string* mod = search(muls[0], consumers, 8);
            if (!mod)
                continue;
            if (*mod == embed_m || is_lm_head(*mod)) {
                key = "final";
            } else {
                auto [n, p] = layer_of_h(*mod);
                if (p == "self_attn.q_proj" || p == "self_attn.k_proj" || p == "self_attn.v_proj" ||
                    p == "linear_attn.in_proj_qkv" || p == "linear_attn.in_proj_z" || p == "linear_attn.in_proj_a" ||
                    p == "linear_attn.in_proj_b")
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
            if (const std::string* mod = search(muls[0], up, 8)) {
                auto [n, p] = layer_of_h(*mod);
                if (p == "self_attn.q_proj")
                    key = std::to_string(n) + ".q";
                else if (p == "self_attn.k_proj")
                    key = std::to_string(n) + ".k";
                else
                    continue;
            } else if (const std::string* down = search(muls[0], consumers, 4)) {
                // the gated norm: weight * rmsnorm(core) * silu(z), then out_proj
                auto [n, p] = layer_of_h(*down);
                if (p != "linear_attn.out_proj")
                    continue;
                key = std::to_string(n) + ".gnorm";
            } else {
                continue;
            }
        }
        if (norms.count(key))
            fail("two constants map to the norm " + key);
        norms[key] = floats(c);
    }

    // ---- 3. epsilons: RMSNorm (Add of ReduceMean and a scalar), L2 norm (Add of ReduceSum and a scalar)
    std::vector<double> eps, l2;
    for (const auto& op : ops) {
        if (!is(op.get(), "Add") || op->get_input_size() != 2)
            continue;
        Node* a = op->get_input_node_ptr(0);
        Node* b = op->get_input_node_ptr(1);
        if (is(b, "ReduceMean") || is(b, "ReduceSum"))
            std::swap(a, b);
        auto c = const_value(b);
        if (!c || ov::shape_size(c->get_shape()) != 1)
            continue;
        if (is(a, "ReduceMean"))
            eps.push_back(c->cast_vector<double>()[0]);
        else if (is(a, "ReduceSum"))
            l2.push_back(c->cast_vector<double>()[0]);
    }
    if (eps.empty() || l2.size() != 2 * n_lin)
        fail("expected RMSNorm epsilons and two L2-norm epsilons per linear_attn layer, found " +
             std::to_string(eps.size()) + "/" + std::to_string(l2.size()));
    for (double e : eps)
        if (std::fabs(e - eps[0]) > 1e-12)
            fail("RMSNorm epsilons differ between norms");
    for (double e : l2)
        if (std::fabs(e - l2[0]) > 1e-12)
            fail("L2-norm epsilons differ between layers");
    hp.rms_eps = eps[0];
    hp.l2_eps = l2[0];

    // ---- 4. every linear: x * W^T with the weight on input 1
    std::map<std::string, Node*> mm_of;
    std::unordered_set<const Node*> gqa_index_ops;  // the checked repeat_interleave index subgraphs (step 8)
    for (const auto& op : ops) {
        if (!is(op.get(), "MatMul"))
            continue;
        const std::string* m = matmul_module(op.get());
        if (!m)
            continue;
        auto mm = ov::as_type<const ov::op::v0::MatMul>(op.get());
        Node* w = op->get_input_node_ptr(1);
        const std::string* wm = module_of.count(w) ? &module_of.at(w) : matmul_module(w);
        if (!mm || mm->get_transpose_a() || !mm->get_transpose_b() || !wm || *wm != *m)
            fail(*m + ": MatMul is not x * W^T with the weight as input 1 (transpose_a=false, transpose_b=true)");
        if (mm_of.count(*m))
            fail(*m + ": its weight feeds more than one MatMul");
        mm_of[*m] = op.get();
    }
    auto mm = [&](const std::string& m) -> Node* {
        auto it = mm_of.find(m);
        if (it == mm_of.end())
            fail("no MatMul reads " + m);
        return it->second;
    };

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
    auto check_no_const_arith = [&](Node* n, const std::string& what) {
        for (Node* c : consumers(n)) {
            if (!(is(c, "Add") || is(c, "Multiply") || is(c, "Subtract") || is(c, "Divide")))
                continue;
            for (size_t i = 0; i < c->get_input_size(); ++i)
                if (c->get_input_node_ptr(i) != n && const_like(c->get_input_node_ptr(i)))
                    fail(what + " feeds a " + c->get_type_name() + " with a constant (" + c->get_friendly_name() +
                         "): biases and extra scalings are not supported");
        }
    };
    for (const auto& [m, node] : mm_of)
        if (m.find("linear_attn.in_proj_a") == std::string::npos)  // its dt_bias is extracted below
            check_no_const_arith(node, m == embed_m ? "the lm_head (tied to the embedding)" : m);

    // ---- 5. state variables -> layers
    std::unordered_map<std::string, ov::PartialShape> var_shape;
    for (const auto& v : model.get_variables())
        var_shape[v->get_info().variable_id] = v->get_info().data_shape;
    std::unordered_map<const Node*, size_t> state_of;  // ReadValue -> index in L.states
    for (const auto& op : ops) {
        auto rv = ov::as_type<const ov::op::util::ReadValueBase>(op.get());
        if (!rv)
            continue;
        StateVar sv;
        sv.id = rv->get_variable_id();
        const ov::PartialShape& ps = var_shape.at(sv.id);
        // the layer: the first consumer (through the beam_idx Gather) whose name says which layer it is
        std::vector<Node*> todo{op.get()};
        Node* use = nullptr;
        for (int d = 0; d < 3 && !use; ++d) {
            std::vector<Node*> next;
            for (Node* x : todo)
                for (Node* c : consumers(x)) {
                    if (!use && (is(c, "Concat") || is(c, "Loop")) &&
                        (layer_in_name(c->get_friendly_name()) >= 0 || is(c, "Loop")))
                        use = c;
                    next.push_back(c);
                }
            todo = std::move(next);
        }
        if (!use)
            fail("state variable " + sv.id + " does not feed a layer's Concat or Loop");
        if (ps.rank().is_static() && ps.size() == 3) {
            sv.kind = StateVar::Kind::Conv;
            Node* gc = consumer_of_type(use, "GroupConvolution");
            sv.layer = gc ? layer_in_name(gc->get_friendly_name()) : -1;
        } else if (ps.rank().is_static() && ps.size() == 4 && is(use, "Loop")) {
            sv.kind = StateVar::Kind::Recurrent;
            // the Loop's layer: its beta input comes from that layer's in_proj_b
            for (const auto& [m, node] : mm_of) {
                auto [n, p] = layer_of_h(m);
                if (p == "linear_attn.in_proj_b" && reaches(use, node, 4) >= 0)
                    sv.layer = n;
            }
        } else if (ps.rank().is_static() && ps.size() == 4) {
            sv.layer = layer_in_name(use->get_friendly_name());
            // key or value: which projection the new rows concatenated to the cache come from
            const std::unordered_set<const Node*> stop{use->get_input_node_ptr(0)};
            const std::string pre = P + "layers." + std::to_string(sv.layer) + ".self_attn.";
            const bool k = sv.layer >= 0 && mm_of.count(pre + "k_proj") && reaches(use, mm_of[pre + "k_proj"], 20, stop) >= 0;
            const bool v = sv.layer >= 0 && mm_of.count(pre + "v_proj") && reaches(use, mm_of[pre + "v_proj"], 20, stop) >= 0;
            if (k == v)
                fail("state variable " + sv.id + ": cannot tell whether it is a key or a value cache");
            sv.kind = k ? StateVar::Kind::Key : StateVar::Kind::Value;
        } else {
            fail("state variable " + sv.id + " has shape " + ps.to_string());
        }
        if (sv.layer < 0 || sv.layer >= hp.layers)
            fail("state variable " + sv.id + ": its layer was not found");
        const bool lin_layer = kind[sv.layer] == Mixer::DeltaNet;
        const bool lin_kind = sv.kind == StateVar::Kind::Conv || sv.kind == StateVar::Kind::Recurrent;
        if (lin_layer != lin_kind)
            fail("state variable " + sv.id + " does not match the kind of layer " + std::to_string(sv.layer));
        state_of[op.get()] = L.states.size();
        L.states.push_back(sv);
    }
    if (L.states.size() != 2 * n_full + 2 * n_lin || L.n_variables != L.states.size())
        fail(std::to_string(L.n_variables) + " state variables, expected " + std::to_string(2 * n_full + 2 * n_lin) +
             " (key + value per self_attn layer, conv + recurrent per linear_attn layer)");
    {
        std::set<std::pair<int, int>> seen;
        for (const StateVar& sv : L.states)
            if (!seen.insert({sv.layer, int(sv.kind)}).second)
                fail("two state variables of the same kind for layer " + std::to_string(sv.layer));
    }
    // the DeltaNet sizes, from the state shapes: conv [B, channels, k], recurrent [B, nv, dk, dv]
    for (const StateVar& sv : L.states) {
        const ov::PartialShape& ps = var_shape.at(sv.id);
        if (sv.kind == StateVar::Kind::Conv) {
            // the channels are checked against in_proj_qkv's rows with every other state shape (step 14)
            if (!ps[2].is_static())
                fail("conv state " + sv.id + " has a dynamic shape " + ps.to_string());
            if (hp.conv_k && hp.conv_k != ps[2].get_length())
                fail("conv kernel sizes differ between layers");
            hp.conv_k = ps[2].get_length();
        } else if (sv.kind == StateVar::Kind::Recurrent) {
            for (size_t i = 1; i < 4; ++i)
                if (!ps[i].is_static())
                    fail("recurrent state " + sv.id + " has a dynamic shape " + ps.to_string());
            if (hp.lin_nv && (hp.lin_nv != ps[1].get_length() || hp.lin_dk != ps[2].get_length() ||
                              hp.lin_dv != ps[3].get_length()))
                fail("recurrent state shapes differ between layers");
            hp.lin_nv = ps[1].get_length();
            hp.lin_dk = ps[2].get_length();
            hp.lin_dv = ps[3].get_length();
        }
    }

    // ---- 6. gated attention sizes (from layer `first_full`'s weights)
    int first_full = -1, first_lin = -1;
    for (const auto& [n, k] : kind) {
        if (k == Mixer::GatedAttention && first_full < 0)
            first_full = n;
        if (k == Mixer::DeltaNet && first_lin < 0)
            first_lin = n;
    }
    {
        const std::string n = std::to_string(first_full);
        if (!norms.count(n + ".q"))
            fail("no q_norm found for layer " + n);
        hp.head_dim = int64_t(norms[n + ".q"].size());
        const Linear& q0 = get(P + "layers." + n + ".self_attn.q_proj");
        const Linear& k0 = get(P + "layers." + n + ".self_attn.k_proj");
        if (q0.rows % (2 * hp.head_dim) || k0.rows % hp.head_dim)
            fail("q_proj/k_proj rows are not multiples of 2 x head_dim / head_dim (gated attention)");
        hp.n_head = q0.rows / (2 * hp.head_dim);
        hp.n_kv = k0.rows / hp.head_dim;
        hp.ffn = get(P + "layers." + n + ".mlp.gate_proj").rows;
        if (hp.n_head == 0 || hp.n_kv == 0 || hp.ffn == 0)
            fail("empty attention or MLP sizes");
        const Linear& qkv0 = get(P + "layers." + std::to_string(first_lin) + ".linear_attn.in_proj_qkv");
        if (!hp.lin_nv || !hp.lin_dk || (qkv0.rows - hp.lin_nv * hp.lin_dv) % (2 * hp.lin_dk))
            fail("in_proj_qkv rows do not split into q, k (dk " + std::to_string(hp.lin_dk) + ") and v (" +
                 std::to_string(hp.lin_nv) + " x " + std::to_string(hp.lin_dv) + ")");
        hp.lin_nk = (qkv0.rows - hp.lin_nv * hp.lin_dv) / (2 * hp.lin_dk);
    }
    const int64_t H = hp.hidden, HD = hp.head_dim, NH = hp.n_head, NKV = hp.n_kv;
    const int64_t NK = hp.lin_nk, NV = hp.lin_nv, DK = hp.lin_dk, DV = hp.lin_dv;
    const int64_t C = 2 * NK * DK + NV * DV;
    // the DeltaNet kernel limits, checked before step 8 relies on them (the head repeat divides by NV / NK)
    if (DK != 128 || DV != 128)
        fail("linear_attn head dims " + std::to_string(DK) + "/" + std::to_string(DV) +
             " unsupported (deltanet.comp handles 128 x 128 states)");
    if (NK <= 0 || NV % NK)
        fail("linear_attn value heads " + std::to_string(NV) + " not a multiple of key heads " + std::to_string(NK));
    if (hp.conv_k < 2 || hp.conv_k > 8)
        fail("conv kernel size " + std::to_string(hp.conv_k) + " unsupported (2..8)");

    // ---- 7. rotary embedding: inv_freq (rot_dim/2 values) feeding Sin/Cos through the mrope section copies
    const Node* inv_freq_node = nullptr;
    const Node* rope_mm = nullptr;
    if (type_count["Cos"] != 1 || type_count["Sin"] != 1)
        fail("expected one Cos and one Sin (shared rotary embedding), found " + std::to_string(type_count["Cos"]) +
             "/" + std::to_string(type_count["Sin"]));
    for (const auto& op : ops) {
        if (!is(op.get(), "Cos"))
            continue;
        const Node* cat = op->get_input_node_ptr(0);
        if (!is(cat, "Concat") || cat->get_input_size() != 2 || cat->input_value(0) != cat->input_value(1))
            fail("the rotary angles are not cat(freqs, freqs) (only NeoX/rotate_half RoPE is supported)");
        // the one MatMul upstream of freqs: inv_freq x positions
        std::vector<Node*> frontier{cat->get_input_node_ptr(0)};
        std::unordered_set<Node*> seen;
        std::vector<Node*> mms;
        for (int d = 0; d < 16 && !frontier.empty(); ++d) {
            std::vector<Node*> next;
            for (Node* x : frontier) {
                if (!seen.insert(x).second)
                    continue;
                if (is(x, "MatMul")) {
                    mms.push_back(x);
                    continue;
                }
                for (Node* p : producers(x))
                    next.push_back(p);
            }
            frontier = std::move(next);
        }
        if (mms.size() != 1)
            fail("the rotary angles do not come from one inv_freq x positions MatMul");
        rope_mm = mms[0];
        // inv_freq as the graph computes it (the int8 export even quantizes it: an i8 constant times an f16 scale)
        for (size_t i = 0; i < 2; ++i) {
            auto c = const_eval(rope_mm->input_value(i), 0, true);  // in f32, as the CPU plugin computes it
            if (!c || !c->get_element_type().is_real() || ov::shape_size(c->get_shape()) < 2 ||
                ov::shape_size(c->get_shape()) != *std::max_element(c->get_shape().begin(), c->get_shape().end()))
                continue;
            auto v = c->cast_vector<double>();
            const size_t k = v.size() - 1;
            // non-increasing: when NNCF quantizes inv_freq (it feeds a MatMul) to int8 with an f16 scale, the
            // smallest frequencies round to equal values; the graph computes with those, so the tables use them too
            bool decreasing = v[k] < v[0];
            for (size_t j = 1; j < v.size(); ++j)
                decreasing &= v[j] <= v[j - 1];
            if (std::fabs(v[0] - 1.0) < 1e-2 && v[k] > 0 && decreasing) {
                L.inv_freq = c->cast_vector<float>();
                inv_freq_node = rope_mm->get_input_node_ptr(i);
                hp.rot_dim = int64_t(2 * v.size());
                hp.rope_theta = std::pow(v[k] / v[0], -double(hp.rot_dim) / (2.0 * k));
            }
        }
        if (!inv_freq_node)
            fail("no rotary inv_freq constant on the rotary MatMul");
        // positions: the mrope sections (t, h, w) are copies of one position row (text-only), so the interleaved
        // mrope is plain RoPE: MatMul <- Convert/Unsqueeze <- Slice <- Broadcast(one row [1, 1, n])
        const Node* t = rope_mm->get_input_node_ptr(rope_mm->get_input_node_ptr(0) == inv_freq_node ? 1 : 0);
        while (is(t, "Convert") || is(t, "Unsqueeze") || is(t, "Slice"))
            t = t->get_input_node_ptr(0);
        const auto& row = is(t, "Broadcast") ? t->get_input_partial_shape(0) : ov::PartialShape{};
        if (!is(t, "Broadcast") || row.rank().is_dynamic() || row.size() != 3 || row[0] != 1 || row[1] != 1)
            fail("the rotary positions are not one position row broadcast to every mrope section (vision positions "
                 "are not supported)");
        // the row: either the cached length + arange(new tokens), computed in the graph (optimum-intel's text-only
        // export; positions then continue the cache whatever position_ids says), or the position_ids input through
        // shape/type-only ops (the plugin then requires position_ids to continue the cache). Anything else is refused.
        auto skip_layout = [](const Node* x) {
            while (is(x, "Reshape") || is(x, "Convert") || is(x, "Unsqueeze") || is(x, "Squeeze"))
                x = x->get_input_node_ptr(0);
            return x;
        };
        auto is_param = [](const Node* x, const char* name) {
            if (!is(x, "Parameter"))
                return false;
            const auto& names = x->output(0).get_names();
            return x->get_friendly_name() == name || names.count(name) > 0;
        };
        const Node* src = skip_layout(t->get_input_node_ptr(0));
        const Node* pos_src = src;
        while (is(pos_src, "Transpose"))
            pos_src = skip_layout(pos_src->get_input_node_ptr(0));
        // dim `d` of a tensor: Gather(ShapeOf(x), d, axis 0)
        auto dim_of = [&](const Node* g, int64_t d) -> const Node* {
            if (!is(g, "Gather"))
                return nullptr;
            auto idx = const_eval(g->input_value(1));
            auto ax = const_eval(g->input_value(2));
            const Node* so = g->get_input_node_ptr(0);
            if (!idx || !ax || idx->cast_vector<int64_t>() != std::vector<int64_t>{d} ||
                ax->cast_vector<int64_t>() != std::vector<int64_t>{0} || !is(so, "ShapeOf"))
                return nullptr;
            return so->get_input_node_ptr(0);
        };
        bool cached = false;
        if (is(src, "Add") && src->get_input_size() == 2) {
            for (size_t i = 0; i < 2 && !cached; ++i) {
                const Node* r = skip_layout(src->get_input_node_ptr(i));
                const Node* len = skip_layout(src->get_input_node_ptr(1 - i));
                if (!is(r, "Range") || r->get_input_size() != 3)
                    continue;
                auto start = const_eval(r->input_value(0));
                auto step = const_eval(r->input_value(2));
                const Node* ids = dim_of(skip_layout(r->get_input_node_ptr(1)), 1);
                const Node* kv = dim_of(len, 2);
                while (kv && is(kv, "Gather"))  // the beam_idx reorder
                    kv = kv->get_input_node_ptr(0);
                cached = start && step && start->cast_vector<int64_t>() == std::vector<int64_t>{0} &&
                         step->cast_vector<int64_t>() == std::vector<int64_t>{1} && ids &&
                         is_param(skip_layout(ids), "input_ids") && kv && state_of.count(kv) &&
                         (L.states[state_of.at(kv)].kind == StateVar::Kind::Key ||
                          L.states[state_of.at(kv)].kind == StateVar::Kind::Value);
            }
        }
        if (!cached) {
            if (!is_param(pos_src, "position_ids"))
                fail("the rotary positions are neither the cached length + arange(new tokens) nor the position_ids "
                     "input (found " + std::string(src->get_type_name()) + " " + src->get_friendly_name() + ")");
            L.positions_from_ids = true;
        }
    }
    if (hp.rot_dim > hp.head_dim || hp.rot_dim % 4)
        fail("rotary dims " + std::to_string(hp.rot_dim) + " do not fit head_dim " + std::to_string(hp.head_dim));

    // ---- 8. per layer: weights, constants and wiring
    L.layers.resize(size_t(hp.layers));
    auto shape_is = [&](const Linear& l, int64_t r, int64_t c) {
        if (int64_t(l.rows) != r || int64_t(l.cols) != c)
            fail(l.module + " is [" + std::to_string(l.rows) + ", " + std::to_string(l.cols) + "], expected [" +
                 std::to_string(r) + ", " + std::to_string(c) + "]");
    };
    auto norm = [&](const std::string& key, int64_t len, std::vector<float>& dst) {
        auto it = norms.find(key);
        if (it == norms.end())
            fail("norm weight '" + key + "' not found");
        if (int64_t(it->second.size()) != len)
            fail("norm '" + key + "' has length " + std::to_string(it->second.size()));
        dst = it->second;
    };
    size_t n_rot = 0;
    for (int64_t i = 0; i < hp.layers; ++i) {
        Layer& ly = L.layers[size_t(i)];
        const std::string n = std::to_string(i), pre = P + "layers." + n + ".";
        ly.mixer = kind[int(i)];
        ly.gate = get(pre + "mlp.gate_proj");
        ly.up = get(pre + "mlp.up_proj");
        ly.down = get(pre + "mlp.down_proj");
        shape_is(ly.gate, hp.ffn, H);
        shape_is(ly.up, hp.ffn, H);
        shape_is(ly.down, H, hp.ffn);
        norm(n + ".attn", H, ly.attn_norm);
        norm(n + ".ffn", H, ly.ffn_norm);
        if (ly.mixer == Mixer::DeltaNet) {
            const std::string la = pre + "linear_attn.";
            ly.qkv = get(la + "in_proj_qkv");
            ly.z = get(la + "in_proj_z");
            ly.a = get(la + "in_proj_a");
            ly.b = get(la + "in_proj_b");
            ly.out = get(la + "out_proj");
            shape_is(ly.qkv, C, H);
            shape_is(ly.z, NV * DV, H);
            shape_is(ly.a, NV, H);
            shape_is(ly.b, NV, H);
            shape_is(ly.out, H, NV * DV);
            norm(n + ".gnorm", DV, ly.gnorm);
            // conv: in_proj_qkv -> Transpose -> Concat(conv state, x) -> GroupConvolution -> Slice -> Swish
            Node* tr = only_consumer(mm(la + "in_proj_qkv"), "Transpose", la + "in_proj_qkv");
            Node* cat = only_consumer(tr, "Concat", la + "in_proj_qkv");
            // the window feeds the conv and, sliced to its last conv_k columns, the conv state's Assign
            Node* gc = consumer_of_type(cat, "GroupConvolution");
            Node* keep = consumer_of_type(cat, "Slice");
            if (!gc || !keep || consumers(cat).size() != 2 || consumers(keep).size() != 1 ||
                !is(consumers(keep)[0], "Assign"))
                fail(la + ": the conv window (conv state + new columns) does not feed one GroupConvolution and the "
                          "conv state's Assign");
            {
                auto start = const_eval(keep->input_value(1));
                auto stop = const_eval(keep->input_value(2));
                auto step = const_eval(keep->input_value(3));
                auto axis = keep->get_input_size() > 4 ? const_eval(keep->input_value(4)) : nullptr;
                if (!start || !stop || !step || !axis ||
                    start->cast_vector<int64_t>() != std::vector<int64_t>{-hp.conv_k} ||
                    stop->cast_vector<int64_t>() != std::vector<int64_t>{std::numeric_limits<int64_t>::max()} ||
                    step->cast_vector<int64_t>() != std::vector<int64_t>{1} ||
                    axis->cast_vector<int64_t>() != std::vector<int64_t>{2})
                    fail(la + ": the new conv state is not the window's last " + std::to_string(hp.conv_k) +
                         " columns");
            }
            auto g = ov::as_type<const ov::op::v1::GroupConvolution>(gc);
            if (!g || g->get_strides() != ov::Strides{1} || g->get_dilations() != ov::Strides{1} ||
                g->get_pads_begin() != ov::CoordinateDiff{0} || g->get_pads_end() != ov::CoordinateDiff{0})
                fail(la + ": the conv is not a stride-1, unpadded, undilated 1-D convolution");
            const auto ws = gc->get_input_partial_shape(1);
            if (ws.is_dynamic() || ws.to_shape() != ov::Shape{size_t(C), 1, 1, size_t(hp.conv_k)})
                fail(la + ": conv weight " + ws.to_string() + " is not depthwise [" + std::to_string(C) + ", 1, 1, " +
                     std::to_string(hp.conv_k) + "]");
            ly.conv_w = folded(gc->input_value(1), la + " conv weight");
            Node* st = cat->get_input_node_ptr(0);
            while (is(st, "Gather"))
                st = st->get_input_node_ptr(0);
            if (!state_of.count(st) || L.states[state_of[st]].kind != StateVar::Kind::Conv ||
                L.states[state_of[st]].layer != int(i))
                fail(la + ": the conv does not prepend this layer's conv state");
            Node* sl = consumer_of_type(gc, "Slice");
            Node* sw = sl ? only_consumer(sl, "Swish", la + " conv slice") : nullptr;
            if (!sw)
                fail(la + ": the conv output is not sliced and passed through SiLU");
            {
                // the conv over (conv_k state columns + n new) gives n + 1 columns; the graph keeps the last n:
                // start = -(dim 2 of the new columns), i.e. -1 * Gather(ShapeOf(transposed in_proj_qkv), 2)
                auto stop = const_eval(sl->input_value(2));
                auto step = const_eval(sl->input_value(3));
                auto axis = sl->get_input_size() > 4 ? const_eval(sl->input_value(4)) : nullptr;
                bool ok = stop && step && axis && consumers(gc).size() == 1 &&
                          stop->cast_vector<int64_t>() == std::vector<int64_t>{std::numeric_limits<int64_t>::max()} &&
                          step->cast_vector<int64_t>() == std::vector<int64_t>{1} &&
                          axis->cast_vector<int64_t>() == std::vector<int64_t>{2};
                Node* neg = sl->get_input_node_ptr(1);
                ok = ok && is(neg, "Multiply") && neg->get_input_size() == 2;
                if (ok) {
                    Node* len = neg->get_input_node_ptr(0);
                    Node* m1 = neg->get_input_node_ptr(1);
                    if (const_eval(neg->input_value(0)))
                        std::swap(len, m1);
                    auto mc = const_eval(m1->output(0));
                    ok = mc && mc->cast_vector<double>() == std::vector<double>{-1.0} && is(len, "Gather");
                    if (ok) {
                        auto idx = const_eval(len->input_value(1));
                        auto ax = const_eval(len->input_value(2));
                        Node* so = len->get_input_node_ptr(0);
                        ok = idx && ax && idx->cast_vector<int64_t>() == std::vector<int64_t>{2} &&
                             ax->cast_vector<int64_t>() == std::vector<int64_t>{0} && is(so, "ShapeOf") &&
                             so->get_input_node_ptr(0) == tr;
                    }
                }
                if (!ok)
                    fail(la + ": the conv output slice does not keep the last n columns (n = the new tokens)");
            }
            check_no_const_arith(gc, la + " conv");
            Node* tr2 = only_consumer(sw, "Transpose", la + " conv SiLU");
            Node* split = only_consumer(tr2, "VariadicSplit", la + " conv SiLU");
            auto lens = const_eval(split->input_value(2));
            if (!lens || lens->cast_vector<int64_t>() != std::vector<int64_t>{NK * DK, NK * DK, NV * DV})
                fail(la + ": the conv output is not split into q, k, v of " + std::to_string(NK * DK) + ", " +
                     std::to_string(NK * DK) + ", " + std::to_string(NV * DV));
            // gating scalars: g = a_neg * softplus(a + dt_bias), beta = sigmoid(b)
            Node* add = only_consumer(mm(la + "in_proj_a"), "Add", la + "in_proj_a");
            Node* sp = only_consumer(add, "SoftPlus", la + " a + dt_bias");
            Node* mg = only_consumer(sp, "Multiply", la + " softplus");
            ly.dt_bias = folded(add->input_value(add->get_input_node_ptr(0) == mm(la + "in_proj_a") ? 1 : 0),
                                la + " dt_bias");
            ly.a_neg = folded(mg->input_value(mg->get_input_node_ptr(0) == sp ? 1 : 0), la + " -exp(A_log)");
            if (int64_t(ly.dt_bias.size()) != NV || int64_t(ly.a_neg.size()) != NV)
                fail(la + ": dt_bias / A have " + std::to_string(ly.dt_bias.size()) + " / " +
                     std::to_string(ly.a_neg.size()) + " values, expected " + std::to_string(NV));
            Node* sig = only_consumer(mm(la + "in_proj_b"), "Sigmoid", la + "in_proj_b");
            // the recurrence: one Loop over the tokens with inputs (trip count, cond, q, k, v, g, beta, state, out)
            Node* loop_n = only_consumer(only_consumer(sig, "Transpose", la + " beta"), "Loop", la + " beta");
            auto loop = ov::as_type<const ov::op::v5::Loop>(loop_n);
            if (!loop || loop->get_input_size() != 9)
                fail(la + ": the recurrence Loop does not have the expected 9 inputs");
            std::map<std::string, size_t> body_count;
            for (const auto& b : loop->get_function()->get_ordered_ops())
                ++body_count[b->get_type_name()];
            const std::map<std::string, size_t> expect_body = {
                {"Add", 1},       {"Constant", body_count["Constant"]}, {"Exp", 1},     {"Multiply", 5},
                {"Parameter", 8}, {"ReduceSum", 2},  {"Result", 3},  {"ScatterUpdate", 1}, {"Squeeze", 3},
                {"Subtract", 1},  {"Unsqueeze", 5}};
            if (body_count != expect_body)
                fail(la + ": the recurrence Loop body is not the gated delta rule exported by optimum-intel");
            // both reductions (the memory read S^T k and the output S^T q) sum over dk: axis -2 (or 2) of the
            // [B, H, dk, dv] product, keep_dims or not
            for (const auto& b : loop->get_function()->get_ordered_ops()) {
                if (!is(b.get(), "ReduceSum"))
                    continue;
                const auto& ps = b->get_input_partial_shape(0);
                auto ax = const_eval(b->input_value(1));
                const bool ok = ps.rank().is_static() && ps.size() == 4 && ps[2].is_static() && ps[2].get_length() == DK &&
                                ps[3].is_static() && ps[3].get_length() == DV && ax &&
                                (ax->cast_vector<int64_t>() == std::vector<int64_t>{-2} ||
                                 ax->cast_vector<int64_t>() == std::vector<int64_t>{2});
                if (!ok)
                    fail(la + ": a recurrence ReduceSum (" + b->get_friendly_name() +
                         ") does not sum over dk (axis -2 of [B, H, dk, dv])");
            }
            // inputs 2..6 sliced per token along axis 2, input 7 the state (merged)
            std::map<size_t, std::pair<size_t, int64_t>> in_desc;  // loop input -> (body parameter, slice axis | -1)
            for (const auto& d : loop->get_input_descriptions()) {
                auto s = ov::as_type_ptr<ov::op::util::SubGraphOp::SliceInputDescription>(d);
                in_desc[d->m_input_index] = {d->m_body_parameter_index, s ? s->m_axis : -1};
                if (s && (s->m_stride != 1 || s->m_part_size != 1))
                    fail(la + ": the recurrence Loop does not step one token at a time");
            }
            for (size_t k = 2; k <= 6; ++k)
                if (!in_desc.count(k) || in_desc[k].second != 2)
                    fail(la + ": recurrence Loop input " + std::to_string(k) + " is not sliced per token");
            Node* rv = loop_n->get_input_node_ptr(7);
            while (is(rv, "Gather"))
                rv = rv->get_input_node_ptr(0);
            if (!state_of.count(rv) || L.states[state_of[rv]].kind != StateVar::Kind::Recurrent ||
                L.states[state_of[rv]].layer != int(i))
                fail(la + ": the recurrence Loop does not start from this layer's recurrent state");
            // q, k, v come from the split's ports 0, 1, 2; g from the softplus product, beta from the sigmoid
            for (size_t k = 0; k < 3; ++k)
                if (reaches(loop_n->get_input_node_ptr(2 + k), split, 12) != int(k))
                    fail(la + ": recurrence Loop input " + std::to_string(2 + k) + " does not take split output " +
                         std::to_string(k));
            auto through_layout = [](Node* x) {
                while (is(x, "Transpose") || is(x, "Reshape") || is(x, "Convert"))
                    x = x->get_input_node_ptr(0);
                return x;
            };
            if (through_layout(loop_n->get_input_node_ptr(5)) != mg ||
                through_layout(loop_n->get_input_node_ptr(6)) != sig)
                fail(la + ": the recurrence Loop's decay/beta inputs are not -exp(A) * softplus(a + dt_bias) / sigmoid(b)");
            // the body: g -> Exp (decay), v -> Subtract (the delta), q -> the output
            auto body = loop->get_function();
            auto bparam = [&](size_t input) { return body->get_parameters().at(in_desc[input].first).get(); };
            auto body_reaches = [&](Node* from, const char* type) {
                std::vector<Node*> todo{from};
                std::unordered_set<Node*> seen;
                while (!todo.empty()) {
                    Node* x = todo.back();
                    todo.pop_back();
                    if (!seen.insert(x).second)
                        continue;
                    if (is(x, type))
                        return x;
                    for (Node* c : consumers(x))
                        todo.push_back(c);
                }
                return static_cast<Node*>(nullptr);
            };
            Node* bg = bparam(5);
            if (consumers(bg).size() != 1 || !is(consumers(bg)[0], "Exp"))
                fail(la + ": the recurrence does not decay the state by exp(g)");
            Node* bv = bparam(4);
            Node* sub = body_reaches(bv, "Subtract");
            if (!sub || reaches(sub, bv, 2) < 0 || reaches(sub->get_input_node_ptr(0), bv, 2) < 0)
                fail(la + ": the recurrence's delta is not v - S^T k");
            Node* bbeta = bparam(6);
            if (consumers(bbeta).size() != 1 || !is(consumers(bbeta)[0], "Multiply") ||
                (consumers(bbeta)[0]->get_input_node_ptr(0) != sub && consumers(bbeta)[0]->get_input_node_ptr(1) != sub))
                fail(la + ": the recurrence's delta is not scaled by beta");
            Node* bq = bparam(2);
            if (body_reaches(bq, "Subtract") || !body_reaches(bq, "ScatterUpdate"))
                fail(la + ": the recurrence's output is not S^T q");
            if (!body_reaches(bparam(3), "Subtract"))
                fail(la + ": the recurrence's memory read does not use k");
            // q, k: L2-normalised (a ReduceSum between the split and the Loop); q also divided by sqrt(dk)
            for (size_t k = 0; k < 2; ++k) {
                bool l2n = false, scaled = false;
                int n_repeat = 0;
                for (Node* x = loop_n->get_input_node_ptr(2 + k); x != split; x = x->get_input_node_ptr(0)) {
                    // more value than key heads (NV = r * NK): q and k heads repeated as repeat_interleave does,
                    // a Gather over the head axis of [b, t, heads, dk] with indices h / r (deltanet.comp's hk)
                    if (is(x, "Gather")) {
                        auto idx = const_eval(x->input_value(1));
                        auto axis = const_eval(x->input_value(2));
                        const auto& ps = x->get_input_partial_shape(0);
                        auto g8 = ov::as_type<const ov::op::util::GatherBase>(x);
                        bool ok = NK > 0 && NV % NK == 0 && idx && axis && ps.rank().is_static() && ps.size() == 4 &&
                                  g8 && g8->get_batch_dims() == 0 &&
                                  axis->cast_vector<int64_t>() == std::vector<int64_t>{2} &&
                                  ps[2].is_static() && ps[2].get_length() == NK;
                        if (ok) {
                            const auto v = idx->cast_vector<int64_t>();
                            ok = int64_t(v.size()) == NV;
                            for (int64_t h = 0; ok && h < NV; ++h)
                                ok = v[size_t(h)] == h / (NV / NK);
                        }
                        if (!ok)
                            fail(la + ": " + (k ? "k" : "q") + " heads are gathered other than as repeat_interleave to " +
                                 std::to_string(NV) + " value heads of the " + std::to_string(NK) + " key heads");
                        ++n_repeat;
                        std::vector<Node*> todo{x->get_input_node_ptr(1)};
                        for (size_t i = 0; i < todo.size() && i < 64; ++i) {
                            gqa_index_ops.insert(todo[i]);
                            for (Node* p : producers(todo[i]))
                                todo.push_back(p);
                        }
                    }
                    if (is(x, "Divide") && k == 0) {
                        auto dv = folded(x->input_value(1), la + " query scale");
                        scaled = dv.size() == 1 && std::fabs(dv[0] - std::sqrt(double(DK))) < 1e-4;
                    }
                    // x * 1 / sqrt(sum(x * x) + eps): the divisor's chain reads the same x
                    if (is(x, "Multiply") && x->get_input_size() == 2 && is(x->get_input_node_ptr(1), "Divide") &&
                        reaches(x->get_input_node_ptr(1), x->get_input_node_ptr(0), 6) >= 0)
                        l2n = true;
                    if (x->get_input_size() == 0)
                        break;
                }
                if (n_repeat != (NV == NK ? 0 : 1))
                    fail(la + ": " + (k ? "k" : "q") + " reaches the recurrence through " + std::to_string(n_repeat) +
                         " head repeats, expected " + (NV == NK ? "none" : "one"));
                if (!l2n || (k == 0 && !scaled))
                    fail(la + ": " + (k ? "k" : "q") + " is not L2-normalised" + (k ? "" : " and scaled by 1/sqrt(dk)") +
                         " before the recurrence");
            }
            // the gated norm: out_proj(gnorm * rmsnorm(core) * silu(z)), z = in_proj_z reshaped per head
            {
                Node* x = mm(la + "in_proj_z");
                while (consumers(x).size() == 1 && is(consumers(x)[0], "Reshape"))
                    x = consumers(x)[0];
                Node* zsw = consumers(x).size() == 1 && is(consumers(x)[0], "Swish") ? consumers(x)[0] : nullptr;
                Node* gm = zsw && consumers(zsw).size() == 1 && is(consumers(zsw)[0], "Multiply") ? consumers(zsw)[0]
                                                                                                    : nullptr;
                Node* y = gm;
                while (y && consumers(y).size() == 1 && is(consumers(y)[0], "Reshape"))
                    y = consumers(y)[0];
                bool ok = y && consumers(y).size() == 1 && consumers(y)[0] == mm(la + "out_proj");
                // the other factor: gnorm weight * (core * 1 / sqrt(mean(core^2) + eps)), core from the Loop
                Node* wn = ok ? gm->get_input_node_ptr(gm->get_input_node_ptr(0) == zsw ? 1 : 0) : nullptr;
                ok = ok && is(wn, "Multiply") && reaches(wn, loop_n, 12) >= 0;
                if (ok) {
                    Node* c0 = wn->get_input_node_ptr(0);
                    Node* rn = wn->get_input_node_ptr(1);
                    if (!const_value(c0))
                        std::swap(c0, rn);
                    auto gw = const_value(c0);
                    ok = gw && floats(gw.get()) == ly.gnorm &&
                         is(rn, "Multiply") && is(rn->get_input_node_ptr(1), "Divide") &&
                         reaches(rn->get_input_node_ptr(1), rn->get_input_node_ptr(0), 6) >= 0;
                }
                if (!ok)
                    fail(la + ": out_proj does not read gnorm * rmsnorm(core) * silu(z)");
            }
        } else {
            const std::string sa = pre + "self_attn.";
            const Linear& qf = get(sa + "q_proj");
            ly.k = get(sa + "k_proj");
            ly.v = get(sa + "v_proj");
            ly.o = get(sa + "o_proj");
            shape_is(qf, 2 * NH * HD, H);
            shape_is(ly.k, NKV * HD, H);
            shape_is(ly.v, NKV * HD, H);
            shape_is(ly.o, H, NH * HD);
            norm(n + ".q", HD, ly.q_norm);
            norm(n + ".k", HD, ly.k_norm);
            // q_proj -> Reshape [.., NH, 2 HD] -> split [HD | HD] per head: port 0 the query, port 1 the gate
            Node* rs = only_consumer(mm(sa + "q_proj"), "Reshape", sa + "q_proj");
            const auto rps = rs->get_output_partial_shape(0);
            if (rps.rank().is_dynamic() || rps.size() != 4 || rps[2] != NH || rps[3] != 2 * HD)
                fail(sa + "q_proj: not reshaped to [.., " + std::to_string(NH) + ", " + std::to_string(2 * HD) +
                     "] (query and output gate per head)");
            Node* split = consumer_of_type(rs, "VariadicSplit");
            if (!split || split->get_output_size() != 2 || split->get_output_partial_shape(0)[3] != HD ||
                split->get_output_partial_shape(1)[3] != HD)
                fail(sa + "q_proj: not split per head into query and gate halves");
            Node* sg = nullptr;
            for (const auto& in : split->output(1).get_target_inputs()) {
                Node* x = in.get_node();
                while (is(x, "Reshape") && consumers(x).size() == 1)
                    x = consumers(x)[0];
                if (is(x, "Sigmoid"))
                    sg = x;
            }
            Node* gm = sg ? only_consumer(sg, "Multiply", sa + " gate") : nullptr;
            if (!gm || consumers(gm).size() != 1 || consumers(gm)[0] != mm(sa + "o_proj"))
                fail(sa + ": the attention output is not multiplied by sigmoid(gate) right before o_proj");
            std::vector<uint32_t> qrows, grows;
            for (int64_t h = 0; h < NH; ++h)
                for (int64_t r = 0; r < HD; ++r) {
                    qrows.push_back(uint32_t(h * 2 * HD + r));
                    grows.push_back(uint32_t(h * 2 * HD + HD + r));
                }
            ly.q = select_rows(qf, qrows, sa + "q_proj (query rows)");
            ly.q_gate = select_rows(qf, grows, sa + "q_proj (gate rows)");
        }
    }

    // ---- 9. RoPE wiring: per gated attention layer, q and k: x = norm(..)[:rot]; x * cos + rotate_half(x) * sin,
    // concatenated with norm(..)[rot:]
    for (const auto& op : ops) {
        if (!is(op.get(), "Sin") && !is(op.get(), "Cos"))
            continue;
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
                         " (" + c->get_friendly_name() + ")");
                Node* other = c->get_input_node_ptr(0) == t ? c->get_input_node_ptr(1) : c->get_input_node_ptr(0);
                if (const_like(other))
                    fail("the rotary cos/sin are scaled by a constant (" + c->get_friendly_name() + ")");
                auto slice_of = [&](const Node* sl, int64_t start, int64_t stop, const Node*& src) {
                    if (!is(sl, "Slice") || sl->get_input_size() < 5)
                        return false;
                    auto c1 = ov::as_type<const Constant>(sl->get_input_node_ptr(1));
                    auto c2 = ov::as_type<const Constant>(sl->get_input_node_ptr(2));
                    auto c3 = ov::as_type<const Constant>(sl->get_input_node_ptr(3));
                    auto c4 = ov::as_type<const Constant>(sl->get_input_node_ptr(4));
                    if (!c1 || !c2 || !c3 || !c4)
                        return false;
                    auto b = c1->cast_vector<int64_t>(), e = c2->cast_vector<int64_t>(),
                         st = c3->cast_vector<int64_t>(), ax = c4->cast_vector<int64_t>();
                    src = sl->get_input_node_ptr(0);
                    const auto rank = src->get_output_partial_shape(0).rank();
                    const bool last = ax.size() == 1 && (ax[0] == -1 || (rank.is_static() && ax[0] == rank.get_length() - 1));
                    return last && b.size() == 1 && e.size() == 1 && st == std::vector<int64_t>{1} && b[0] == start &&
                           (e[0] == stop || (stop < 0 && e[0] >= hp.head_dim));
                };
                const int64_t R = hp.rot_dim, half = R / 2;
                const Node* head = nullptr;  // the normed q/k head the rotary slice is taken from
                if (is(op.get(), "Cos")) {
                    if (!slice_of(other, 0, R, head))
                        fail("the rotary cos term does not multiply x[..., :" + std::to_string(R) + "] (" +
                             c->get_friendly_name() + ")");
                    continue;
                }
                const Node* r = other;
                const Node *s0 = nullptr, *s1 = nullptr;
                bool ok = is(r, "Concat") && r->get_input_size() == 2 && is(r->get_input_node_ptr(0), "Multiply");
                if (ok) {
                    const Node* neg = r->get_input_node_ptr(0);
                    const Node* a = neg->get_input_node_ptr(0);
                    const Node* m1 = neg->get_input_node_ptr(1);
                    if (const_like(a))
                        std::swap(a, m1);
                    const Node* m1s = m1;
                    while (is(m1s, "Convert"))
                        m1s = m1s->get_input_node_ptr(0);
                    auto mc = ov::as_type<const Constant>(m1s);
                    ok = mc && ov::shape_size(mc->get_shape()) == 1 && mc->cast_vector<double>()[0] == -1.0 &&
                         slice_of(a, half, -1, s0) && slice_of(r->get_input_node_ptr(1), 0, half, s1) && s0 == s1 &&
                         slice_of(s0, 0, R, head);
                }
                // the rotated part, then the pass-through rest: Concat(x*cos + rotate_half(x)*sin, head[R:])
                Node* sum = ok ? consumer_of_type(c, "Add") : nullptr;
                Node* joined = sum ? consumer_of_type(sum, "Concat") : nullptr;
                const Node* rest = nullptr;
                ok = joined && joined->get_input_size() == 2 && joined->get_input_node_ptr(0) == sum &&
                     slice_of(joined->get_input_node_ptr(1), R, -1, rest) && rest == head;
                if (!ok)
                    fail("the rotary sin term is not rotate_half(x[..., :rot]) * sin with the rest of the head passed "
                         "through (" + c->get_friendly_name() + ")");
                ++n_rot;
            }
        }
    }
    if (n_rot != 2 * n_full)
        fail(std::to_string(n_rot) + " rotary (q/k) applications for " + std::to_string(n_full) + " self_attn layers");

    // ---- 10. attention: one SDPA per gated attention layer, a constant scale
    size_t n_sdpa = 0;
    for (const auto& op : ops) {
        if (!is(op.get(), "ScaledDotProductAttention"))
            continue;
        ++n_sdpa;
        float s = 1.0f / std::sqrt(float(HD));
        if (op->get_input_size() >= 5) {
            auto c = const_value(op->get_input_node_ptr(4));
            if (!c || ov::shape_size(c->get_shape()) != 1)
                fail("the ScaledDotProductAttention scale is not a scalar constant");
            s = c->cast_vector<float>()[0];
        }
        if (L.attn_scale != 0 && std::fabs(L.attn_scale - s) > 1e-9f)
            fail("attention scales differ between layers");
        L.attn_scale = s;
    }
    if (n_sdpa != n_full)
        fail(std::to_string(n_sdpa) + " ScaledDotProductAttention ops for " + std::to_string(n_full) +
             " self_attn layers");
    // SwiGLU per layer; plus per DeltaNet layer the conv SiLU and the gated norm's silu(z)
    if (type_count["Swish"] != size_t(hp.layers) + 2 * n_lin)
        fail(std::to_string(type_count["Swish"]) + " Swish ops, expected " + std::to_string(hp.layers + 2 * n_lin));

    // ---- 11. op types, lm_head, embedding, residual stream
    {
        static const std::unordered_set<std::string> kAllowed = {
            "Add", "Assign", "BitwiseAnd", "Broadcast", "Concat", "Constant", "Convert", "Cos", "Divide", "Gather",
            "Greater", "GroupConvolution", "LessEqual", "Loop", "MatMul", "Mod", "Multiply", "Pad", "Parameter",
            "Power", "Range", "ReadValue", "ReduceMean", "ReduceProd", "ReduceSum", "Reshape", "Result",
            "ScaledDotProductAttention", "ScatterNDUpdate", "Select", "ShapeOf", "Sigmoid", "Sin", "Slice", "SoftPlus",
            "Split", "Sqrt", "Squeeze", "StridedSlice", "Subtract", "Swish", "Tile", "Transpose", "Unsqueeze",
            "VariadicSplit"};
        for (const auto& [t, cnt] : type_count)
            if (!kAllowed.count(t))
                fail("unsupported op type " + t + " (" + std::to_string(cnt) + "x) in the graph");
        // Tile only builds the repeat_interleave indices checked in step 8
        for (const auto& op : ops)
            if (is(op.get(), "Tile") && !gqa_index_ops.count(op.get()))
                fail("a Tile (" + op->get_friendly_name() + ") outside the linear_attn head-repeat indices");
    }
    if (!norms.count("final"))
        fail("final norm weight not found");
    L.final_norm = norms["final"];
    {
        const Node* n = model.get_results()[0]->get_input_node_ptr(0);
        while (is(n, "Convert"))
            n = n->get_input_node_ptr(0);
        const std::string* m = is(n, "MatMul") ? matmul_module(const_cast<Node*>(n)) : nullptr;
        if (!m || (*m != embed_m && !is_lm_head(*m)))
            fail("the logits are not the lm_head MatMul's output over the int8 embedding/lm_head weight");
        L.tied = *m == embed_m;
        if (L.embed.group || get(*m).group)
            fail("the embedding/lm_head weight is int4; only int8 per-row is supported there");
        L.lm_head = get(*m);
        if (int64_t(L.lm_head.cols) != H || L.lm_head.rows != L.embed.rows)
            fail("lm_head is [" + std::to_string(L.lm_head.rows) + ", " + std::to_string(L.lm_head.cols) +
                 "], the embedding [" + std::to_string(L.embed.rows) + ", " + std::to_string(L.embed.cols) + "]");
    }
    const auto& out = model.get_results()[0]->get_output_partial_shape(0);
    if (!(out.rank().is_static() && out.size() == 3 && out[2].is_static() && out[2].get_length() == L.lm_head.rows))
        fail("logits shape " + out.to_string() + " is not [batch, seq, " + std::to_string(L.lm_head.rows) + "]");
    hp.vocab = L.lm_head.rows;
    L.last_only = logits_last_only(model);
    const size_t expected = 8 * n_lin + 7 * n_full + 1 + (L.tied ? 0 : 1);
    if (lin.size() != expected)
        fail(std::to_string(lin.size()) + " quantized weights, expected " + std::to_string(expected) +
             " (unexpected extra modules)");
    Node* gather = nullptr;
    for (const auto& op : ops) {
        const std::string* m = is(op.get(), "Gather") ? matmul_module(op.get()) : nullptr;
        if (m && *m == embed_m)
            gather = op.get();
    }
    if (!gather)
        fail("no embedding Gather over the int8 embedding weight");
    check_no_const_arith(gather, "the embedding");
    {
        auto skip_convert = [](const Node* n) {
            while (is(n, "Convert"))
                n = n->get_input_node_ptr(0);
            return n;
        };
        auto residual_add = [&](Node* m, const std::string& what) -> Node* {
            Node* add = nullptr;
            for (Node* c : consumers(m))
                if (is(c, "Add"))
                    add = c;
            if (!add || consumers(m).size() != 1)
                fail(what + ": its output is not added to the residual stream directly");
            return add;
        };
        auto other_input = [&](Node* add, Node* mine) {
            Node* a = add->get_input_node_ptr(0);
            return skip_convert(a == mine ? add->get_input_node_ptr(1) : a);
        };
        const Node* x = skip_convert(gather);
        for (int64_t i = 0; i < hp.layers; ++i) {
            const std::string pre = P + "layers." + std::to_string(i) + ".";
            const std::string om = pre + (L.layers[size_t(i)].mixer == Mixer::DeltaNet ? "linear_attn.out_proj"
                                                                                         : "self_attn.o_proj");
            Node* a1 = residual_add(mm(om), om);
            if (other_input(a1, mm(om)) != x)
                fail("layer " + std::to_string(i) + ": the mixer residual add does not take the previous residual "
                     "stream directly");
            Node* a2 = residual_add(mm(pre + "mlp.down_proj"), pre + "mlp.down_proj");
            if (other_input(a2, mm(pre + "mlp.down_proj")) != a1)
                fail("layer " + std::to_string(i) + ": the MLP residual add does not take the mixer residual sum");
            check_no_const_arith(a1, "layer " + std::to_string(i) + "'s mixer residual sum");
            check_no_const_arith(a2, "layer " + std::to_string(i) + "'s MLP residual sum");
            x = a2;
        }
        if (mm_of.count(embed_m) == 0 && mm_of.count("self.lm_head") == 0 && mm_of.count("self.model.lm_head") == 0)
            fail("no lm_head MatMul");
    }

    // ---- 12. kernel constraints (shaders/*.comp)
    if (HD % 8 || HD > 256 || 256 % (HD / 2))
        fail("head_dim " + std::to_string(HD) + " unsupported by the attention kernels");
    if (NH % NKV)
        fail("n_head is not a multiple of n_kv");
    if (H % 16 || hp.ffn % 16)
        fail("hidden/ffn sizes must be multiples of 16");
    // (the DeltaNet head dims, head ratio and conv kernel size are checked after step 6)
    // every declared state shape must be exactly what the engine allocates (get_state/set_state copy that many
    // values): conv [?, 2 nk dk + nv dv, conv_k], recurrent [?, nv, dk, dv], all f32; KV [?, n_kv, ?, head_dim]
    {
        std::unordered_map<std::string, ov::element::Type> var_type;
        for (const auto& v : model.get_variables())
            var_type[v->get_info().variable_id] = v->get_info().data_type;
        const int64_t C = 2 * NK * DK + NV * DV;
        auto dim_is = [](const ov::Dimension& d, int64_t want) { return d.is_static() && d.get_length() == want; };
        for (const StateVar& sv : L.states) {
            const ov::PartialShape& ps = var_shape.at(sv.id);
            const bool rec = sv.kind == StateVar::Kind::Conv || sv.kind == StateVar::Kind::Recurrent;
            bool ok;
            std::string want;
            if (sv.kind == StateVar::Kind::Conv) {
                ok = ps.size() == 3 && dim_is(ps[1], C) && dim_is(ps[2], hp.conv_k);
                want = "[?, " + std::to_string(C) + ", " + std::to_string(hp.conv_k) + "]";
            } else if (sv.kind == StateVar::Kind::Recurrent) {
                ok = ps.size() == 4 && dim_is(ps[1], NV) && dim_is(ps[2], DK) && dim_is(ps[3], DV);
                want = "[?, " + std::to_string(NV) + ", " + std::to_string(DK) + ", " + std::to_string(DV) + "]";
            } else {
                ok = ps.size() == 4 && dim_is(ps[1], NKV) && ps[2].is_dynamic() && dim_is(ps[3], HD);
                want = "[?, " + std::to_string(NKV) + ", ?, " + std::to_string(HD) + "]";
            }
            ok = ok && (ps[0].is_dynamic() || ps[0].get_length() == 1);
            if (rec && var_type.at(sv.id) != ov::element::f32)
                fail("state variable " + sv.id + " is " + var_type.at(sv.id).get_type_name() + ", expected f32");
            if (!ok)
                fail("state variable " + sv.id + " has shape " + ps.to_string() + ", expected " + want);
        }
    }

    size_t n_int4 = 0, n_zp = 0;
    for (const auto& [m, l] : lin)
        n_int4 += l.group != 0, n_zp += l.zp != nullptr;
    std::ostringstream s;
    s << "hybrid (Gated DeltaNet + gated attention): hidden=" << H << " layers=" << hp.layers << " (" << n_lin
      << " linear_attn, " << n_full << " self_attn) heads=" << NH << "/" << NKV << " head_dim=" << HD
      << " rot_dim=" << hp.rot_dim << " linear heads=" << NK << "/" << NV << " dk/dv=" << DK << "/" << DV
      << " conv_k=" << hp.conv_k << " ffn=" << hp.ffn << " vocab=" << hp.vocab << " rms_eps=" << hp.rms_eps
      << " rope_theta=" << hp.rope_theta << " attn_scale=" << L.attn_scale
      << " tied_lm_head=" << (L.tied ? "yes" : "no") << "; matched " << L.n_graph_ops << " graph ops -> "
      << lin.size() << " linears (" << n_int4 << " int4, " << n_zp << " with zero points), " << L.n_variables
      << " state variables";
    L.summary = s.str();
    return L;
}

// ---------------------------------------------------------------- Muse Glimmer lowering
// Walks the graph backward from the logits to the embedding. Each step names the op it expects, checks the constants,
// shapes and wiring the kernels assume, and returns the node the matched part reads; the scalars (epsilons, q scale,
// window, caps) are read from the graph. At the end every op of the model must have been reached, so a graph that
// computes anything else is refused.
constexpr const char* kMusePrefix = "model.language_model.";

struct MuseMatcher {
    const ov::Model& model;
    Lowered& L;
    std::unordered_map<std::string, const Constant*> by_name;
    std::unordered_set<const Node*> seen;
    std::unordered_map<std::string, Node*> assigns;        // variable id -> its Assign
    std::unordered_map<const Node*, uint32_t> masks;       // checked attention masks -> their window (0: none)
    std::unordered_set<const Node*> pasts;                 // the beam-gathered K and V caches
    std::vector<const Node*> mask_pasts;                   // what the masks take the cached length from
    const Node *cos = nullptr, *sin = nullptr;             // the checked rotary cos / sin
    std::string at = "output";

    MuseMatcher(const ov::Model& m, Lowered& l) : model(m), L(l) {}

    [[noreturn]] void bad(const Node* n, const std::string& what) const {
        fail("Muse Glimmer, " + at + ": " + what + " (" + n->get_type_name() + " " + n->get_friendly_name() + ")");
    }
    void expect(bool ok, const Node* n, const std::string& what) const {
        if (!ok)
            bad(n, what);
    }
    Node* need(Node* n, const char* type) {
        expect(is(n, type), n, std::string("expected ") + type);
        seen.insert(n);
        return n;
    }
    Node* raw(Node* n, size_t i) const {
        expect(i < n->get_input_size(), n, "input " + std::to_string(i) + " is missing");
        return n->get_input_node_ptr(i);
    }
    Node* in(Node* n, size_t i, const char* type) { return need(raw(n, i), type); }
    // a small constant (through Converts), and one number
    std::vector<double> values(Node* n, size_t i) {
        Node* c = raw(n, i);
        while (is(c, "Convert"))
            c = in(need(c, "Convert"), 0, raw(c, 0)->get_type_name());
        need(c, "Constant");
        expect(ov::shape_size(c->get_output_shape(0)) <= 4096, c, "a small constant was expected");
        return ov::as_type<const Constant>(c)->cast_vector<double>();
    }
    double scalar(Node* n, size_t i) {
        const auto v = values(n, i);
        expect(v.size() == 1, n, "input " + std::to_string(i) + " is not one number");
        return v[0];
    }
    void is_scalar(Node* n, size_t i, double want) {
        const double v = scalar(n, i);
        expect(v == want, n, "input " + std::to_string(i) + " is " + std::to_string(v) + ", expected " +
                                 std::to_string(want));
    }
    // constant `v` is axis `axis` of a rank-`rank` tensor
    void is_axis(Node* n, double v, int64_t axis, int64_t rank) const {
        expect(int64_t(v) == axis || int64_t(v) == axis - rank, n, "works on axis " + std::to_string(v));
    }
    int64_t rank(const Node* n) const {
        const auto& ps = n->get_output_partial_shape(0);
        expect(ps.rank().is_static(), n, "has a dynamic rank");
        return ps.rank().get_length();
    }
    // Shapes may be computed (batch and sequence lengths): the ops of such a subgraph, which only decide sizes
    void shape(Node* n) {
        if (seen.count(n))
            return;
        static const std::unordered_set<std::string> kShapeOps = {
            "Constant", "ShapeOf", "Gather", "Concat", "Unsqueeze", "Squeeze", "Reshape", "Convert", "Add", "Multiply",
            "Split", "ReduceProd", "Range"};
        expect(kShapeOps.count(n->get_type_name()) && n->get_output_element_type(0).is_integral_number(), n,
               "unexpected op in a shape computation");
        seen.insert(n);
        if (!is(n, "ShapeOf"))
            for (Node* p : producers(n))
                shape(p);
    }
    void param(Node* n, const char* name) {
        need(n, "Parameter");
        expect(n->output(0).get_names().count(name) != 0, n, std::string("expected the input ") + name);
    }
    // Reshape to `want`: 0 stands for the batch or sequence length (copied, or inferred in one place)
    Node* reshape(Node* n, const std::vector<int64_t>& want) {
        need(n, "Reshape");
        const auto c = values(n, 1);
        bool ok = c.size() == want.size();
        int inferred = 0;
        for (size_t i = 0; ok && i < want.size(); ++i) {
            inferred += c[i] == -1;
            ok = int64_t(c[i]) == want[i] || c[i] == -1;
        }
        expect(ok && inferred <= 1, n, "unexpected target shape");
        const auto& ps = n->get_output_partial_shape(0);
        for (size_t i = 0; i < want.size(); ++i)
            expect(want[i] == 0 || (ps[i].is_static() && ps[i].get_length() == want[i]), n, "unexpected output shape");
        return raw(n, 0);
    }
    Node* transpose(Node* n, const std::vector<double>& order) {
        need(n, "Transpose");
        expect(values(n, 1) == order, n, "unexpected axis order");
        return raw(n, 0);
    }
    Node* concat(Node* n, int64_t axis) {
        need(n, "Concat");
        expect(n->get_input_size() == 2, n, "expected two inputs");
        is_axis(n, double(ov::as_type<const ov::op::v0::Concat>(n)->get_axis()), axis, rank(n));
        return n;
    }
    Node* gather(Node* n, int64_t axis) {  // whole slices along a constant axis
        need(n, "Gather");
        is_axis(n, scalar(n, 2), axis, rank(raw(n, 0)));
        return raw(n, 0);
    }
    const Constant* weight(Node* n, const std::string& name, ov::element::Type type, const ov::Shape& sh) {
        need(n, "Constant");
        expect(n->get_friendly_name() == name, n, "expected the weight " + name);
        expect(n->get_output_element_type(0) == type && n->get_output_shape(0) == sh, n,
               "expected " + type.get_type_name() + " " + sh.to_string());
        return ov::as_type<const Constant>(n);
    }
    const ov::Shape& shape_of(const std::string& name, size_t dims) const {
        auto it = by_name.find(name);
        if (it == by_name.end() || it->second->get_shape().size() != dims)
            fail("Muse Glimmer: no weight " + name + " with " + std::to_string(dims) + " dimensions");
        return it->second->get_shape();
    }
    // the mean over the last axis
    Node* last_mean(Node* n, bool keep) {
        need(n, "ReduceMean");
        const int64_t r = rank(raw(n, 0));
        is_axis(n, scalar(n, 1), r - 1, r);
        expect((rank(n) == r) == keep, n, "keep_dims differs");
        return raw(n, 0);
    }
    // x * (mean(x^2) + eps)^-0.5 over the last axis; returns x. *eps: read when 0, else the value it must have.
    Node* rms(Node* n, double& eps) {
        need(n, "Multiply");
        Node *x = raw(n, 0), *r = raw(n, 1), *add = nullptr;
        if (is(r, "Divide")) {
            need(r, "Divide");
            is_scalar(r, 0, 1);
            add = in(in(r, 1, "Sqrt"), 0, "Add");
        } else {
            need(r, "Power");
            is_scalar(r, 1, -0.5);
            add = in(r, 0, "Add");
        }
        const double e = scalar(add, 1);
        expect(e > 0 && (eps == 0 || eps == e), add, "RMSNorm epsilon " + std::to_string(e) + " differs");
        eps = e;
        Node* sq = last_mean(raw(add, 0), true);
        if (is(sq, "Power"))
            is_scalar(need(sq, "Power"), 1, 2);
        else
            expect(raw(need(sq, "Multiply"), 1) == x, sq, "not x * x");
        expect(raw(sq, 0) == x, sq, "the RMSNorm's mean square is of another tensor");
        return x;
    }
    Node* norm(Node* n, const std::string& name, double& eps, std::vector<float>& w) {
        need(n, "Multiply");
        w = weight(raw(n, 1), name, ov::element::f32, {1, 1, size_t(L.hp.hidden)})->cast_vector<float>();
        return rms(raw(n, 0), eps);
    }
    // y = x W^T with W = q * scale, plus mean(x over each group) t^T; returns x
    Node* linear(Node* n, const std::string& module, int64_t rows, int64_t cols, Linear& l) {
        need(n, "Add");
        Node *mm = in(n, 0, "MatMul"), *om = in(n, 1, "MatMul");
        for (Node* m : {mm, om}) {
            auto op = ov::as_type<const ov::op::v0::MatMul>(m);
            expect(op && !op->get_transpose_a() && op->get_transpose_b(), m, "is not x * W^T");
        }
        const ov::Shape ws = shape_of(module + ".weight_i4", 3);
        const size_t G = ws[1], gs = ws[2];
        expect(int64_t(ws[0]) == rows && int64_t(G * gs) == cols && gs && gs % 32 == 0, mm,
               module + " is " + ws.to_string() + ", expected " + std::to_string(rows) + " rows of " +
                   std::to_string(cols) + " columns in groups of a multiple of 32");
        Node* x = raw(mm, 0);
        Node* dec = in(mm, 1, "Convert");
        Node* mul = need(reshape(raw(dec, 0), {rows, cols}), "Multiply");
        l.module = module;
        l.w = static_cast<const int8_t*>(weight(raw(in(mul, 0, "Convert"), 0), module + ".weight_i4", ov::element::i4,
                                                ws)->get_data_ptr());
        l.scale = weight(raw(mul, 1), module + ".weight_scale", ov::element::f16, {ws[0], G, 1})->get_data_ptr();
        l.scale_type = ov::element::Type_t::f16;
        Node* t = in(om, 1, "Convert");
        l.off = weight(raw(t, 0), module + ".weight_offset_term", ov::element::f16, {ws[0], G})->get_data_ptr();
        l.off_type = ov::element::Type_t::f16;
        l.off_mul = 1.0f / float(gs);  // t * mean(x) = (t / gs) * sum(x)
        for (Node* c : {dec, raw(mul, 0), t})
            expect(c->get_output_element_type(0).is_real(), c, "converts to an integer type");
        Node* mean_of = reshape(last_mean(raw(om, 0), false), {0, 0, int64_t(G), int64_t(gs)});
        expect(mean_of == x, om, module + ": the offset term reads another tensor than the weight");
        l.rows = uint32_t(rows), l.cols = uint32_t(cols), l.group = uint32_t(gs);
        return x;
    }
    // [1, 1, n * head_dim] -> [1, n, T, head_dim]
    Node* heads(Node* n, int64_t count) { return reshape(transpose(n, {0, 2, 1, 3}), {0, 0, count, L.hp.head_dim}); }

    // Cos or Sin of cat(freqs, freqs), freqs = position_ids x inv_freq
    void angle(Node* n) {
        Node* cat = concat(raw(n, 0), 2);
        expect(raw(cat, 0) == raw(cat, 1), cat, "the rotary angles are not cat(freqs, freqs)");
        Node* mm = need(transpose(raw(cat, 0), {0, 2, 1}), "MatMul");
        auto op = ov::as_type<const ov::op::v0::MatMul>(mm);
        expect(op && !op->get_transpose_a() && !op->get_transpose_b(), mm, "unexpected transpose");
        Node* bc = in(mm, 0, "Broadcast");
        const auto v = values(bc, 0);
        expect(int64_t(v.size()) == L.hp.head_dim / 2 && rank(bc) == 3 && v.back() > 0, bc,
               "inv_freq does not have head_dim / 2 values");
        shape(raw(bc, 1));
        L.inv_freq.assign(v.begin(), v.end());
        L.hp.rope_theta = std::pow(v.back(), -double(L.hp.head_dim) / (2.0 * double(v.size() - 1)));
        Node* us = in(in(mm, 1, "Convert"), 0, "Unsqueeze");
        is_axis(us, scalar(us, 1), 1, 3);
        param(raw(us, 0), "position_ids");
    }
    // q or k: x * cos + cat(-x[half:], x[:half]) * sin; returns x
    Node* rotary(Node* n) {
        need(n, "Add");
        Node *c = in(n, 0, "Multiply"), *s = in(n, 1, "Multiply"), *x = raw(c, 0);
        const Node** want[] = {&cos, &sin};
        Node* angles[2];
        for (int i = 0; i < 2; ++i) {
            Node* us = in(i ? s : c, 1, "Unsqueeze");
            is_axis(us, scalar(us, 1), 1, 4);
            Node* f = in(us, 0, i ? "Sin" : "Cos");
            if (!*want[i])
                angle(f), *want[i] = f;
            expect(*want[i] == f, f, "a second rotary table");
            angles[i] = raw(f, 0);
        }
        expect(angles[0] == angles[1], angles[1], "cos and sin take different angles");
        Node* cat = concat(raw(s, 0), 3);
        Node* neg = in(cat, 0, "Multiply");
        is_scalar(neg, 1, -1);
        const double half = double(L.hp.head_dim / 2);
        for (int i = 0; i < 2; ++i) {
            Node* sl = i ? in(cat, 1, "Slice") : in(neg, 0, "Slice");
            expect(raw(sl, 0) == x, sl, "rotate_half reads another tensor");
            const double stop = scalar(sl, 2);
            expect(scalar(sl, 1) == (i ? 0 : half) && (i ? stop == half : stop >= 2 * half) && scalar(sl, 3) == 1, sl,
                   "is not rotate_half's slice");
            expect(sl->get_input_size() == 5, sl, "has no axis");
            is_axis(sl, scalar(sl, 4), 3, 4);
        }
        return x;
    }
    // [1, n_head, S, head_dim] <- the KV cache (past, then the new keys or values), repeated per query head. Returns the
    // new ones.
    Node* cached(Node* n, int64_t layer, const std::string& kind) {
        const int64_t rep = L.hp.n_head / L.hp.n_kv;
        Node* bc = need(reshape(n, {0, L.hp.n_head, 0, L.hp.head_dim}), "Broadcast");
        const auto& ps = bc->get_output_partial_shape(0);
        expect(ps.rank().is_static() && ps.size() == 5 && ps[1] == L.hp.n_kv && ps[2] == rep && ps[4] == L.hp.head_dim,
               bc, "does not repeat each KV head " + std::to_string(rep) + " times");
        shape(raw(bc, 1));
        Node* us = in(bc, 0, "Unsqueeze");
        is_axis(us, scalar(us, 1), 2, 5);
        Node* cat = concat(raw(us, 0), 2);
        Node* past = raw(cat, 0);
        Node* rv = need(gather(past, 0), "ReadValue");
        param(raw(past, 1), "beam_idx");
        const std::string id = "past_key_values." + std::to_string(layer) + "." + kind + "present." +
                               std::to_string(layer) + "." + kind;
        auto op = ov::as_type<const ov::op::util::ReadValueBase>(rv);
        expect(op && op->get_variable_id() == id, rv, "expected the state " + id);
        const auto info = op->get_variable()->get_info();  // get_state / set_state copy the declared shape
        expect(info.data_type == ov::element::f32 && info.data_shape == ov::PartialShape{-1, L.hp.n_kv, -1, L.hp.head_dim},
               rv, "the state is declared " + info.data_shape.to_string());
        Node* init = in(rv, 0, "Broadcast");  // an empty cache: the value does not matter
        const auto& is0 = init->get_output_partial_shape(0);
        expect(is0.rank().is_static() && is0.size() == 4 && is0[1] == L.hp.n_kv && is0[2] == 0 &&
                   is0[3] == L.hp.head_dim, init, "the cache does not start empty");
        scalar(init, 0);
        shape(raw(init, 1));
        auto a = assigns.find(id);
        expect(a != assigns.end() && raw(need(a->second, "Assign"), 0) == cat, rv, "the state is not written back");
        pasts.insert(past);
        return raw(cat, 1);
    }

    // masks: the cached length, the length of this call
    void past_len(Node* n) {
        Node* so = need(gather(n, 0), "ShapeOf");
        is_scalar(n, 1, 2);
        mask_pasts.push_back(raw(so, 0));
    }
    void call_len(Node* n) {
        Node* so = need(gather(n, 0), "ShapeOf");
        is_scalar(n, 1, 1);
        const auto& ps = raw(so, 0)->get_output_partial_shape(0);
        expect(ps.rank().is_static() && ps.size() == 3 && ps[2] == L.hp.hidden, so, "is not the hidden states' length");
    }
    Node* unsqueezed(Node* n, size_t seq_axis) {
        const auto& ps = n->get_output_partial_shape(0);
        expect(ps.rank().is_static() && ps.size() == 4, n, "a mask position is not 4-dimensional");
        for (size_t i = 0; i < 4; ++i)
            expect((i == seq_axis) == ps[i].is_dynamic() && (i == seq_axis || ps[i] == 1), n,
                   "unexpected mask position shape");
        while (is(n, "Unsqueeze")) {
            values(need(n, "Unsqueeze"), 1);
            n = raw(n, 0);
        }
        return n;
    }
    void key_positions(Node* n) {  // 0 .. cached + call - 1, along the last axis
        Node* r = need(unsqueezed(n, 3), "Range");
        is_scalar(r, 0, 0);
        is_scalar(r, 2, 1);
        Node* total = in(r, 1, "Add");
        past_len(raw(total, 0));
        call_len(raw(total, 1));
    }
    void query_positions(Node* n) {  // cached .. cached + call - 1, along axis 2
        Node* add = need(unsqueezed(n, 2), "Add");
        Node* r = in(add, 0, "Range");
        is_scalar(r, 0, 0);
        is_scalar(r, 2, 1);
        call_len(raw(r, 1));
        past_len(raw(add, 1));
    }
    Node* and_true(Node* n) {  // true & x; returns x
        need(n, "BitwiseAnd");
        is_scalar(n, 0, 1);
        return raw(n, 1);
    }
    // 0 where the key may be read, else a huge negative number: key <= pos, [key > pos - window,] attention_mask (all
    // ones, which the plugin requires: every value gathered from it is true). Returns the window (0: none).
    uint32_t mask(Node* n) {
        if (auto it = masks.find(n); it != masks.end())
            return it->second;
        need(n, "Select");
        is_scalar(n, 1, 0);
        // -65504 or lower: with |score| <= |q||k| * scale = q's norm weight * sqrt(head_dim), a masked key weighs 0 in f32
        expect(scalar(n, 2) <= -65504, n, "masked keys are not minus infinity");
        Node* bc = in(n, 0, "Broadcast");
        shape(raw(bc, 1));
        Node* both = in(bc, 0, "BitwiseAnd");
        for (Node* a = raw(both, 1);;) {
            if (is(a, "Convert")) {
                param(raw(need(a, "Convert"), 0), "attention_mask");
                expect(a->get_output_element_type(0) == ov::element::boolean, a, "is not a boolean mask");
                break;
            }
            expect(is(a, "Reshape") || is(a, "Gather"), a, "unexpected op on the attention mask");
            seen.insert(a);
            for (size_t i = 1; i < a->get_input_size(); ++i)
                shape(raw(a, i));
            a = raw(a, 0);
        }
        Node* c = and_true(raw(both, 0));
        uint32_t window = 0;
        if (is(c, "BitwiseAnd")) {
            Node* gt = need(and_true(in(c, 0, "BitwiseAnd")), "Greater");
            key_positions(raw(gt, 0));
            Node* sub = in(gt, 1, "Add");
            query_positions(raw(sub, 0));
            const double w = -scalar(sub, 1);
            expect(w >= kMinWindow && w <= 1 << 30, sub, "sliding window " + std::to_string(w) + ", at least " +
                                                             std::to_string(kMinWindow) + " is supported");
            window = uint32_t(w);
            need(c, "BitwiseAnd");
            c = raw(c, 1);
        }
        need(c, "LessEqual");
        key_positions(raw(c, 0));
        query_positions(raw(c, 1));
        return masks[n] = window;
    }

    // one decoder layer, from its output back to its input (returned)
    Node* layer(int64_t i, Node* out) {
        HParams& hp = L.hp;
        Layer& ly = L.layers[size_t(i)];
        const std::string p = kMusePrefix + ("layers." + std::to_string(i) + ".");
        const int64_t q_rows = hp.n_head * hp.head_dim, kv_rows = hp.n_kv * hp.head_dim;
        at = "layer " + std::to_string(i);
        // x2 = x1 + post_norm(down(swish(gate(n)) * up(n))), n = norm(x1)
        need(out, "Add");
        Node* x1 = raw(out, 0);
        Node* h = linear(norm(raw(out, 1), p + "post_feedforward_layernorm.scale", hp.post_eps, ly.post_ffn_norm),
                         p + "mlp.down_proj", hp.hidden, hp.ffn, ly.down);
        need(h, "Multiply");
        Node* sw = in(h, 0, "Swish");
        expect(sw->get_input_size() == 1, sw, "has a beta");
        Node* n = linear(raw(sw, 0), p + "mlp.gate_proj", hp.ffn, hp.hidden, ly.gate);
        expect(linear(raw(h, 1), p + "mlp.up_proj", hp.ffn, hp.hidden, ly.up) == n, h, "gate and up read two tensors");
        expect(norm(n, p + "pre_feedforward_layernorm.scale", hp.rms_eps, ly.ffn_norm) == x1, n,
               "the MLP does not read the attention residual sum");
        // x1 = x0 + post_norm(o(attention * sigmoid(gate(n)))), n = norm(x0)
        need(x1, "Add");
        Node* x0 = raw(x1, 0);
        Node* g = linear(norm(raw(x1, 1), p + "post_attention_layernorm.scale", hp.post_eps, ly.post_attn_norm),
                         p + "self_attn.o_proj", hp.hidden, q_rows, ly.o);
        need(g, "Multiply");
        n = linear(raw(in(g, 1, "Sigmoid"), 0), p + "self_attn.gate_proj", q_rows, hp.hidden, ly.q_gate);
        expect(norm(n, p + "input_layernorm.scale", hp.rms_eps, ly.attn_norm) == x0, n,
               "the attention does not read the residual stream");
        Node* att = need(transpose(reshape(raw(g, 0), {0, 0, q_rows}), {0, 2, 1, 3}), "ScaledDotProductAttention");
        auto sdpa = ov::as_type<const ov::op::v13::ScaledDotProductAttention>(att);
        expect(sdpa && !sdpa->get_causal() && att->get_input_size() == 5, att, "expected a mask and a scale");
        const float scale = float(scalar(att, 4));
        expect(scale > 0 && (L.attn_scale == 0 || L.attn_scale == scale), att, "attention scales differ");
        L.attn_scale = scale;
        ly.mixer = Mixer::GatedAttention;
        ly.window = mask(raw(att, 3));
        ly.rope = is(raw(att, 0), "Add");
        // q = rope(rms(q_proj(n)) * s), k = rope(rms(k_proj(n))): weightless norms, so s is q's norm weight
        Node* q = need(ly.rope ? rotary(raw(att, 0)) : raw(att, 0), "Multiply");
        ly.q_norm.assign(size_t(hp.head_dim), float(scalar(q, 1)));
        ly.k_norm.assign(size_t(hp.head_dim), 1.0f);
        Node* k = cached(raw(att, 1), i, "key");
        Node* v = cached(raw(att, 2), i, "value");
        expect(is(k, "Add") == ly.rope, k, "only one of q and k is rotated");
        q = heads(rms(raw(q, 0), hp.rms_eps), hp.n_head);
        k = heads(rms(ly.rope ? rotary(k) : k, hp.rms_eps), hp.n_kv);
        v = heads(v, hp.n_kv);
        expect(linear(q, p + "self_attn.q_proj", q_rows, hp.hidden, ly.q) == n &&
                   linear(k, p + "self_attn.k_proj", kv_rows, hp.hidden, ly.k) == n &&
                   linear(v, p + "self_attn.v_proj", kv_rows, hp.hidden, ly.v) == n,
               att, "q, k, v and the gate read different tensors");
        return x0;
    }

    // rms((code + offset) * scale), codes two per byte (low nibble first)
    void embedding(Node* n) {
        at = "embedding";
        const int64_t H = L.hp.hidden, V = L.hp.vocab;
        const std::string name = std::string(kMusePrefix) + "embed_tokens.weight_";
        n = rms(n, L.hp.embed_eps);
        L.embed_norm.assign(size_t(H), 1.0f);
        const ov::Shape ss = shape_of(name + "scale", 2);
        const int64_t G = int64_t(ss[1]);
        expect(G > 0 && H % G == 0 && H / G % 32 == 0, n, "hidden is not split into groups of a multiple of 32");
        Node* mul = need(reshape(n, {0, 0, H}), "Multiply");
        Node* add = in(mul, 0, "Add");
        Node* ids = nullptr;
        auto row = [&](Node* g, const std::string& suffix, ov::element::Type t, int64_t cols) {
            Node* table = gather(g, 0);
            Node* i = in(g, 1, "Convert");
            expect(!ids || ids == i, g, "reads other token ids");
            ids = i;
            return weight(table, name + suffix, t, {size_t(V), size_t(cols)})->get_data_ptr();
        };
        Node *us_s = in(mul, 1, "Unsqueeze"), *us_o = in(add, 1, "Unsqueeze");
        Linear& e = L.embed;
        e.scale = row(raw(us_s, 0), "scale", ov::element::f32, G);
        e.off = row(raw(us_o, 0), "offset", ov::element::f32, G);
        Node* cat = concat(reshape(raw(add, 0), {0, 0, G, H / G}), 3);
        Node *us_lo = in(cat, 0, "Unsqueeze"), *us_hi = in(cat, 1, "Unsqueeze");
        for (Node* u : {us_s, us_o, us_lo, us_hi})
            is_axis(u, scalar(u, 1), 3, 4);
        Node* hi = in(us_hi, 0, "Floor");  // byte / 16
        Node* lo = in(us_lo, 0, "Subtract");  // byte - hi * 16
        Node *div = in(hi, 0, "Multiply"), *sub = in(lo, 1, "Multiply");
        is_scalar(div, 1, 1.0 / 16);
        is_scalar(sub, 1, 16);
        Node* code = in(div, 0, "Convert");
        expect(raw(lo, 0) == code && raw(sub, 0) == hi && code->get_output_element_type(0) == ov::element::f32, lo,
               "is not the low nibble");
        e.w = static_cast<const int8_t*>(row(raw(code, 0), "packed", ov::element::u8, H / 2));
        param(raw(ids, 0), "input_ids");
        e.module = std::string(kMusePrefix) + "embed_tokens";
        e.scale_type = e.off_type = ov::element::Type_t::f32;
        e.rows = uint32_t(V), e.cols = uint32_t(H), e.group = uint32_t(H / G);
    }

    void run() {
        const auto ops = model.get_ordered_ops();
        HParams& hp = L.hp;
        L.n_graph_ops = ops.size();
        L.n_variables = model.get_variables().size();
        Node* att = nullptr;
        for (const auto& op : ops) {
            if (auto c = ov::as_type<const Constant>(op.get()))
                by_name[op->get_friendly_name()] = c;
            if (is(op.get(), "ScaledDotProductAttention")) {
                ++hp.layers;
                att = op.get();
            }
            if (auto a = ov::as_type<const ov::op::util::AssignBase>(op.get()))
                assigns[a->get_variable_id()] = op.get();
        }
        if (!att || model.get_results().size() != 1)
            fail("Muse Glimmer: expected attention layers and one output (logits)");
        // sizes, from the weights' shapes and the attention's query and cache
        const std::string p0 = std::string(kMusePrefix) + "layers.0.";
        const ov::Shape head = shape_of("lm_head.weight_i4", 3);
        hp.vocab = int64_t(head[0]), hp.hidden = int64_t(head[1] * head[2]);
        hp.ffn = int64_t(shape_of(p0 + "mlp.gate_proj.weight_i4", 3)[0]);
        const auto& qs = att->get_input_partial_shape(0);
        if (!(qs.rank().is_static() && qs.size() == 4 && qs[1].is_static() && qs[3].is_static()))
            fail("Muse Glimmer: the attention's query is " + qs.to_string());
        hp.n_head = qs[1].get_length(), hp.head_dim = hp.rot_dim = qs[3].get_length();
        const int64_t k_rows = int64_t(shape_of(p0 + "self_attn.k_proj.weight_i4", 3)[0]);
        // kernel limits (shaders/*.comp), and nothing below divides by 0
        if (!hp.vocab || !hp.hidden || !hp.ffn || hp.hidden % 16 || hp.ffn % 16 || hp.head_dim < 2 ||
            hp.head_dim % 2 || hp.head_dim > 256 || 256 % (hp.head_dim / 2) || !k_rows || k_rows % hp.head_dim ||
            !hp.n_head || hp.n_head % (k_rows / hp.head_dim))
            fail("Muse Glimmer: unsupported sizes: hidden " + std::to_string(hp.hidden) + ", ffn " +
                 std::to_string(hp.ffn) + ", head_dim " + std::to_string(hp.head_dim) + ", " +
                 std::to_string(hp.n_head) + " heads, " + std::to_string(k_rows) + " key rows");
        hp.n_kv = k_rows / hp.head_dim;

        // logits = cap * tanh(m * lm_head(norm(x)) / cap)
        Node* n = need(need(model.get_results()[0].get(), "Result")->get_input_node_ptr(0), "Multiply");
        const double cap = scalar(n, 1);
        Node* div = in(in(n, 0, "Tanh"), 0, "Divide");
        expect(cap > 0, n, "the softcap is not positive");
        is_scalar(div, 1, cap);
        L.logit_cap = float(cap);
        Node* mul = in(div, 0, "Multiply");
        const float m = float(scalar(mul, 1));
        n = linear(raw(mul, 0), "lm_head", hp.vocab, hp.hidden, L.lm_head);
        if (is(n, "Slice")) {  // the last position only, for the weight and its offset term both
            need(n, "Slice");
            const double stop = scalar(n, 2), step = scalar(n, 3);
            expect(n->get_input_size() == 5 && scalar(n, 1) == -1 &&
                       ((step == 1 && stop >= 2147483647.0) || (step == -1 && stop == -2)),
                   n, "does not take the last position");
            is_axis(n, scalar(n, 4), 1, 3);
            L.last_only = true;
            n = raw(n, 0);
        }
        n = norm(n, std::string(kMusePrefix) + "norm.weight", hp.rms_eps, L.final_norm);
        for (float& w : L.final_norm)  // the lm_head is linear: its output multiplier goes in here
            w *= m;
        L.tied = false;

        L.layers.resize(size_t(hp.layers));
        for (int64_t i = hp.layers; i-- > 0;)
            n = layer(i, n);
        embedding(n);
        at = "masks";
        for (const Node* p : mask_pasts)
            expect(pasts.count(p) != 0, p, "a mask takes the cached length from something else than the KV cache");
        at = "leftovers";
        for (const auto& op : ops)
            expect(seen.count(op.get()) != 0, op.get(), "an op outside the known structure");
        if (L.n_variables != size_t(2 * hp.layers) || assigns.size() != L.n_variables)
            fail("Muse Glimmer: " + std::to_string(L.n_variables) + " state variables for " +
                 std::to_string(hp.layers) + " layers");
        // a model without any rotated layer has no table; the engine then never reads it
        if (L.inv_freq.empty())
            L.inv_freq.assign(size_t(hp.head_dim / 2), 0.0f);

        size_t n_rope = 0, n_window = 0;
        uint32_t window = 0;
        for (const Layer& l : L.layers) {
            n_rope += l.rope;
            n_window += l.window != 0;
            window = std::max(window, l.window);
        }
        std::ostringstream s;
        s << "Muse Glimmer: hidden=" << hp.hidden << " layers=" << hp.layers << " heads=" << hp.n_head << "/" << hp.n_kv
          << " head_dim=" << hp.head_dim << " ffn=" << hp.ffn << " vocab=" << hp.vocab << " rms_eps=" << hp.rms_eps
          << " post_eps=" << hp.post_eps << " embed_eps=" << hp.embed_eps << " q_scale=" << L.layers[0].q_norm[0]
          << " rope_theta=" << hp.rope_theta << " (" << n_rope << " layers) window=" << window << " (" << n_window
          << " layers) attn_scale=" << L.attn_scale << " output_multiplier=" << m << " softcap=" << L.logit_cap
          << "; matched " << L.n_graph_ops << " graph ops -> " << 8 * hp.layers + 1 << " linears and the embedding (int4 group "
          << L.lm_head.group << " with fractional offsets), " << L.n_variables << " KV variables";
        L.summary = s.str();
    }
};

bool is_muse(const ov::Model& model) {
    for (const auto& op : model.get_ops())
        if (op->get_friendly_name() == std::string(kMusePrefix) + "embed_tokens.weight_packed")
            return true;
    return false;
}

Lowered lower_muse(const ov::Model& model) {
    Lowered L;
    MuseMatcher(model, L).run();
    return L;
}

}  // namespace

void Linear::for_rows(uint32_t begin, uint32_t count,
                      const std::function<void(uint32_t, uint32_t, uint32_t)>& fn) const {
    if (uint64_t(begin) + count > rows)
        OPENVINO_THROW("VULKAN: rows ", begin, "+", count, " of ", module, " (", rows, " rows)");
    if (runs.empty()) {
        if (count)
            fn(begin, begin, count);
        return;
    }
    uint32_t row = 0;  // this weight's first row of the run
    for (const Run& r : runs) {
        const uint32_t lo = std::max(row, begin), hi = std::min(row + r.n, begin + count);
        if (lo < hi)
            fn(r.src + (lo - row), lo, hi - lo);
        row += r.n;
    }
}

// `count` f16 / bf16 / f32 values from index `first` on, widened exactly
static void widen(const std::string& module, const void* src, ov::element::Type_t type, uint64_t first, uint64_t count,
                  float* dst) {
    switch (type) {
    case ov::element::Type_t::f16: {
        const auto* p = static_cast<const uint16_t*>(src) + first;
        for (uint64_t i = 0; i < count; ++i)
            dst[i] = f16::to_f32(p[i]);
        break;
    }
    case ov::element::Type_t::bf16: {
        const auto* p = static_cast<const uint16_t*>(src) + first;
        for (uint64_t i = 0; i < count; ++i) {
            const uint32_t bits = uint32_t(p[i]) << 16;
            std::memcpy(dst + i, &bits, 4);
        }
        break;
    }
    case ov::element::Type_t::f32:
        std::memcpy(dst, static_cast<const float*>(src) + first, count * 4);
        break;
    default:
        OPENVINO_THROW("VULKAN: ", module, ": unsupported scale type");
    }
}

void Linear::read_scales(uint64_t first, uint64_t count, float* dst) const {
    widen(module, scale, scale_type, first, count, dst);
}

void Linear::read_offsets(uint64_t first, uint64_t count, float* dst) const {
    if (!off)
        OPENVINO_THROW("VULKAN: ", module, " has no fractional offsets");
    widen(module, off, off_type, first, count, dst);
    for (uint64_t i = 0; i < count; ++i)
        dst[i] *= off_mul;
}

void Linear::read_zero_points(uint64_t first, uint64_t count, uint8_t* dst) const {
    if (!zp)
        OPENVINO_THROW("VULKAN: ", module, " has no zero points");
    if (!group) {  // u8
        std::memcpy(dst, zp + first, count);
        return;
    }
    for (uint64_t i = 0; i < count; ++i) {  // u4: element 2b in the low nibble of byte b, as the weights
        const uint64_t e = first + i;
        dst[i] = uint8_t((zp[e / 2] >> ((e & 1) * 4)) & 0xf);
    }
}

Lowered lower(const ov::Model& model) {
    if (is_inkling(model)) {
        // lower_inkling refuses anything else with "cannot lower"; the engine records the plan (Engine::build_ink)
        auto plan = std::make_shared<InklingPlan>(lower_inkling(model));
        Lowered L;
        L.hp.hidden = plan->hidden;
        L.hp.layers = plan->n_layers;
        L.hp.vocab = plan->vocab;
        L.embed_rows = plan->embed_rows;
        L.last_only = plan->last_only;
        // the conv states summarise every cached token (no rewind, a trim must set them all, reset zeroes them) and
        // the log scaling reads position_ids: the hybrid models' state and position rules
        L.hybrid = true;
        L.positions_from_ids = true;
        for (const InkState& st : plan->states) {
            StateVar sv;
            sv.id = st.id;
            sv.layer = st.slot;
            switch (st.kind) {
            case InkStateKind::Key: sv.kind = StateVar::Kind::Key; break;
            case InkStateKind::Value: sv.kind = StateVar::Kind::Value; break;
            default: sv.kind = StateVar::Kind::Conv, sv.sub = int(st.kind) - int(InkStateKind::ConvK); break;
            }
            L.states.push_back(sv);
        }
        L.n_graph_ops = plan->n_graph_ops;
        L.n_variables = plan->n_variables;
        L.summary = plan->summary;
        L.ink = std::move(plan);
        return L;
    }
    if (is_muse(model))
        return lower_muse(model);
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
    //    or the same asymmetric: u8 / u4 values + a zero point of the scale's shape, u8 / u4 as the weight
    //    (--weight-format int8, int4 --group-size gs, without --sym; int8_asym backup), decided per module
    std::map<std::string, Linear> lin;                       // module -> weight
    std::unordered_map<const Node*, std::string> module_of;  // weight constant (and zero-point Subtract) -> module
    std::unordered_set<const Node*> zp_subtracts;            // the asymmetric weights' decompression Subtracts
    for (const auto& [name, c] : by_name) {
        const size_t sl = std::strlen(kSuffix);
        if (name.size() <= sl || name.compare(name.size() - sl, sl, kSuffix) != 0)
            continue;
        const std::string module = name.substr(0, name.size() - sl);
        const auto et = c->get_element_type();
        const bool int8 = et == ov::element::i8 || et == ov::element::u8;
        const bool asym = et == ov::element::u8 || et == ov::element::u4;
        if (!int8 && et != ov::element::i4 && et != ov::element::u4)
            fail(module + ": weight is " + et.get_type_name() +
                 ", only int8 per-row and int4 per-group weights are supported (i8 / i4 symmetric, u8 / u4 with zero "
                 "points: export with --weight-format int8 or int4 --group-size N, with or without --sym)");
        auto s = by_name.find(name + "/scale");
        if (s == by_name.end())
            fail(module + ": no '/scale' constant");
        auto z = by_name.find(name + "/zero_point");
        if (asym && z == by_name.end())
            fail(module + ": " + et.get_type_name() + " weight without a '/zero_point' constant");
        if (!asym && z != by_name.end())
            fail(module + ": signed (" + et.get_type_name() + ") weight with a zero point; zero points are supported "
                 "only with u8 / u4 weights");
        const auto ws = c->get_shape(), ss = s->second->get_shape();
        Linear l;
        l.module = module;
        l.w = static_cast<const int8_t*>(c->get_data_ptr());  // i4/u4: two per byte, as OpenVINO stores them
        if (int8) {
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
        if (l.rows == 0 || l.cols == 0 || (!int8 && l.group == 0))
            fail(module + ": weight " + ws.to_string() + " has an empty dimension");
        if (asym) {
            // one zero point per scale, of the weight's own type (u8 per row, u4 per group packed like the weight)
            const Constant* zc = z->second;
            if (zc->get_element_type() != et || zc->get_shape() != ss)
                fail(module + ": zero point " + zc->get_element_type().get_type_name() + " " +
                     zc->get_shape().to_string() + " for a " + et.get_type_name() + " weight " + ws.to_string() +
                     " with scale " + ss.to_string() + " (expected one " + et.get_type_name() + " per scale)");
            Node* sub = zero_point_subtract(const_cast<Constant*>(c), zc, s->second);
            if (!sub)
                fail(module + ": the zero point is not applied as (Convert(weight) - zero point) * scale");
            l.zp = static_cast<const uint8_t*>(zc->get_data_ptr());
            module_of[sub] = module;
            zp_subtracts.insert(sub);
        }
        // read on upload (f16/bf16 -> f32 is exact); int4: [out][groups]
        const auto st = s->second->get_element_type();
        if (st != ov::element::f16 && st != ov::element::bf16 && st != ov::element::f32)
            fail(module + ": scale is " + st.get_type_name() + ", expected f16, bf16 or f32");
        l.scale = s->second->get_data_ptr();
        l.scale_type = st;
        lin[module] = std::move(l);
        module_of[c] = module;
    }
    for (const auto& [m, l] : lin)
        if (m.find(".linear_attn.") != std::string::npos)
            return lower_hybrid(model, ops, type_count, lin, module_of, std::move(L));
    if (!lin.count("self.model.embed_tokens"))
        fail("no 'self.model.embed_tokens._openvino_orig_weight' int8 constant (expects an optimum-intel export with "
             "--weight-format int8|int4)");

    auto matmul_module = [&](Node* mm) { return matmul_module_of(mm, module_of); };
    auto search = [&](Node* start, const std::function<std::vector<Node*>(Node*)>& step, int depth) {
        return search_module(start, step, depth, module_of);
    };

    HParams& hp = L.hp;
    L.embed = lin.at("self.model.embed_tokens");
    hp.hidden = L.embed.cols;
    hp.vocab = L.embed.rows;

    // 2. RMSNorm weights: unnamed f32/f16 constants [..., n] multiplied into the stream, placed by tracing
    std::map<std::string, std::vector<float>> norms;  // "<layer>.attn" / ".ffn" / ".q" / ".k" / "final"
    int64_t head_dim = 0;
    for (const auto& op : ops) {
        // only vector-shaped values (checked before const_value widens an f16 constant to an f32 copy)
        if (op->get_output_size() != 1 || !(is(op.get(), "Constant") || is(op.get(), "Convert")))
            continue;
        const auto& ops0 = op->get_output_partial_shape(0);
        if (ops0.is_dynamic() || ov::shape_size(ops0.to_shape()) != (ops0.size() ? ops0.to_shape().back() : 1))
            continue;
        const auto cv = const_value(op.get());  // a Constant, or Convert(Constant f16) in fp16-compressed IRs
        const Constant* c = cv.get();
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
    hp.rot_dim = head_dim;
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
        auto c = const_value(b);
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
            auto c = const_value(op->get_input_node_ptr(4));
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
            "Split", "Sqrt", "Squeeze", "StridedSlice", "Subtract", "Swish", "Transpose", "Unsqueeze"};
        for (const auto& [t, n] : type_count)
            if (!kAllowed.count(t))
                fail("unsupported op type " + t + " (" + std::to_string(n) + "x) in the graph");
        // Subtract only as an asymmetric weight's zero point (step 1)
        for (const auto& op : ops)
            if (is(op.get(), "Subtract") && !zp_subtracts.count(op.get()))
                fail("a Subtract outside the weights' zero-point decompression (" + op->get_friendly_name() + ")");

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

    size_t n_int4 = 0, n_zp = 0;
    std::string group_sizes;
    for (const auto& [m, l] : lin)
        n_zp += l.zp != nullptr;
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
      << " int4 group " << group_sizes << ", " << 7 * hp.layers + 1 - n_int4 << " int8 per-row; " << n_zp
      << " with zero points), "
      << 4 * hp.layers + 1 << " norms, " << hp.layers << " SDPA, " << L.n_variables << " KV variables";
    L.summary = s.str();
    return L;
}


// ---------------------------------------------------------------- Inkling-2-Mini lowering
//
// The reference is HF transformers' modeling_inkling2_loop.py (5.24.0) and the exporter's --attention sdpa form
// (tools/inkling2_ov/export_ir.py). The graph is not matched op by op: every weight is found by name, the 48 SDPA ops
// anchor the layer visits, and short breadth-first searches from each anchor find the visit's own instances (the
// projections' MatMuls, the router, the experts, the residual softmaxes) and the scalar constants between them. Every
// state variable is tied to the visit whose instances read and write it. Op types outside the export's set, unknown
// weight names, and any scalar that differs from HF's value refuse the model.

namespace {

// The sizes whose every hyperparameter is known (HF config.json): the real model and the exporter's tiny test model
// (same structure, small dims, random weights). The graph must match one of them exactly.
struct InkSize {
    const char* name;
    int64_t hidden, layers, n_head, n_kv, head_dim, d_rel, conv_k, experts, top_k, moe_inter, gate_rank, vocab,
        embed_rows, window, rel_extent, log_floor, loop_start, loop_end, passes, block;
};
const InkSize kInkSizes[] = {
    {"Inkling-2-Mini", 2304, 24, 24, 8, 128, 16, 4, 128, 8, 1152, 64, 200058, 201024, 1024, 1024, 8192, 6, 18, 3, 6},
    {"Inkling tiny test model", 64, 24, 4, 2, 16, 4, 4, 8, 2, 32, 8, 200058, 201024, 6, 8, 4, 6, 18, 3, 6},
};
// HF values shared by every size (config.json; Inkling2LoopL2Clip; Inkling2LoopRMSNorm eps)
constexpr double kInkQkClip = 22.627416997969522, kInkRelClip = 8.0, kInkEps = 1e-6, kInkRouteScale = 8.0,
                 kInkGateCap = 4.0, kInkUpCap = 25.0, kInkLogitCap = 30.0, kInkLogAlpha = 0.1, kInkRouterEps = 1e-20;

// the op types of the --attention sdpa export (and GenAI's Slice before the lm_head)
const char* const kInkOps[] = {
    "Add",       "Assign",  "BitwiseAnd", "BitwiseOr", "Broadcast", "Clamp",     "Concat",          "Constant", "Convert",
    "CumSum",    "Divide",  "Equal",      "Floor",     "Gather",    "GatherElements",  "Greater",  "GreaterEqual",
    "GroupConvolution",     "GroupedMatMul",           "Less",      "Log",             "MatMul",   "Maximum",
    "Minimum",   "Multiply", "Parameter", "Power",     "Range",     "ReadValue",       "ReduceL2", "ReduceMean",
    "ReduceSum", "Reshape", "Result",     "ScaledDotProductAttention", "ScatterElementsUpdate", "Select", "ShapeOf",
    "Sigmoid",   "Slice",   "Softmax",    "Split",     "Sqrt",      "Squeeze",         "Subtract", "Tanh",
    "TopK",      "Transpose", "Unsqueeze"};

std::string fmt(double v) {
    std::ostringstream s;
    s.precision(10);
    s << v;
    return s.str();
}

bool same_value(double got, double want) {
    return want == 0 ? got == 0 : std::fabs(got - want) <= 1e-6 * std::fabs(want);
}

void ink_expect(const std::string& what, double got, double want) {
    if (std::isnan(got))
        fail(what + ": not a scalar constant where HF has " + fmt(want));
    if (!same_value(got, want))
        fail(what + " is " + fmt(got) + " in the graph, HF's value is " + fmt(want));
}

// the value of a one-element constant (a Constant, or a Convert of a real one); NaN otherwise
double scalar_of(const Node* n) {
    auto c = const_value(n);
    if (!c || ov::shape_size(c->get_shape()) != 1)
        return std::nan("");
    return c->cast_vector<double>()[0];
}

// The scalar operand of a two-input op and the other input: returns the scalar (NaN when neither is one).
double scalar_operand(Node* op, Node** other = nullptr, size_t* at = nullptr) {
    for (size_t i = 0; i < 2 && i < op->get_input_size(); ++i) {
        const double v = scalar_of(op->get_input_node_ptr(i));
        if (!std::isnan(v)) {
            if (other)
                *other = op->get_input_node_ptr(1 - i);
            if (at)
                *at = i;
            return v;
        }
    }
    return std::nan("");
}

std::string describe(const Node* n) {
    return std::string(n->get_type_name()) + " '" + n->get_friendly_name() + "'";
}

struct Hit {
    Node* node = nullptr;
    int port = -1;  // back searches: the output port of `node` the path came through (-1: several or forward)
    int depth = 0;
};

// Breadth-first from `start` (excluded) over producers (back) or consumers, at most `depth` steps: the node `match`
// accepts at the smallest distance. Two different nodes at that distance refuse the model (`what` names the search);
// none gives an empty Hit. Matched nodes are not searched through.
Hit ink_find(Node* start, bool back, int depth, const std::function<bool(Node*)>& match, const std::string& what) {
    std::vector<Node*> frontier{start};
    std::unordered_set<Node*> seen{start};
    for (int d = 1; d <= depth && !frontier.empty(); ++d) {
        std::vector<Node*> next;
        Hit hit;
        std::set<int> ports;
        auto step = [&](Node* y, int port) {
            if (match(y)) {
                if (hit.node && hit.node != y)
                    fail(what + ": two candidates at the same distance from " + describe(start) + ": " +
                         describe(hit.node) + " and " + describe(y));
                hit.node = y;
                ports.insert(port);
            } else if (seen.insert(y).second) {
                next.push_back(y);
            }
        };
        for (Node* x : frontier) {
            if (back) {
                for (size_t i = 0; i < x->get_input_size(); ++i)
                    step(x->get_input_node_ptr(i), int(x->input_value(i).get_index()));
            } else {
                for (Node* y : consumers(x))
                    step(y, -1);
            }
        }
        if (hit.node) {
            hit.depth = d;
            hit.port = ports.size() == 1 ? *ports.begin() : -1;
            return hit;
        }
        frontier = std::move(next);
    }
    return {};
}

Node* ink_need(Node* start, bool back, int depth, const std::function<bool(Node*)>& match, const std::string& what) {
    Hit h = ink_find(start, back, depth, match, what);
    if (!h.node)
        fail(what + ": not found within " + std::to_string(depth) + " ops " + (back ? "before " : "after ") +
             describe(start));
    return h.node;
}

// The parsed weights, by base name (the constant's name without "/copyN").
struct InkWeights {
    std::map<std::string, Linear> quant;                // u8 per row / u4 per group linears (2D or 3D)
    std::map<std::string, ExpertTensor> experts;        // u4 [E, rows, groups, group_size]
    std::map<std::string, F32Tensor> f32;
    std::unordered_map<const Node*, std::string> out;   // a weight's value as the graph reads it -> base name
    std::set<std::string> claimed;                      // base names the plan uses
};

// the base name of the weight an op reads directly ("" if none)
std::string weight_in(const InkWeights& w, const Node* op) {
    for (size_t i = 0; i < op->get_input_size(); ++i)
        if (auto it = w.out.find(op->get_input_node_ptr(i)); it != w.out.end())
            return it->second;
    return "";
}

// maps a weight's value node, and the single-consumer layout/decompression chain after it, to its base name
void map_chain(InkWeights& w, Node* n, const std::string& base, bool quantized) {
    for (int i = 0; i < 8; ++i) {
        w.out[n] = base;
        const auto cs = consumers(n);
        if (cs.size() != 1)
            return;
        Node* c = cs[0];
        const bool layout = is(c, "Convert") || is(c, "Reshape") || is(c, "Transpose") || is(c, "Unsqueeze");
        if (!(layout || (quantized && (is(c, "Subtract") || is(c, "Multiply")))))
            return;
        // a Multiply/Subtract is part of the chain only while it decompresses this weight
        if (!layout && w.out.count(c))
            return;
        n = c;
    }
}

F32Tensor make_f32(const std::string& base, const Constant* c) {
    F32Tensor t;
    t.name = base;
    t.shape = c->get_shape();
    if (c->get_element_type() == ov::element::f32) {
        t.data = c->get_data_ptr<float>();
    } else {
        auto v = std::make_shared<std::vector<float>>(c->cast_vector<float>());
        t.data = v->data();
        t.owned = v;
    }
    return t;
}

// Collects every "w:" constant. Quantized ones need "/scale" and "/zero_point" companions and the decompression
// (Convert(w) - Convert(zero_point)) * scale; float ones may have "/copyN" duplicates, which must hold the same values.
InkWeights ink_weights(const std::vector<std::shared_ptr<Node>>& ops) {
    InkWeights W;
    std::map<std::string, const Constant*> byname;
    for (const auto& op : ops)
        if (auto c = ov::as_type<const Constant>(op.get()); c && op->get_friendly_name().rfind("w:", 0) == 0)
            byname[op->get_friendly_name()] = c;
    auto ends = [](const std::string& s, const std::string& suf) {
        return s.size() > suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    auto copy_base = [](const std::string& s) -> std::string {  // "x/copy<n>" -> "x"; "" otherwise
        const size_t at = s.rfind("/copy");
        if (at == std::string::npos || at + 5 >= s.size())
            return "";
        for (size_t i = at + 5; i < s.size(); ++i)
            if (!std::isdigit(static_cast<unsigned char>(s[i])))
                return "";
        return s.substr(0, at);
    };
    std::vector<std::pair<std::string, const Constant*>> copies;
    for (const auto& [name, c] : byname) {
        if (ends(name, "/scale") || ends(name, "/zero_point")) {
            const std::string w = name.substr(0, name.rfind('/'));
            if (!byname.count(w))
                fail(name + " has no weight '" + w + "'");
            continue;
        }
        if (!copy_base(name).empty()) {
            copies.push_back({name, c});
            continue;
        }
        const auto et = c->get_element_type();
        if (et == ov::element::f32 || et == ov::element::f16 || et == ov::element::bf16) {
            if (byname.count(name + "/scale") || byname.count(name + "/zero_point"))
                fail(name + ": a float weight with a scale or zero point");
            W.f32[name] = make_f32(name, c);
            Node* n = const_cast<Constant*>(c);
            map_chain(W, n, name, false);
            continue;
        }
        if (et != ov::element::u8 && et != ov::element::u4)
            fail(name + ": weight is " + et.get_type_name() + "; the Inkling export has u8 per-row and u4 per-group "
                 "weights with zero points, and f32 ones");
        auto s = byname.find(name + "/scale");
        auto z = byname.find(name + "/zero_point");
        if (s == byname.end() || z == byname.end())
            fail(name + ": " + et.get_type_name() + " weight without its '/scale' and '/zero_point' constants");
        const auto ws = c->get_shape(), ss = s->second->get_shape();
        const Constant* zc = z->second;
        if (zc->get_element_type() != et || zc->get_shape() != ss)
            fail(name + ": zero point " + zc->get_element_type().get_type_name() + " " + zc->get_shape().to_string() +
                 " for a " + et.get_type_name() + " weight " + ws.to_string() + " with scale " + ss.to_string() +
                 " (expected one per scale, of the weight's type)");
        const auto st = s->second->get_element_type();
        if (st != ov::element::f16 && st != ov::element::bf16 && st != ov::element::f32)
            fail(name + ": scale is " + st.get_type_name() + ", expected f16, bf16 or f32");
        Linear l;
        l.module = name;
        l.w = static_cast<const int8_t*>(c->get_data_ptr());
        l.scale = s->second->get_data_ptr();
        l.scale_type = st;
        l.zp = static_cast<const uint8_t*>(zc->get_data_ptr());
        bool expert = false;
        uint32_t n_exp = 0, exp_rows = 0;
        if (et == ov::element::u8) {
            if (ws.size() != 2 || ss != ov::Shape{ws[0], 1} || ws[1] % 16)
                fail(name + ": u8 weight " + ws.to_string() + " / scale " + ss.to_string() +
                     " is not per-row with a row length that is a multiple of 16");
            l.rows = uint32_t(ws[0]);
            l.cols = uint32_t(ws[1]);
        } else if (ws.size() == 3) {
            if (ss != ov::Shape{ws[0], ws[1], 1} || ws[2] % 32)
                fail(name + ": u4 weight " + ws.to_string() + " / scale " + ss.to_string() +
                     " is not [out, groups, group_size] with a group size that is a multiple of 32");
            l.rows = uint32_t(ws[0]);
            l.group = uint32_t(ws[2]);
            l.cols = uint32_t(ws[1] * ws[2]);
        } else if (ws.size() == 4) {
            if (ss != ov::Shape{ws[0], ws[1], ws[2], 1} || ws[3] % 32)
                fail(name + ": u4 expert weight " + ws.to_string() + " / scale " + ss.to_string() +
                     " is not [experts, rows, groups, group_size] with a group size that is a multiple of 32");
            if (ws[0] * ws[1] > std::numeric_limits<uint32_t>::max())
                fail(name + ": too many rows");
            expert = true;
            n_exp = uint32_t(ws[0]);
            exp_rows = uint32_t(ws[1]);
            l.rows = uint32_t(ws[0] * ws[1]);
            l.group = uint32_t(ws[3]);
            l.cols = uint32_t(ws[2] * ws[3]);
        } else {
            fail(name + ": u4 weight of rank " + std::to_string(ws.size()));
        }
        if (l.rows == 0 || l.cols == 0)
            fail(name + ": weight " + ws.to_string() + " has an empty dimension");
        Node* sub = zero_point_subtract(const_cast<Constant*>(c), zc, s->second);
        if (!sub)
            fail(name + ": the zero point is not applied as (Convert(weight) - zero point) * scale");
        map_chain(W, const_cast<Constant*>(c), name, true);
        if (expert)
            W.experts[name] = ExpertTensor{l, n_exp, exp_rows};
        else
            W.quant[name] = l;
    }
    // "/copyN": the exporter copies float weights read by several MatMuls (once per loop pass); same values, one
    // upload. Each copy is checked value by value against its original.
    for (const auto& [name, c] : copies) {
        const std::string base = copy_base(name);
        auto it = W.f32.find(base);
        if (it == W.f32.end())
            fail(name + ": a copy of '" + base + "', which is not a float weight of the graph");
        F32Tensor& t = it->second;
        if (c->get_shape() != ov::Shape(t.shape))
            fail(name + ": shape " + c->get_shape().to_string() + " differs from '" + base + "' " +
                 ov::Shape(t.shape).to_string());
        const F32Tensor cp = make_f32(name, c);
        size_t differ = 0;
        for (size_t i = 0; i < t.size(); ++i)
            differ += std::memcmp(&cp.data[i], &t.data[i], 4) != 0;
        if (differ)
            fail(name + ": " + std::to_string(differ) + " of " + std::to_string(t.size()) +
                 " values differ from '" + base + "' (a copy must be identical to be folded)");
        ++t.copies;
        map_chain(W, const_cast<Constant*>(c), base, false);
    }
    return W;
}

const char* kind_name(InkStateKind k) {
    switch (k) {
    case InkStateKind::Key: return "key";
    case InkStateKind::Value: return "value";
    case InkStateKind::ConvK: return "conv_k";
    case InkStateKind::ConvV: return "conv_v";
    case InkStateKind::ConvAttn: return "conv_attn";
    case InkStateKind::ConvMlp: return "conv_mlp";
    }
    return "?";
}

// A block attention residual: Softmax(Multiply(MatMul(query, stack^T), Power(H, -0.5))). Returns the query's
// constant node (through Broadcast/Reshape/Gather) and, for a Gather of message_input.query, the row it takes.
struct Residual {
    Node* softmax = nullptr;
    std::string query;  // base name of the query weight
    int64_t row = -1;   // message_input.query row
    int64_t queries = 0, stack = 0;
};

bool residual_of(Node* sm, const InkWeights& W, Residual& r) {
    if (!is(sm, "Softmax"))
        return false;
    Node* mul = sm->get_input_node_ptr(0);
    if (!is(mul, "Multiply"))
        return false;
    Node* mm = nullptr;
    Node* pw = nullptr;
    for (size_t i = 0; i < 2; ++i) {
        Node* x = mul->get_input_node_ptr(i);
        if (is(x, "MatMul"))
            mm = x;
        else if (is(x, "Power"))
            pw = x;
    }
    if (!mm || !pw)
        return false;
    Node* x = mm->get_input_node_ptr(0);
    int64_t row = -1;
    for (int i = 0; i < 6 && !W.out.count(x); ++i) {
        if (is(x, "Gather")) {
            const double r = scalar_of(x->get_input_node_ptr(1));
            if (std::isnan(r))
                return false;
            row = int64_t(r);
        } else if (!(is(x, "Broadcast") || is(x, "Reshape") || is(x, "Unsqueeze") || is(x, "Squeeze") ||
                     is(x, "Convert"))) {
            return false;
        }
        if (x->get_input_size() == 0)
            return false;
        x = x->get_input_node_ptr(0);
    }
    auto it = W.out.find(x);
    if (it == W.out.end())
        return false;
    const auto& ps = sm->get_output_partial_shape(0);
    if (ps.rank().is_dynamic() || ps.size() < 2 || ps[ps.size() - 1].is_dynamic() || ps[ps.size() - 2].is_dynamic())
        fail("residual softmax " + describe(sm) + " has dynamic query/stack dimensions " + ps.to_string());
    // the scale H^-0.5 is computed from the stack's shape
    if (scalar_of(pw->get_input_node_ptr(1)) != -0.5 || !ink_find(pw, true, 4, [](Node* n) { return is(n, "ShapeOf"); },
                                                                   "residual scale").node)
        fail("residual softmax " + describe(sm) + ": its scale is not Power(hidden, -0.5) of the stacked states' shape");
    r.softmax = sm;
    r.query = it->second;
    r.row = row;
    r.queries = ps[ps.size() - 2].get_length();
    r.stack = ps[ps.size() - 1].get_length();
    return true;
}

// The L2 clip `x * min(threshold / (||x|| + eps), 1)` behind a Minimum: returns the threshold, checks eps and the 1.
double clip_threshold(Node* mn, const std::string& what) {
    Node* div = nullptr;
    if (scalar_operand(mn, &div) != 1.0 || !is(div, "Divide"))
        fail(what + ": " + describe(mn) + " is not min(threshold / (norm + eps), 1)");
    const double thr = scalar_of(div->get_input_node_ptr(0));
    Node* add = div->get_input_node_ptr(1);
    Node* l2 = nullptr;
    if (!is(add, "Add") || std::isnan(scalar_operand(add, &l2)) || !is(l2, "ReduceL2"))
        fail(what + ": the clip's divisor is not ReduceL2(x) + eps");
    ink_expect(what + " eps", scalar_operand(add), kInkEps);
    return thr;
}

bool is_f32_minimum(Node* n) {
    return is(n, "Minimum") && n->get_output_element_type(0) == ov::element::f32;
}

// the Divide by a scalar constant (input 1) nearest to `start`
double divisor_near(Node* start, bool back, int depth, const std::string& what) {
    Node* d = ink_need(start, back, depth, [](Node* n) {
        return is(n, "Divide") && !std::isnan(scalar_of(n->get_input_node_ptr(1)));
    }, what);
    return scalar_of(d->get_input_node_ptr(1));
}

// softcap tanh(x / c) * c after `start`: returns c (checked equal on both sides)
double softcap_after(Node* start, const std::string& what) {
    Node* th = ink_need(start, false, 4, [](Node* n) { return is(n, "Tanh"); }, what);
    Node* div = th->get_input_node_ptr(0);
    if (!is(div, "Divide"))
        fail(what + ": the Tanh's input is not x / cap");
    const double in = scalar_of(div->get_input_node_ptr(1));
    const auto cs = consumers(th);
    if (cs.size() != 1 || !is(cs[0], "Multiply"))
        fail(what + ": the Tanh's output is not multiplied by the cap");
    const double out = scalar_operand(cs[0]);
    ink_expect(what + " (input divisor)", in, out);
    return out;
}

}  // namespace

size_t F32Tensor::size() const {
    size_t n = 1;
    for (size_t d : shape)
        n *= d;
    return n;
}

bool is_inkling(const ov::Model& model) {
    for (const auto& op : model.get_ordered_ops())
        if (op->get_friendly_name() == "w:tm.embed_tokens.weight" && ov::as_type<const Constant>(op.get()))
            return true;
    return false;
}

InklingPlan lower_inkling(const ov::Model& model) {
    InklingPlan P;
    const auto ops = model.get_ordered_ops();
    P.n_graph_ops = ops.size();
    P.n_variables = model.get_variables().size();

    // 1. form: one SDPA per visit, the export's op types only
    std::map<std::string, size_t> type_count;
    std::map<std::string, const Node*> type_example;
    for (const auto& op : ops) {
        ++type_count[op->get_type_name()];
        type_example.emplace(op->get_type_name(), op.get());
    }
    if (!type_count.count("ScaledDotProductAttention"))
        fail("Inkling IR without ScaledDotProductAttention ops: this is the sparse export (hand-written attention with "
             "MatMul/Softmax); the VULKAN plugin takes only `export_ir.py --attention sdpa`");
    {
        std::set<std::string> allowed(std::begin(kInkOps), std::end(kInkOps));
        for (const auto& [t, n] : type_count)
            if (!allowed.count(t))
                fail("op type " + t + " (" + std::to_string(n) + "x, e.g. '" + type_example[t]->get_friendly_name() +
                     "') is not part of the Inkling --attention sdpa export (re-export with --attention sdpa and the "
                     "default MoE, without --prefill-buckets)");
    }

    // 2. inputs and output, as GenAI passes them
    std::map<std::string, Node*> param;
    for (const auto& p : model.get_parameters()) {
        const auto names = p->output(0).get_names();
        if (names.size() != 1)
            fail("input '" + p->get_friendly_name() + "' has " + std::to_string(names.size()) + " names");
        param[*names.begin()] = p.get();
    }
    const std::pair<const char*, std::pair<ov::element::Type_t, size_t>> kInputs[] = {
        {"input_ids", {ov::element::i64, 2}}, {"attention_mask", {ov::element::i64, 2}},
        {"position_ids", {ov::element::i64, 2}}, {"beam_idx", {ov::element::i32, 1}}};
    if (param.size() != 4)
        fail("expected the inputs input_ids, attention_mask, position_ids, beam_idx; the model has " +
             std::to_string(param.size()));
    for (const auto& [name, tr] : kInputs) {
        auto it = param.find(name);
        if (it == param.end())
            fail(std::string("no '") + name + "' input");
        const auto& ps = it->second->get_output_partial_shape(0);
        if (it->second->get_output_element_type(0) != tr.first || ps.rank().is_dynamic() || ps.size() != tr.second)
            fail(std::string("input '") + name + "' is " + it->second->get_output_element_type(0).get_type_name() +
                 " " + ps.to_string());
    }
    if (model.get_results().size() != 1)
        fail("expected one output (logits)");
    Node* result = model.get_results()[0].get();
    if (!model.get_results()[0]->output(0).get_names().count("logits") &&
        !result->input_value(0).get_names().count("logits"))
        fail("the output is not named 'logits'");

    // 3. weights by name
    InkWeights W = ink_weights(ops);
    auto take_q = [&](const std::string& name) -> Linear {
        auto it = W.quant.find(name);
        if (it == W.quant.end())
            fail("no quantized weight '" + name + "'" + (W.f32.count(name) ? " (it is a float constant)" : ""));
        W.claimed.insert(name);
        return it->second;
    };
    auto take_f = [&](const std::string& name) -> F32Tensor {
        auto it = W.f32.find(name);
        if (it == W.f32.end())
            fail("no float weight '" + name + "'");
        W.claimed.insert(name);
        return it->second;
    };
    auto take_e = [&](const std::string& name) -> ExpertTensor {
        auto it = W.experts.find(name);
        if (it == W.experts.end())
            fail("no u4 expert weight '" + name + "'");
        W.claimed.insert(name);
        return it->second;
    };
    auto has = [&](const std::string& name) { return W.quant.count(name) || W.f32.count(name) || W.experts.count(name); };

    P.embed = take_q("w:tm.embed_tokens.weight");
    P.embed_norm = take_f("w:tm.embed_tokens.embed_norm.weight");
    P.final_norm = take_f("w:tm.norm.weight");
    P.final_query = take_f("w:tm.final_input.query");
    P.message_query = take_f("w:tm.message_input.query");
    P.lm_head = take_q("w:lm_head.weight");
    if (P.embed.group || P.lm_head.group)
        fail("the embedding / lm_head are u4; the Inkling export keeps them u8 per row");
    P.hidden = P.embed.cols;
    P.embed_rows = P.embed.rows;
    P.vocab = P.lm_head.rows;
    const int64_t H = P.hidden;

    // layers: "w:tm.layers.<N>.<suffix>"
    int max_layer = -1;
    auto layer_index = [](const std::string& name) -> int {
        const std::string pre = "w:tm.layers.";
        if (name.rfind(pre, 0) != 0)
            return -1;
        size_t e = pre.size();
        while (e < name.size() && std::isdigit(static_cast<unsigned char>(name[e])))
            ++e;
        if (e == pre.size() || e >= name.size() || name[e] != '.')
            return -1;
        return std::stoi(name.substr(pre.size(), e - pre.size()));
    };
    std::vector<std::string> all_names;
    for (const auto& [n, l] : W.quant)
        all_names.push_back(n);
    for (const auto& [n, l] : W.f32)
        all_names.push_back(n);
    for (const auto& [n, l] : W.experts)
        all_names.push_back(n);
    for (const auto& n : all_names)
        max_layer = std::max(max_layer, layer_index(n));
    if (max_layer < 0)
        fail("no 'w:tm.layers.N...' weights");
    P.n_layers = max_layer + 1;
    P.layers.resize(size_t(P.n_layers));
    auto ln = [](int L, const std::string& suffix) { return "w:tm.layers." + std::to_string(L) + "." + suffix; };
    static const char* const kGate[4] = {"q", "k", "v", "mlp"};
    for (int L = 0; L < int(P.n_layers); ++L) {
        InkLayer& l = P.layers[size_t(L)];
        l.index = L;
        const bool full = has(ln(L, "q_input_layernorm.weight"));
        const bool sliding = has(ln(L, "input_layernorm.weight"));
        if (full == sliding)
            fail("layer " + std::to_string(L) + " has " + (full ? "both" : "neither") +
                 " input_layernorm and q_input_layernorm (sliding vs full attention)");
        l.full = full;
        l.loop = has(ln(L, "q_message_gate.down_proj.weight"));
        l.q = take_q(ln(L, "self_attn.q_proj.linear.weight"));
        l.q_scale = take_f(ln(L, "self_attn.q_proj.norm.scale"));
        l.k = take_q(ln(L, "self_attn.k_proj.linear.weight"));
        l.v = take_q(ln(L, "self_attn.v_proj.linear.weight"));
        l.rel = take_q(ln(L, "self_attn.relative_position_bias.linear.weight"));
        l.rel_scale = take_f(ln(L, "self_attn.relative_position_bias.norm.scale"));
        l.rel_proj = take_f(ln(L, "self_attn.relative_position_bias.proj"));
        l.sink = take_q(ln(L, "self_attn.sink_proj.weight"));
        l.o_gate = take_q(ln(L, "self_attn.o_proj.gate_proj.weight"));
        l.o = take_q(ln(L, "self_attn.o_proj.linear.weight"));
        l.conv_attn = take_f(ln(L, "post_attention_convolution.conv1d.weight"));
        l.conv_mlp = take_f(ln(L, "post_mlp_convolution.conv1d.weight"));
        l.post_attn_norm = take_f(ln(L, "post_attention_layernorm.weight"));
        l.mlp_query = take_f(ln(L, "mlp_input.query"));
        l.router = take_f(ln(L, "mlp.gate.weight"));
        l.router_bias = take_f(ln(L, "mlp.gate.e_score_correction_bias"));
        l.gate = take_e(ln(L, "mlp.experts.gate_proj"));
        l.up = take_e(ln(L, "mlp.experts.up_proj"));
        l.down = take_e(ln(L, "mlp.experts.down_proj"));
        if (L > 0)
            l.attn_query = take_f(ln(L, "attention_input.query"));
        if (full) {
            l.q_norm = take_f(ln(L, "q_input_layernorm.weight"));
            l.k_norm = take_f(ln(L, "k_input_layernorm.weight"));
            l.v_norm = take_f(ln(L, "v_input_layernorm.weight"));
            l.k_static = take_f(ln(L, "self_attn.k_proj.sconv.static_weight"));
            l.v_static = take_f(ln(L, "self_attn.v_proj.sconv.static_weight"));
            l.k_dyn = take_q(ln(L, "self_attn.k_proj.sconv.weight_proj.weight"));
            l.v_dyn = take_q(ln(L, "self_attn.v_proj.sconv.weight_proj.weight"));
        } else {
            l.input_norm = take_f(ln(L, "input_layernorm.weight"));
            l.k_conv = take_f(ln(L, "self_attn.k_proj.sconv.conv1d.weight"));
            l.v_conv = take_f(ln(L, "self_attn.v_proj.sconv.conv1d.weight"));
        }
        if (l.loop)
            for (int g = 0; g < 4; ++g) {
                const std::string m = std::string(kGate[g]) + "_message_gate.";
                l.msg[g].down = take_q(ln(L, m + "down_proj.weight"));
                l.msg[g].forget = take_f(ln(L, m + "forget_gate_proj.weight"));
                l.msg[g].message = take_f(ln(L, m + "message_gate_proj.weight"));
            }
    }
    for (const auto& n : all_names)
        if (!W.claimed.count(n))
            fail("unknown weight '" + n + "' (not part of the Inkling-2-Mini structure this plugin knows)");

    // 4. sizes from the shapes, matched against a known configuration
    {
        const InkLayer& l0 = P.layers[0];
        if (l0.q_scale.shape.size() != 2 || l0.rel_scale.shape.size() != 2 || l0.conv_attn.shape.size() != 3 ||
            l0.router.shape.size() != 2)
            fail("unexpected ranks of layer 0's q scale / rel scale / conv / router");
        P.n_head = int64_t(l0.q_scale.shape[0]);
        P.head_dim = int64_t(l0.q_scale.shape[1]);
        P.n_kv = int64_t(l0.k.rows) / std::max<int64_t>(P.head_dim, 1);
        P.d_rel = int64_t(l0.rel_scale.shape[1]);
        P.conv_k = int64_t(l0.conv_attn.shape[2]);
        P.experts = int64_t(l0.router.shape[0]);
        P.moe_inter = l0.gate.rows;
        const InkLayer* lp = nullptr;
        for (const auto& l : P.layers)
            if (l.loop && !lp)
                lp = &l;
        if (!lp)
            fail("no loop layers (message gates)");
        P.gate_rank = lp->msg[0].down.rows;
        int first = -1, last = -1;
        for (const auto& l : P.layers)
            if (l.loop) {
                if (first < 0)
                    first = l.index;
                if (last >= 0 && l.index != last + 1)
                    fail("the loop layers are not consecutive");
                last = l.index;
            }
        P.loop_start = first;
        P.loop_end = last + 1;
    }
    const InkSize* size = nullptr;
    std::string mismatch;
    for (const InkSize& z : kInkSizes) {
        if (z.hidden != H)
            continue;
        std::ostringstream m;
        auto cmp = [&](const char* what, int64_t got, int64_t want) {
            if (got != want)
                m << " " << what << "=" << got << " (expected " << want << ")";
        };
        cmp("layers", P.n_layers, z.layers);
        cmp("heads", P.n_head, z.n_head);
        cmp("kv_heads", P.n_kv, z.n_kv);
        cmp("head_dim", P.head_dim, z.head_dim);
        cmp("d_rel", P.d_rel, z.d_rel);
        cmp("conv_k", P.conv_k, z.conv_k);
        cmp("experts", P.experts, z.experts);
        cmp("moe_inter", P.moe_inter, z.moe_inter);
        cmp("gate_rank", P.gate_rank, z.gate_rank);
        cmp("vocab", P.vocab, z.vocab);
        cmp("embed_rows", P.embed_rows, z.embed_rows);
        cmp("loop_start", P.loop_start, z.loop_start);
        cmp("loop_end", P.loop_end, z.loop_end);
        if (m.str().empty()) {
            size = &z;
            break;
        }
        mismatch += std::string(" vs ") + z.name + ":" + m.str();
    }
    if (!size)
        fail("hidden size " + std::to_string(H) + ": not a known Inkling configuration" +
             (mismatch.empty() ? std::string(" (known: 2304 Inkling-2-Mini, 64 tiny test model)") : mismatch));
    P.size_name = size->name;
    P.block = size->block;
    P.passes = size->passes;
    P.c.top_k = size->top_k;
    const int64_t loop_len = P.loop_end - P.loop_start;
    P.slots = P.n_layers + (P.passes - 1) * loop_len;
    const int64_t HD = P.head_dim, NH = P.n_head, NKV = P.n_kv, K = P.conv_k, E = P.experts, I = P.moe_inter;

    // every weight's shape
    auto need_shape = [&](const F32Tensor& t, std::vector<size_t> s) {
        if (t.shape != s)
            fail(t.name + " is " + ov::Shape(t.shape).to_string() + ", expected " + ov::Shape(s).to_string());
    };
    auto need_lin = [&](const Linear& l, int64_t rows, int64_t cols) {
        if (int64_t(l.rows) != rows || int64_t(l.cols) != cols)
            fail(l.module + " is [" + std::to_string(l.rows) + ", " + std::to_string(l.cols) + "], expected [" +
                 std::to_string(rows) + ", " + std::to_string(cols) + "]");
    };
    auto need_exp = [&](const ExpertTensor& e, int64_t rows, int64_t cols) {
        if (int64_t(e.experts) != E || int64_t(e.rows) != rows || int64_t(e.w.cols) != cols)
            fail(e.w.module + " is " + std::to_string(e.experts) + " experts x [" + std::to_string(e.rows) + ", " +
                 std::to_string(e.w.cols) + "], expected " + std::to_string(E) + " x [" + std::to_string(rows) + ", " +
                 std::to_string(cols) + "]");
    };
    const size_t h = size_t(H);
    need_lin(P.embed, P.embed_rows, H);
    need_lin(P.lm_head, P.vocab, H);
    need_shape(P.embed_norm, {h});
    need_shape(P.final_norm, {h});
    need_shape(P.final_query, {h});
    need_shape(P.message_query, {size_t(loop_len), 4, h});
    for (InkLayer& l : P.layers) {
        const int L = l.index;
        if (l.full != (L % P.block == P.block - 1))
            fail("layer " + std::to_string(L) + " is " + (l.full ? "full" : "sliding") +
                 " attention; the known configurations have full attention on every " + std::to_string(P.block) +
                 "th layer (" + std::to_string(P.block - 1) + ", " + std::to_string(2 * P.block - 1) + ", ...)");
        if (l.loop != (L >= P.loop_start && L < P.loop_end))
            fail("layer " + std::to_string(L) + " loop membership");
        l.boundary = L % P.block == 0;
        need_lin(l.q, NH * HD, H);
        need_shape(l.q_scale, {size_t(NH), size_t(HD)});
        need_lin(l.k, NKV * HD, H);
        need_lin(l.v, NKV * HD, H);
        need_lin(l.rel, NH * P.d_rel, H);
        need_shape(l.rel_scale, {size_t(NH), size_t(P.d_rel)});
        need_shape(l.rel_proj, {size_t(P.d_rel), size_t(l.full ? size->rel_extent : size->window)});
        need_lin(l.sink, NH, H);
        need_lin(l.o_gate, NH * HD, H);
        need_lin(l.o, H, NH * HD);
        need_shape(l.conv_attn, {h, 1, size_t(K)});
        need_shape(l.conv_mlp, {h, 1, size_t(K)});
        need_shape(l.post_attn_norm, {h});
        need_shape(l.mlp_query, {h});
        need_shape(l.router, {size_t(E), h});
        need_shape(l.router_bias, {size_t(E)});
        need_exp(l.gate, I, H);
        need_exp(l.up, I, H);
        need_exp(l.down, H, I);
        if (L > 0)
            need_shape(l.attn_query, l.full ? std::vector<size_t>{3, h} : std::vector<size_t>{h});
        if (l.full) {
            for (const F32Tensor* t : {&l.q_norm, &l.k_norm, &l.v_norm})
                need_shape(*t, {h});
            need_shape(l.k_static, {size_t(K), size_t(NKV * HD)});
            need_shape(l.v_static, {size_t(K), size_t(NKV * HD)});
            need_lin(l.k_dyn, NKV * K, H);
            need_lin(l.v_dyn, NKV * K, H);
        } else {
            need_shape(l.input_norm, {h});
            need_shape(l.k_conv, {size_t(NKV * HD), 1, size_t(K)});
            need_shape(l.v_conv, {size_t(NKV * HD), 1, size_t(K)});
        }
        if (l.loop)
            for (const auto& g : l.msg) {
                need_lin(g.down, P.gate_rank, 2 * H);
                need_shape(g.forget, {h, size_t(P.gate_rank)});
                need_shape(g.message, {h, size_t(P.gate_rank)});
            }
    }
    for (const auto& [n, t] : W.f32) {
        P.f32_bytes += uint64_t(t.size()) * 4;
        P.f32_copy_bytes_dropped += uint64_t(t.size()) * 4 * t.copies;
    }

    // 5. the visits HF makes (Inkling2LoopTextModel.forward), with their block-state bookkeeping
    {
        int stored = 0, pre_stored = 0;
        auto visit = [&](int L, int p) {
            InkVisit v;
            v.layer = L;
            v.pass = p;
            v.slot = p == 0 ? L : int(P.n_layers + (p - 1) * loop_len + L - P.loop_start);
            v.full = P.layers[size_t(L)].full;
            v.stored_before = stored;
            v.attn_queries = L == 0 ? 0 : (v.full ? 3 : 1);
            v.attn_stack = L == 0 ? 0 : stored + 1;
            v.boundary = P.layers[size_t(L)].boundary;
            v.mlp_stack = stored + 1 + (v.boundary ? 1 : 0);
            stored += v.boundary ? 1 : 0;
            P.visits.push_back(v);
        };
        for (int L = 0; L < int(P.loop_end); ++L) {
            if (L == P.loop_start)
                pre_stored = stored;
            visit(L, 0);
            P.visits.back().save_pre_loop = L == P.loop_start;
        }
        for (int p = 1; p < int(P.passes); ++p) {
            P.visits.back().msg_source = true;  // the previous pass's last visit
            const int msg_stack = stored - pre_stored - 1 + 1;
            stored = pre_stored;
            for (int L = int(P.loop_start); L < int(P.loop_end); ++L) {
                visit(L, p);
                InkVisit& v = P.visits.back();
                v.restore_pre_loop = L == P.loop_start;
                v.msg_query = L - int(P.loop_start);
                v.msg_stack = msg_stack;
            }
        }
        for (int L = int(P.loop_end); L < int(P.n_layers); ++L)
            visit(L, 0);
        P.c.window = size->window;
        P.c.rel_extent = size->rel_extent;
    }

    // 6. state variables: past.<slot>.<kind>present.<slot>.<kind>
    std::map<std::string, std::pair<int, InkStateKind>> var_of;
    {
        static const std::pair<const char*, InkStateKind> kKinds[] = {
            {"key", InkStateKind::Key},         {"value", InkStateKind::Value},
            {"conv_k", InkStateKind::ConvK},    {"conv_v", InkStateKind::ConvV},
            {"conv_attn", InkStateKind::ConvAttn}, {"conv_mlp", InkStateKind::ConvMlp}};
        std::set<std::pair<int, int>> seen;
        for (const auto& var : model.get_variables()) {
            const auto& info = var->get_info();
            const std::string& id = info.variable_id;
            int slot = -1;
            int kind = -1;
            for (int k = 0; k < 6 && kind < 0; ++k)
                for (int s = 0; s < int(P.slots) && kind < 0; ++s) {
                    const std::string part = std::to_string(s) + "." + kKinds[k].first;
                    if (id == "past." + part + "present." + part)
                        slot = s, kind = k;
                }
            if (kind < 0)
                fail("state variable '" + id + "' is not past.<slot>.<kind>present.<slot>.<kind> with a slot below " +
                     std::to_string(P.slots) + " and a kind of key, value, conv_k, conv_v, conv_attn, conv_mlp");
            if (!seen.insert({slot, kind}).second)
                fail("state variable '" + id + "' twice");
            if (info.data_type != ov::element::f32)
                fail("state variable '" + id + "' is " + info.data_type.get_type_name() + ", expected f32");
            const InkStateKind sk = kKinds[kind].second;
            const auto& ps = info.data_shape;
            std::vector<int64_t> want;
            const InkVisit* v = nullptr;
            for (const auto& x : P.visits)
                if (x.slot == slot)
                    v = &x;
            switch (sk) {
            case InkStateKind::Key:
            case InkStateKind::Value: want = {-1, NKV, -1, HD}; break;
            case InkStateKind::ConvK:
            case InkStateKind::ConvV: want = {-1, NKV * HD, K - 1}; break;
            default: want = {-1, H, K - 1}; break;
            }
            bool ok = ps.rank().is_static() && ps.size() == want.size();
            for (size_t i = 0; ok && i < want.size(); ++i)
                ok = want[i] < 0 ? ps[i].is_dynamic() || ps[i].get_length() >= 0
                                 : ps[i].is_static() && ps[i].get_length() == want[i];
            if (!ok)
                fail("state variable '" + id + "' is declared " + ps.to_string() + "; expected " +
                     ov::PartialShape(std::vector<ov::Dimension>(want.begin(), want.end())).to_string() +
                     " (slot " + std::to_string(slot) + " = layer " + std::to_string(v ? v->layer : -1) + ")");
            P.states.push_back(InkState{id, slot, sk, want});
            var_of[id] = {slot, sk};
        }
        if (seen.size() != size_t(P.slots) * 6)
            fail(std::to_string(seen.size()) + " state variables; expected 6 for each of the " +
                 std::to_string(P.slots) + " slots");
        std::sort(P.states.begin(), P.states.end(), [](const InkState& a, const InkState& b) {
            return a.slot != b.slot ? a.slot < b.slot : int(a.kind) < int(b.kind);
        });
    }
    std::map<std::pair<int, InkStateKind>, Node*> read_of, assign_of;
    for (const auto& op : ops) {
        if (auto rv = ov::as_type<const ov::op::util::ReadValueBase>(op.get())) {
            const auto& k = var_of.at(rv->get_variable_id());
            read_of[k] = op.get();
            // every state is reordered by beam_idx before use
            bool gathered = false;
            for (Node* c : consumers(op.get()))
                if (is(c, "Gather") && c->get_input_node_ptr(1) == param.at("beam_idx") &&
                    scalar_of(c->get_input_node_ptr(2)) == 0)
                    gathered = true;
            if (!gathered)
                fail("state '" + rv->get_variable_id() + "' is not reordered by Gather(state, beam_idx, 0)");
        } else if (auto as = ov::as_type<const ov::op::util::AssignBase>(op.get())) {
            assign_of[var_of.at(as->get_variable_id())] = op.get();
        }
    }
    if (read_of.size() != P.states.size() || assign_of.size() != P.states.size())
        fail("every state variable needs one ReadValue and one Assign");
    auto slot_of_read = [&](Node* rv) -> std::pair<int, InkStateKind> {
        auto r = ov::as_type<const ov::op::util::ReadValueBase>(rv);
        return var_of.at(r->get_variable_id());
    };

    // 7. each SDPA is a visit: its key/value states give the slot, its q projection the layer
    auto mod_is = [&](const char* type, const std::string& base) {
        return [&W, type, base](Node* n) { return is(n, type) && weight_in(W, n) == base; };
    };
    std::vector<Node*> sdpas;
    for (const auto& op : ops)
        if (is(op.get(), "ScaledDotProductAttention"))
            sdpas.push_back(op.get());
    if (sdpas.size() != P.visits.size())
        fail(std::to_string(sdpas.size()) + " ScaledDotProductAttention ops; " + P.size_name + " makes " +
             std::to_string(P.visits.size()) + " layer visits per token");
    struct Inst {
        Node *sdpa = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *router = nullptr,
             *gate = nullptr, *up = nullptr, *down = nullptr, *conv_k = nullptr, *conv_v = nullptr,
             *conv_attn = nullptr, *conv_mlp = nullptr, *attn_sm = nullptr, *mlp_sm = nullptr;
    };
    std::vector<Inst> inst(P.visits.size());
    std::map<int, size_t> visit_of_slot;
    for (size_t i = 0; i < P.visits.size(); ++i)
        visit_of_slot[P.visits[i].slot] = i;
    Node* dist = nullptr;  // the relative distance (shared by every visit)
    Node* log_node = nullptr;
    for (const auto& op : ops)
        if (is(op.get(), "Log")) {
            if (log_node)
                fail("more than one Log op (the log scaling is computed once)");
            log_node = op.get();
        }
    if (!log_node)
        fail("no Log op (the full layers' log scaling)");
    std::set<Node*> clips_seen;
    double static_div = std::nan(""), dyn_div = std::nan("");

    for (Node* s : sdpas) {
        const std::string sn = describe(s);
        auto rd = [&](size_t in, const char* what) {
            Node* rv = ink_need(s->get_input_node_ptr(in), true, 8, [](Node* n) { return is(n, "ReadValue"); },
                                sn + ": the " + what + " cache state");
            return slot_of_read(rv);
        };
        const auto [kslot, kkind] = rd(1, "key");
        const auto [vslot, vkind] = rd(2, "value");
        if (kkind != InkStateKind::Key || vkind != InkStateKind::Value || kslot != vslot)
            fail(sn + " reads " + kind_name(kkind) + " state of slot " + std::to_string(kslot) + " as keys and " +
                 kind_name(vkind) + " state of slot " + std::to_string(vslot) + " as values");
        auto vit = visit_of_slot.find(kslot);
        if (vit == visit_of_slot.end())
            fail(sn + ": slot " + std::to_string(kslot) + " is no visit");
        const size_t vi = vit->second;
        InkVisit& V = P.visits[vi];
        Inst& X = inst[vi];
        if (X.sdpa)
            fail("two SDPA ops read the KV states of slot " + std::to_string(kslot));
        X.sdpa = s;
        const int L = V.layer;
        const InkLayer& l = P.layers[size_t(L)];
        const std::string at = "layer " + std::to_string(L) + " pass " + std::to_string(V.pass) + " (slot " +
                               std::to_string(V.slot) + ")";
        // the layer of the q projection must be the slot's layer
        Node* q = ink_need(s->get_input_node_ptr(0), true, 12, [&](Node* n) {
            return is(n, "MatMul") && weight_in(W, n).find(".self_attn.q_proj.linear.weight") != std::string::npos;
        }, sn + ": the q projection");
        if (weight_in(W, q) != l.q.module)
            fail(sn + " (KV slot " + std::to_string(kslot) + " = " + at + ") takes its queries from '" +
                 weight_in(W, q) + "'");
        X.q = q;
        X.k = ink_need(s->get_input_node_ptr(1), true, 16, mod_is("MatMul", l.k.module), at + ": the k projection");
        X.v = ink_need(s->get_input_node_ptr(2), true, 16, mod_is("MatMul", l.v.module), at + ": the v projection");
        ink_need(s->get_input_node_ptr(5), true, 6, mod_is("MatMul", l.sink.module), at + ": the sink projection");
        ink_need(s->get_input_node_ptr(3), true, 10, mod_is("MatMul", l.rel_proj.name), at + ": the rel bias proj");
        ink_need(s->get_input_node_ptr(3), true, 14, mod_is("MatMul", l.rel.module), at + ": the rel bias linear");
        X.o = ink_need(s, false, 8, mod_is("MatMul", l.o.module), at + ": the o projection");
        ink_need(X.o, true, 8, mod_is("MatMul", l.o_gate.module), at + ": the output gate");
        X.router = ink_need(s, false, 60, mod_is("MatMul", l.router.name), at + ": the router");
        X.gate = ink_need(X.router, false, 40, mod_is("GroupedMatMul", l.gate.w.module), at + ": the expert gate");
        X.up = ink_need(X.router, false, 40, mod_is("GroupedMatMul", l.up.w.module), at + ": the expert up");
        X.down = ink_need(X.gate, false, 20, mod_is("GroupedMatMul", l.down.w.module), at + ": the expert down");

        // SDPA: 6 inputs, not causal (masks are explicit), scale 1/sqrt(head_dim)
        if (s->get_input_size() != 6)
            fail(sn + " has " + std::to_string(s->get_input_size()) + " inputs; expected q, k, v, mask, scale, sink");
        auto sd = ov::as_type<const ov::op::v13::ScaledDotProductAttention>(s);
        if (!sd || sd->get_causal())
            fail(sn + " is causal or not opset13 SDPA (the export passes explicit masks)");
        P.c.attn_scale = scalar_of(s->get_input_node_ptr(4));
        ink_expect(at + " attention scale", P.c.attn_scale, 1.0 / std::sqrt(double(HD)));

        // q, k and rel clips; v norm (its eps is in the global RMSNorm check)
        Node* qmin = ink_need(s->get_input_node_ptr(0), true, 4, is_f32_minimum, at + ": the q L2 clip");
        P.c.qk_clip = clip_threshold(qmin, at + " q clip");
        ink_expect(at + " q L2 clip threshold", P.c.qk_clip, kInkQkClip);
        ink_need(qmin, true, 4, mod_is("Multiply", l.q_scale.name), at + ": the q learned scale");
        Node* kmin = ink_need(s->get_input_node_ptr(1), true, 8, is_f32_minimum, at + ": the k L2 clip");
        ink_expect(at + " k L2 clip threshold", clip_threshold(kmin, at + " k clip"), kInkQkClip);
        Node* rmin = ink_need(s->get_input_node_ptr(3), true, 10, is_f32_minimum, at + ": the rel L2 clip");
        P.c.rel_clip = clip_threshold(rmin, at + " rel clip");
        ink_expect(at + " rel L2 clip threshold", P.c.rel_clip, kInkRelClip);
        ink_need(rmin, true, 4, mod_is("Multiply", l.rel_scale.name), at + ": the rel learned scale");
        P.c.clip_eps = kInkEps;
        for (Node* m : {qmin, kmin, rmin})
            if (!clips_seen.insert(m).second)
                fail(at + ": an L2 clip shared with another visit");
        // v: unweighted RMSNorm right before the cache (no clip)
        if (ink_find(s->get_input_node_ptr(2), true, 8, is_f32_minimum, at + ": v").node)
            fail(at + ": the values are clipped; HF normalises them (unweighted RMSNorm)");
        ink_need(s->get_input_node_ptr(2), true, 9, [](Node* n) { return is(n, "Sqrt"); }, at + ": the value norm");

        // log scaling: full visits only (q and rel states)
        const bool q_log = ink_find(s->get_input_node_ptr(0), true, 8, [&](Node* n) { return n == log_node; },
                                    at + ": q log scaling").node != nullptr;
        const bool r_log = ink_find(s->get_input_node_ptr(3), true, 16, [&](Node* n) { return n == log_node; },
                                    at + ": rel log scaling").node != nullptr;
        if (q_log != V.full || r_log != V.full)
            fail(at + (V.full ? " (full attention) lacks" : " (sliding attention) has") +
                 " the log scaling of its " + (q_log != V.full ? "queries" : "relative states"));

        // the mask and rel bias: Add(Select(dist < 0 | dist >= extent, 0, gather(rel_logits, clamp(dist))),
        //                           Select(dist >= 0 & mask > 0 [& dist < window], 0, -inf))
        {
            Node* add = s->get_input_node_ptr(3);
            if (!is(add, "Add"))
                fail(at + ": the SDPA mask input is not Add(rel bias, mask)");
            Node* bias = nullptr;
            Node* mask = nullptr;
            for (size_t i = 0; i < 2; ++i) {
                Node* x = add->get_input_node_ptr(i);
                while (is(x, "Unsqueeze") || is(x, "Reshape"))
                    x = x->get_input_node_ptr(0);
                if (is(x, "Select") && is(x->get_input_node_ptr(2), "GatherElements"))
                    bias = x;
                else if (is(x, "Select"))
                    mask = x;
            }
            if (!bias || !mask)
                fail(at + ": the SDPA mask input is not Add(rel bias, mask)");
            // rel bias outside [0, extent): 0
            Node* orr = bias->get_input_node_ptr(0);
            if (!is(orr, "BitwiseOr") || scalar_of(bias->get_input_node_ptr(1)) != 0.0)
                fail(at + ": the rel bias is not zeroed outside its extent");
            int64_t extent = -1;
            bool neg = false;
            for (size_t i = 0; i < 2; ++i) {
                Node* c = orr->get_input_node_ptr(i);
                Node* d = c->get_input_node_ptr(0);
                if (dist && d != dist)
                    fail(at + ": the rel bias uses another relative distance than the other visits");
                dist = d;
                if (is(c, "Less") && scalar_of(c->get_input_node_ptr(1)) == 0)
                    neg = true;
                else if (is(c, "GreaterEqual"))
                    extent = int64_t(scalar_of(c->get_input_node_ptr(1)));
                else
                    fail(at + ": the rel bias range test " + describe(c));
            }
            const int64_t want_extent = V.full ? size->rel_extent : size->window;
            if (!neg || extent != want_extent)
                fail(at + ": the rel bias covers distance 0 .. " + std::to_string(extent) + "-1; HF uses " +
                     std::to_string(want_extent) + (V.full ? " (rel_extent)" : " (the window)"));
            // the gather index clamp(dist, 0, extent - 1): Minimum(Maximum(dist, 0), extent - 1), or one Clamp when
            // OpenVINO folded the two (the real model: window == rel_extent == 1024)
            Node* idx = bias->get_input_node_ptr(2)->get_input_node_ptr(1);
            Node* mn = ink_need(idx, true, 3, [](Node* n) { return is(n, "Minimum") || is(n, "Clamp"); },
                                at + ": the rel bias index");
            bool clamp_ok = false;
            if (auto cl = ov::as_type<const ov::op::v0::Clamp>(mn)) {
                clamp_ok = cl->get_min() == 0 && cl->get_max() == double(extent - 1) && mn->get_input_node_ptr(0) == dist;
            } else {
                Node* mx = nullptr;
                clamp_ok = scalar_operand(mn, &mx) == double(extent - 1) && is(mx, "Maximum") &&
                           scalar_operand(mx) == 0 && mx->get_input_node_ptr(0) == dist;
            }
            if (!clamp_ok)
                fail(at + ": the rel bias index is not clamp(distance, 0, " + std::to_string(extent - 1) + ")");
            // the mask: causal, attention_mask, and the window on sliding visits
            if (scalar_of(mask->get_input_node_ptr(1)) != 0 ||
                !(scalar_of(mask->get_input_node_ptr(2)) <= -1e38))
                fail(at + ": the mask is not where(allowed, 0, -inf)");
            bool causal = false, padding = false;
            int64_t window = 0;
            std::vector<Node*> todo{mask->get_input_node_ptr(0)};
            for (int guard = 0; !todo.empty() && guard < 16; ++guard) {
                Node* x = todo.back();
                todo.pop_back();
                if (is(x, "BitwiseAnd")) {
                    todo.push_back(x->get_input_node_ptr(0));
                    todo.push_back(x->get_input_node_ptr(1));
                } else if (is(x, "Unsqueeze")) {
                    todo.push_back(x->get_input_node_ptr(0));
                } else if (is(x, "GreaterEqual") && x->get_input_node_ptr(0) == dist &&
                           scalar_of(x->get_input_node_ptr(1)) == 0) {
                    causal = true;
                } else if (is(x, "Less") && x->get_input_node_ptr(0) == dist) {
                    window = int64_t(scalar_of(x->get_input_node_ptr(1)));
                } else if (is(x, "Greater") && scalar_of(x->get_input_node_ptr(1)) == 0 &&
                           ink_find(x, true, 2, [&](Node* n) { return n == param.at("attention_mask"); },
                                    "mask").node) {
                    padding = true;
                } else {
                    fail(at + ": unexpected mask term " + describe(x));
                }
            }
            if (!causal || !padding)
                fail(at + ": the mask is not causal (distance >= 0) and attention_mask > 0");
            if (V.full ? window != 0 : window != size->window)
                fail(at + (V.full ? ": a full attention visit with a window of " + std::to_string(window)
                                  : ": the window is " + std::to_string(window) + " keys; HF uses " +
                                        std::to_string(size->window)));
        }

        // k/v convolutions: static (sliding) or dynamic (full), their residual and divisor
        for (int kv = 0; kv < 2; ++kv) {
            Node* mm = kv ? X.v : X.k;
            const char* nm = kv ? "v" : "k";
            const double div = divisor_near(s->get_input_node_ptr(1 + kv), true, 10, at + " " + nm + " conv divisor");
            if (V.full) {
                ink_expect(at + " " + nm + " dynamic conv divisor (sqrt(2K+1))", div, std::sqrt(2.0 * K + 1));
                dyn_div = div;
                const Linear& dyn = kv ? l.v_dyn : l.k_dyn;
                const F32Tensor& st = kv ? l.v_static : l.k_static;
                Node* d = ink_need(s->get_input_node_ptr(1 + kv), true, 10, [](Node* n) {
                    return is(n, "Divide") && !std::isnan(scalar_of(n->get_input_node_ptr(1)));
                }, at + " conv");
                ink_need(d, true, 14, mod_is("MatMul", dyn.module), at + ": the " + nm + " dynamic conv weights");
                ink_need(d, true, 14, [&](Node* n) { return weight_in(W, n) == st.name; },
                         at + ": the " + nm + " conv static taps");
            } else {
                ink_expect(at + " " + nm + " conv divisor (sqrt(K+1))", div, std::sqrt(K + 1.0));
                static_div = div;
                Node* gc = ink_need(mm, false, 6, mod_is("GroupConvolution", (kv ? l.v_conv : l.k_conv).name),
                                    at + ": the " + nm + " conv");
                (kv ? X.conv_v : X.conv_k) = gc;
                ink_expect(at + " " + nm + " conv divisor after the conv", divisor_near(gc, false, 4, at + " conv"),
                           std::sqrt(K + 1.0));
            }
        }
        // post-attention and post-MLP convs
        X.conv_attn = ink_need(X.o, false, 6, mod_is("GroupConvolution", l.conv_attn.name), at + ": the post-attention conv");
        ink_expect(at + " post-attention conv divisor (sqrt(K+1))", divisor_near(X.conv_attn, false, 4, at),
                   std::sqrt(K + 1.0));
        X.conv_mlp = ink_need(X.down, false, 24, mod_is("GroupConvolution", l.conv_mlp.name), at + ": the post-MLP conv");
        ink_expect(at + " post-MLP conv divisor (sqrt(K+1))", divisor_near(X.conv_mlp, false, 4, at),
                   std::sqrt(K + 1.0));

        // router: f32 logits, sigmoid, + bias for the ranking, top-k, / (sum + eps) * route_scale
        {
            ink_need(X.router, false, 1, [](Node* n) { return is(n, "Sigmoid"); }, at + ": the router sigmoid");
            ink_need(X.router, false, 3, mod_is("Add", l.router_bias.name), at + ": the router bias");
            Node* tk = ink_need(X.router, false, 4, [](Node* n) { return is(n, "TopK"); }, at + ": the router top-k");
            auto tkb = ov::as_type<const ov::op::util::TopKBase>(tk);
            if (!tkb || tkb->get_mode() != ov::op::TopKMode::MAX)
                fail(at + ": the router top-k does not take the largest scores");
            P.c.top_k = int64_t(scalar_of(tk->get_input_node_ptr(1)));
            if (P.c.top_k != size->top_k)
                fail(at + ": the router keeps " + std::to_string(P.c.top_k) + " experts; HF " +
                     std::to_string(size->top_k));
            Node* sc = ink_need(X.router, false, 12, [](Node* n) {
                return is(n, "Multiply") && n->get_output_element_type(0) == ov::element::f32 &&
                       !std::isnan(scalar_operand(n));
            }, at + ": the route scale");
            P.c.route_scale = scalar_operand(sc);
            ink_expect(at + " route scale", P.c.route_scale, kInkRouteScale);
            Node* ep = ink_need(X.router, false, 12, [](Node* n) {
                return is(n, "Add") && n->get_output_element_type(0) == ov::element::f32 &&
                       !std::isnan(scalar_operand(n));
            }, at + ": the router eps");
            P.c.router_eps = scalar_operand(ep);
            // HF adds 1e-20 to a sum of sigmoids (always > 0); the export stores 0 (an f32 1e-20 lost on the way)
            if (P.c.router_eps != 0 && !same_value(P.c.router_eps, kInkRouterEps))
                fail(at + ": the router normalisation eps is " + fmt(P.c.router_eps) + "; HF adds 1e-20 (0 accepted)");
        }
        // SwiGLU softcaps: tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25
        P.c.gate_softcap = softcap_after(X.gate, at + " gate softcap");
        ink_expect(at + " gate softcap", P.c.gate_softcap, kInkGateCap);
        ink_need(X.gate, false, 3, [](Node* n) { return is(n, "Sigmoid"); }, at + ": sigmoid(gate)");
        P.c.up_softcap = softcap_after(X.up, at + " up softcap");
        ink_expect(at + " up softcap", P.c.up_softcap, kInkUpCap);

        // block attention residuals
        auto residual = [&](Node* from, bool back, int depth, const std::string& query, const std::string& what) {
            Residual r;
            ink_need(from, back, depth, [&](Node* n) {
                Residual t;
                if (!residual_of(n, W, t) || t.query != query)
                    return false;
                r = t;
                return true;
            }, at + ": " + what);
            return r;
        };
        if (L > 0) {
            Residual r = residual(X.q, true, 40, l.attn_query.name, "attention_input");
            X.attn_sm = r.softmax;
            if (r.queries != V.attn_queries || r.stack != V.attn_stack)
                fail(at + ": attention_input mixes " + std::to_string(r.stack) + " states with " +
                     std::to_string(r.queries) + " queries; HF " + std::to_string(V.attn_stack) + " with " +
                     std::to_string(V.attn_queries) + " (block states " + std::to_string(V.stored_before) + " + input)");
            if (V.full) {  // q, k, v take outputs 0, 1, 2 of its Split
                Node* mm2 = consumers(r.softmax).size() == 1 ? consumers(r.softmax)[0] : nullptr;
                for (int j = 0; j < 3; ++j) {
                    Node* proj = j == 0 ? X.q : j == 1 ? X.k : X.v;
                    Hit sp = ink_find(proj, true, 40, [&](Node* n) {
                        return is(n, "Split") && n->get_input_node_ptr(0) == mm2;
                    }, at + ": attention_input split");
                    if (!sp.node || sp.port != j)
                        fail(at + ": the " + std::string("qkv").substr(size_t(j), 1) +
                             " input is not attention_input's output " + std::to_string(j));
                }
            }
        } else if (ink_find(X.q, true, 40, [&](Node* n) { Residual t; return residual_of(n, W, t); },
                            at + ": attention_input").node) {
            fail(at + ": layer 0 mixes block states before attention; HF uses its input as is");
        }
        {
            Residual r = residual(s, false, 40, l.mlp_query.name, "mlp_input");
            X.mlp_sm = r.softmax;
            if (r.queries != 1 || r.stack != V.mlp_stack)
                fail(at + ": mlp_input mixes " + std::to_string(r.stack) + " states; HF " +
                     std::to_string(V.mlp_stack) + (V.boundary ? " (a block boundary: its input is kept)" : ""));
            if (!ink_find(X.conv_attn, false, 10, [&](Node* n) { return n == r.softmax; }, at + ": mlp_input").node)
                fail(at + ": the post-attention conv does not reach mlp_input");
        }
        // message gates (passes after the first): q/k/v from the projections' inputs, mlp before the router
        Node* msg_down[4] = {};
        for (int g = 0; g < 4; ++g) {
            Node* from = g == 0 ? X.q : g == 1 ? X.k : g == 2 ? X.v : X.router;
            if (!l.loop)
                break;
            msg_down[g] = ink_find(from, true, 14, mod_is("MatMul", l.msg[g].down.module),
                                   at + ": the " + kGate[g] + " message gate").node;
            if ((msg_down[g] != nullptr) != (V.pass > 0))
                fail(at + (V.pass > 0 ? ": no " : ": a ") + kGate[g] + " message gate" +
                     (V.pass > 0 ? " (HF gates every pass after the first)" : " in the first pass"));
            if (msg_down[g]) {
                ink_need(msg_down[g], false, 2, mod_is("MatMul", l.msg[g].forget.name), at + ": forget gate");
                ink_need(msg_down[g], false, 2, mod_is("MatMul", l.msg[g].message.name), at + ": message gate");
            }
        }
        if (V.pass > 0) {
            Residual r = residual(msg_down[0], true, 16, P.message_query.name, "message_input");
            if (r.row != V.msg_query || r.queries != 4 || r.stack != V.msg_stack)
                fail(at + ": message_input uses query row " + std::to_string(r.row) + " over " +
                     std::to_string(r.stack) + " states; HF row " + std::to_string(V.msg_query) + " over " +
                     std::to_string(V.msg_stack));
        }
    }
    // attention_input shared between passes: only for the first loop layer (identical inputs after the restart)
    for (size_t i = 0; i < P.visits.size(); ++i) {
        InkVisit& V = P.visits[i];
        if (V.pass == 0 || !inst[i].attn_sm)
            continue;
        const Node* first = inst[visit_of_slot.at(V.layer)].attn_sm;
        V.shares_attn_input = inst[i].attn_sm == first;
        if (V.shares_attn_input && V.layer != P.loop_start)
            fail("layer " + std::to_string(V.layer) + " pass " + std::to_string(V.pass) +
                 " shares its attention_input with pass 0; HF's passes differ after the first loop layer");
    }

    // 8. every state variable is read and written by its own visit
    for (const InkState& st : P.states) {
        const size_t vi = visit_of_slot.at(st.slot);
        const InkVisit& V = P.visits[vi];
        const Inst& X = inst[vi];
        const InkLayer& l = P.layers[size_t(V.layer)];
        const std::string at = "state '" + st.id + "' (layer " + std::to_string(V.layer) + " pass " +
                               std::to_string(V.pass) + ")";
        Node* want = nullptr;
        std::string module;
        const char* type = "MatMul";
        switch (st.kind) {
        case InkStateKind::Key:
        case InkStateKind::ConvK: want = X.k; module = l.k.module; break;
        case InkStateKind::Value:
        case InkStateKind::ConvV: want = X.v; module = l.v.module; break;
        case InkStateKind::ConvAttn: want = X.o; module = l.o.module; break;
        case InkStateKind::ConvMlp: want = X.down; module = l.down.w.module; type = "GroupedMatMul"; break;
        }
        Node* as = assign_of.at({st.slot, st.kind});
        Node* got = ink_need(as, true, 24, mod_is(type, module), at + ": what its Assign stores");
        if (got != want)
            fail(at + " stores the output of another visit's " + module);
        Node* rv = read_of.at({st.slot, st.kind});
        Node* reader = nullptr;
        Node* expect = nullptr;
        switch (st.kind) {
        case InkStateKind::Key:
        case InkStateKind::Value:
            continue;  // the SDPA was found through them
        case InkStateKind::ConvK:
        case InkStateKind::ConvV:
            if (V.full) {
                reader = ink_need(rv, false, 24, [](Node* n) { return is(n, "ScaledDotProductAttention"); }, at);
                expect = X.sdpa;
            } else {
                reader = ink_need(rv, false, 4, [](Node* n) { return is(n, "GroupConvolution"); }, at);
                expect = st.kind == InkStateKind::ConvK ? X.conv_k : X.conv_v;
            }
            break;
        case InkStateKind::ConvAttn:
            reader = ink_need(rv, false, 4, [](Node* n) { return is(n, "GroupConvolution"); }, at);
            expect = X.conv_attn;
            break;
        case InkStateKind::ConvMlp:
            reader = ink_need(rv, false, 4, [](Node* n) { return is(n, "GroupConvolution"); }, at);
            expect = X.conv_mlp;
            break;
        }
        if (reader != expect)
            fail(at + " is read by " + describe(reader) + ", not by its visit's " + kind_name(st.kind) + " op");
    }

    // 9. graph-wide: counts per visit, every RMSNorm and clip eps, the log scaling, the relative distance source
    {
        const size_t nv = P.visits.size();
        auto need_count = [&](const char* t, size_t want) {
            const size_t got = type_count.count(t) ? type_count.at(t) : 0;
            if (got != want)
                fail(std::to_string(got) + " " + t + " ops; the " + P.size_name + " structure has " +
                     std::to_string(want));
        };
        need_count("GroupedMatMul", 3 * nv);  // gate, up, down
        need_count("TopK", 2 * nv);           // routing + the token grouping's sort (dropped: one token per step)
        need_count("CumSum", nv);
        need_count("ScatterElementsUpdate", nv);
        size_t n_minimum_f32 = 0;
        for (const auto& op : ops) {
            Node* n = op.get();
            if (is_f32_minimum(n))
                ++n_minimum_f32;
            if (is(n, "Sqrt")) {  // every RMSNorm (weighted or not): rsqrt(mean(x^2) + eps)
                Node* other = nullptr;
                const double eps = is(n->get_input_node_ptr(0), "Add")
                                       ? scalar_operand(n->get_input_node_ptr(0), &other) : std::nan("");
                if (!other || !is(other, "ReduceMean"))
                    fail(describe(n) + " is not sqrt(mean(x^2) + eps)");
                ink_expect("RMSNorm eps at " + describe(n), eps, kInkEps);
                P.c.norm_eps = eps;
            }
        }
        if (n_minimum_f32 != clips_seen.size())
            fail(std::to_string(n_minimum_f32) + " float Minimum ops, of which " + std::to_string(clips_seen.size()) +
                 " are the q/k/rel L2 clips; the others are unknown");
        // log scaling: 1 + alpha * log(max((position_ids + 1) / floor, 1))
        Node* mx = log_node->get_input_node_ptr(0);
        Node* dv = nullptr;
        if (!is(mx, "Maximum") || scalar_operand(mx, &dv) != 1.0 || !is(dv, "Divide"))
            fail("the log scaling is not log(max(x / floor, 1))");
        P.c.log_floor = scalar_of(dv->get_input_node_ptr(1));
        ink_expect("log scaling floor (log_scaling_n_floor)", P.c.log_floor, double(size->log_floor));
        Node* pos = ink_need(dv->get_input_node_ptr(0), true, 3, [](Node* n) { return is(n, "Add"); }, "log scaling");
        Node* pin = nullptr;
        if (scalar_operand(pos, &pin) != 1.0 || pin != param.at("position_ids"))
            fail("the log scaling does not read position_ids + 1");
        const auto lc = consumers(log_node);
        if (lc.size() != 1 || !is(lc[0], "Multiply"))
            fail("the log is not multiplied by alpha");
        P.c.log_alpha = scalar_operand(lc[0]);
        ink_expect("log scaling alpha", P.c.log_alpha, kInkLogAlpha);
        const auto ac = consumers(lc[0]);
        if (ac.size() != 1 || !is(ac[0], "Add") || scalar_operand(ac[0]) != 1.0)
            fail("the log scaling is not 1 + alpha * log(...)");
        // position_ids feed nothing else
        if (consumers(param.at("position_ids")).size() != 1)
            fail("position_ids is used beyond the log scaling");
        // relative distance: the cached length of a key state + i
        if (!dist || !is(dist, "Subtract"))
            fail("the relative distance is not q_position - k_position");
        Node* rv = ink_need(dist, true, 8, [](Node* n) { return is(n, "ReadValue"); }, "relative distance");
        P.distance_state = ov::as_type<const ov::op::util::ReadValueBase>(rv)->get_variable_id();
        if (var_of.at(P.distance_state).second != InkStateKind::Key)
            fail("the relative distance counts from '" + P.distance_state + "', not a key cache");
        P.c.static_conv_div = static_div;
        P.c.dynamic_conv_div = dyn_div;
    }

    // 10. embedding, final residual, head and the logit softcap; GenAI's slice
    {
        Node* emb = nullptr;
        for (const auto& op : ops)
            if (is(op.get(), "Gather") && weight_in(W, op.get()) == P.embed.module)
                emb = op.get();
        if (!emb || ink_find(emb, true, 3, [&](Node* n) { return n == param.at("input_ids"); }, "embedding").node ==
                        nullptr)
            fail("the embedding is not a Gather of input_ids rows");
        ink_need(emb, false, 8, mod_is("Multiply", P.embed_norm.name), "the embedding norm");
        // logits = tanh(head(x) / cap) * cap
        Node* mul = result->get_input_node_ptr(0);
        Node* th = nullptr;
        const double cap_out = is(mul, "Multiply") ? scalar_operand(mul, &th) : std::nan("");
        if (!th || !is(th, "Tanh") || !is(th->get_input_node_ptr(0), "Divide"))
            fail("the logits are not tanh(head(x) / cap) * cap");
        Node* div = th->get_input_node_ptr(0);
        P.c.logit_softcap = cap_out;
        ink_expect("logit softcap", cap_out, kInkLogitCap);
        ink_expect("logit softcap divisor", scalar_of(div->get_input_node_ptr(1)), kInkLogitCap);
        Node* head = div->get_input_node_ptr(0);
        if (!is(head, "MatMul") || weight_in(W, head) != P.lm_head.module)
            fail("the logit softcap does not read the lm_head MatMul");
        const auto& ops0 = result->get_output_partial_shape(0);
        if (!(ops0.rank().is_static() && ops0.size() == 3 && ops0[2].is_static() && ops0[2].get_length() == P.vocab))
            fail("logits shape " + ops0.to_string() + " is not [batch, seq, " + std::to_string(P.vocab) + "]");
        // the head's input: the final norm, optionally behind GenAI's Slice of the last position. A Gather there is
        // the bucketed export's index_select of the real positions (--prefill-buckets), which this plugin does not take.
        Node* x = head->get_input_node_ptr(0);
        for (int i = 0; i < 4; ++i) {
            if (is(x, "Gather"))
                fail("a Gather (" + x->get_friendly_name() + ") feeds the lm_head: the bucketed export "
                     "(--prefill-buckets index_select of the real positions); export with --attention sdpa and "
                     "without --prefill-buckets");
            if (is(x, "Slice") || is(x, "StridedSlice")) {
                P.last_only = true;
                x = x->get_input_node_ptr(0);
                continue;
            }
            if (is(x, "Convert") || is(x, "Reshape") || is(x, "Squeeze") || is(x, "Unsqueeze")) {
                x = x->get_input_node_ptr(0);
                continue;
            }
            break;
        }
        if (!is(x, "Multiply") || weight_in(W, x) != P.final_norm.name)
            fail("the lm_head input is not the final RMSNorm (found " + describe(x) + ")");
        Residual r;
        int stored_end = 0;
        for (const auto& v : P.visits)
            stored_end = v.stored_before + (v.boundary ? 1 : 0);
        Hit fh = ink_find(x, true, 12, [&](Node* n) {
            Residual t;
            if (!residual_of(n, W, t) || t.query != P.final_query.name)
                return false;
            r = t;
            return true;
        }, "final_input");
        if (!fh.node || r.queries != 1 || r.stack != stored_end + 1)
            fail("final_input mixes " + std::to_string(r.stack) + " states; HF " + std::to_string(stored_end + 1));
    }

    // summary
    size_t n_u8 = 0, n_exp = 0, n_f32 = 0, n_copies = 0;
    n_u8 = W.quant.size();
    n_exp = W.experts.size();
    n_f32 = W.f32.size();
    for (const auto& [n, t] : W.f32)
        n_copies += t.copies;
    uint64_t exp_max = 0;
    for (const auto& [n, e] : W.experts)
        exp_max = std::max<uint64_t>(exp_max, e.w.bytes());
    size_t n_full = 0;
    for (const auto& v : P.visits)
        n_full += v.full;
    std::ostringstream s;
    s << "Inkling (" << P.size_name << "): hidden=" << H << " layers=" << P.n_layers << " heads=" << NH << "/" << NKV
      << " head_dim=" << HD << " d_rel=" << P.d_rel << " conv_k=" << K << " experts=" << E << " top_k=" << P.c.top_k
      << " moe_inter=" << I << " gate_rank=" << P.gate_rank << " vocab=" << P.vocab << "/" << P.embed_rows
      << " loop=" << P.loop_start << ".." << P.loop_end - 1 << "x" << P.passes << " window=" << P.c.window
      << " rel_extent=" << P.c.rel_extent << "; " << P.visits.size() << " visits (" << n_full << " full), "
      << P.slots << " slots, " << P.states.size() << " states; weights: " << n_u8 << " u8, " << n_exp
      << " u4 expert tensors (largest " << exp_max << " B), " << n_f32 << " f32 (" << n_copies
      << " /copyN folded, " << P.f32_copy_bytes_dropped << " B); matched " << P.n_graph_ops << " graph ops";
    P.summary = s.str();
    return P;
}

}  // namespace ovvk
