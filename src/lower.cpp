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
#include "openvino/op/constant.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/util/read_value_base.hpp"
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

void Linear::read_scales(uint64_t first, uint64_t count, float* dst) const {
    switch (scale_type) {
    case ov::element::Type_t::f16: {
        const auto* p = static_cast<const uint16_t*>(scale) + first;
        for (uint64_t i = 0; i < count; ++i)
            dst[i] = f16::to_f32(p[i]);
        break;
    }
    case ov::element::Type_t::bf16: {
        const auto* p = static_cast<const uint16_t*>(scale) + first;
        for (uint64_t i = 0; i < count; ++i) {
            const uint32_t bits = uint32_t(p[i]) << 16;
            std::memcpy(dst + i, &bits, 4);
        }
        break;
    }
    case ov::element::Type_t::f32:
        std::memcpy(dst, static_cast<const float*>(scale) + first, count * 4);
        break;
    default:
        OPENVINO_THROW("VULKAN: ", module, ": unsupported scale type");
    }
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

}  // namespace ovvk
