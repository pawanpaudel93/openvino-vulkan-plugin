// Lowering checks: the unmodified model must be fully supported, and variants that the fused kernels would compute
// wrongly (a bias, scaled RoPE, extra scalings, a different rotation) must be rejected at compile_model with
// "cannot lower". The variants are made by editing a supported Qwen3 (dense) or Qwen3.5 (hybrid) IR in memory.
//   lower_test <model_dir> <path to libopenvino_vulkan_plugin.so>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/openvino.hpp"

namespace {

std::shared_ptr<ov::Node> by_name(const std::shared_ptr<ov::Model>& m, const std::string& name) {
    for (const auto& op : m->get_ordered_ops())
        if (op->get_friendly_name() == name)
            return op;
    throw std::runtime_error("no node named " + name);
}

std::shared_ptr<ov::Node> by_type(const std::shared_ptr<ov::Model>& m, const std::string& type) {
    for (const auto& op : m->get_ordered_ops())
        if (type == op->get_type_name())
            return op;
    throw std::runtime_error("no node of type " + type);
}

std::shared_ptr<ov::op::v0::Constant> scalar(float v) {
    return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {v});
}

// Puts op(out, c) between `out` and all its current consumers.
template <class Op>
void insert_after(const ov::Output<ov::Node>& out, const std::shared_ptr<ov::Node>& c) {
    const auto targets = out.get_target_inputs();
    auto n = std::make_shared<Op>(out, c);
    for (auto in : targets)
        in.replace_source_output(n);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model_dir> <libopenvino_vulkan_plugin.so>\n", argv[0]);
        return 2;
    }
    const std::string xml = std::string(argv[1]) + "/openvino_model.xml";
    ov::Core core;
    try {
        core.register_plugin(argv[2], "VULKAN");
    } catch (const std::exception&) {
        std::printf("note: VULKAN already registered by plugins.xml; using that entry\n");
    }
    int failures = 0;

    // the unmodified model: every node supported (query_model runs the lowering without touching the GPU)
    {
        auto m = core.read_model(xml);
        const auto supported = core.query_model(m, "VULKAN");
        const bool ok = supported.size() == m->get_ordered_ops().size();
        failures += !ok;
        std::printf("%-44s %s (%zu of %zu ops supported)\n", "unmodified model", ok ? "ACCEPTED OK" : "REJECTED FAIL",
                    supported.size(), m->get_ordered_ops().size());
    }

    // dense Qwen3 (__module.model.layers.N) or hybrid Qwen3.5 (__module.model.model.layers.N; layer 0 Gated DeltaNet,
    // layer 3 gated attention)
    bool hybrid = false;
    for (const auto& op : core.read_model(xml)->get_ordered_ops())
        hybrid |= op->get_friendly_name() == "__module.model.model.embed_tokens/ov_ext::embedding/Gather";
    const std::string M = hybrid ? "__module.model.model." : "__module.model.";
    const std::string LA = M + (hybrid ? "layers.3." : "layers.0.");  // a softmax attention layer
    const std::string LO = M + (hybrid ? "layers.7." : "layers.3.");  // an attention layer for the o_proj scaling
    const std::string LR = M + (hybrid ? "layers.7." : "layers.5.");  // its residual sum
    std::vector<std::pair<std::string, std::function<void(const std::shared_ptr<ov::Model>&)>>> variants = {
        {"q_proj bias (attention_bias=true)",
         [&](const auto& m) {
             auto mm = by_name(m, LA + "self_attn.q_proj/ov_ext::linear/MatMul");
             insert_after<ov::op::v1::Add>(mm->output(0), scalar(0.1f));
         }},
        {"RoPE attention factor (cos * 1.2)",
         [&](const auto& m) { insert_after<ov::op::v1::Multiply>(by_type(m, "Cos")->output(0), scalar(1.2f)); }},
        {"RoPE position scaling (positions * 0.25)",
         [&](const auto& m) {
             // Cos <- Concat <- ... <- MatMul(inv_freq, positions): scale the non-constant input
             auto mm = by_type(m, "Cos")->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
             while (std::string(mm->get_type_name()) != "MatMul")
                 mm = mm->input_value(0).get_node_shared_ptr();
             for (size_t i = 0; i < 2; ++i)
                 if (!ov::as_type_ptr<ov::op::v0::Constant>(mm->input_value(i).get_node_shared_ptr()) &&
                     std::string(mm->input_value(i).get_node()->get_type_name()) != "Broadcast") {
                     const auto src = mm->input_value(i);
                     auto mul = std::make_shared<ov::op::v1::Multiply>(src, scalar(0.25f));
                     mm->input(i).replace_source_output(mul);
                     break;
                 }
         }},
        {"rotate_half without the negation",
         [&](const auto& m) {
             auto neg = by_name(m, LA + "self_attn/aten::neg/Multiply");
             neg->input(1).replace_source_output(scalar(1.0f));
         }},
        {"embedding scaling (x * sqrt(hidden))",
         [&](const auto& m) {
             auto g = by_name(m, M + "embed_tokens/ov_ext::embedding/Gather");
             insert_after<ov::op::v1::Multiply>(g->output(0), scalar(32.0f));
         }},
        {"residual scaling (o_proj * 0.5)",
         [&](const auto& m) {
             auto mm = by_name(m, LO + "self_attn.o_proj/ov_ext::linear/MatMul");
             insert_after<ov::op::v1::Multiply>(mm->output(0), scalar(0.5f));
         }},
        {"residual stream scaling (x1 * 0.9)",
         [&](const auto& m) {
             auto o = by_name(m, LR + "self_attn.o_proj/ov_ext::linear/MatMul");
             auto add = o->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
             insert_after<ov::op::v1::Multiply>(add->output(0), scalar(0.9f));
         }},
        {"logit scaling (logits * 0.5)",
         [&](const auto& m) {
             auto mm = by_name(m, (hybrid ? "__module.model.lm_head" : "__module.lm_head") +
                                      std::string("/ov_ext::linear/MatMul"));
             insert_after<ov::op::v1::Multiply>(mm->output(0), scalar(0.5f));
         }},
    };
    if (hybrid) {
        const std::string L0 = M + "layers.0.linear_attn";
        variants.push_back({"linear_attn conv bias", [&, L0](const auto& m) {
                                insert_after<ov::op::v1::Add>(
                                    by_name(m, L0 + "/aten::_convolution/GroupConvolution")->output(0), scalar(0.1f));
                            }});
        variants.push_back({"linear_attn decay scaling (g * 0.5)", [&, L0](const auto& m) {
                                insert_after<ov::op::v1::Multiply>(by_name(m, L0 + "/aten::mul/Multiply_7")->output(0),
                                                                   scalar(0.5f));
                            }});
        variants.push_back({"linear_attn beta scaling (beta * 0.5)", [&, L0](const auto& m) {
                                insert_after<ov::op::v1::Multiply>(
                                    by_name(m, L0 + "/aten::sigmoid/Sigmoid")->output(0), scalar(0.5f));
                            }});
        variants.push_back({"linear_attn out_proj residual scaling", [&, L0](const auto& m) {
                                insert_after<ov::op::v1::Multiply>(
                                    by_name(m, L0 + ".out_proj/ov_ext::linear/MatMul")->output(0), scalar(0.5f));
                            }});
        variants.push_back({"linear_attn gated norm without silu(z)", [&, L0](const auto& m) {
                                auto sw = by_name(m, L0 + ".norm/aten::silu/Swish");
                                const auto targets = sw->output(0).get_target_inputs();
                                for (auto in : targets)
                                    in.replace_source_output(sw->input_value(0));
                            }});
        variants.push_back({"gated attention without the output gate", [&, L0](const auto& m) {
                                auto sg = by_name(m, LA + "self_attn/aten::sigmoid/Sigmoid");
                                const auto targets = sg->output(0).get_target_inputs();
                                auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1}, {1.0f});
                                auto b = std::make_shared<ov::op::v3::Broadcast>(
                                    one, std::make_shared<ov::op::v3::ShapeOf>(sg->input_value(0)));
                                for (auto in : targets)
                                    in.replace_source_output(b);
                            }});
        // the recurrence's reductions must sum over dk (axis -2 of [B, H, dk, dv]); dk == dv, so -1 still validates
        variants.push_back({"recurrence ReduceSum over dv, not dk", [](const auto& m) {
                                auto loop = ov::as_type_ptr<ov::op::v5::Loop>(by_type(m, "Loop"));
                                for (const auto& b : loop->get_function()->get_ordered_ops())
                                    if (std::string(b->get_type_name()) == "ReduceSum") {
                                        b->input(1).replace_source_output(ov::op::v0::Constant::create(
                                            ov::element::i64, ov::Shape{}, {int64_t(-1)}));
                                        return;
                                    }
                                throw std::runtime_error("no ReduceSum in the Loop body");
                            }});
        // the window kept as the next conv state: every other column of the last 2 * conv_k
        variants.push_back({"conv state slice with step 2", [&, L0](const auto& m) {
                                auto cat = by_name(m, L0 + "/aten::_convolution/GroupConvolution")->input_value(0);
                                for (auto in : cat.get_target_inputs()) {
                                    auto* sl = in.get_node();
                                    if (std::string(sl->get_type_name()) != "Slice")
                                        continue;
                                    sl->input(1).replace_source_output(
                                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {int64_t(-8)}));
                                    sl->input(3).replace_source_output(
                                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {int64_t(2)}));
                                    return;
                                }
                                throw std::runtime_error("no conv state Slice");
                            }});
        // the conv output keeps n + 1 columns instead of the last n
        variants.push_back({"conv output slice keeps n + 1 columns", [&, L0](const auto& m) {
                                auto gc = by_name(m, L0 + "/aten::_convolution/GroupConvolution");
                                auto* sl = gc->output(0).get_target_inputs().begin()->get_node();
                                auto start = sl->input_value(1);
                                sl->input(1).replace_source_output(std::make_shared<ov::op::v1::Subtract>(
                                    start, ov::op::v0::Constant::create(start.get_element_type(), ov::Shape{1}, {1})));
                            }});
        // RoPE positions = arange(new tokens) without the cached length: neither form the plugin supports
        variants.push_back({"rotary positions without the cached length", [](const auto& m) {
                                std::shared_ptr<ov::Node> bc;
                                for (const auto& op : m->get_ordered_ops())
                                    if (std::string(op->get_type_name()) == "Broadcast" &&
                                        op->get_friendly_name().find("aten::expand") != std::string::npos &&
                                        op->get_output_partial_shape(0).rank().get_length() == 3)
                                        bc = op;
                                if (!bc)
                                    throw std::runtime_error("no positions Broadcast");
                                auto x = bc->input_value(0).get_node_shared_ptr();
                                while (std::string(x->get_type_name()) != "Add")
                                    x = x->input_value(0).get_node_shared_ptr();
                                for (size_t i = 0; i < 2; ++i)
                                    if (std::string(x->input_value(i).get_node()->get_type_name()) == "Range") {
                                        const auto targets = x->output(0).get_target_inputs();
                                        for (auto in : targets)
                                            in.replace_source_output(x->input_value(i));
                                        return;
                                    }
                                throw std::runtime_error("no Range in the positions");
                            }});
        // more value than key heads (Qwen3.5-27B: 48 / 16): q and k are repeated per value head as repeat_interleave
        // (h / r); only IRs with such a repeat get these variants
        auto repeat_gather = [](const std::shared_ptr<ov::Model>& m, size_t which) -> std::shared_ptr<ov::Node> {
            auto loop = by_type(m, "Loop");
            auto x = loop->input_value(2 + which).get_node_shared_ptr();
            for (int i = 0; i < 40 && x->get_input_size(); ++i, x = x->input_value(0).get_node_shared_ptr())
                if (std::string(x->get_type_name()) == "Gather" && x->get_input_partial_shape(0).rank().is_static() &&
                    x->get_input_partial_shape(0).size() == 4)
                    return x;
            return nullptr;
        };
        if (repeat_gather(core.read_model(xml), 1)) {
            variants.push_back({"k heads repeated as tile (h % nk)", [repeat_gather](const auto& m) {
                                    auto g = repeat_gather(m, 1);
                                    const int64_t nk = g->get_input_partial_shape(0)[2].get_length();
                                    const int64_t nv = g->get_output_partial_shape(0)[2].get_length();
                                    std::vector<int64_t> idx;
                                    for (int64_t h = 0; h < nv; ++h)
                                        idx.push_back(h % nk);
                                    g->input(1).replace_source_output(
                                        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{size_t(nv)}, idx));
                                }});
            // the repeat Gather on k removed; the value heads still get nv k heads (as a Concat tile, so the graph
            // stays valid), but lowering must see that k reaches the recurrence without the repeat
            variants.push_back({"k head repeat removed (k tiled by Concat)", [repeat_gather](const auto& m) {
                                    auto gk = repeat_gather(m, 1);
                                    const int64_t nk = gk->get_input_partial_shape(0)[2].get_length();
                                    const int64_t nv = gk->get_output_partial_shape(0)[2].get_length();
                                    ov::OutputVector parts(size_t(nv / nk), gk->input_value(0));
                                    auto cat = std::make_shared<ov::op::v0::Concat>(parts, 2);
                                    const auto targets = gk->output(0).get_target_inputs();
                                    for (auto in : targets)
                                        in.replace_source_output(cat);
                                }});
        }
    }
    if (hybrid) {
        // a declared state shape the engine does not allocate (the graph still validates: the dimension is dynamic);
        // get_state/set_state copy the declared shape, so lowering must refuse it
        auto redeclare = [](const std::shared_ptr<ov::Model>& m, const std::string& prefix, size_t axis) {
            for (const auto& v : m->get_variables())
                if (v->get_info().variable_id.rfind(prefix, 0) == 0) {
                    ov::PartialShape ps = v->get_info().data_shape;
                    ps[axis] = ov::Dimension::dynamic();
                    v->update_data_shape(ps);
                    return;
                }
            throw std::runtime_error("no state variable " + prefix);
        };
        variants.push_back({"conv state channels not declared",
                            [redeclare](const auto& m) { redeclare(m, "cache_params.past.conv.0", 1); }});
        variants.push_back({"key cache heads not declared",
                            [redeclare](const auto& m) { redeclare(m, "cache_params.past.key.0", 1); }});
    }
    // asymmetric weights: the zero point's Subtract (Convert(w) - Convert(zero_point)) of the first such weight
    auto zp_subtract = [](const std::shared_ptr<ov::Model>& m) -> std::shared_ptr<ov::Node> {
        for (const auto& op : m->get_ordered_ops()) {
            if (std::string(op->get_type_name()) != "Subtract")
                continue;
            auto z = op->input_value(1).get_node_shared_ptr();
            while (std::string(z->get_type_name()) == "Convert")
                z = z->input_value(0).get_node_shared_ptr();
            const std::string n = z->get_friendly_name();
            if (n.size() > 11 && n.compare(n.size() - 11, 11, "/zero_point") == 0)
                return op;
        }
        return nullptr;
    };
    if (zp_subtract(core.read_model(xml))) {
        variants.push_back({"zero point dropped (u8/u4 used as signed)", [zp_subtract](const auto& m) {
                                auto sub = zp_subtract(m);
                                const auto targets = sub->output(0).get_target_inputs();
                                for (auto in : targets)
                                    in.replace_source_output(sub->input_value(0));
                            }});
        variants.push_back({"zero point added instead of subtracted", [zp_subtract](const auto& m) {
                                auto sub = zp_subtract(m);
                                auto add = std::make_shared<ov::op::v1::Add>(sub->input_value(0), sub->input_value(1));
                                const auto targets = sub->output(0).get_target_inputs();
                                for (auto in : targets)
                                    in.replace_source_output(add);
                            }});
    }
    for (const auto& [name, edit] : variants) {
        std::string verdict;
        try {
            auto m = core.read_model(xml);
            edit(m);
            m->validate_nodes_and_infer_types();
            core.compile_model(m, "VULKAN");
            verdict = "ACCEPTED FAIL (must be rejected)";
            ++failures;
        } catch (const std::exception& e) {
            std::string msg = e.what();
            const size_t at = msg.find("cannot lower this model: ");
            if (at == std::string::npos) {
                verdict = "FAIL: unexpected error: " + msg.substr(0, 300);
                ++failures;
            } else {
                msg = msg.substr(at + 25);
                verdict = "REJECTED OK: " + msg.substr(0, msg.find('\n')).substr(0, 170);
            }
        }
        std::printf("%-44s %s\n", name.c_str(), verdict.c_str());
        std::fflush(stdout);
    }
    std::printf(failures ? "LOWER TEST FAIL (%d)\n" : "LOWER TEST PASS\n", failures);
    return failures ? 1 : 0;
}
