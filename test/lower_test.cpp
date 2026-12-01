// Lowering checks: the unmodified model must be fully supported, and variants that the fused kernels would compute
// wrongly (a bias, scaled RoPE, extra scalings, a different rotation) must be rejected at compile_model with
// "cannot lower". The variants are made by editing a supported Qwen3 IR in memory.
//   lower_test <model_dir> <path to libopenvino_vulkan_plugin.so>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

#include "openvino/op/add.hpp"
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

    const std::string L0 = "__module.model.layers.0.";
    const std::vector<std::pair<std::string, std::function<void(const std::shared_ptr<ov::Model>&)>>> variants = {
        {"q_proj bias (attention_bias=true)",
         [&](const auto& m) {
             auto mm = by_name(m, L0 + "self_attn.q_proj/ov_ext::linear/MatMul");
             insert_after<ov::op::v1::Add>(mm->output(0), scalar(0.1f));
         }},
        {"RoPE attention factor (cos * 1.2)",
         [&](const auto& m) { insert_after<ov::op::v1::Multiply>(by_type(m, "Cos")->output(0), scalar(1.2f)); }},
        {"RoPE position scaling (positions * 0.25)",
         [&](const auto& m) {
             // Cos <- Concat <- Transpose <- MatMul(inv_freq, positions): scale the non-constant input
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
             auto neg = by_name(m, "__module.model.layers.0.self_attn/aten::neg/Multiply");
             neg->input(1).replace_source_output(scalar(1.0f));
         }},
        {"embedding scaling (x * sqrt(hidden))",
         [&](const auto& m) {
             auto g = by_name(m, "__module.model.embed_tokens/ov_ext::embedding/Gather");
             insert_after<ov::op::v1::Multiply>(g->output(0), scalar(32.0f));
         }},
        {"residual scaling (o_proj * 0.5)",
         [&](const auto& m) {
             auto mm = by_name(m, "__module.model.layers.3.self_attn.o_proj/ov_ext::linear/MatMul");
             insert_after<ov::op::v1::Multiply>(mm->output(0), scalar(0.5f));
         }},
        {"residual stream scaling (x1 * 0.9)",
         [&](const auto& m) {
             auto o = by_name(m, "__module.model.layers.5.self_attn.o_proj/ov_ext::linear/MatMul");
             auto add = o->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
             insert_after<ov::op::v1::Multiply>(add->output(0), scalar(0.9f));
         }},
        {"logit scaling (logits * 0.5)",
         [&](const auto& m) {
             auto mm = by_name(m, "__module.lm_head/ov_ext::linear/MatMul");
             insert_after<ov::op::v1::Multiply>(mm->output(0), scalar(0.5f));
         }},
    };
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
