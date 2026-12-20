// Lowering checks: the unmodified model must be fully supported, and variants that the fused kernels would compute
// wrongly (a bias, scaled RoPE, extra scalings, a different rotation) must be rejected at compile_model with
// "cannot lower". The variants are made by editing a supported Qwen3 (dense) or Qwen3.5 (hybrid) IR in memory.
// An Inkling-2-Mini IR (--attention sdpa export): the unmodified model (and its real-model Clamp form) must compile and
// be fully supported by query_model, and its variants must be refused with "cannot lower".
// A Muse Glimmer 1.5 IR: as Qwen, with its own variants; --plan checks what was read from the graph against config.json.
//   lower_test <model_dir> <path to libopenvino_vulkan_plugin.so>
//   lower_test --plan <model_dir>    Inkling, Muse Glimmer: lower in-process, print it, check it against config.json
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "lower.hpp"

#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/util/read_value_base.hpp"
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

// ---------------------------------------------------------------- Inkling

// a number from config.json by key (the first `"key": value`; nested text_config keys are found the same way)
bool config_number(const std::string& json, const std::string& key, double& out) {
    const size_t at = json.find("\"" + key + "\"");
    if (at == std::string::npos)
        return false;
    size_t c = json.find(':', at);
    if (c == std::string::npos)
        return false;
    out = std::strtod(json.c_str() + c + 1, nullptr);
    return true;
}

// layer_types (tiny) or local_layer_ids (real) -> the full attention layers
std::set<int> config_full_layers(const std::string& json, int layers) {
    std::set<int> full;
    size_t at = json.find("\"layer_types\"");
    if (at != std::string::npos) {
        const size_t e = json.find(']', at);
        int i = 0;
        for (size_t p = json.find('"', json.find('[', at)); p < e; p = json.find('"', p + 1)) {
            const size_t q = json.find('"', p + 1);
            if (json.substr(p + 1, q - p - 1) == "hybrid")
                full.insert(i);
            ++i;
            p = q;
        }
        return full;
    }
    at = json.find("\"local_layer_ids\"");
    if (at != std::string::npos) {
        std::set<int> local;
        const size_t e = json.find(']', at);
        std::istringstream in(json.substr(json.find('[', at) + 1, e - json.find('[', at) - 1));
        for (std::string tok; std::getline(in, tok, ',');)
            local.insert(std::stoi(tok));
        for (int i = 0; i < layers; ++i)
            if (!local.count(i))
                full.insert(i);
    }
    return full;
}

const char* kind_str(ovvk::InkStateKind k) {
    switch (k) {
    case ovvk::InkStateKind::Key: return "key";
    case ovvk::InkStateKind::Value: return "value";
    case ovvk::InkStateKind::ConvK: return "conv_k";
    case ovvk::InkStateKind::ConvV: return "conv_v";
    case ovvk::InkStateKind::ConvAttn: return "conv_attn";
    case ovvk::InkStateKind::ConvMlp: return "conv_mlp";
    }
    return "?";
}

std::string dims(const std::vector<int64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i)
        s += (i ? "," : "") + (d[i] < 0 ? std::string("?") : std::to_string(d[i]));
    return s + "]";
}

// --plan for Muse Glimmer: the sizes, constants and per-layer attention kinds against config.json
int muse_plan(const ov::Model& m, const std::string& dir) {
    ovvk::Lowered L;
    try {
        L = ovvk::lower(m);
    } catch (const std::exception& e) {
        std::printf("PLAN REFUSED: %s\n", e.what());
        return 3;
    }
    std::printf("summary: %s\n", L.summary.c_str());
    std::ifstream in(dir + "/config.json");
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string json = buf.str();
    int failures = 0;
    auto cfg = [&](const char* key, double got) {
        double want = 0;
        const bool ok = config_number(json, key, want) && std::fabs(got - want) <= 1e-6 * std::fabs(want);
        failures += !ok;
        std::printf("  %-28s %.10g, config %.10g %s\n", key, got, want, ok ? "OK" : "MISMATCH");
    };
    cfg("hidden_size", double(L.hp.hidden));
    cfg("num_hidden_layers", double(L.hp.layers));
    cfg("num_attention_heads", double(L.hp.n_head));
    cfg("num_key_value_heads", double(L.hp.n_kv));
    cfg("head_dim", double(L.hp.head_dim));
    cfg("intermediate_size", double(L.hp.ffn));
    cfg("vocab_size", double(L.hp.vocab));
    cfg("rms_norm_eps", L.hp.rms_eps);
    cfg("post_norm_eps", L.hp.post_eps);
    cfg("final_logit_softcapping", L.logit_cap);
    cfg("rope_theta", L.hp.rope_theta);
    cfg("qk_scale_factor", L.layers[0].q_norm[0]);
    for (const auto& op : m.get_ordered_ops())  // the lm_head's multiplier is folded into the final norm's weights
        if (auto c = ov::as_type_ptr<const ov::op::v0::Constant>(op);
            c && c->get_friendly_name() == "model.language_model.norm.weight")
            cfg("output_multiplier", L.final_norm[0] / c->cast_vector<float>()[0]);
    // layer_types: "sliding_attention" layers rotate q and k and see the last sliding_window positions
    double window = 0;
    failures += !config_number(json, "sliding_window", window);
    std::vector<bool> sliding;
    if (const size_t at = json.find("\"layer_types\""); at != std::string::npos)
        for (size_t p = json.find('"', json.find('[', at)), e = json.find(']', at); p < e; p = json.find('"', p + 1)) {
            const size_t q = json.find('"', p + 1);
            sliding.push_back(json.substr(p + 1, q - p - 1) == "sliding_attention");
            p = q;
        }
    failures += sliding.size() != L.layers.size();
    for (size_t i = 0; i < L.layers.size() && i < sliding.size(); ++i)
        if (L.layers[i].rope != sliding[i] || L.layers[i].window != (sliding[i] ? uint32_t(window) : 0u)) {
            std::printf("  MISMATCH layer %zu: rope %d window %u, config sliding %d\n", i, L.layers[i].rope,
                        L.layers[i].window, int(sliding[i]));
            ++failures;
        }
    std::printf(failures ? "PLAN TEST FAIL (%d)\n" : "PLAN TEST PASS\n", failures);
    return failures ? 1 : 0;
}

// lower_test --plan <model_dir>: prints the Inkling plan and checks it against config.json
int plan_mode(const std::string& dir) {
    ov::Core core;
    auto m = core.read_model(dir + "/openvino_model.xml");
    if (!ovvk::is_inkling(*m))
        return muse_plan(*m, dir);
    ovvk::InklingPlan P;
    try {
        P = ovvk::lower_inkling(*m);
    } catch (const std::exception& e) {
        std::string msg = e.what();
        const size_t at = msg.find("cannot lower this model: ");
        std::printf("PLAN REFUSED: %s\n", at == std::string::npos ? msg.c_str() : msg.substr(at).c_str());
        return 3;
    }
    int failures = 0;
    auto check = [&](const char* what, double got, double want) {
        const bool ok = want == 0 ? got == 0 : std::fabs(got - want) <= 1e-6 * std::fabs(want);
        if (!ok) {
            std::printf("  MISMATCH %s: plan %.10g, config %.10g\n", what, got, want);
            ++failures;
        }
    };
    std::printf("summary: %s\n", P.summary.c_str());

    // weights by form
    size_t n_u8 = 0, n_exp = 0, n_f32 = 0, n_copies = 0;
    uint64_t u8_bytes = 0, exp_bytes = 0, exp_max = 0, f32_bytes = 0;
    std::set<std::string> f32_names;
    auto lin = [&](const ovvk::Linear& l) {
        if (!l.w)
            return;
        ++n_u8;
        u8_bytes += l.bytes();
        if (!l.zp || l.group) {
            std::printf("  FAIL %s is not u8 per-row with zero points\n", l.module.c_str());
            ++failures;
        }
    };
    auto f32 = [&](const ovvk::F32Tensor& t) {
        if (t.empty() || !f32_names.insert(t.name).second)
            return;
        ++n_f32;
        n_copies += t.copies;
        f32_bytes += t.size() * 4;
    };
    auto exp = [&](const ovvk::ExpertTensor& e) {
        ++n_exp;
        exp_bytes += e.w.bytes();
        exp_max = std::max<uint64_t>(exp_max, e.w.bytes());
        if (!e.w.zp || !e.w.group) {
            std::printf("  FAIL %s is not u4 per group with zero points\n", e.w.module.c_str());
            ++failures;
        }
    };
    lin(P.embed);
    lin(P.lm_head);
    f32(P.embed_norm);
    f32(P.final_norm);
    f32(P.final_query);
    f32(P.message_query);
    int n_full = 0, n_loop = 0, n_loop_full = 0;
    for (const auto& l : P.layers) {
        n_full += l.full;
        n_loop += l.loop;
        n_loop_full += l.loop && l.full;
        for (const auto* x : {&l.q, &l.k, &l.v, &l.rel, &l.sink, &l.o_gate, &l.o, &l.k_dyn, &l.v_dyn})
            lin(*x);
        for (const auto& g : l.msg) {
            lin(g.down);
            f32(g.forget);
            f32(g.message);
        }
        for (const auto* t : {&l.input_norm, &l.q_norm, &l.k_norm, &l.v_norm, &l.post_attn_norm, &l.attn_query,
                              &l.mlp_query, &l.q_scale, &l.k_conv, &l.v_conv, &l.k_static, &l.v_static, &l.rel_scale,
                              &l.rel_proj, &l.conv_attn, &l.conv_mlp, &l.router, &l.router_bias})
            f32(*t);
        for (const auto* e : {&l.gate, &l.up, &l.down})
            exp(*e);
    }
    std::printf("weights: u8 per-row %zu (%.1f MiB) | u4 expert tensors %zu (%.1f MiB, largest %.2f MiB, kept whole) | "
                "f32 %zu (%.1f KiB) + %zu /copyN folded (%.1f KiB dropped, proved identical)\n",
                n_u8, u8_bytes / 1048576.0, n_exp, exp_bytes / 1048576.0, exp_max / 1048576.0, n_f32,
                f32_bytes / 1024.0, n_copies, P.f32_copy_bytes_dropped / 1024.0);
    const int L = int(P.n_layers), LL = int(P.loop_end - P.loop_start);
    check("u8 linears = 2 + 7 per layer + 2 per full layer + 4 per loop layer", double(n_u8),
          2 + 7 * L + 2 * n_full + 4 * LL);
    check("u4 expert tensors = 3 per layer", double(n_exp), 3 * L);
    // per layer 9 (q/rel scales, rel proj, 2 convs, post-attn norm, mlp query, router, bias) + attention_input query
    // (all but layer 0) + full 5 / sliding 3 + loop 8, and 4 global
    check("f32 tensors", double(n_f32), 9 * L + (L - 1) + 5 * n_full + 3 * (L - n_full) + 8 * LL + 4);

    // the 48 visits
    std::printf("visits (%zu):\n", P.visits.size());
    std::printf("   #  layer pass slot kind    stored attn(q x stack) boundary mlp_stack msg(row x stack) flags\n");
    int i = 0, n_full_visits = 0;
    for (const auto& v : P.visits) {
        n_full_visits += v.full;
        std::string flags;
        if (v.save_pre_loop)
            flags += " save_pre_loop";
        if (v.restore_pre_loop)
            flags += " restore_pre_loop";
        if (v.msg_source)
            flags += " msg_source";
        if (v.shares_attn_input)
            flags += " shares_attn_input";
        std::printf("  %2d  %5d %4d %4d %-7s %6d %4d x %-5d %8s %9d %6d x %-5d%s\n", i++, v.layer, v.pass, v.slot,
                    v.full ? "full" : "sliding", v.stored_before, v.attn_queries, v.attn_stack,
                    v.boundary ? "yes" : "-", v.mlp_stack, v.msg_query, v.msg_stack, flags.c_str());
        const int want_slot =
            v.pass == 0 ? v.layer : int(P.n_layers + (v.pass - 1) * LL + v.layer - P.loop_start);
        check("visit slot", v.slot, want_slot);
    }
    // config.json
    std::ifstream in(dir + "/config.json");
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string json = buf.str();
    if (json.empty()) {
        std::printf("  FAIL no config.json in %s\n", dir.c_str());
        ++failures;
    }
    auto cfg = [&](const char* key, double got) {
        double want = 0;
        if (!config_number(json, key, want)) {
            std::printf("  FAIL config.json has no %s\n", key);
            ++failures;
            return;
        }
        check(key, got, want);
    };
    cfg("hidden_size", double(P.hidden));
    cfg("num_hidden_layers", double(P.n_layers));
    cfg("num_attention_heads", double(P.n_head));
    cfg("num_key_value_heads", double(P.n_kv));
    cfg("head_dim", double(P.head_dim));
    cfg("d_rel", double(P.d_rel));
    cfg("n_routed_experts", double(P.experts));
    cfg("num_experts_per_tok", double(P.c.top_k));
    // HF Inkling2LoopConfig maps "intermediate_size" to moe_intermediate_size (configuration_inkling2_loop.py
    // attribute_map): the real Inkling-2-Mini config.json writes the former, the tiny test model the latter
    double inter = 0;
    cfg(config_number(json, "moe_intermediate_size", inter) ? "moe_intermediate_size" : "intermediate_size",
        double(P.moe_inter));
    cfg("unpadded_vocab_size", double(P.vocab));
    cfg("vocab_size", double(P.embed_rows));
    cfg("sliding_window_size", double(P.c.window));
    cfg("rel_extent", double(P.c.rel_extent));
    cfg("log_scaling_n_floor", P.c.log_floor);
    cfg("log_scaling_alpha", P.c.log_alpha);
    cfg("qk_l2_clip_threshold", P.c.qk_clip);
    cfg("rel_l2_clip_threshold", P.c.rel_clip);
    cfg("rms_norm_eps", P.c.norm_eps);
    cfg("route_scale", P.c.route_scale);
    cfg("mlp_gate_softcap", P.c.gate_softcap);
    cfg("mlp_up_softcap", P.c.up_softcap);
    cfg("final_logit_softcapping", P.c.logit_softcap);
    cfg("n_layers_per_attn_res_block", double(P.block));
    cfg("core_start", double(P.loop_start));
    cfg("core_end", double(P.loop_end));
    cfg("num_passes", double(P.passes));
    double k = 0;
    if (config_number(json, "conv_kernel_size", k) || config_number(json, "sconv_kernel_size", k))
        check("conv kernel size", double(P.conv_k), k);
    if (config_number(json, "loop_gate_rank", k) || config_number(json, "gate_rank", k))
        check("loop gate rank", double(P.gate_rank), k);
    const std::set<int> full = config_full_layers(json, L);
    for (const auto& l : P.layers)
        if (l.full != bool(full.count(l.index))) {
            std::printf("  MISMATCH layer %d: plan %s, config %s\n", l.index, l.full ? "full" : "sliding",
                        full.count(l.index) ? "full" : "sliding");
            ++failures;
        }
    check("attention scale = 1/sqrt(head_dim)", P.c.attn_scale, 1.0 / std::sqrt(double(P.head_dim)));
    check("static conv divisor = sqrt(K+1)", P.c.static_conv_div, std::sqrt(double(P.conv_k) + 1));
    check("dynamic conv divisor = sqrt(2K+1)", P.c.dynamic_conv_div, std::sqrt(2.0 * P.conv_k + 1));
    // visit / state counts from the config
    check("visits = layers + (passes - 1) * loop layers", double(P.visits.size()), L + (P.passes - 1) * LL);
    check("full-attention visits", n_full_visits, double(full.size()) + (P.passes - 1) * n_loop_full);
    check("states = 6 per slot", double(P.states.size()), 6.0 * P.slots);
    check("slots", double(P.slots), L + (P.passes - 1) * LL);

    // the 288 states, one line per slot
    std::printf("states (%zu, by slot):\n", P.states.size());
    std::map<int, std::string> by_slot;
    std::map<int, int> kinds_per_slot;
    for (const auto& st : P.states) {
        by_slot[st.slot] += std::string(" ") + kind_str(st.kind) + dims(st.shape);
        ++kinds_per_slot[st.slot];
    }
    for (const auto& v : P.visits) {
        std::printf("  slot %2d (layer %2d pass %d %-7s):%s\n", v.slot, v.layer, v.pass, v.full ? "full" : "sliding",
                    by_slot[v.slot].c_str());
        check("kinds per slot", kinds_per_slot[v.slot], 6);
    }
    std::printf("constants: qk_clip=%.9g rel_clip=%g clip_eps=%g norm_eps=%g attn_scale=%g static_conv_div=%.9g "
                "dynamic_conv_div=%g route_scale=%g router_eps=%g gate_softcap=%g up_softcap=%g logit_softcap=%g "
                "log_alpha=%g log_floor=%g window=%lld rel_extent=%lld top_k=%lld\n",
                P.c.qk_clip, P.c.rel_clip, P.c.clip_eps, P.c.norm_eps, P.c.attn_scale, P.c.static_conv_div,
                P.c.dynamic_conv_div, P.c.route_scale, P.c.router_eps, P.c.gate_softcap, P.c.up_softcap,
                P.c.logit_softcap, P.c.log_alpha, P.c.log_floor, (long long)P.c.window, (long long)P.c.rel_extent,
                (long long)P.c.top_k);
    std::printf("io: inputs input_ids, attention_mask (masks + conv padding only: all ones), position_ids (log scaling "
                "only), beam_idx (gathers all %zu states: zeros); logits %s; relative distance from the length of '%s'\n",
                P.states.size(), P.last_only ? "last position" : "every position", P.distance_state.c_str());
    std::printf(failures ? "PLAN TEST FAIL (%d)\n" : "PLAN TEST PASS\n", failures);
    return failures ? 1 : 0;
}

std::shared_ptr<ov::op::v0::Constant> like(const std::shared_ptr<ov::Node>& c, double v) {
    auto k = ov::as_type_ptr<ov::op::v0::Constant>(c);
    if (!k)
        throw std::runtime_error("not a constant: " + c->get_friendly_name());
    return ov::op::v0::Constant::create(k->get_element_type(), k->get_shape(), {v});
}

// the input of `op` that is a one-element constant equal to `v` (or any one-element constant when v is NaN)
size_t const_input(const std::shared_ptr<ov::Node>& op, double v) {
    for (size_t i = 0; i < op->get_input_size(); ++i)
        if (auto k = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(i)))
            if (ov::shape_size(k->get_shape()) == 1 && (std::isnan(v) || k->cast_vector<double>()[0] == double(float(v))))
                return i;
    throw std::runtime_error("no constant input " + std::to_string(v) + " on " + op->get_friendly_name());
}

// the first op of `type` with a one-element constant input equal to `v`
std::shared_ptr<ov::Node> op_with_const(const std::shared_ptr<ov::Model>& m, const std::string& type, double v) {
    for (const auto& op : m->get_ordered_ops())
        if (type == op->get_type_name())
            try {
                const_input(op, v);
                return op;
            } catch (const std::exception&) {
            }
    throw std::runtime_error("no " + type + " with constant " + std::to_string(v));
}

void set_const(const std::shared_ptr<ov::Node>& op, double from, double to) {
    const size_t i = const_input(op, from);
    op->input(i).replace_source_output(like(op->get_input_node_shared_ptr(i), to));
}

std::shared_ptr<ov::Node> sdpa_of_slot(const std::shared_ptr<ov::Model>& m, int slot) {
    const std::string id = "past." + std::to_string(slot) + ".keypresent." + std::to_string(slot) + ".key";
    for (const auto& op : m->get_ordered_ops()) {
        if (std::string(op->get_type_name()) != "ScaledDotProductAttention")
            continue;
        auto x = op->get_input_node_shared_ptr(1);
        while (x->get_input_size() && std::string(x->get_type_name()) != "ReadValue")
            x = x->get_input_node_shared_ptr(0);
        if (x->get_friendly_name().empty() || std::string(x->get_type_name()) != "ReadValue")
            continue;
        if (auto rv = ov::as_type_ptr<ov::op::util::ReadValueBase>(x); rv && rv->get_variable_id() == id)
            return op;
    }
    throw std::runtime_error("no SDPA for slot " + std::to_string(slot));
}

std::vector<std::pair<std::string, std::function<void(const std::shared_ptr<ov::Model>&)>>> inkling_variants() {
    return {
        {"q/k L2 clip 22.63 -> 20 (one visit)",
         [](const std::shared_ptr<ov::Model>& m) { set_const(op_with_const(m, "Divide", 22.627416997969522), 22.627416997969522, 20); }},
        {"rel L2 clip 8 -> 4",
         [](const std::shared_ptr<ov::Model>& m) {
             for (const auto& op : m->get_ordered_ops())  // Divide(8, ...) feeding a Minimum
                 if (std::string(op->get_type_name()) == "Divide" &&
                     std::string(op->output(0).get_target_inputs().begin()->get_node()->get_type_name()) == "Minimum")
                     try {
                         set_const(op, 8.0, 4.0);
                         return;
                     } catch (const std::exception&) {
                     }
             throw std::runtime_error("no rel clip");
         }},
        {"attention scale 1/sqrt(hd) -> * 1.2",
         [](const std::shared_ptr<ov::Model>& m) {
             auto s = sdpa_of_slot(m, 3);
             const double v = ov::as_type_ptr<ov::op::v0::Constant>(s->get_input_node_shared_ptr(4))->cast_vector<double>()[0];
             s->input(4).replace_source_output(like(s->get_input_node_shared_ptr(4), v * 1.2));
         }},
        {"static conv divisor sqrt(5) -> 2", [](const std::shared_ptr<ov::Model>& m) { set_const(op_with_const(m, "Divide", std::sqrt(5.0)), std::sqrt(5.0), 2); }},
        {"dynamic conv divisor 3 -> sqrt(5)", [](const std::shared_ptr<ov::Model>& m) { set_const(op_with_const(m, "Divide", 3.0), 3.0, std::sqrt(5.0)); }},
        {"window 6 -> 5 (sliding mask)",
         [](const std::shared_ptr<ov::Model>& m) {
             for (const auto& op : m->get_ordered_ops())
                 if (std::string(op->get_type_name()) == "Less")
                     try {
                         const size_t i = const_input(op, std::nan(""));
                         auto k = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(i));
                         const double v = k->cast_vector<double>()[0];
                         if (v > 0) {
                             op->input(i).replace_source_output(like(k, v - 1));
                             return;
                         }
                     } catch (const std::exception&) {
                     }
             throw std::runtime_error("no window Less");
         }},
        {"log scaling floor x2",
         [](const std::shared_ptr<ov::Model>& m) {
             auto lg = by_type(m, "Log");
             auto mx = lg->get_input_node_shared_ptr(0);
             for (size_t i = 0; i < 2; ++i) {
                 auto dv = mx->get_input_node_shared_ptr(i);
                 if (std::string(dv->get_type_name()) == "Divide") {
                     auto k = ov::as_type_ptr<ov::op::v0::Constant>(dv->get_input_node_shared_ptr(1));
                     dv->input(1).replace_source_output(like(k, k->cast_vector<double>()[0] * 2));
                     return;
                 }
             }
             throw std::runtime_error("no log floor");
         }},
        {"log scaling alpha 0.1 -> 0.2",
         [](const std::shared_ptr<ov::Model>& m) {
             auto lg = by_type(m, "Log");
             set_const(lg->output(0).get_target_inputs().begin()->get_node()->shared_from_this(), 0.1, 0.2);
         }},
        {"route scale 8 -> 4", [](const std::shared_ptr<ov::Model>& m) { set_const(op_with_const(m, "Multiply", 8.0), 8.0, 4.0); }},
        {"router eps 0 -> 0.5",
         [](const std::shared_ptr<ov::Model>& m) {
             for (const auto& op : m->get_ordered_ops())
                 if (std::string(op->get_type_name()) == "Add" && op->get_output_element_type(0) == ov::element::f32 &&
                     std::string(op->get_input_node_ptr(0)->get_type_name()) == "ReduceSum")
                     try {
                         set_const(op, std::nan(""), 0.5);
                         return;
                     } catch (const std::exception&) {
                     }
             throw std::runtime_error("no router eps");
         }},
        {"gate softcap divisor 4 -> 5",
         [](const std::shared_ptr<ov::Model>& m) {
             for (const auto& op : m->get_ordered_ops())
                 if (std::string(op->get_type_name()) == "Tanh") {
                     auto dv = op->get_input_node_shared_ptr(0);
                     if (std::string(dv->get_type_name()) == "Divide")
                         try {
                             set_const(dv, 4.0, 5.0);
                             return;
                         } catch (const std::exception&) {
                         }
                 }
             throw std::runtime_error("no gate softcap");
         }},
        {"up softcap 25 -> 20 (both sides)",
         [](const std::shared_ptr<ov::Model>& m) {
             set_const(op_with_const(m, "Divide", 25.0), 25.0, 20.0);
             set_const(op_with_const(m, "Multiply", 25.0), 25.0, 20.0);
         }},
        {"logit softcap 30 -> 15 (both sides)",
         [](const std::shared_ptr<ov::Model>& m) {
             set_const(op_with_const(m, "Divide", 30.0), 30.0, 15.0);
             set_const(op_with_const(m, "Multiply", 30.0), 30.0, 15.0);
         }},
        {"message query row 1 -> 2",
         [](const std::shared_ptr<ov::Model>& m) {
             for (const auto& op : m->get_ordered_ops())
                 if (std::string(op->get_type_name()) == "Gather" &&
                     op->get_input_node_ptr(0)->get_friendly_name() == "w:tm.message_input.query")
                     try {
                         set_const(op, 1.0, 2.0);
                         return;
                     } catch (const std::exception&) {
                     }
             throw std::runtime_error("no message query Gather");
         }},
        {"KV slots 7 and 8: key caches read by the other visit",
         [](const std::shared_ptr<ov::Model>& m) {
             std::shared_ptr<ov::op::util::ReadValueBase> rv[2];
             for (const auto& op : m->get_ordered_ops())
                 if (auto r = ov::as_type_ptr<ov::op::util::ReadValueBase>(op))
                     for (int j = 0; j < 2; ++j)
                         if (r->get_variable_id() == "past." + std::to_string(7 + j) + ".keypresent." +
                                                         std::to_string(7 + j) + ".key")
                             rv[j] = r;
             if (!rv[0] || !rv[1])
                 throw std::runtime_error("no key ReadValue for slot 7 or 8");
             auto v0 = rv[0]->get_variable(), v1 = rv[1]->get_variable();
             rv[0]->set_variable(v1);
             rv[1]->set_variable(v0);
         }},
        {"a /copy1 float weight differs from its original",
         [](const std::shared_ptr<ov::Model>& m) {
             auto c = ov::as_type_ptr<ov::op::v0::Constant>(by_name(m, "w:tm.layers.7.mlp.gate.weight/copy1"));
             auto v = c->cast_vector<float>();
             v[0] += 1.0f;
             auto n = ov::op::v0::Constant::create(c->get_element_type(), c->get_shape(), v);
             n->set_friendly_name(c->get_friendly_name());
             ov::replace_node(c, n);
         }},
        {"a weight renamed (expected one missing, an unknown one present)",
         [](const std::shared_ptr<ov::Model>& m) { by_name(m, "w:tm.layers.7.mlp_input.query")->set_friendly_name("w:tm.layers.7.mlp_input.extra"); }},
        {"bucketed export: Gather of positions before lm_head",
         [](const std::shared_ptr<ov::Model>& m) {
             auto head = by_name(m, "w:lm_head.weight");
             std::shared_ptr<ov::Node> mm;
             for (const auto& op : m->get_ordered_ops())
                 if (std::string(op->get_type_name()) == "MatMul" && op->get_output_partial_shape(0).rank().is_static() &&
                     op->get_output_partial_shape(0).size() == 3 && op->get_output_partial_shape(0)[2].is_static() &&
                     op->get_output_partial_shape(0)[2].get_length() == 200058)
                     mm = op;
             (void)head;
             if (!mm)
                 throw std::runtime_error("no lm_head MatMul");
             auto x = mm->input_value(0);
             auto i64 = [](int64_t v) { return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {v}); };
             auto len = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(x), i64(1), i64(0));
             auto idx = std::make_shared<ov::op::v4::Range>(i64(0), len, i64(1), ov::element::i64);
             auto g = std::make_shared<ov::op::v8::Gather>(x, idx, i64(1));
             mm->input(0).replace_source_output(g);
         }},
        {"an op type outside the export (Abs on the logits)",
         [](const std::shared_ptr<ov::Model>& m) {
             auto mul = m->get_results()[0]->get_input_node_shared_ptr(0);
             auto abs = std::make_shared<ov::op::v0::Abs>(mul->input_value(0));
             mul->input(0).replace_source_output(abs);
         }},
    };
}

// The node whose output feeds `op`'s input `i`, replaced for this one consumer
void rewire(const std::shared_ptr<ov::Node>& op, size_t i, const ov::Output<ov::Node>& to) {
    op->input(i).replace_source_output(to);
}

std::vector<std::pair<std::string, std::function<void(const std::shared_ptr<ov::Model>&)>>> muse_variants() {
    using Model = std::shared_ptr<ov::Model>;
    const std::string M = "__module.model.language_model.", L0 = M + "layers.0.", L3 = M + "layers.3.";
    auto name = [](const std::string& module) {  // a linear's output: friendly names keep or drop the __module prefix
        return module.substr(std::string("__module.").size()) + "/offset_term/Add";
    };
    auto drop = [](const Model& m, const std::string& n, size_t keep) {  // the op replaced by one of its inputs
        auto op = by_name(m, n);
        const auto targets = op->output(0).get_target_inputs();
        for (auto in : targets)
            in.replace_source_output(op->input_value(keep));
    };
    auto last = [](const ov::Output<ov::Node>& x) {
        auto c = [](int64_t v) { return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {v}); };
        return std::make_shared<ov::op::v8::Slice>(x, c(-1), c(INT64_MAX), c(1), c(1));
    };
    auto set_input = [](const std::shared_ptr<ov::Node>& op, size_t i, double v) {
        rewire(op, i, like(op->get_input_node_shared_ptr(i), v));
    };
    return {
        {"offset term dropped (q_proj)", [=](const Model& m) { drop(m, name(L0 + "self_attn.q_proj"), 0); }},
        {"offset term scaled (mlp.down_proj * 0.5)",
         [=](const Model& m) {
             insert_after<ov::op::v1::Multiply>(by_name(m, name(L0 + "mlp.down_proj"))->input_value(1), scalar(0.5f));
         }},
        {"offset term of another tensor (gate_proj: layer 3's)",
         [=](const Model& m) {
             rewire(by_name(m, name(L3 + "mlp.gate_proj"))->get_input_node_shared_ptr(1), 0,
                    by_name(m, name(L0 + "mlp.gate_proj"))->get_input_node_shared_ptr(1)->input_value(0));
         }},
        {"lm_head sliced without its offset term",
         [=](const Model& m) {
             auto mm = by_name(m, "lm_head/offset_term/Add")->get_input_node_shared_ptr(0);
             rewire(mm, 0, last(mm->input_value(0)));
         }},
        {"logit scaling before the softcap (* 0.5)",
         [](const Model& m) {
             insert_after<ov::op::v1::Multiply>(by_name(m, "lm_head/offset_term/Add")->output(0), scalar(0.5f));
         }},
        {"softcap divisor 20 -> 10",
         [=](const Model& m) { set_input(by_type(m, "Tanh")->get_input_node_shared_ptr(0), 1, 10); }},
        {"embedding nibbles swapped",
         [=](const Model& m) {
             auto cat = by_type(m, "Floor")->output(0);
             for (auto& t : cat.get_target_inputs())
                 if (std::string(t.get_node()->get_type_name()) == "Unsqueeze") {
                     auto* c = t.get_node()->output(0).get_target_inputs().begin()->get_node();
                     const auto lo = c->input_value(0), hi = c->input_value(1);
                     c->input(0).replace_source_output(hi);
                     c->input(1).replace_source_output(lo);
                     return;
                 }
             throw std::runtime_error("no nibble Concat");
         }},
        {"embedding scaling (x * 32)",
         [=](const Model& m) {
             insert_after<ov::op::v1::Multiply>(by_name(m, "model.language_model.embed_tokens.embed_norm/Multiply")->output(0),
                                                scalar(32.0f));
         }},
        {"post-norm epsilon of one layer",
         [=](const Model& m) { set_input(by_name(m, L3 + "post_feedforward_layernorm/aten::add/Add"), 1, 1e-3); }},
        {"post-norm dropped",
         [=](const Model& m) {
             auto n = by_name(m, name(L0 + "self_attn.o_proj"));
             auto mul = by_name(m, L0 + "post_attention_layernorm/aten::mul/Multiply_1");
             const auto targets = mul->output(0).get_target_inputs();
             for (auto in : targets)
                 in.replace_source_output(n->output(0));
         }},
        {"key norm dropped (no-RoPE layer)",
         [=](const Model& m) { drop(m, L3 + "self_attn.qk_norm/aten::mul/Multiply_1", 0); }},
        {"rotate_half without the negation",
         [=](const Model& m) { rewire(by_name(m, L0 + "self_attn/aten::neg/Multiply"), 1, scalar(1.0f)); }},
        {"RoPE attention factor (cos * 1.2)",
         [](const Model& m) { insert_after<ov::op::v1::Multiply>(by_type(m, "Cos")->output(0), scalar(1.2f)); }},
        {"sin of other frequencies than cos",
         [](const Model& m) {
             auto sin = by_type(m, "Sin"), cat = sin->get_input_node_shared_ptr(0), tr = cat->get_input_node_shared_ptr(0),
                  mm = tr->get_input_node_shared_ptr(0), bc = mm->get_input_node_shared_ptr(0);
             auto f = ov::as_type_ptr<ov::op::v0::Constant>(bc->get_input_node_shared_ptr(0));
             auto v = f->cast_vector<float>();
             v[1] *= 2;
             auto f2 = ov::op::v0::Constant::create(f->get_element_type(), f->get_shape(), v);
             auto mm2 = mm->clone_with_new_inputs({bc->clone_with_new_inputs({f2, bc->input_value(1)}), mm->input_value(1)});
             auto tr2 = tr->clone_with_new_inputs({mm2, tr->input_value(1)});
             rewire(sin, 0, cat->clone_with_new_inputs({tr2, tr2}));
         }},
        {"attention without the output gate",
         [=](const Model& m) {
             auto sg = by_type(m, "Sigmoid");
             auto* mul = sg->output(0).get_target_inputs().begin()->get_node();
             const auto targets = mul->output(0).get_target_inputs();
             for (auto in : targets)
                 in.replace_source_output(mul->input_value(0));
         }},
        {"window of 64 positions",
         [=](const Model& m) { set_input(by_type(m, "Greater")->get_input_node_shared_ptr(1), 1, -64); }},
        {"masked keys at -1, not -infinity", [=](const Model& m) { set_input(by_type(m, "Select"), 2, -1); }},
        {"window compared as >=",
         [](const Model& m) {
             auto gt = by_type(m, "Greater");
             ov::replace_node(gt, std::make_shared<ov::op::v1::GreaterEqual>(gt->input_value(0), gt->input_value(1)));
         }},
        {"key caches of layers 0 and 1 exchanged",
         [](const Model& m) {
             std::shared_ptr<ov::op::util::ReadValueBase> rv[2];
             for (const auto& op : m->get_ordered_ops())
                 if (auto r = ov::as_type_ptr<ov::op::util::ReadValueBase>(op))
                     for (int j = 0; j < 2; ++j)
                         if (r->get_variable_id() == "past_key_values." + std::to_string(j) + ".keypresent." +
                                                         std::to_string(j) + ".key")
                             rv[j] = r;
             if (!rv[0] || !rv[1])
                 throw std::runtime_error("no key ReadValue for layer 0 or 1");
             auto v0 = rv[0]->get_variable(), v1 = rv[1]->get_variable();
             rv[0]->set_variable(v1);
             rv[1]->set_variable(v0);
         }},
        {"residual stream scaling (x1 * 0.9)",
         [=](const Model& m) {
             insert_after<ov::op::v1::Multiply>(by_name(m, M + "layers.3/aten::add/Add")->output(0), scalar(0.9f));
         }},
    };
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model_dir> <libopenvino_vulkan_plugin.so> | --plan <model_dir>\n", argv[0]);
        return 2;
    }
    if (std::string(argv[1]) == "--plan")
        return plan_mode(argv[2]);
    const std::string xml = std::string(argv[1]) + "/openvino_model.xml";
    ov::Core core;
    // as in model_test: since 2026.5 registering a second library under a listed name makes a dispatch group
    const bool listed = !core.get_versions("VULKAN").empty();  // empty, not a throw, for an unregistered name
    if (listed)
        std::printf("note: VULKAN already registered by plugins.xml; using that entry\n");
    else
        core.register_plugin(argv[2], "VULKAN");
    int failures = 0;
    const bool inkling = ovvk::is_inkling(*core.read_model(xml));

    // Inkling: the plan builds and the engine records it, so compile_model succeeds and query_model supports every op
    if (inkling) {
        auto m = core.read_model(xml);
        std::string verdict;
        try {
            core.compile_model(m, "VULKAN");
            verdict = "COMPILED OK";
        } catch (const std::exception& e) {
            verdict = "FAIL: " + std::string(e.what()).substr(0, 400);
            ++failures;
        }
        std::printf("%-44s %s\n", "unmodified Inkling model", verdict.c_str());
        const size_t n = core.query_model(m, "VULKAN").size(), all = m->get_ordered_ops().size();
        failures += n != all;
        std::printf("%-44s %s (%zu of %zu ops)\n", "query_model", n == all ? "ACCEPTED OK" : "REJECTED FAIL", n, all);
        // the real model's form: OpenVINO folds the rel bias index Minimum(Maximum(d, 0), extent - 1) into one Clamp
        // (window == rel_extent there); the plan must accept it
        auto r = core.read_model(xml);
        size_t folded = 0;
        for (const auto& op : r->get_ordered_ops()) {
            if (std::string(op->get_type_name()) != "Minimum" || op->get_output_element_type(0).is_real())
                continue;
            auto mx = op->get_input_node_shared_ptr(0);
            auto hi = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(1));
            if (std::string(mx->get_type_name()) != "Maximum" || !hi)
                continue;
            auto cl = std::make_shared<ov::op::v0::Clamp>(mx->input_value(0), 0.0, hi->cast_vector<double>()[0]);
            ov::replace_node(op, cl);
            ++folded;
        }
        r->validate_nodes_and_infer_types();
        std::string v2;
        try {
            core.compile_model(r, "VULKAN");
            failures += folded == 0;
            v2 = folded ? "COMPILED OK (" + std::to_string(folded) + " index clamps folded)" : "FAIL: nothing folded";
        } catch (const std::exception& e) {
            ++failures;
            v2 = "FAIL: " + std::string(e.what()).substr(0, 400);
        }
        std::printf("%-44s %s\n", "real-model form: Clamp on the distance", v2.c_str());
    }

    // the unmodified model: every node supported (query_model runs the lowering without touching the GPU)
    if (!inkling) {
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
    const bool muse = [&] {
        for (const auto& op : core.read_model(xml)->get_ops())
            if (op->get_friendly_name() == "lm_head.weight_offset_term")
                return true;
        return false;
    }();
    std::vector<std::pair<std::string, std::function<void(const std::shared_ptr<ov::Model>&)>>> variants;
    if (inkling)
        variants = inkling_variants();
    else if (muse)
        variants = muse_variants();
    else variants = {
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
    if (hybrid && !inkling) {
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
    if (hybrid && !inkling) {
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
