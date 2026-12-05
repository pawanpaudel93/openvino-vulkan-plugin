// Inkling-2-Mini decode step (Engine::build_ink): the InklingPlan's layer visits recorded once into command buffers,
// as engine.cpp does for the Qwen layer list. One token per submit (no batched prefill: every token picks its own
// experts). The dataflow follows HF Inkling2LoopTextModel.forward and its decoder layers
// (transformers/models/inkling2_loop/modeling_inkling2_loop.py); every scalar comes from the plan, which checked it.
//
// Hidden states. The block states are kept in one buffer `bs` ([n][H], what blockres.comp reads), and a visit whose
// input becomes a block state finds that input already there: the visit before it writes its output straight into
// bs[n]. So the pre-loop state needs no copy: the loop's first layer is a block boundary, its input (the pre-loop
// hidden state) is bs[pre_stored], and the passes only write block states above it. The last visit of every pass but
// the last writes `xmsg`, the next pass's message source; the next pass computes all its loop layers' messages
// (message_input, 4 queries each) before its first visit, from bs[pre_stored + 1 ..] and xmsg. Other visits alternate
// between two buffers.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

#include "engine.hpp"

namespace ovvk {
namespace {

using Clock = std::chrono::steady_clock;

VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    return (v + a - 1) / a * a;
}

void stream(vkrt::Device& d, const vkrt::Buffer& dst, VkDeviceSize off, const void* src, VkDeviceSize size) {
    const auto* p = static_cast<const uint8_t*>(src);
    for (VkDeviceSize done = 0; done < size;) {
        const VkDeviceSize n = std::min(size - done, d.staging_size());
        std::memcpy(d.stage(dst, off + done, n), p + done, n);
        done += n;
    }
}

std::string mib(VkDeviceSize b) {
    std::ostringstream s;
    s.precision(1);
    s << std::fixed << double(b) / double(1 << 20) << " MiB";
    return s.str();
}

[[noreturn]] void refuse(const std::string& why) {
    throw std::runtime_error("VULKAN: cannot run this Inkling model: " + why);
}

}  // namespace

void Engine::build_ink(const InklingPlan& P, uint32_t n_ctx) {
    using vkrt::Buffer;
    using vkrt::Device;
    using vkrt::Dispatch;
    using vkrt::Range;
    const auto t0 = Clock::now();
    m_dev = std::make_unique<Device>();
    Device& d = *m_dev;
    const VkDeviceSize align = d.storage_align();
    const VkDeviceSize max_bind = std::min<VkDeviceSize>(vkrt::kMaxBinding, d.props().limits.maxStorageBufferRange);
    const VkDeviceSize wide_bind = std::min<VkDeviceSize>(d.max_binding(), d.props().limits.maxStorageBufferRange);
    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    auto make = [&](const std::string& name, VkDeviceSize size) -> const Buffer* {
        m_buffers.push_back(d.create_buffer(name, std::max<VkDeviceSize>(size, 16), Device::Mem::DeviceLocal, storage));
        return &m_buffers.back();
    };
    const InkConstants& C = P.c;
    const uint32_t H = uint32_t(P.hidden), NH = uint32_t(P.n_head), NKV = uint32_t(P.n_kv), HD = uint32_t(P.head_dim),
                   DR = uint32_t(P.d_rel), K = uint32_t(P.conv_k), E = uint32_t(P.experts), I = uint32_t(P.moe_inter),
                   R = uint32_t(P.gate_rank), TOPK = uint32_t(C.top_k), V = uint32_t(P.vocab);
    const uint32_t loop_len = uint32_t(P.loop_end - P.loop_start);
    const uint32_t WIN = uint32_t(C.window), REL_FULL = uint32_t(C.rel_extent);
    const uint32_t REL_MAX = std::max(WIN, REL_FULL);
    // hidden vectors are bound by range at multiples of H floats (the block states, the q/k/v inputs)
    if ((VkDeviceSize(H) * 4) % align)
        refuse("hidden size " + std::to_string(H) + " x 4 bytes is not a multiple of the storage offset alignment (" +
               std::to_string(align) + ")");
    if (TOPK > 8 || E > 256)
        refuse("the router kernel takes at most 256 experts and the expert kernels 8 per token");

    // ---- weights: u8 linears (and the u4 experts, one binding each) packed into slab buffers as in build(); their
    // f32 scales and u8 zero points in two buffers at the same index; plain f32 tensors in the constants buffer
    struct Item {
        const Linear* l;
        uint32_t row0, rows;
        VkDeviceSize bytes;
        size_t slab = 0;
        VkDeviceSize off = 0;
    };
    struct Lin {
        size_t item = 0;
        uint32_t scale_off = 0, rows = 0, cols = 0, group = 0;
        bool zp = false;
    };
    struct Part {
        size_t item;
        uint32_t row_begin, rows;
    };
    std::vector<Item> items;
    std::vector<std::pair<const Linear*, uint64_t>> scale_at;
    uint64_t n_scales = 0;
    auto add_scales = [&](const Linear& l) -> uint32_t {
        const uint64_t off = n_scales;
        n_scales += l.n_scales();
        if (n_scales > UINT32_MAX)
            throw std::runtime_error("VULKAN: the weight scales exceed 2^32 values");
        scale_at.push_back({&l, off});
        return uint32_t(off);
    };
    // wide: a tensor that is bound whole even above 128 MiB (an expert tensor; up to the device's binding limit)
    auto add_lin = [&](const Linear& l, bool wide) -> Lin {
        const VkDeviceSize bytes = l.bytes();
        const VkDeviceSize lim = wide ? wide_bind : max_bind;
        if (bytes > lim)
            throw std::runtime_error("VULKAN: " + l.module + " (" + mib(bytes) + ") exceeds one storage binding (" +
                                     mib(lim) + " on this device)");
        if (!wide && l.group)
            refuse(l.module + " is int4; the Inkling linears are u8 per row");
        items.push_back({&l, 0, l.rows, bytes});
        return {items.size() - 1, add_scales(l), l.rows, l.cols, l.group, l.zp != nullptr};
    };
    auto add_parts = [&](const Linear& l, uint32_t& scale_off) {
        std::vector<Part> parts;
        const uint32_t max_rows = uint32_t(max_bind / l.row_bytes());
        if (max_rows == 0)
            throw std::runtime_error("VULKAN: " + l.module + ": one row exceeds one storage binding");
        const uint32_t n_parts = (l.rows + max_rows - 1) / max_rows;
        const uint32_t per = (l.rows + n_parts - 1) / n_parts;
        for (uint32_t b = 0; b < l.rows; b += per) {
            const uint32_t n = std::min(per, l.rows - b);
            items.push_back({&l, b, n, VkDeviceSize(n) * l.row_bytes()});
            parts.push_back({items.size() - 1, b, n});
        }
        scale_off = add_scales(l);
        return parts;
    };
    // the f32 constants: each tensor at an offset aligned for a range binding (relbias.comp binds its scale and bank)
    std::vector<std::pair<const F32Tensor*, uint64_t>> cn_at;
    uint64_t n_cn = 0;
    const uint64_t cn_align = align / 4;
    auto addf = [&](const F32Tensor& t, bool aligned = true) -> uint32_t {
        if (t.empty())
            refuse("float tensor " + t.name + " missing from the plan");
        if (aligned)
            n_cn = align_up(n_cn, cn_align);
        const uint64_t off = n_cn;
        n_cn += t.size();
        if (n_cn > UINT32_MAX)
            throw std::runtime_error("VULKAN: the float weights exceed 2^32 values");
        cn_at.push_back({&t, off});
        return uint32_t(off);
    };

    if (P.embed.group || P.lm_head.group)
        refuse("int4 embedding / lm_head");
    uint32_t embed_soff = 0, lm_soff = 0;
    const std::vector<Part> embed_parts = add_parts(P.embed, embed_soff);
    const std::vector<Part> lm_parts = add_parts(P.lm_head, lm_soff);
    const uint32_t off_embed_norm = addf(P.embed_norm), off_final_norm = addf(P.final_norm);
    const uint32_t off_final_q = addf(P.final_query), off_msg_q = addf(P.message_query);

    struct LRef {
        Lin q, k, v, rel, sink, og, o, kdyn, vdyn, gate, up, down, msg_down[4];
        uint32_t input_norm = 0, qn = 0, kn = 0, vn = 0, post_norm = 0, attn_q = 0, mlp_q = 0, q_scale = 0;
        uint32_t rel_scale = 0, rel_proj = 0, k_conv = 0, v_conv = 0, k_static = 0, v_static = 0;
        uint32_t conv_attn = 0, conv_mlp = 0, router = 0, router_bias = 0, msg_fg[4] = {};
    };
    std::vector<LRef> lr(P.layers.size());
    for (size_t li = 0; li < P.layers.size(); ++li) {
        const InkLayer& l = P.layers[li];
        LRef& r = lr[li];
        r.q = add_lin(l.q, false), r.k = add_lin(l.k, false), r.v = add_lin(l.v, false);
        r.rel = add_lin(l.rel, false), r.sink = add_lin(l.sink, false);
        r.og = add_lin(l.o_gate, false), r.o = add_lin(l.o, false);
        if (l.full)
            r.kdyn = add_lin(l.k_dyn, false), r.vdyn = add_lin(l.v_dyn, false);
        r.gate = add_lin(l.gate.w, true), r.up = add_lin(l.up.w, true), r.down = add_lin(l.down.w, true);
        if (l.loop)
            for (int g = 0; g < 4; ++g) {
                r.msg_down[g] = add_lin(l.msg[g].down, false);
                r.msg_fg[g] = addf(l.msg[g].forget);
                const uint32_t m = addf(l.msg[g].message, false);  // right after forget: one [2H][rank] matvec
                if (m != r.msg_fg[g] + H * R)
                    throw std::logic_error("msg gate layout");
            }
        if (l.full)
            r.qn = addf(l.q_norm), r.kn = addf(l.k_norm), r.vn = addf(l.v_norm);
        else
            r.input_norm = addf(l.input_norm);
        r.post_norm = addf(l.post_attn_norm);
        if (l.index > 0)
            r.attn_q = addf(l.attn_query);
        r.mlp_q = addf(l.mlp_query);
        r.q_scale = addf(l.q_scale);
        r.rel_scale = addf(l.rel_scale), r.rel_proj = addf(l.rel_proj);
        if (l.full)
            r.k_static = addf(l.k_static), r.v_static = addf(l.v_static);
        else
            r.k_conv = addf(l.k_conv), r.v_conv = addf(l.v_conv);
        r.conv_attn = addf(l.conv_attn), r.conv_mlp = addf(l.conv_mlp);
        r.router = addf(l.router), r.router_bias = addf(l.router_bias);
    }

    std::vector<VkDeviceSize> slab_size;
    for (Item& it : items) {
        VkDeviceSize off = slab_size.empty() ? 0 : align_up(slab_size.back(), align);
        if (slab_size.empty() || off + it.bytes > max_bind) {
            slab_size.push_back(0);
            off = 0;
        }
        it.slab = slab_size.size() - 1;
        it.off = off;
        slab_size.back() = off + it.bytes;
    }

    // ---- sizes, checked before anything large is allocated
    const uint64_t slots = uint64_t(P.slots);
    const VkDeviceSize kv_bytes = VkDeviceSize(n_ctx) * NKV * HD * 2;  // per slot, K or V, f16 [n_ctx][n_kv][hd]
    // conv states per slot: conv_k, conv_v [n_kv * hd][K-1], conv_attn, conv_mlp [H][K-1] (f32, the IR's layout)
    const uint64_t ckv = uint64_t(NKV) * HD * (K - 1), chid = uint64_t(H) * (K - 1);
    const uint64_t slot_conv = 2 * ckv + 2 * chid;
    const VkDeviceSize conv_bytes = VkDeviceSize(slots * slot_conv) * 4;
    const vkrt::AttnPlan ap_full = vkrt::attn_plan(HD, NH, NKV, n_ctx);
    const vkrt::AttnPlan ap_slide = vkrt::attn_plan(HD, NH, NKV, std::min(WIN, n_ctx));
    const uint64_t part_floats = std::max(ap_full.part_floats, ap_slide.part_floats);
    if (kv_bytes > wide_bind)
        throw std::runtime_error("VULKAN: KV cache of one slot (" + mib(kv_bytes) + ") exceeds one storage binding (" +
                                 mib(wide_bind) + "); lower VULKAN_N_CTX");
    if (VkDeviceSize(n_scales) * 4 > wide_bind || VkDeviceSize(n_cn) * 4 > wide_bind || conv_bytes > wide_bind)
        throw std::runtime_error("VULKAN: the weight scales (" + mib(VkDeviceSize(n_scales) * 4) + "), float weights (" +
                                 mib(VkDeviceSize(n_cn) * 4) + ") or conv states exceed one storage binding (" +
                                 mib(wide_bind) + ")");
    const VkDeviceSize zp_bytes = align_up(VkDeviceSize(n_scales), 4);
    VkDeviceSize need = 2 * kv_bytes * slots + VkDeviceSize(n_scales) * 4 + zp_bytes + VkDeviceSize(n_cn) * 4 +
                        conv_bytes + part_floats * 4;
    for (VkDeviceSize b : slab_size)
        need += b;
    const VkDeviceSize have = d.device_memory_bytes();
    if (need > have)
        throw std::runtime_error("VULKAN: the model needs " + mib(need) + " of device memory (KV cache " +
                                 mib(2 * kv_bytes * slots) + " at n_ctx " + std::to_string(n_ctx) +
                                 "), the device's largest memory heap has " + mib(have) + "; lower VULKAN_N_CTX");

    // ---- upload
    std::vector<const Buffer*> slabs;
    VkDeviceSize weight_bytes = 0;
    for (size_t i = 0; i < slab_size.size(); ++i) {
        slabs.push_back(make("weights" + std::to_string(i), slab_size[i]));
        weight_bytes += slab_size[i];
    }
    for (const Item& it : items) {
        const Linear& l = *it.l;
        const uint64_t rb = l.row_bytes();
        l.for_rows(it.row0, it.rows, [&](uint32_t src, uint32_t row, uint32_t n) {
            stream(d, *slabs[it.slab], it.off + VkDeviceSize(row - it.row0) * rb,
                   reinterpret_cast<const uint8_t*>(l.w) + uint64_t(src) * rb, VkDeviceSize(n) * rb);
        });
    }
    auto W = [&](size_t item) { return Range{slabs[items[item].slab], items[item].off, items[item].bytes}; };
    const Buffer* b_scales = make("scales", VkDeviceSize(n_scales) * 4);
    const uint64_t stage_floats = d.staging_size() / 4;
    for (const auto& [lp, off] : scale_at) {
        const Linear& l = *lp;
        const uint64_t rs = l.row_scales();
        l.for_rows(0, l.rows, [&](uint32_t src, uint32_t row, uint32_t n) {
            const uint64_t count = uint64_t(n) * rs;
            for (uint64_t done = 0; done < count;) {
                const uint64_t k = std::min(count - done, stage_floats);
                auto* f = reinterpret_cast<float*>(d.stage(*b_scales, (off + uint64_t(row) * rs + done) * 4, k * 4));
                l.read_scales(uint64_t(src) * rs + done, k, f);
                done += k;
            }
        });
    }
    const Buffer* b_zp = make("zero_points", zp_bytes);
    d.fill_zero(*b_zp);
    for (const auto& [lp, off] : scale_at) {
        const Linear& l = *lp;
        if (!l.zp)
            continue;
        const uint64_t rs = l.row_scales();
        l.for_rows(0, l.rows, [&](uint32_t src, uint32_t row, uint32_t n) {
            const uint64_t count = uint64_t(n) * rs;
            for (uint64_t done = 0; done < count;) {
                const uint64_t k = std::min(count - done, VkDeviceSize(d.staging_size()));
                l.read_zero_points(uint64_t(src) * rs + done, k, d.stage(*b_zp, off + uint64_t(row) * rs + done, k));
                done += k;
            }
        });
    }
    const Buffer* b_cn = make("constants", VkDeviceSize(n_cn) * 4);
    d.fill_zero(*b_cn);  // the alignment gaps
    for (const auto& [t, off] : cn_at)
        stream(d, *b_cn, VkDeviceSize(off) * 4, t->data, VkDeviceSize(t->size()) * 4);
    d.flush_staged();

    // ---- states: KV caches (f16, per slot) and the conv states (f32, one buffer), zeroed
    std::vector<const Buffer*> kc(slots), vc(slots);
    for (uint64_t s = 0; s < slots; ++s) {
        kc[s] = make("k_cache" + std::to_string(s), kv_bytes);
        vc[s] = make("v_cache" + std::to_string(s), kv_bytes);
        d.fill_zero(*kc[s]);
        d.fill_zero(*vc[s]);
    }
    const Buffer* b_conv = make("conv_states", conv_bytes);
    d.fill_zero(*b_conv);
    m_recs.push_back(b_conv);
    // float offsets of a slot's conv states, in the order of StateVar::sub
    auto conv_off = [&](int slot, int sub) -> uint32_t {
        const uint64_t base = uint64_t(slot) * slot_conv;
        const uint64_t o[4] = {0, ckv, 2 * ckv, 2 * ckv + chid};
        return uint32_t(base + o[sub]);
    };
    for (int s = 0; s < int(slots); ++s)
        for (int sub = 0; sub < 4; ++sub)
            m_state_at[{s, int(StateVar::Kind::Conv), sub}] = {b_conv, VkDeviceSize(conv_off(s, sub)) * 4,
                                                                size_t(sub < 2 ? ckv : chid)};

    // ---- activations
    uint32_t n_bs = 0;
    for (const InkVisit& v : P.visits)
        n_bs = std::max<uint32_t>(n_bs, uint32_t(v.stored_before + (v.boundary ? 1 : 0)));
    if (n_bs > 4)
        refuse(std::to_string(n_bs) + " block states (blockres.comp takes at most 4)");
    const Buffer* bs = make("block_states", VkDeviceSize(n_bs) * H * 4);
    const Buffer* xa = make("xa", H * 4);
    const Buffer* xb = make("xb", H * 4);
    const Buffer* xmsg = make("xmsg", H * 4);
    const Buffer* xe = make("embed", H * 4);
    const Buffer* ain = make("attn_in", 3 * H * 4);  // attention_input outputs (q, k, v inputs)
    const Buffer* gin = make("gated_in", 3 * H * 4); // after the message gates
    const Buffer* xn3 = make("xn3", 3 * H * 4);      // the q, k, v inputs after their RMSNorms
    const Buffer* g2h = make("gate_in", 4 * 2 * H * 4);
    const Buffer* gz = make("gate_z", 4 * R * 4);
    const Buffer* gfg = make("gate_fg", 4 * 2 * H * 4);
    // The attention projections' outputs (q, k, v, rel, sink, o_gate, k_dyn, v_dyn) side by side in one buffer, each
    // at an offset aligned for a range binding (256: WebGPU's minStorageBufferOffsetAlignment), so one dispatch can
    // write them all (matvec_zp_multi); every kernel binds its own range. Ranges of one buffer never overlap, which
    // WebGPU hosts accept in one dispatch (see bres below).
    const VkDeviceSize palign = std::max<VkDeviceSize>(256, align);
    VkDeviceSize proj_bytes = 0;
    auto proj_sub = [&](VkDeviceSize floats) {
        const Range r{nullptr, proj_bytes, std::max<VkDeviceSize>(floats * 4, 16)};
        proj_bytes = align_up(proj_bytes + r.size, palign);
        return r;
    };
    Range Rq = proj_sub(NH * HD), Rk = proj_sub(NKV * HD), Rv = proj_sub(NKV * HD), Rrel = proj_sub(NH * DR);
    Range Rsink = proj_sub(NH), Rog = proj_sub(NH * HD), Rkd = proj_sub(NKV * K), Rvd = proj_sub(NKV * K);
    const Buffer* bproj = make("proj", proj_bytes);
    for (Range* r : {&Rq, &Rk, &Rv, &Rrel, &Rsink, &Rog, &Rkd, &Rvd})
        r->buf = bproj;
    const Buffer* bbias = make("rel_bias", VkDeviceSize(NH) * REL_MAX * 4);
    const Buffer* batt = make("att", NH * HD * 4);
    const Buffer* bpart = make("attn_part", part_floats * 4);
    const Buffer* babr = make("attn_branch", H * 4);  // the attention branch, then the residual
    const Buffer* bmlp = make("mlp_in", H * 4);
    const Buffer* bxn = make("xn", H * 4);
    const Buffer* brl = make("router_logits", E * 4);
    const Buffer* bro = make("router_out", 16 * 4);  // uint ids[8]; float weights[8]
    const Buffer* bh = make("expert_h", VkDeviceSize(TOPK) * I * 4);
    const Buffer* bmsgs = make("messages", VkDeviceSize(loop_len) * 4 * H * 4);

    m_step = d.create_buffer("step", sizeof(vkrt::Step), Device::Mem::HostUpload, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    m_logits = d.create_buffer("logits", VkDeviceSize(V) * 4, Device::Mem::HostReadback, storage);

    // ---- the attention projections of a layer, batched: they read xn3 (at the q, k, v inputs' offsets) and write
    // the proj ranges, independent of each other. The asymmetric ones whose weights share a slab run as one
    // matvec_zp_multi dispatch (job table in `proj_jobs`, written here); a slab with one of them, or a symmetric one,
    // keeps its own matvec(_zp) dispatch as before. Per layer two variants: the q, k, v inputs at xn3 offsets 0, H, 2H
    // (`sep`, full layers and three distinct inputs) or all three at 0.
    struct PJob {
        const Lin* l;
        uint32_t in;  // 0 q, 1 k, 2 v input
        uint32_t out_off;
    };
    struct PGroup {
        std::vector<PJob> jobs;  // one job: a plain linear()
        Range w;                 // the slab range the jobs' weights lie in (several jobs)
        VkDeviceSize table = 0;  // job table offset in proj_jobs (bytes)
        uint32_t groups = 0;
    };
    std::vector<std::array<std::vector<PGroup>, 2>> pgroups(P.layers.size());
    std::vector<uint32_t> jobs_host;
    for (size_t li = 0; li < P.layers.size(); ++li) {
        const LRef& r = lr[li];
        // today's dispatch order: q, k, v, rel, sink, (k_dyn, v_dyn), o_gate
        std::vector<PJob> all = {{&r.q, 0, uint32_t(Rq.off / 4)},       {&r.k, 1, uint32_t(Rk.off / 4)},
                                 {&r.v, 2, uint32_t(Rv.off / 4)},       {&r.rel, 0, uint32_t(Rrel.off / 4)},
                                 {&r.sink, 0, uint32_t(Rsink.off / 4)}};
        if (P.layers[li].full)
            all.insert(all.end(), {{&r.kdyn, 1, uint32_t(Rkd.off / 4)}, {&r.vdyn, 2, uint32_t(Rvd.off / 4)}});
        all.push_back({&r.og, 0, uint32_t(Rog.off / 4)});
        for (int sep = 0; sep < 2; ++sep) {
            std::vector<PGroup>& gs = pgroups[li][size_t(sep)];
            std::map<size_t, size_t> by_slab;  // slab -> group (in order of first use)
            for (const PJob& j : all) {
                const Item& it = items[j.l->item];
                const bool batch = j.l->zp && it.off % 16 == 0 && j.l->cols % 16 == 0 && (H * j.in * sep) % 4 == 0;
                if (!batch) {
                    gs.push_back({{j}, {}, 0, 0});
                    continue;
                }
                auto f = by_slab.find(it.slab);
                if (f == by_slab.end()) {
                    f = by_slab.emplace(it.slab, gs.size()).first;
                    gs.push_back({{}, Range{slabs[it.slab], it.off, 0}, 0, 0});
                }
                gs[f->second].jobs.push_back(j);
            }
            for (PGroup& g : gs) {
                if (g.jobs.size() < 2 || !g.jobs[0].l->zp || g.w.buf == nullptr)
                    continue;
                VkDeviceSize lo = ~VkDeviceSize(0), hi = 0;
                for (const PJob& j : g.jobs) {
                    const Item& it = items[j.l->item];
                    lo = std::min(lo, it.off), hi = std::max(hi, it.off + it.bytes);
                }
                g.w.off = lo, g.w.size = hi - lo;  // within one slab, so within one binding; lo is a slab offset
                g.table = VkDeviceSize(jobs_host.size()) * 4;
                for (const PJob& j : g.jobs) {
                    const Item& it = items[j.l->item];
                    jobs_host.insert(jobs_host.end(), {g.groups, H * j.in * uint32_t(sep) / 4,
                                                       uint32_t((it.off - lo) / 16), j.l->rows, j.l->cols,
                                                       j.l->scale_off, j.out_off, 0u});
                    g.groups += (j.l->rows + 7) / 8;
                }
                jobs_host.resize(size_t(align_up(VkDeviceSize(jobs_host.size()) * 4, palign) / 4), 0u);
            }
        }
    }
    // The message gates' down projections of the attention inputs (gates 0, 1, 2 of a loop layer, side by side: input
    // g2h[i * 2H ..], output gate_z[i * R ..]) as one matvec_zp_multi dispatch, when the three are asymmetric and
    // their weights share a slab; otherwise (msg_jobs[layer].groups == 0) three matvec(_zp) dispatches as before.
    std::vector<PGroup> msg_jobs(P.layers.size());
    for (size_t li = 0; li < P.layers.size(); ++li) {
        if (!P.layers[li].loop)
            continue;
        const LRef& r = lr[li];
        const size_t slab = items[r.msg_down[0].item].slab;
        bool ok = (2 * H) % 4 == 0;
        VkDeviceSize lo = ~VkDeviceSize(0), hi = 0;
        for (int g = 0; g < 3; ++g) {
            const Lin& l = r.msg_down[g];
            const Item& it = items[l.item];
            ok = ok && l.zp && it.slab == slab && it.off % 16 == 0 && l.cols % 16 == 0;
            lo = std::min(lo, it.off), hi = std::max(hi, it.off + it.bytes);
        }
        if (!ok)
            continue;
        PGroup& g = msg_jobs[li];
        g.w = Range{slabs[slab], lo, hi - lo};
        g.table = VkDeviceSize(jobs_host.size()) * 4;
        for (uint32_t i = 0; i < 3; ++i) {
            const Lin& l = r.msg_down[i];
            g.jobs.push_back({&l, 0, i * R});
            jobs_host.insert(jobs_host.end(), {g.groups, i * 2 * H / 4, uint32_t((items[l.item].off - lo) / 16), l.rows,
                                               l.cols, l.scale_off, i * R, 0u});
            g.groups += (l.rows + 7) / 8;
        }
        jobs_host.resize(size_t(align_up(VkDeviceSize(jobs_host.size()) * 4, palign) / 4), 0u);
    }
    const Buffer* bjobs = make("proj_jobs", std::max<VkDeviceSize>(VkDeviceSize(jobs_host.size()) * 4, 16));
    if (!jobs_host.empty())
        d.upload(*bjobs, 0, jobs_host.data(), VkDeviceSize(jobs_host.size()) * 4);

    // ---- kernels
    const vkrt::Kernel& k_embed = d.kernel(P.embed.zp ? "embed_zp" : "embed");
    const vkrt::Kernel& k_norm = d.kernel("rmsnorm");
    const vkrt::Kernel& k_normm = d.kernel("rmsnorm_multi");
    const vkrt::Kernel& k_mv = d.kernel("matvec");
    const vkrt::Kernel& k_mvz = d.kernel("matvec_zp");
    const vkrt::Kernel& k_mvzm = d.kernel("matvec_zp_multi");
    const vkrt::Kernel& k_mvf = d.kernel("matvec_f32");
    const vkrt::Kernel& k_mvfm = d.kernel("matvec_f32_multi");
    const vkrt::Kernel& k_qprep = d.kernel("qprep");
    const vkrt::Kernel& k_sconv = d.kernel("sconv");
    const vkrt::Kernel& k_sconvm = d.kernel("sconv_multi");
    const vkrt::Kernel& k_dconv = d.kernel("dynconv");
    const vkrt::Kernel& k_dconvm = d.kernel("dynconv_multi");
    const vkrt::Kernel& k_kvs = d.kernel("kvstore");
    const vkrt::Kernel& k_router = d.kernel("router");
    const vkrt::Kernel& k_cap = d.kernel("softcap");
    const vkrt::Kernel& k_bres = d.kernel("blockres");
    const vkrt::Kernel& k_bresm = d.kernel("blockres_multi");
    const vkrt::Kernel& k_msg = d.kernel("msg_gate");
    const vkrt::Kernel& k_msgm = d.kernel("msg_gate_multi");
    const vkrt::Kernel& k_rb = d.kernel("relbias");
    const vkrt::Kernel& k_attn1 = d.kernel("attn_ink");
    const vkrt::Kernel& k_attns = d.kernel("attn_split_ink");
    const vkrt::Kernel& k_merge = d.kernel("attn_merge_ink");
    const vkrt::Kernel& k_gm = d.kernel("gate_mul");
    const vkrt::Kernel *k_gu = nullptr, *k_down = nullptr;
    try {
        k_gu = &d.kernel("moe_gateup");
        k_down = &d.kernel("moe_down");
    } catch (const std::exception& e) {
        refuse(std::string("the expert kernels (moe_gateup, moe_down) are not available: ") + e.what());
    }

    // a hidden vector: buffer + offset in floats
    struct Loc {
        const Buffer* b = nullptr;
        uint32_t off = 0;
        bool operator==(const Loc& o) const { return b == o.b && off == o.off; }
    };
    auto rng = [&](Loc l, uint32_t n = 1) { return Range{l.b, VkDeviceSize(l.off) * 4, VkDeviceSize(n) * H * 4}; };
    auto BS = [&](int n) { return Loc{bs, uint32_t(n) * H}; };
    const float eps = float(C.norm_eps);
    // Where visit vi's output goes (shared by the decode and the chunk recordings, each with its own buffers): the next
    // pass's message source, the block-state row the next visit (a block boundary) reads as its input, or the other of
    // two scratch buffers.
    auto out_loc = [&](size_t vi, Loc in, Loc a, Loc b, Loc msg, auto bs_row) -> Loc {
        const InkVisit& v = P.visits[vi];
        const InkVisit* next = vi + 1 < P.visits.size() ? &P.visits[vi + 1] : nullptr;
        if (v.msg_source)
            return msg;
        if (next && next->boundary)
            return bs_row(next->stored_before);
        return in.b == a.b ? b : a;
    };

    // Records the decode step; `split`: split attention (positions >= kSplitFrom). Returns the dispatches and, in
    // n_pre, how many of them make the prefill variant (everything before the final residual, norm and lm_head).
    auto record = [&](bool split, size_t& n_pre) {
        std::vector<Dispatch> ds;
        auto push = [&](Dispatch z, bool barrier = true) {
            z.barrier_after = barrier;
            ds.push_back(z);
        };
        auto rms = [&](Range in, uint32_t w_off, Range out, bool barrier = true) {
            Dispatch z;
            z.kernel = &k_norm;
            z.params.u[0] = H, z.params.u[1] = w_off, z.params.f[0] = eps;
            z.storage = {in, {b_cn}, out};
            push(z, barrier);
        };
        // y[out_off ..] (=|+=) l(x); x bound by range at its start
        auto linear = [&](Range in, const Lin& l, const Buffer* out, uint32_t out_off, bool barrier = true) {
            Dispatch z;
            z.kernel = l.zp ? &k_mvz : &k_mv;
            z.params.u[0] = l.cols, z.params.u[1] = l.rows, z.params.u[2] = out_off, z.params.u[3] = l.scale_off;
            z.storage = {in, W(l.item), {b_scales}, {out}};
            if (l.zp)
                z.storage.push_back({b_zp});
            z.groups = (l.rows + 7) / 8;
            push(z, barrier);
        };
        // y[out_off + r] = sum_c W[r][c] x[x_off + c], W row-major [rows][in] at w_off of the constants
        auto mvf = [&](const Buffer* x, uint32_t x_off, uint32_t w_off, uint32_t rows, uint32_t in, const Buffer* y,
                       uint32_t y_off, bool barrier = true) {
            Dispatch z;
            z.kernel = &k_mvf;
            z.params.u[0] = in, z.params.u[1] = rows, z.params.u[2] = y_off, z.params.u[3] = w_off;
            z.params.u[4] = 0, z.params.u[5] = x_off, z.params.u[6] = 1;
            z.storage = {{x}, {b_cn}, {y}};
            z.groups = (rows + 7) / 8;
            push(z, barrier);
        };
        // nj > 1: nj calls in one blockres_multi dispatch, call j with queries at q_off + j * qs, output at o_off + j * os
        auto bres = [&](uint32_t nb, uint32_t bs_off, Loc part, uint32_t q_off, uint32_t nq, const Buffer* out,
                        uint32_t o_off, bool barrier = true, uint32_t nj = 1, uint32_t qs = 0, uint32_t os = 0) {
            Dispatch z;
            z.kernel = &k_bres;
            if (nj > 1) {
                z.kernel = &k_bresm;
                z.params.u[7] = nj, z.params.u[8] = qs, z.params.u[9] = os;
                z.groups = nj;
            }
            z.params.u[0] = H, z.params.u[1] = nb, z.params.u[2] = nq, z.params.u[3] = bs_off;
            z.params.u[4] = part.off, z.params.u[5] = q_off, z.params.u[6] = o_off;
            z.params.f[0] = eps, z.params.f[1] = float(1.0 / std::sqrt(double(H)));
            z.storage = {{bs}, {part.b}, {b_cn}, {out}};
            // Bind the rows the shader reads, not the whole buffers: at a block boundary the partial state is a row of
            // the block-state buffer (BS(stored), right after the nb rows read), and two whole-buffer bindings of one
            // buffer make WebGPU hosts (unkernel's kwvk binds read-only SPIR-V buffers read_write) copy one aside and
            // break the compute pass. The rows never overlap, so the ranges don't. Offsets are multiples of H * 4
            // bytes (9216 for Inkling-2-Mini's H = 2304, 256 for the tiny H = 64), which meet every storage offset
            // alignment (Vulkan allows at most 256, WebGPU asks 256); for an H that doesn't, or a partial state among
            // the rows read (no visit order makes one), keep the whole buffers. nb == 0 reads no block state: bind
            // router_out there (in no other binding here; a size of 0 would mean the whole buffer again).
            constexpr VkDeviceSize kAlign = 256;
            const VkDeviceSize row = VkDeviceSize(H) * 4;
            const bool part_in_read = part.b == bs && part.off >= bs_off && part.off < bs_off + nb * H;
            if (row % kAlign == 0 && !part_in_read) {
                z.params.u[3] = 0, z.params.u[4] = 0;
                z.storage[0] = nb ? Range{bs, VkDeviceSize(bs_off) * 4, VkDeviceSize(nb) * row} : Range{bro};
                z.storage[1] = Range{part.b, VkDeviceSize(part.off) * 4, row};
            }
            push(z, barrier);
        };
        // sconv in place on x[x_off ..] (+ r[r_off ..] when add)
        auto sconv = [&](Range x, uint32_t x_off, uint32_t c, uint32_t w_off, uint32_t s_off, bool add,
                         Loc res, bool barrier = true) {
            Dispatch z;
            z.kernel = &k_sconv;
            z.params.u[0] = c, z.params.u[1] = K, z.params.u[2] = w_off, z.params.u[3] = s_off;
            z.params.u[4] = x_off, z.params.u[5] = add ? 1 : 0, z.params.u[6] = add ? res.off : 0;
            z.params.f[0] = float(C.static_conv_div);
            // r is read only when add: otherwise bind router_out, a buffer in no other binding here (x again would be a
            // second binding of x's buffer, and b_cn a second one of the constants; WebGPU hosts copy either aside)
            z.storage = {x, {b_cn}, {b_conv}, {add ? res.b : bro}};
            z.groups = (c + 255) / 256;
            push(z, barrier);
        };
        // message gate g of loop layer `ll` on h (a hidden vector), the message msgs[ll][g]; result in y
        // (three or four gates run side by side: each has its own temporaries at index `slot`)
        struct Gate {
            Loc h;
            int g;
            Loc y;
        };
        // msg_gate_multi: the gates' dispatches of one mode as one, when every gate's h is in one buffer (and y, MODE 1)
        // and each offset steps by a fixed amount from gate to gate; otherwise one msg_gate per gate
        auto gate_strides = [&](const std::vector<Gate>& gs, uint32_t ll, bool mode1, std::array<uint32_t, 4>& st) {
            if (gs.size() < 2)
                return false;
            for (size_t i = 0; i < gs.size(); ++i)
                if (gs[i].h.b != gs[0].h.b || (mode1 && gs[i].y.b != gs[0].y.b))
                    return false;
            auto at = [&](size_t i) -> std::array<uint32_t, 4> {
                return {gs[i].h.off, (ll * 4 + uint32_t(gs[i].g)) * H, mode1 ? uint32_t(i) * 2 * H : 0u,
                        mode1 ? gs[i].y.off : uint32_t(i) * 2 * H};
            };
            for (int k = 0; k < 4; ++k)
                st[size_t(k)] = at(1)[size_t(k)] - at(0)[size_t(k)];
            for (size_t i = 0; i < gs.size(); ++i)
                for (int k = 0; k < 4; ++k)
                    if (at(i)[size_t(k)] != at(0)[size_t(k)] + uint32_t(i) * st[size_t(k)])
                        return false;
            return true;
        };
        auto gates = [&](const LRef& r, uint32_t ll, const std::vector<Gate>& gs) {
            std::array<uint32_t, 4> st{};
            if (gate_strides(gs, ll, false, st)) {
                Dispatch z;
                z.kernel = &k_msgm;
                z.params.u[0] = H, z.params.u[1] = 0, z.params.u[2] = gs[0].h.off;
                z.params.u[3] = (ll * 4 + uint32_t(gs[0].g)) * H, z.params.u[4] = 0, z.params.u[5] = 0;
                z.params.u[6] = st[0], z.params.u[7] = st[1], z.params.u[8] = st[2], z.params.u[9] = st[3];
                z.params.u[10] = uint32_t(gs.size()), z.params.f[0] = eps;
                z.storage = {{gs[0].h.b}, {bmsgs}, {gfg}, {g2h}};
                z.groups = uint32_t(gs.size());
                push(z, true);
            } else {
                for (size_t i = 0; i < gs.size(); ++i) {
                    Dispatch z;
                    z.kernel = &k_msg;
                    z.params.u[0] = H, z.params.u[1] = 0, z.params.u[2] = gs[i].h.off;
                    z.params.u[3] = (ll * 4 + uint32_t(gs[i].g)) * H, z.params.u[4] = 0;
                    z.params.u[5] = uint32_t(i) * 2 * H, z.params.f[0] = eps;
                    z.storage = {{gs[i].h.b}, {bmsgs}, {gfg}, {g2h}};
                    push(z, i + 1 == gs.size());
                }
            }
            const PGroup& md = msg_jobs[size_t(&r - lr.data())];
            if (gs.size() == 3 && md.groups && gs[0].g == 0 && gs[1].g == 1 && gs[2].g == 2) {
                Dispatch z;  // the three down projections in one dispatch (msg_jobs)
                z.kernel = &k_mvzm;
                z.params.u[0] = 3;
                z.storage = {{g2h}, md.w, {b_scales}, {gz}, {b_zp}, {bjobs, md.table, VkDeviceSize(3) * 32}};
                z.groups = md.groups;
                push(z, true);
            } else {
                for (size_t i = 0; i < gs.size(); ++i)
                    linear(Range{g2h, VkDeviceSize(i) * 2 * H * 4, VkDeviceSize(2) * H * 4}, r.msg_down[gs[i].g], gz,
                           uint32_t(i) * R, i + 1 == gs.size());
            }
            if (gs.size() == 2 || gs.size() == 3) {  // forget then message: [2H][rank], one matvec_f32_multi
                Dispatch z;
                z.kernel = &k_mvfm;
                z.params.u[0] = R, z.params.u[1] = 2 * H, z.params.u[2] = 0, z.params.u[3] = r.msg_fg[gs[0].g];
                z.params.u[4] = 0, z.params.u[5] = 0, z.params.u[6] = 1, z.params.u[7] = uint32_t(gs.size());
                z.params.u[8] = R, z.params.u[9] = 2 * H, z.params.u[10] = r.msg_fg[gs[1].g];
                z.params.u[11] = gs.size() == 3 ? r.msg_fg[gs[2].g] : 0;
                z.storage = {{gz}, {b_cn}, {gfg}};
                z.groups = uint32_t(gs.size()) * ((2 * H + 7) / 8);
                push(z, true);
            } else {
                for (size_t i = 0; i < gs.size(); ++i)  // forget then message: [2H][rank]
                    mvf(gz, uint32_t(i) * R, r.msg_fg[gs[i].g], 2 * H, R, gfg, uint32_t(i) * 2 * H,
                        i + 1 == gs.size());
            }
            if (gate_strides(gs, ll, true, st)) {
                Dispatch z;
                z.kernel = &k_msgm;
                z.params.u[0] = H, z.params.u[1] = 1, z.params.u[2] = gs[0].h.off;
                z.params.u[3] = (ll * 4 + uint32_t(gs[0].g)) * H, z.params.u[4] = 0, z.params.u[5] = gs[0].y.off;
                z.params.u[6] = st[0], z.params.u[7] = st[1], z.params.u[8] = st[2], z.params.u[9] = st[3];
                z.params.u[10] = uint32_t(gs.size()), z.params.f[0] = eps;
                z.storage = {{gs[0].h.b}, {bmsgs}, {gfg}, {gs[0].y.b}};
                z.groups = uint32_t(gs.size()) * ((H + 255) / 256);
                push(z, true);
                return;
            }
            for (size_t i = 0; i < gs.size(); ++i) {
                Dispatch z;
                z.kernel = &k_msg;
                z.params.u[0] = H, z.params.u[1] = 1, z.params.u[2] = gs[i].h.off;
                z.params.u[3] = (ll * 4 + uint32_t(gs[i].g)) * H, z.params.u[4] = uint32_t(i) * 2 * H;
                z.params.u[5] = gs[i].y.off, z.params.f[0] = eps;
                z.storage = {{gs[i].h.b}, {bmsgs}, {gfg}, {gs[i].y.b}};
                z.groups = (H + 255) / 256;
                push(z, i + 1 == gs.size());
            }
        };

        // embedding (u8 row parts), then its RMSNorm into the first visit's input
        for (size_t i = 0; i < embed_parts.size(); ++i) {
            Dispatch z;
            z.kernel = &k_embed;
            z.params.u[0] = embed_parts[i].row_begin, z.params.u[1] = embed_parts[i].rows, z.params.u[2] = H;
            z.params.u[3] = embed_soff;
            z.storage = {W(embed_parts[i].item), {b_scales}, {xe}};
            if (P.embed.zp)
                z.storage.push_back({b_zp});
            push(z, i + 1 == embed_parts.size());
        }
        Loc cur = P.visits.front().boundary ? BS(0) : Loc{xa, 0};
        rms({xe}, off_embed_norm, rng(cur));

        Loc pre{};  // the pre-loop hidden state (the input of the first loop visit)
        for (size_t vi = 0; vi < P.visits.size(); ++vi) {
            const InkVisit& v = P.visits[vi];
            const InkLayer& L = P.layers[size_t(v.layer)];
            const LRef& r = lr[size_t(v.layer)];
            const uint32_t stored = uint32_t(v.stored_before);
            if (v.save_pre_loop)
                pre = cur;
            Loc in = cur;
            if (v.restore_pre_loop) {
                in = pre;
                // this pass's messages, for every loop layer: message_input over the previous pass's block states
                // after its first one, and its output
                const uint32_t pre_stored = uint32_t(v.stored_before);
                // one blockres_multi dispatch: the same block states and xmsg, query and output step 4H per layer
                if (loop_len)
                    bres(uint32_t(v.msg_stack - 1), (pre_stored + 1) * H, Loc{xmsg, 0}, off_msg_q, 4, bmsgs, 0, true,
                         loop_len, 4 * H, 4 * H);
            }
            if (v.boundary && !(in == BS(int(stored))))
                refuse("visit of layer " + std::to_string(v.layer) + " pass " + std::to_string(v.pass) +
                       ": a block boundary whose input is not in the block-state buffer");
            if (v.save_pre_loop && !v.boundary)
                refuse("the first loop layer is not a block boundary (its input could not be kept without a copy)");
            // where this visit's output goes
            const Loc out = out_loc(vi, in, Loc{xa, 0}, Loc{xb, 0}, Loc{xmsg, 0}, BS);
            const bool msgs = v.msg_query >= 0;
            const uint32_t ll = msgs ? uint32_t(v.msg_query) : 0;

            // -- attention inputs (q, k, v): attention_input, message gates, input RMSNorms
            Loc src[3] = {in, in, in};
            if (v.attn_queries > 0) {
                bres(stored, 0, in, r.attn_q, uint32_t(v.attn_queries), ain, 0);
                for (uint32_t c = 0; c < 3; ++c)
                    src[c] = Loc{ain, (v.attn_queries == 3 ? c : 0) * H};
            }
            if (msgs) {
                std::vector<Gate> gs;
                for (int c = 0; c < 3; ++c)
                    gs.push_back({src[c], c, Loc{gin, uint32_t(c) * H}});
                gates(r, ll, gs);
                for (uint32_t c = 0; c < 3; ++c)
                    src[c] = Loc{gin, c * H};
            }
            Range nq, nk, nv;
            // the three norms into xn3[c * H] (weights w[c]): one rmsnorm_multi dispatch when the inputs share a
            // buffer (not xn3) and their offsets step evenly, else three rmsnorm dispatches
            auto rms3 = [&](const uint32_t (&w)[3]) {
                const uint32_t xs = src[1].off - src[0].off;
                if (src[1].b == src[0].b && src[2].b == src[0].b && src[0].b != xn3 && src[2].off - src[1].off == xs) {
                    Dispatch z;
                    z.kernel = &k_normm;
                    z.params.u[0] = H, z.params.u[1] = 3;
                    z.params.u[4] = src[0].off, z.params.u[5] = xs, z.params.u[6] = 0, z.params.u[7] = H;
                    z.params.u[8] = w[0], z.params.u[9] = w[1], z.params.u[10] = w[2], z.params.f[0] = eps;
                    z.storage = {{src[0].b}, {b_cn}, {xn3}};
                    z.groups = 3;
                    push(z, true);
                    return;
                }
                for (uint32_t c = 0; c < 3; ++c)
                    rms(rng(src[c]), w[c], rng({xn3, c * H}), c == 2);
            };
            if (L.full) {
                rms3({r.qn, r.kn, r.vn});
                nq = rng({xn3, 0}), nk = rng({xn3, H}), nv = rng({xn3, 2 * H});
            } else if (src[0] == src[1] && src[1] == src[2]) {
                rms(rng(src[0]), r.input_norm, rng({xn3, 0}));
                nq = nk = nv = rng({xn3, 0});
            } else {
                rms3({r.input_norm, r.input_norm, r.input_norm});
                nq = rng({xn3, 0}), nk = rng({xn3, H}), nv = rng({xn3, 2 * H});
            }
            // -- projections (all read the normalised inputs only): batched per weight slab (pgroups)
            {
                const bool sep = nk.off != nq.off;
                if (nq.off != 0 || nk.off != (sep ? VkDeviceSize(H) * 4 : 0) ||
                    nv.off != (sep ? VkDeviceSize(2) * H * 4 : 0))
                    throw std::logic_error("projection inputs");
                const std::vector<PGroup>& gs = pgroups[size_t(v.layer)][sep ? 1 : 0];
                for (size_t gi = 0; gi < gs.size(); ++gi) {
                    const PGroup& g = gs[gi];
                    const bool last = gi + 1 == gs.size();
                    if (g.jobs.size() == 1) {
                        const PJob& j = g.jobs[0];
                        linear(j.in == 0 ? nq : j.in == 1 ? nk : nv, *j.l, bproj, j.out_off, last);
                        continue;
                    }
                    Dispatch z;
                    z.kernel = &k_mvzm;
                    z.params.u[0] = uint32_t(g.jobs.size());
                    z.storage = {{xn3}, g.w, {b_scales}, {bproj}, {b_zp},
                                 {bjobs, g.table, VkDeviceSize(g.jobs.size()) * 32}};
                    z.groups = g.groups;
                    push(z, last);
                }
            }
            // -- q scale / clip / log scaling; k, v short convs; relative-position bias
            {
                Dispatch z;
                z.kernel = &k_qprep;
                z.params.u[0] = HD, z.params.u[1] = NH, z.params.u[2] = r.q_scale, z.params.u[3] = L.full ? 1 : 0;
                z.params.u[4] = 0;
                z.params.f[0] = float(C.qk_clip), z.params.f[1] = float(C.log_alpha);
                z.params.f[2] = float(C.log_floor), z.params.f[3] = float(C.clip_eps);
                z.storage = {Rq, {b_cn}};
                z.groups = NH;
                push(z, false);
            }
            const uint32_t KV = NKV * HD;
            if (L.full && Rv.off > Rk.off && Rvd.off > Rkd.off && Rkd.off >= Rv.off + Rv.size) {
                // the k and v convs in one dynconv_multi dispatch: x binds proj from k's range to the end of v's,
                // the dynamic weights from k_dyn's to the end of v_dyn's (after v: the two ranges do not overlap)
                Dispatch z;
                z.kernel = &k_dconvm;
                z.params.u[0] = KV, z.params.u[1] = K, z.params.u[2] = NKV;
                z.params.u[3] = r.k_static, z.params.u[4] = conv_off(v.slot, 0), z.params.u[5] = 0, z.params.u[6] = 0;
                z.params.u[8] = r.v_static, z.params.u[9] = conv_off(v.slot, 1);
                z.params.u[10] = uint32_t((Rvd.off - Rkd.off) / 4), z.params.u[11] = uint32_t((Rv.off - Rk.off) / 4);
                z.params.f[0] = float(C.dynamic_conv_div);
                z.storage = {Range{bproj, Rk.off, Rv.off + Rv.size - Rk.off}, {b_cn},
                             Range{bproj, Rkd.off, Rvd.off + Rvd.size - Rkd.off}, {b_conv}};
                z.groups = 2 * ((KV + 255) / 256);
                push(z, false);
            } else if (L.full) {
                for (int c = 0; c < 2; ++c) {
                    Dispatch z;
                    z.kernel = &k_dconv;
                    z.params.u[0] = KV, z.params.u[1] = K, z.params.u[2] = NKV;
                    z.params.u[3] = c ? r.v_static : r.k_static, z.params.u[4] = conv_off(v.slot, c);
                    z.params.u[5] = 0, z.params.u[6] = 0;
                    z.params.f[0] = float(C.dynamic_conv_div);
                    z.storage = {c ? Rv : Rk, {b_cn}, c ? Rvd : Rkd, {b_conv}};
                    z.groups = (KV + 255) / 256;
                    push(z, false);
                }
            } else if (Rv.off > Rk.off) {
                // the k and v convs in one sconv_multi dispatch: x binds proj from k's range to the end of v's
                Dispatch z;
                z.kernel = &k_sconvm;
                z.params.u[0] = KV, z.params.u[1] = K, z.params.u[2] = r.k_conv, z.params.u[3] = conv_off(v.slot, 0);
                z.params.u[4] = 0, z.params.u[5] = 0, z.params.u[6] = 0;
                z.params.u[8] = r.v_conv, z.params.u[9] = conv_off(v.slot, 1);
                z.params.u[10] = uint32_t((Rv.off - Rk.off) / 4), z.params.u[11] = 0;
                z.params.f[0] = float(C.static_conv_div);
                z.storage = {Range{bproj, Rk.off, Rv.off + Rv.size - Rk.off}, {b_cn}, {b_conv}, {bro}};
                z.groups = 2 * ((KV + 255) / 256);
                push(z, false);
            } else {
                sconv(Rk, 0, KV, r.k_conv, conv_off(v.slot, 0), false, {}, false);
                sconv(Rv, 0, KV, r.v_conv, conv_off(v.slot, 1), false, {}, false);
            }
            const uint32_t REL = L.full ? REL_FULL : WIN;
            {
                Dispatch z;
                z.kernel = &k_rb;
                z.params.u[0] = NH, z.params.u[1] = DR, z.params.u[2] = REL;
                z.params.f[0] = float(C.rel_clip), z.params.f[1] = L.full ? float(C.log_alpha) : 0.f;
                z.params.f[2] = float(C.log_floor);
                z.storage = {Rrel,
                             {b_cn, VkDeviceSize(r.rel_scale) * 4, VkDeviceSize(NH) * DR * 4},
                             {b_cn, VkDeviceSize(r.rel_proj) * 4, VkDeviceSize(DR) * REL * 4},
                             {bbias}};
                z.groups = NH * ((REL + 255) / 256);
                push(z, true);
            }
            // -- k clip, v norm, f16 store into this slot's cache
            {
                Dispatch z;
                z.kernel = &k_kvs;
                z.params.u[0] = HD, z.params.u[1] = NKV, z.params.u[2] = 0, z.params.u[3] = 0, z.params.u[4] = 0;
                z.params.f[0] = float(C.qk_clip), z.params.f[1] = eps, z.params.f[2] = float(C.clip_eps);
                z.storage = {Rk, Rv, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}};
                z.groups = 2 * NKV;
                push(z);
            }
            // -- attention: window on sliding visits, bias, sink; single pass or split + merge
            {
                const uint32_t win = L.full ? 0 : WIN;
                const vkrt::AttnPlan& ap = L.full ? ap_full : ap_slide;
                vkrt::Params pr;
                pr.u[0] = HD, pr.u[1] = NH, pr.u[2] = NKV;
                pr.u[5] = win, pr.u[6] = REL, pr.u[7] = 0;  // RING 0: the full cache
                pr.f[0] = float(C.attn_scale);
                if (!split) {
                    Dispatch a;
                    a.kernel = &k_attn1;
                    a.params = pr;
                    a.storage = {Rq, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}, {batt}, {bbias}, Rsink};
                    a.groups = NH;
                    push(a);
                } else {
                    pr.u[3] = ap.splits, pr.u[4] = ap.heads_per_group;
                    Dispatch a;
                    a.kernel = &k_attns;
                    a.params = pr;
                    a.storage = {Rq, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}, {bpart}, {bbias}};
                    a.groups = ap.split_workgroups;
                    push(a);
                    Dispatch m;
                    m.kernel = &k_merge;
                    m.params = pr;
                    m.storage = {{bpart}, {batt}, Rsink};
                    m.groups = NH;
                    push(m);
                }
            }
            // -- sigmoid output gate, o_proj, post-attention conv (+ the block residual unless a boundary)
            {
                Dispatch z;
                z.kernel = &k_gm;
                z.params.u[0] = NH * HD, z.params.u[1] = 0;
                z.storage = {{batt}, Rog};
                z.groups = (NH * HD + 255) / 256;
                push(z);
            }
            linear({batt}, r.o, babr, 0);
            sconv({babr}, 0, H, r.conv_attn, conv_off(v.slot, 2), !v.boundary, in);
            // -- mlp_input (a boundary visit's input is the newest block state), message gate, norm
            bres(stored + (v.boundary ? 1 : 0), 0, Loc{babr, 0}, r.mlp_q, 1, bmlp, 0);
            // The mlp message gate writes out of place, into gated_in's first slot: in place on mlp_in (h and y one
            // range) makes WebGPU hosts copy h aside and break the compute pass. gated_in is dead here: its only
            // writer is the attention-input gates above, read only by the input RMSNorms of this same visit (src[c],
            // before the projections); every later visit that reads it writes it first (gates before its RMSNorms),
            // the final residual and lm_head never touch it, the prefill programs are prefixes of these same
            // dispatches, and no state variable maps to it (m_state_at holds the conv states). mlp_in after the
            // gate was read only by the post_norm RMSNorm below, which now reads the gate's output instead.
            Range mlp_in{bmlp, 0, VkDeviceSize(H) * 4};
            if (msgs) {
                gates(r, ll, {{Loc{bmlp, 0}, 3, Loc{gin, 0}}});
                mlp_in = rng(Loc{gin, 0});
            }
            rms(mlp_in, r.post_norm, {bxn});
            // -- router (f32) and experts
            mvf(bxn, 0, r.router, E, H, brl, 0);
            {
                Dispatch z;
                z.kernel = &k_router;
                z.params.u[0] = E, z.params.u[1] = TOPK, z.params.u[2] = 0, z.params.u[3] = r.router_bias;
                z.params.u[4] = 0;
                z.params.f[0] = float(C.router_eps), z.params.f[1] = float(C.route_scale);
                z.storage = {{brl}, {b_cn}, {bro}};
                push(z);
            }
            {
                Dispatch z;
                z.kernel = k_gu;
                z.params.u[0] = H, z.params.u[1] = I, z.params.u[2] = r.gate.scale_off, z.params.u[3] = r.up.scale_off;
                z.params.u[4] = r.gate.group, z.params.u[5] = E, z.params.u[6] = TOPK;
                z.params.f[0] = float(C.gate_softcap), z.params.f[1] = float(C.up_softcap);
                z.storage = {{bxn}, W(r.gate.item), W(r.up.item), {b_scales}, {b_zp}, {bro}, {bh}};
                z.groups = (TOPK * I + 7) / 8;
                push(z);
            }
            {
                Dispatch z;
                z.kernel = k_down;
                z.params.u[0] = I, z.params.u[1] = H, z.params.u[2] = out.off, z.params.u[3] = r.down.scale_off;
                z.params.u[4] = 0, z.params.u[5] = r.down.group, z.params.u[6] = E, z.params.u[7] = TOPK;
                z.storage = {{bh}, W(r.down.item), {b_scales}, {b_zp}, {bro}, {out.b}};
                z.groups = (H + 7) / 8;
                push(z);
            }
            // -- post-MLP conv + the residual: the visit's output
            sconv({out.b}, out.off, H, r.conv_mlp, conv_off(v.slot, 3), true, Loc{babr, 0});
            cur = out;
        }
        n_pre = ds.size();
        // final_input, final norm, lm_head (u8 row parts), logits softcap
        uint32_t n_final = 0;
        for (const InkVisit& v : P.visits)
            n_final = std::max<uint32_t>(n_final, uint32_t(v.stored_before + (v.boundary ? 1 : 0)));
        bres(n_final, 0, cur, off_final_q, 1, bmlp, 0);
        rms({bmlp}, off_final_norm, {bxn});
        for (size_t i = 0; i < lm_parts.size(); ++i) {
            Dispatch z;
            z.kernel = P.lm_head.zp ? &k_mvz : &k_mv;
            z.params.u[0] = H, z.params.u[1] = lm_parts[i].rows, z.params.u[2] = lm_parts[i].row_begin;
            z.params.u[3] = lm_soff + lm_parts[i].row_begin;
            z.storage = {{bxn}, W(lm_parts[i].item), {b_scales}, {&m_logits}};
            if (P.lm_head.zp)
                z.storage.push_back({b_zp});
            z.groups = (lm_parts[i].rows + 7) / 8;
            push(z, i + 1 == lm_parts.size());
        }
        {
            Dispatch z;
            z.kernel = &k_cap;
            z.params.u[0] = V, z.params.u[1] = 0, z.params.f[0] = float(C.logit_softcap);
            z.storage = {{&m_logits}};
            z.groups = (V + 255) / 256;
            push(z);
        }
        return ds;
    };

    size_t n_pre = 0, n_pre1 = 0;
    const std::vector<Dispatch> ds = record(true, n_pre), ds1 = record(false, n_pre1);
    if (vkrt::dump_program_wanted()) {
        vkrt::dump_program(d, "decode_split", ds);  // positions >= kSplitFrom
        vkrt::dump_program(d, "decode", ds1);       // below kSplitFrom: single-pass attention
    }
    m_full = std::make_unique<vkrt::Program>(d, m_step, ds, &m_logits);
    m_prefill = std::make_unique<vkrt::Program>(d, m_step, std::vector<Dispatch>(ds.begin(), ds.begin() + n_pre),
                                                nullptr);
    m_full1 = std::make_unique<vkrt::Program>(d, m_step, ds1, &m_logits);
    m_prefill1 = std::make_unique<vkrt::Program>(d, m_step, std::vector<Dispatch>(ds1.begin(), ds1.begin() + n_pre1),
                                                 nullptr);
    // ---- chunked prompt reading: the same visits for a chunk of up to T prompt tokens (positions st.pos ..
    // st.pos + st.n - 1), recorded once, one submit per chunk. Its own activation buffers ([T][...] f32 rows); the
    // weights, the KV caches (RING 0: every slot holds all n_ctx positions, sliding layers too) and the conv states are
    // the decode step's. Per visit, as the decode step does it but for st.n tokens at once: the per-token kernels' -DPF
    // variants (the same math per token), pf_mm_zpr for the wide linears, split-K pf_mmk / pf_mm_f32 for the small
    // ones, pf_attn_ink, and the chunk MoE (router_pf -> pf_route -> pf_moe gate / up / down -> pf_moe_combine).
    // Block states are [n][T][H] (row n of every token contiguous, bound by range as in the decode step). Messages: at
    // the first visit of a later pass, pf_copy snapshots the previous pass's block states after its first one (the
    // rows message_input reads, which this pass overwrites); each visit with messages then computes its own 4 messages
    // from that snapshot and xmsg ([4][T][H]) just before it uses them (the decode step precomputes every loop layer's).
    std::string no_chunk;  // why there is no chunk program
    const uint32_t T = std::min<uint32_t>(kChunkInk, uint32_t(align_up(n_ctx, 64)));  // a multiple of 64
    const uint32_t KV = NKV * HD;
    const uint32_t NHD = NH * HD;
    if (chunk_disabled())
        no_chunk = "OV_VULKAN_CHUNK=0";
    else if (E > 128 || TOPK > 8)
        no_chunk = "pf_route.comp takes at most 128 experts and 8 per token";
    else if (HD % 8 || HD < 8 || HD > 256)
        no_chunk = "pf_attn.comp needs head_dim % 8 == 0, 8 .. 256";
    else if (H % 16 || NHD % 16 || I % 16)
        no_chunk = "the chunk matmuls need hidden, n_head * head_dim and moe_intermediate multiples of 16";
    for (const LRef& r : lr)
        for (const Lin* l : {&r.gate, &r.up, &r.down})
            if (no_chunk.empty() && (l->group == 0 || l->group % 16 || !l->zp))
                no_chunk = "pf_moe.comp takes asymmetric u4 experts in groups of a multiple of 16";
    // split-K slice width of a small matmul `rows` x `in` (0: none, pf_mm_zpr's 128 x 64 tiles). Measured in Brave at
    // T = 512 (CHUNK-IFACE-2 "Measured picks"): 24 / 32 rows of 2304 KC 192, 64 rows of 4608 KC 128, 384 rows of 2304
    // KC 384, the f32 router 128 rows of 2304 KC 384; linears of >= 1024 rows stay whole (pf_mm_zpr). As slice counts
    // (12, 36, 6) so smaller models split the same way; a multiple of 16.
    auto kc_for = [&](uint32_t rows, uint32_t in) -> uint32_t {
        if (rows >= 1024)
            return 0;
        const uint32_t ns = in >= 4096 ? 36 : rows <= 64 ? 12 : 6;
        return ((in + ns - 1) / ns + 15) / 16 * 16;
    };
    auto nsplit = [&](uint32_t kc, uint32_t in) { return kc ? (in + kc - 1) / kc : 1u; };
    // split-K partials: one region per split matmul running side by side (between two flushes), each sized for the
    // largest; counted per group of matmuls the recording issues together (the projections, 3 message gates, router)
    uint64_t part_region = 0;
    uint32_t n_regions = 1;
    auto split_floats = [&](uint32_t rows, uint32_t in, bool f32) -> uint64_t {
        if (f32 && in % 16)
            return 0;  // matvec_f32 fallback
        const uint32_t kc = f32 ? (rows >= 1024 ? in : kc_for(rows, in)) : kc_for(rows, in);
        const uint32_t ns = nsplit(kc, in);
        return ns > 1 ? uint64_t(ns) * T * rows : 0;
    };
    for (size_t li = 0; li < P.layers.size(); ++li) {
        const LRef& r = lr[li];
        auto group = [&](std::initializer_list<const Lin*> ls) {
            uint32_t n = 0;
            for (const Lin* l : ls)
                if (l->rows && l->zp)
                    if (const uint64_t f = split_floats(l->rows, l->cols, false)) {
                        part_region = std::max(part_region, f);
                        ++n;
                    }
            n_regions = std::max(n_regions, n);
        };
        group({&r.q, &r.k, &r.v, &r.rel, &r.sink, &r.kdyn, &r.vdyn, &r.og});
        group({&r.o});
        if (P.layers[li].loop)
            for (int g = 0; g < 4; ++g)
                group({&r.msg_down[g], &r.msg_down[g], &r.msg_down[g]});  // up to 3 gates side by side
        if (P.layers[li].loop && split_floats(2 * H, R, true))
            part_region = std::max(part_region, split_floats(2 * H, R, true)), n_regions = std::max(n_regions, 3u);
        part_region = std::max(part_region, split_floats(E, H, true));
    }
    part_region = align_up(part_region, 64);  // 256-byte offsets
    uint32_t msg_rows = 0;                     // snapshot rows: the previous pass's block states after its first one
    for (const InkVisit& v : P.visits)
        if (v.restore_pre_loop)
            msg_rows = std::max<uint32_t>(msg_rows, uint32_t(v.msg_stack - 1));
    if (msg_rows > 4 && no_chunk.empty())
        no_chunk = std::to_string(msg_rows) + " message block states (blockres.comp takes at most 4)";
    const uint32_t S = (T * TOPK + 31) / 32 + E;  // pf_route tile slots
    const uint32_t TILE_OFF = E + 1, GATHER_OFF = TILE_OFF + S, WROW_OFF = GATHER_OFF + T * TOPK,
                   INV_OFF = WROW_OFF + T * TOPK, PLAN_WORDS = INV_OFF + T * TOPK;
    const VkDeviceSize TH = VkDeviceSize(T) * H;  // floats in one [T][H] block
    // name, floats
    const std::vector<std::pair<std::string, VkDeviceSize>> chunk_bufs = {
        {"pf_block_states", n_bs * TH}, {"pf_xa", TH}, {"pf_xb", TH}, {"pf_xmsg", TH}, {"pf_embed", TH},
        {"pf_attn_in", 3 * TH}, {"pf_gated_in", 3 * TH}, {"pf_xn3", 3 * TH}, {"pf_gate_in", 3 * 2 * TH},
        {"pf_gate_z", VkDeviceSize(3) * T * R}, {"pf_gate_fg", 3 * 2 * TH}, {"pf_q", VkDeviceSize(T) * NHD},
        {"pf_k", VkDeviceSize(T) * KV}, {"pf_v", VkDeviceSize(T) * KV}, {"pf_rel", VkDeviceSize(T) * NH * DR},
        {"pf_sink", VkDeviceSize(T) * NH}, {"pf_o_gate", VkDeviceSize(T) * NHD}, {"pf_k_dyn", VkDeviceSize(T) * NKV * K},
        {"pf_v_dyn", VkDeviceSize(T) * NKV * K}, {"pf_rel_bias", VkDeviceSize(T) * NH * REL_MAX},
        {"pf_att", VkDeviceSize(T) * NHD}, {"pf_attn_branch", TH}, {"pf_mlp_in", TH}, {"pf_xn", TH},
        {"pf_router_logits", VkDeviceSize(T) * E}, {"pf_router_out", VkDeviceSize(T) * 16}, {"pf_plan", PLAN_WORDS},
        {"pf_expert_h", VkDeviceSize(T) * TOPK * I}, {"pf_expert_y", VkDeviceSize(T) * TOPK * H},
        {"pf_msg_snapshot", std::max<uint32_t>(msg_rows, 1) * TH}, {"pf_messages", 4 * TH},
        {"pf_partials", std::max<uint64_t>(n_regions * part_region, 4)}};
    VkDeviceSize chunk_bytes = VkDeviceSize(T) * 4;  // + the token ids
    for (const auto& [name, floats] : chunk_bufs) {
        chunk_bytes += floats * 4;
        if (floats * 4 > max_bind && no_chunk.empty())
            no_chunk = name + " (" + mib(floats * 4) + ") exceeds one storage binding";
    }
    if (no_chunk.empty() && need + chunk_bytes > have)
        no_chunk = "the chunk buffers (" + mib(chunk_bytes) + ") do not fit in device memory";
    if (no_chunk.empty()) {
        std::map<std::string, const Buffer*> cb;
        for (const auto& [name, floats] : chunk_bufs) {
            cb[name] = make(name, floats * 4);
            d.fill_zero(*cb[name]);  // rows past a partial chunk are read by some kernels (never used)
        }
        const Buffer *cbs = cb["pf_block_states"], *cxa = cb["pf_xa"], *cxb = cb["pf_xb"], *cxmsg = cb["pf_xmsg"],
                     *cxe = cb["pf_embed"], *cain = cb["pf_attn_in"], *cgin = cb["pf_gated_in"], *cxn3 = cb["pf_xn3"],
                     *cg2h = cb["pf_gate_in"], *cgz = cb["pf_gate_z"], *cgfg = cb["pf_gate_fg"], *cq = cb["pf_q"],
                     *ck = cb["pf_k"], *cv = cb["pf_v"], *crel = cb["pf_rel"], *csink = cb["pf_sink"],
                     *cog = cb["pf_o_gate"], *ckd = cb["pf_k_dyn"], *cvd = cb["pf_v_dyn"], *cbias = cb["pf_rel_bias"],
                     *catt = cb["pf_att"], *cabr = cb["pf_attn_branch"], *cmlp = cb["pf_mlp_in"], *cxn = cb["pf_xn"],
                     *crl = cb["pf_router_logits"], *cro = cb["pf_router_out"], *cplan = cb["pf_plan"],
                     *chg = cb["pf_expert_h"], *cyd = cb["pf_expert_y"], *csnap = cb["pf_msg_snapshot"],
                     *cmsgs = cb["pf_messages"], *cpart = cb["pf_partials"];
        m_ids = d.create_buffer("pf_ids", VkDeviceSize(T) * 4, Device::Mem::HostUpload, storage);
        const vkrt::Kernel& p_mmk = d.kernel("pf_mmk");
        const vkrt::Kernel& p_sum = d.kernel("pf_mmk_sum");
        const vkrt::Kernel& p_mmf = d.kernel("pf_mm_f32");
        const vkrt::Kernel& p_norm = d.kernel("pf_rmsnorm");
        const vkrt::Kernel& p_bres = d.kernel("blockres_pf");
        const vkrt::Kernel& p_msg = d.kernel("msg_gate_pf");
        const vkrt::Kernel& p_sconv = d.kernel("pf_sconv");
        const vkrt::Kernel& p_moe = d.kernel("pf_moe");
        const vkrt::Kernel& p_gm = k_gm;  // gate_mul with PREFILL = 1

        auto CBS = [&](int n) { return Loc{cbs, uint32_t(VkDeviceSize(n) * TH)}; };
        auto crng = [&](Loc l, uint32_t n = 1) { return Range{l.b, VkDeviceSize(l.off) * 4, VkDeviceSize(n) * TH * 4}; };
        std::vector<Dispatch> pf;
        auto push = [&](Dispatch z, bool barrier = true) {
            z.barrier_after = barrier;
            pf.push_back(z);
        };
        // split-K second passes, run after the next flush (their first passes run side by side, each with its own
        // partials region)
        std::vector<Dispatch> sums;
        uint32_t region = 0;  // the next free partials region
        auto flush = [&]() {
            region = 0;
            if (pf.empty() || sums.empty())
                return;
            pf.back().barrier_after = true;
            for (size_t i = 0; i < sums.size(); ++i)
                push(sums[i], i + 1 == sums.size());
            sums.clear();
        };
        auto part_range = [&](uint32_t reg) {
            if (reg >= n_regions)
                throw std::logic_error("VULKAN: chunk split-K partials regions");
            return Range{cpart, VkDeviceSize(reg) * part_region * 4, VkDeviceSize(part_region) * 4};
        };
        // out (=) l(in) for the chunk's rows: in [T][cols], out [T][rows], both bound by range. Wide linears on
        // pf_mm_zpr (128 x 64 tiles; symmetric ones on pf_mm, 64 x 64), small ones split-K (pf_mmk + pf_mmk_sum at the
        // next flush, partials in the next free region).
        auto lin = [&](Range in, const Lin& l, Range out, bool barrier) {
            const uint32_t kc = l.zp ? kc_for(l.rows, l.cols) : 0, ns = nsplit(kc, l.cols);
            Dispatch z;
            z.params.u[0] = l.cols, z.params.u[1] = l.rows, z.params.u[3] = l.scale_off;
            z.params.u[4] = 0, z.params.u[5] = l.group;
            if (kc == 0) {
                z.kernel = &d.kernel(l.zp ? "pf_mm_zpr" : "pf_mm");
                z.storage = {in, W(l.item), {b_scales}, out};
                if (l.zp)
                    z.storage.push_back({b_zp});
                const uint32_t bm = l.zp ? 128 : 64;  // row tile
                z.groups = (l.rows + bm - 1) / bm * ((T + 63) / 64);
                push(z, barrier);
                return;
            }
            z.kernel = &p_mmk;
            z.params.u[2] = kc, z.params.u[6] = ns;
            const uint32_t reg = ns > 1 ? region++ : 0;
            z.storage = {in, W(l.item), {b_scales}, ns > 1 ? part_range(reg) : out, {b_zp}};
            z.groups = (l.rows + 63) / 64 * ns * ((T + 63) / 64);
            push(z, barrier);
            if (ns > 1) {
                Dispatch s;
                s.kernel = &p_sum;
                s.params.u[0] = l.rows, s.params.u[1] = ns, s.params.u[2] = l.scale_off, s.params.u[3] = 1;
                s.params.u[4] = 0;
                s.storage = {part_range(reg), {b_scales}, out};
                s.groups = uint32_t((VkDeviceSize(T) * l.rows + 255) / 256);
                sums.push_back(s);
            }
        };
        // out = W x for f32 weights [rows][in] at w_off of the constants (router, message gates)
        auto mmf = [&](Range in, uint32_t w_off, uint32_t rows, uint32_t inn, Range out, bool barrier) {
            Dispatch z;
            if (inn % 16) {
                // pf_mm_f32 needs in % 16 == 0 (a test model's gate rank): matvec_f32 over all T rows (rows past
                // st.n compute values nothing reads)
                z.kernel = &k_mvf;
                z.params.u[0] = inn, z.params.u[1] = rows, z.params.u[2] = 0, z.params.u[3] = w_off;
                z.params.u[4] = 0, z.params.u[5] = 0, z.params.u[6] = T;
                z.storage = {in, {b_cn}, out};
                z.groups = T * ((rows + 7) / 8);
                push(z, barrier);
                return;
            }
            const uint32_t kc = rows >= 1024 ? inn : kc_for(rows, inn), ns = nsplit(kc, inn);
            z.kernel = &p_mmf;
            z.params.u[0] = inn, z.params.u[1] = rows, z.params.u[2] = kc, z.params.u[3] = w_off;
            z.params.u[4] = 0, z.params.u[5] = 0, z.params.u[6] = ns;
            const uint32_t reg = ns > 1 ? region++ : 0;
            z.storage = {in, {b_cn}, ns > 1 ? part_range(reg) : out};
            z.groups = (rows + 63) / 64 * ns * ((T + 63) / 64);
            push(z, barrier);
            if (ns > 1) {
                Dispatch s;
                s.kernel = &p_sum;
                s.params.u[0] = rows, s.params.u[1] = ns, s.params.u[2] = 0, s.params.u[3] = 0, s.params.u[4] = 0;
                s.storage = {part_range(reg), {b_scales}, out};  // scales not read (SCALED 0)
                s.groups = uint32_t((VkDeviceSize(T) * rows + 255) / 256);
                sums.push_back(s);
            }
        };
        auto rms = [&](Range in, uint32_t w_off, Range out, bool barrier = true) {
            Dispatch z;
            z.kernel = &p_norm;
            z.params.u[0] = H, z.params.u[1] = w_off, z.params.u[2] = 0, z.params.f[0] = eps;
            z.storage = {in, {b_cn}, out};
            z.groups = T;
            push(z, barrier);
        };
        // blockres_pf: nb block states [nb][T][H] from row sb_off (floats) of `sb`, the partial state `part`, nq queries
        // at q_off of the constants, out [nq][T][H] at `o`. row: the logits program's ROW mode (token st.row into
        // output row 0 of a single [H] row). Bound by range like the decode step's bres (rows never overlap; if the
        // partial is among the rows read, whole buffers with offsets).
        auto bres = [&](const Buffer* sb, uint32_t sb_off, uint32_t nb, Loc part, uint32_t q_off, uint32_t nq, Loc o,
                        bool row = false) {
            Dispatch z;
            z.kernel = &p_bres;
            z.params.u[0] = H, z.params.u[1] = nb, z.params.u[2] = nq, z.params.u[3] = sb_off;
            z.params.u[4] = part.off, z.params.u[5] = q_off, z.params.u[6] = o.off, z.params.u[7] = uint32_t(TH);
            z.params.u[8] = row ? H : uint32_t(TH), z.params.u[9] = H, z.params.u[10] = row ? 1 : 0;
            z.params.f[0] = eps, z.params.f[1] = float(1.0 / std::sqrt(double(H)));
            z.storage = {{sb}, {part.b}, {b_cn}, {o.b}};
            const bool part_in_read = part.b == sb && part.off >= sb_off && part.off < sb_off + VkDeviceSize(nb) * TH;
            if (!part_in_read) {
                z.params.u[3] = 0, z.params.u[4] = 0, z.params.u[6] = 0;
                z.storage[0] = nb ? Range{sb, VkDeviceSize(sb_off) * 4, VkDeviceSize(nb) * TH * 4} : Range{cro};
                z.storage[1] = crng(part);
                z.storage[3] = Range{o.b, VkDeviceSize(o.off) * 4, VkDeviceSize(nq) * (row ? H : TH) * 4};
            }
            z.groups = row ? 1 : T;
            push(z, true);
        };
        // pf_sconv in place on x [T][c] (+ r [T][c] when add)
        auto sconv = [&](Loc x, uint32_t c, uint32_t w_off, uint32_t s_off, bool add, Loc res, bool barrier = true) {
            Dispatch z;
            z.kernel = &p_sconv;
            z.params.u[0] = c, z.params.u[1] = K, z.params.u[2] = w_off, z.params.u[3] = s_off;
            z.params.u[4] = x.off, z.params.u[5] = add ? 1 : 0, z.params.u[6] = add ? res.off : 0, z.params.u[7] = c;
            z.params.u[8] = c;
            z.params.f[0] = float(C.static_conv_div);
            z.storage = {{x.b}, {b_cn}, {b_conv}, {add ? res.b : cro}};  // r read only when add (as the decode step)
            z.groups = (c + 63) / 64;
            push(z, barrier);
        };
        // message gates of loop layer `ll` (the messages in cmsgs, this visit's), side by side; slot i's temporaries
        // at index i of the [3][T][...] buffers
        struct Gate {
            Loc h;
            int g;
            Loc y;
        };
        auto gates = [&](const LRef& r, const std::vector<Gate>& gs) {
            const VkDeviceSize T2H = 2 * TH, TR = VkDeviceSize(T) * R;
            for (size_t i = 0; i < gs.size(); ++i) {
                Dispatch z;
                z.kernel = &p_msg;
                z.params.u[0] = H, z.params.u[1] = 0, z.params.u[2] = gs[i].h.off;
                z.params.u[3] = uint32_t(uint32_t(gs[i].g) * TH), z.params.u[4] = 0;
                z.params.u[5] = uint32_t(i * T2H), z.params.u[6] = 2 * H, z.params.f[0] = eps;
                z.storage = {{gs[i].h.b}, {cmsgs}, {cgfg}, {cg2h}};
                z.groups = T;
                push(z, i + 1 == gs.size());
            }
            for (size_t i = 0; i < gs.size(); ++i)
                lin(Range{cg2h, i * T2H * 4, T2H * 4}, r.msg_down[gs[i].g], Range{cgz, i * TR * 4, TR * 4},
                    i + 1 == gs.size());
            flush();
            for (size_t i = 0; i < gs.size(); ++i)  // forget then message: [2H][rank]
                mmf(Range{cgz, i * TR * 4, TR * 4}, r.msg_fg[gs[i].g], 2 * H, R, Range{cgfg, i * T2H * 4, T2H * 4},
                    i + 1 == gs.size());
            flush();
            for (size_t i = 0; i < gs.size(); ++i) {
                Dispatch z;
                z.kernel = &p_msg;
                z.params.u[0] = H, z.params.u[1] = 1, z.params.u[2] = gs[i].h.off;
                z.params.u[3] = uint32_t(uint32_t(gs[i].g) * TH), z.params.u[4] = uint32_t(i * T2H);
                z.params.u[5] = gs[i].y.off, z.params.u[6] = 2 * H, z.params.f[0] = eps;
                z.storage = {{gs[i].h.b}, {cmsgs}, {cgfg}, {gs[i].y.b}};
                z.groups = uint32_t((TH + 255) / 256);
                push(z, i + 1 == gs.size());
            }
        };

        // embedding (u8 row parts) of the chunk's token ids, then its RMSNorm into the first visit's input
        for (size_t i = 0; i < embed_parts.size(); ++i) {
            Dispatch z;
            z.kernel = &d.kernel(P.embed.zp ? "pf_embed_zp" : "pf_embed");
            z.params.u[0] = embed_parts[i].row_begin, z.params.u[1] = embed_parts[i].rows, z.params.u[2] = H;
            z.params.u[3] = embed_soff;
            z.storage = {W(embed_parts[i].item), {b_scales}, {&m_ids}, {cxe}};
            if (P.embed.zp)
                z.storage.push_back({b_zp});
            z.groups = T;
            push(z, i + 1 == embed_parts.size());  // parts write disjoint rows
        }
        Loc cur = P.visits.front().boundary ? CBS(0) : Loc{cxa, 0};
        rms({cxe}, off_embed_norm, crng(cur));

        Loc pre{};
        uint32_t snap = 0;  // rows in the message snapshot
        for (size_t vi = 0; vi < P.visits.size(); ++vi) {
            const InkVisit& v = P.visits[vi];
            const InkLayer& L = P.layers[size_t(v.layer)];
            const LRef& r = lr[size_t(v.layer)];
            const uint32_t stored = uint32_t(v.stored_before);
            if (v.save_pre_loop)
                pre = cur;
            Loc in = cur;
            if (v.restore_pre_loop) {
                in = pre;
                // the message source rows this pass will overwrite: the previous pass's block states after its first
                snap = uint32_t(v.msg_stack - 1);
                if (snap) {
                    Dispatch z;
                    z.kernel = &d.kernel("pf_copy");
                    z.params.u[0] = uint32_t(snap * TH), z.params.u[1] = 0, z.params.u[2] = 0;
                    z.storage = {Range{cbs, VkDeviceSize(stored + 1) * TH * 4, snap * TH * 4}, {csnap}};
                    z.groups = uint32_t((snap * TH + 255) / 256);
                    push(z);
                }
            }
            const Loc out = out_loc(vi, in, Loc{cxa, 0}, Loc{cxb, 0}, Loc{cxmsg, 0}, CBS);
            const bool msgs = v.msg_query >= 0;
            const uint32_t ll = msgs ? uint32_t(v.msg_query) : 0;
            // this visit's 4 messages (q, k, v, mlp): message_input over the snapshot and the previous pass's output
            if (msgs)
                bres(csnap, 0, snap, Loc{cxmsg, 0}, off_msg_q + ll * 4 * H, 4, Loc{cmsgs, 0});

            // -- attention inputs (q, k, v): attention_input, message gates, input RMSNorms
            Loc src[3] = {in, in, in};
            if (v.attn_queries > 0) {
                bres(cbs, 0, stored, in, r.attn_q, uint32_t(v.attn_queries), Loc{cain, 0});
                for (uint32_t c = 0; c < 3; ++c)
                    src[c] = Loc{cain, uint32_t((v.attn_queries == 3 ? c : 0) * TH)};
            }
            if (msgs) {
                std::vector<Gate> gs;
                for (int c = 0; c < 3; ++c)
                    gs.push_back({src[c], c, Loc{cgin, uint32_t(c * TH)}});
                gates(r, gs);
                for (uint32_t c = 0; c < 3; ++c)
                    src[c] = Loc{cgin, uint32_t(c * TH)};
            }
            Range nq, nk, nv;
            auto X3 = [&](uint32_t c) { return Loc{cxn3, uint32_t(c * TH)}; };
            if (L.full) {
                rms(crng(src[0]), r.qn, crng(X3(0)), false);
                rms(crng(src[1]), r.kn, crng(X3(1)), false);
                rms(crng(src[2]), r.vn, crng(X3(2)));
                nq = crng(X3(0)), nk = crng(X3(1)), nv = crng(X3(2));
            } else if (src[0] == src[1] && src[1] == src[2]) {
                rms(crng(src[0]), r.input_norm, crng(X3(0)));
                nq = nk = nv = crng(X3(0));
            } else {
                for (uint32_t c = 0; c < 3; ++c)
                    rms(crng(src[c]), r.input_norm, crng(X3(c)), c == 2);
                nq = crng(X3(0)), nk = crng(X3(1)), nv = crng(X3(2));
            }
            // -- projections (all read the normalised inputs only)
            lin(nq, r.q, {cq}, false);
            lin(nk, r.k, {ck}, false);
            lin(nv, r.v, {cv}, false);
            lin(nq, r.rel, {crel}, false);
            lin(nq, r.sink, {csink}, false);
            if (L.full) {
                lin(nk, r.kdyn, {ckd}, false);
                lin(nv, r.vdyn, {cvd}, false);
            }
            lin(nq, r.og, {cog}, true);
            flush();
            // -- q scale / clip / log scaling; k, v short convs; relative-position bias
            {
                Dispatch z;
                z.kernel = &d.kernel("qprep_pf");
                z.params.u[0] = HD, z.params.u[1] = NH, z.params.u[2] = r.q_scale, z.params.u[3] = L.full ? 1 : 0;
                z.params.u[4] = 0, z.params.u[5] = NHD;
                z.params.f[0] = float(C.qk_clip), z.params.f[1] = float(C.log_alpha);
                z.params.f[2] = float(C.log_floor), z.params.f[3] = float(C.clip_eps);
                z.storage = {{cq}, {b_cn}};
                z.groups = T * NH;
                push(z, false);
            }
            if (L.full) {
                for (int c = 0; c < 2; ++c) {
                    Dispatch z;
                    z.kernel = &d.kernel("pf_dynconv");
                    z.params.u[0] = KV, z.params.u[1] = K, z.params.u[2] = NKV;
                    z.params.u[3] = c ? r.v_static : r.k_static, z.params.u[4] = conv_off(v.slot, c);
                    z.params.u[5] = 0, z.params.u[6] = 0, z.params.u[7] = KV, z.params.u[8] = NKV * K;
                    z.params.f[0] = float(C.dynamic_conv_div);
                    z.storage = {{c ? cv : ck}, {b_cn}, {c ? cvd : ckd}, {b_conv}};
                    z.groups = (KV + 63) / 64;
                    push(z, false);
                }
            } else {
                sconv(Loc{ck, 0}, KV, r.k_conv, conv_off(v.slot, 0), false, {}, false);
                sconv(Loc{cv, 0}, KV, r.v_conv, conv_off(v.slot, 1), false, {}, false);
            }
            const uint32_t REL = L.full ? REL_FULL : WIN;
            {
                Dispatch z;
                z.kernel = &d.kernel("relbias_pf");
                z.params.u[0] = NH, z.params.u[1] = DR, z.params.u[2] = REL, z.params.u[3] = NH * DR;
                z.params.f[0] = float(C.rel_clip), z.params.f[1] = L.full ? float(C.log_alpha) : 0.f;
                z.params.f[2] = float(C.log_floor);
                z.storage = {{crel},
                             {b_cn, VkDeviceSize(r.rel_scale) * 4, VkDeviceSize(NH) * DR * 4},
                             {b_cn, VkDeviceSize(r.rel_proj) * 4, VkDeviceSize(DR) * REL * 4},
                             {cbias}};
                z.groups = T * NH * ((REL + 255) / 256);
                push(z, true);
            }
            // -- k clip, v norm, f16 store of the chunk's K/V at slots st.pos + tok (RING 0)
            {
                Dispatch z;
                z.kernel = &d.kernel("kvstore_pf");
                z.params.u[0] = HD, z.params.u[1] = NKV, z.params.u[2] = 0, z.params.u[3] = 0, z.params.u[4] = 0;
                z.params.u[5] = KV, z.params.u[6] = KV;
                z.params.f[0] = float(C.qk_clip), z.params.f[1] = eps, z.params.f[2] = float(C.clip_eps);
                z.storage = {{ck}, {cv}, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}};
                z.groups = T * 2 * NKV;
                push(z);
            }
            // -- attention over the cache (the chunk's own K/V included): window on sliding visits, bias, sink.
            // relbias_pf writes bias[(tok * NH + h) * REL + d] (d = distance), what pf_attn_ink reads at row tok
            {
                Dispatch a;
                a.kernel = &d.kernel("pf_attn_ink");
                a.params.u[0] = HD, a.params.u[1] = NH, a.params.u[2] = NKV;
                a.params.u[5] = L.full ? 0 : WIN, a.params.u[6] = REL, a.params.u[7] = 0;  // RING 0
                a.params.f[0] = float(C.attn_scale);
                a.storage = {{cq}, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}, {catt}, {cbias}, {csink}};
                a.groups = NH * ((T + 2048 / HD - 1) / (2048 / HD));
                push(a);
            }
            // -- sigmoid output gate, o_proj, post-attention conv (+ the block residual unless a boundary)
            {
                Dispatch z;
                z.kernel = &p_gm;
                z.params.u[0] = NHD, z.params.u[1] = 1;
                z.storage = {{catt}, {cog}};
                z.groups = uint32_t((VkDeviceSize(T) * NHD + 255) / 256);
                push(z);
            }
            lin({catt}, r.o, {cabr}, true);
            flush();
            sconv(Loc{cabr, 0}, H, r.conv_attn, conv_off(v.slot, 2), !v.boundary, in);
            // -- mlp_input, message gate (out of place into gated_in's first slot, as the decode step), norm
            bres(cbs, 0, stored + (v.boundary ? 1 : 0), Loc{cabr, 0}, r.mlp_q, 1, Loc{cmlp, 0});
            Loc mlp_in{cmlp, 0};
            if (msgs) {
                gates(r, {{Loc{cmlp, 0}, 3, Loc{cgin, 0}}});
                mlp_in = Loc{cgin, 0};
            }
            rms(crng(mlp_in), r.post_norm, {cxn});
            // -- router (f32 logits, split-K), top-k, the routing plan, experts, combine into the visit's output
            mmf({cxn}, r.router, E, H, {crl}, true);
            flush();
            {
                Dispatch z;
                z.kernel = &d.kernel("router_pf");
                z.params.u[0] = E, z.params.u[1] = TOPK, z.params.u[2] = 0, z.params.u[3] = r.router_bias;
                z.params.u[4] = 0;
                z.params.f[0] = float(C.router_eps), z.params.f[1] = float(C.route_scale);
                z.storage = {{crl}, {b_cn}, {cro}};
                z.groups = T;
                push(z);
            }
            {
                Dispatch z;
                z.kernel = &d.kernel("pf_route");
                z.params.u[0] = E, z.params.u[1] = TOPK, z.params.u[2] = S, z.params.u[3] = 0;
                z.params.u[4] = TILE_OFF, z.params.u[5] = GATHER_OFF, z.params.u[6] = WROW_OFF, z.params.u[7] = INV_OFF;
                z.storage = {{cro}, {cplan}};
                push(z);
            }
            auto moe = [&](const Buffer* x, const Lin& l, const Buffer* y, uint32_t cols, uint32_t rows, uint32_t mode,
                           bool gather) {
                Dispatch z;
                z.kernel = &p_moe;
                z.params.u[0] = cols, z.params.u[1] = rows, z.params.u[2] = TILE_OFF, z.params.u[3] = l.scale_off;
                z.params.u[4] = mode, z.params.u[5] = l.group, z.params.u[6] = WROW_OFF;
                z.params.u[7] = gather ? GATHER_OFF : 0, z.params.u[8] = S;
                z.params.f[0] = float(C.gate_softcap), z.params.f[1] = float(C.up_softcap);
                z.storage = {{x}, W(l.item), {b_scales}, {y}, {b_zp}, {cplan}};
                z.groups = (rows + 127) / 128 * S;
                push(z);
            };
            moe(cxn, r.gate, chg, H, I, 0, true);
            moe(cxn, r.up, chg, H, I, 3, true);  // h = softcapped SwiGLU(gate, up) * routing weight
            moe(chg, r.down, cyd, I, H, 0, false);
            {
                Dispatch z;
                z.kernel = &d.kernel("pf_moe_combine");
                z.params.u[0] = H, z.params.u[1] = TOPK, z.params.u[2] = INV_OFF, z.params.u[3] = out.off;
                z.params.u[4] = 0;
                z.storage = {{cyd}, {cplan}, {out.b}};
                z.groups = uint32_t((TH / 4 + 255) / 256);
                push(z);
            }
            // -- post-MLP conv + the residual: the visit's output
            sconv(out, H, r.conv_mlp, conv_off(v.slot, 3), true, Loc{cabr, 0});
            cur = out;
        }
        if (vkrt::dump_program_wanted())
            vkrt::dump_program(d, "prefill_chunk", pf);
        m_pf_chunk = std::make_unique<vkrt::Program>(d, m_step, pf, nullptr);

        // logits for one chunk row (Step.row): final_input over that row's block states (blockres_pf ROW mode, into the
        // decode step's buffer), then the decode step's own tail (final norm, lm_head, softcap) unchanged
        uint32_t n_final = 0;
        for (const InkVisit& v : P.visits)
            n_final = std::max<uint32_t>(n_final, uint32_t(v.stored_before + (v.boundary ? 1 : 0)));
        pf.clear();
        bres(cbs, 0, n_final, cur, off_final_q, 1, Loc{bmlp, 0}, true);
        std::vector<Dispatch> lg = pf;
        lg.insert(lg.end(), ds.begin() + n_pre + 1, ds.end());
        m_pf_logits = std::make_unique<vkrt::Program>(d, m_step, lg, &m_logits);
        m_chunk = T;
    }
    m_min_batched = min_chunk_override() ? min_chunk_override() : kMinBatchedInk;
    m_min_batched_pos = 0;

    VkDeviceSize other = 0;
    for (const Buffer& b : m_buffers)
        other += b.size;
    other -= weight_bytes + 2 * kv_bytes * slots + conv_bytes + (m_chunk ? chunk_bytes - VkDeviceSize(T) * 4 : 0);
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::ostringstream s;
    s << "on " << d.description() << "; n_ctx=" << n_ctx << "; weights " << mib(weight_bytes) << " in "
      << slabs.size() << " buffers (embedding in " << embed_parts.size() << " parts, lm_head in " << lm_parts.size()
      << "), KV cache f16 " << mib(2 * kv_bytes * slots) << " (" << slots << " slots), conv states f32 "
      << mib(conv_bytes) << ", other " << mib(other) << ", logits " << mib(m_logits.size) << "; decode step = 1 command "
      << "buffer, " << m_full->n_dispatches() << " dispatches, " << m_full->n_barriers() << " barriers (prefill variant "
      << m_prefill->n_dispatches() << "; below position " << kSplitFrom << " single-pass attention: "
      << m_full1->n_dispatches() << " dispatches); ";
    if (m_chunk)
        s << "chunked prompt reading: " << m_chunk << " tokens per chunk (from " << m_min_batched << " tokens), "
          << m_pf_chunk->n_dispatches() << " dispatches, " << m_pf_chunk->n_barriers() << " barriers, buffers "
          << mib(chunk_bytes) << "; ";
    else
        s << "prompt tokens one per submit (" << no_chunk << "); ";
    s << "upload+record " << secs << " s";
    m_summary = s.str();
}

}  // namespace ovvk
