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
#include <chrono>
#include <cmath>
#include <cstring>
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
    const Buffer* bq = make("q", NH * HD * 4);
    const Buffer* bk = make("k", NKV * HD * 4);
    const Buffer* bv = make("v", NKV * HD * 4);
    const Buffer* brel = make("rel", NH * DR * 4);
    const Buffer* bsink = make("sink", NH * 4);
    const Buffer* bog = make("o_gate", NH * HD * 4);
    const Buffer* bkd = make("k_dyn", NKV * K * 4);
    const Buffer* bvd = make("v_dyn", NKV * K * 4);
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

    // ---- kernels
    const vkrt::Kernel& k_embed = d.kernel(P.embed.zp ? "embed_zp" : "embed");
    const vkrt::Kernel& k_norm = d.kernel("rmsnorm");
    const vkrt::Kernel& k_mv = d.kernel("matvec");
    const vkrt::Kernel& k_mvz = d.kernel("matvec_zp");
    const vkrt::Kernel& k_mvf = d.kernel("matvec_f32");
    const vkrt::Kernel& k_qprep = d.kernel("qprep");
    const vkrt::Kernel& k_sconv = d.kernel("sconv");
    const vkrt::Kernel& k_dconv = d.kernel("dynconv");
    const vkrt::Kernel& k_kvs = d.kernel("kvstore");
    const vkrt::Kernel& k_router = d.kernel("router");
    const vkrt::Kernel& k_cap = d.kernel("softcap");
    const vkrt::Kernel& k_bres = d.kernel("blockres");
    const vkrt::Kernel& k_msg = d.kernel("msg_gate");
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
        auto bres = [&](uint32_t nb, uint32_t bs_off, Loc part, uint32_t q_off, uint32_t nq, const Buffer* out,
                        uint32_t o_off, bool barrier = true) {
            Dispatch z;
            z.kernel = &k_bres;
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
        auto sconv = [&](const Buffer* x, uint32_t x_off, uint32_t c, uint32_t w_off, uint32_t s_off, bool add,
                         Loc res, bool barrier = true) {
            Dispatch z;
            z.kernel = &k_sconv;
            z.params.u[0] = c, z.params.u[1] = K, z.params.u[2] = w_off, z.params.u[3] = s_off;
            z.params.u[4] = x_off, z.params.u[5] = add ? 1 : 0, z.params.u[6] = add ? res.off : 0;
            z.params.f[0] = float(C.static_conv_div);
            // r is read only when add: otherwise bind router_out, a buffer in no other binding here (x again would be a
            // second binding of x's buffer, and b_cn a second one of the constants; WebGPU hosts copy either aside)
            z.storage = {{x}, {b_cn}, {b_conv}, {add ? res.b : bro}};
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
        auto gates = [&](const LRef& r, uint32_t ll, const std::vector<Gate>& gs) {
            for (size_t i = 0; i < gs.size(); ++i) {
                Dispatch z;
                z.kernel = &k_msg;
                z.params.u[0] = H, z.params.u[1] = 0, z.params.u[2] = gs[i].h.off;
                z.params.u[3] = (ll * 4 + uint32_t(gs[i].g)) * H, z.params.u[4] = 0;
                z.params.u[5] = uint32_t(i) * 2 * H, z.params.f[0] = eps;
                z.storage = {{gs[i].h.b}, {bmsgs}, {gfg}, {g2h}};
                push(z, i + 1 == gs.size());
            }
            for (size_t i = 0; i < gs.size(); ++i)
                linear(Range{g2h, VkDeviceSize(i) * 2 * H * 4, VkDeviceSize(2) * H * 4}, r.msg_down[gs[i].g], gz,
                       uint32_t(i) * R, i + 1 == gs.size());
            for (size_t i = 0; i < gs.size(); ++i)  // forget then message: [2H][rank]
                mvf(gz, uint32_t(i) * R, r.msg_fg[gs[i].g], 2 * H, R, gfg, uint32_t(i) * 2 * H, i + 1 == gs.size());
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
                for (uint32_t ll = 0; ll < loop_len; ++ll)
                    bres(uint32_t(v.msg_stack - 1), (pre_stored + 1) * H, Loc{xmsg, 0}, off_msg_q + ll * 4 * H, 4,
                         bmsgs, ll * 4 * H, ll + 1 == loop_len);
            }
            if (v.boundary && !(in == BS(int(stored))))
                refuse("visit of layer " + std::to_string(v.layer) + " pass " + std::to_string(v.pass) +
                       ": a block boundary whose input is not in the block-state buffer");
            if (v.save_pre_loop && !v.boundary)
                refuse("the first loop layer is not a block boundary (its input could not be kept without a copy)");
            // where this visit's output goes
            Loc out;
            const InkVisit* next = vi + 1 < P.visits.size() ? &P.visits[vi + 1] : nullptr;
            if (v.msg_source)
                out = {xmsg, 0};
            else if (next && next->boundary)
                out = BS(next->stored_before);
            else
                out = in.b == xa ? Loc{xb, 0} : Loc{xa, 0};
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
            if (L.full) {
                rms(rng(src[0]), r.qn, rng({xn3, 0}), false);
                rms(rng(src[1]), r.kn, rng({xn3, H}), false);
                rms(rng(src[2]), r.vn, rng({xn3, 2 * H}));
                nq = rng({xn3, 0}), nk = rng({xn3, H}), nv = rng({xn3, 2 * H});
            } else if (src[0] == src[1] && src[1] == src[2]) {
                rms(rng(src[0]), r.input_norm, rng({xn3, 0}));
                nq = nk = nv = rng({xn3, 0});
            } else {
                for (uint32_t c = 0; c < 3; ++c)
                    rms(rng(src[c]), r.input_norm, rng({xn3, c * H}), c == 2);
                nq = rng({xn3, 0}), nk = rng({xn3, H}), nv = rng({xn3, 2 * H});
            }
            // -- projections (all read the normalised inputs only)
            linear(nq, r.q, bq, 0, false);
            linear(nk, r.k, bk, 0, false);
            linear(nv, r.v, bv, 0, false);
            linear(nq, r.rel, brel, 0, false);
            linear(nq, r.sink, bsink, 0, false);
            if (L.full) {
                linear(nk, r.kdyn, bkd, 0, false);
                linear(nv, r.vdyn, bvd, 0, false);
            }
            linear(nq, r.og, bog, 0, true);
            // -- q scale / clip / log scaling; k, v short convs; relative-position bias
            {
                Dispatch z;
                z.kernel = &k_qprep;
                z.params.u[0] = HD, z.params.u[1] = NH, z.params.u[2] = r.q_scale, z.params.u[3] = L.full ? 1 : 0;
                z.params.u[4] = 0;
                z.params.f[0] = float(C.qk_clip), z.params.f[1] = float(C.log_alpha);
                z.params.f[2] = float(C.log_floor), z.params.f[3] = float(C.clip_eps);
                z.storage = {{bq}, {b_cn}};
                z.groups = NH;
                push(z, false);
            }
            const uint32_t KV = NKV * HD;
            if (L.full) {
                for (int c = 0; c < 2; ++c) {
                    Dispatch z;
                    z.kernel = &k_dconv;
                    z.params.u[0] = KV, z.params.u[1] = K, z.params.u[2] = NKV;
                    z.params.u[3] = c ? r.v_static : r.k_static, z.params.u[4] = conv_off(v.slot, c);
                    z.params.u[5] = 0, z.params.u[6] = 0;
                    z.params.f[0] = float(C.dynamic_conv_div);
                    z.storage = {{c ? bv : bk}, {b_cn}, {c ? bvd : bkd}, {b_conv}};
                    z.groups = (KV + 255) / 256;
                    push(z, false);
                }
            } else {
                sconv(bk, 0, KV, r.k_conv, conv_off(v.slot, 0), false, {}, false);
                sconv(bv, 0, KV, r.v_conv, conv_off(v.slot, 1), false, {}, false);
            }
            const uint32_t REL = L.full ? REL_FULL : WIN;
            {
                Dispatch z;
                z.kernel = &k_rb;
                z.params.u[0] = NH, z.params.u[1] = DR, z.params.u[2] = REL;
                z.params.f[0] = float(C.rel_clip), z.params.f[1] = L.full ? float(C.log_alpha) : 0.f;
                z.params.f[2] = float(C.log_floor);
                z.storage = {{brel},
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
                z.storage = {{bk}, {bv}, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}};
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
                    a.storage = {{bq}, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}, {batt}, {bbias}, {bsink}};
                    a.groups = NH;
                    push(a);
                } else {
                    pr.u[3] = ap.splits, pr.u[4] = ap.heads_per_group;
                    Dispatch a;
                    a.kernel = &k_attns;
                    a.params = pr;
                    a.storage = {{bq}, {kc[size_t(v.slot)]}, {vc[size_t(v.slot)]}, {bpart}, {bbias}};
                    a.groups = ap.split_workgroups;
                    push(a);
                    Dispatch m;
                    m.kernel = &k_merge;
                    m.params = pr;
                    m.storage = {{bpart}, {batt}, {bsink}};
                    m.groups = NH;
                    push(m);
                }
            }
            // -- sigmoid output gate, o_proj, post-attention conv (+ the block residual unless a boundary)
            {
                Dispatch z;
                z.kernel = &k_gm;
                z.params.u[0] = NH * HD, z.params.u[1] = 0;
                z.storage = {{batt}, {bog}};
                z.groups = (NH * HD + 255) / 256;
                push(z);
            }
            linear({batt}, r.o, babr, 0);
            sconv(babr, 0, H, r.conv_attn, conv_off(v.slot, 2), !v.boundary, in);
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
            sconv(out.b, out.off, H, r.conv_mlp, conv_off(v.slot, 3), true, Loc{babr, 0});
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
    m_chunk = 0;  // one token per submit: every token picks its own experts

    VkDeviceSize other = 0;
    for (const Buffer& b : m_buffers)
        other += b.size;
    other -= weight_bytes + 2 * kv_bytes * slots + conv_bytes;
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::ostringstream s;
    s << "on " << d.description() << "; n_ctx=" << n_ctx << "; weights " << mib(weight_bytes) << " in "
      << slabs.size() << " buffers (embedding in " << embed_parts.size() << " parts, lm_head in " << lm_parts.size()
      << "), KV cache f16 " << mib(2 * kv_bytes * slots) << " (" << slots << " slots), conv states f32 "
      << mib(conv_bytes) << ", other " << mib(other) << ", logits " << mib(m_logits.size) << "; decode step = 1 command "
      << "buffer, " << m_full->n_dispatches() << " dispatches, " << m_full->n_barriers() << " barriers (prefill variant "
      << m_prefill->n_dispatches() << "; below position " << kSplitFrom << " single-pass attention: "
      << m_full1->n_dispatches() << " dispatches); prompt tokens one per submit; upload+record " << secs << " s";
    m_summary = s.str();
}

}  // namespace ovvk
