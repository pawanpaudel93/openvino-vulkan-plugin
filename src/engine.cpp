#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace ovvk {
namespace {

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}

VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    return (v + a - 1) / a * a;
}

// Streams `size` host bytes to `dst` at `off` through the staging buffer (no host copy).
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

// Prompt tokens per prefill run. Each linear reads its weights once per run, so larger chunks read them less often;
// the matmul tiles are 64 tokens wide, so a multiple of 64 wastes nothing on full chunks. Chosen by measurement
// (README "Measured performance").
constexpr uint32_t kChunk = 256;

static_assert(kMinWindow >= kSplitFrom, "the single-pass attention has no window");

}  // namespace

bool chunk_disabled() {
    static const bool v = [] {
        const char* e = std::getenv("OV_VULKAN_CHUNK");
        return e && std::strcmp(e, "0") == 0;
    }();
    return v;
}

int64_t min_chunk_override() {
    static const int64_t v = [] {
        const char* e = std::getenv("OV_VULKAN_MIN_CHUNK");
        if (!e || !*e)
            return int64_t(0);
        char* end = nullptr;
        const long long n = std::strtoll(e, &end, 10);
        if (*end || n < 1)
            throw std::runtime_error(std::string("VULKAN: OV_VULKAN_MIN_CHUNK must be a positive integer, got '") + e +
                                     "'");
        return int64_t(n);
    }();
    return v;
}

const char* to_string(LookAhead s) {
    switch (s) {
    case LookAhead::Off: return "off";
    case LookAhead::Ready: return "ready";
    case LookAhead::InFlight: return "in flight";
    case LookAhead::Paused: return "paused";
    }
    return "?";
}

// Read at each compile (not cached), so one process can build engines with and without it (model_test lookahead).
uint32_t look_ahead_depth() {
    const char* e = std::getenv("OV_VULKAN_LOOKAHEAD");
    if (!e || !*e)
        return 1;
    if (e[0] >= '0' && e[0] <= char('0' + kMaxLookAhead) && !e[1])
        return uint32_t(e[0] - '0');
    throw std::runtime_error(std::string("VULKAN: OV_VULKAN_LOOKAHEAD must be 0 .. ") + std::to_string(kMaxLookAhead) +
                             ", got '" + e + "'");
}

Engine::Engine(const Lowered& M, uint32_t n_ctx) : m_hp(M.hp), m_n_ctx(n_ctx) {
    m_tokens = M.embed_rows ? M.embed_rows : M.hp.vocab;
    // A throw part-way leaves buffers and programs that must go before the device does (no destructor runs).
    try {
        if (M.ink)
            build_ink(*M.ink, n_ctx);
        else
            build(M, n_ctx);
    } catch (...) {
        release();
        throw;
    }
}

void Engine::build(const Lowered& M, uint32_t n_ctx) {
    using vkrt::Buffer;
    using vkrt::Device;
    using vkrt::Dispatch;
    using vkrt::Range;
    const auto t0 = Clock::now();
    const HParams& hp = M.hp;
    m_dev = std::make_unique<Device>();
    Device& d = *m_dev;
    const VkDeviceSize align = d.storage_align();
    const VkDeviceSize max_bind = std::min<VkDeviceSize>(vkrt::kMaxBinding, d.props().limits.maxStorageBufferRange);
    const VkDeviceSize wide_bind = std::min<VkDeviceSize>(d.max_binding(), d.props().limits.maxStorageBufferRange);
    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    auto make = [&](const std::string& name, VkDeviceSize size) -> const Buffer* {
        m_buffers.push_back(d.create_buffer(name, size, Device::Mem::DeviceLocal, storage));
        return &m_buffers.back();
    };

    // ---- int8 weights: each tensor (or row part of a large one) is an item packed into <= 128 MiB slab buffers,
    // bound by range; scales and norm weights go into two f32 buffers addressed by offsets in the Params.
    // Only the layout is planned here: the data is streamed from the model's constants after the size checks, so
    // host memory does not grow with the model (it runs in a browser tab's guest with a few GiB of RAM).
    struct Item {
        const Linear* l;
        uint32_t row0, rows;  // the item holds rows row0 .. row0 + rows - 1 of *l
        VkDeviceSize bytes;
        size_t slab = 0;
        VkDeviceSize off = 0;
    };
    struct Lin {
        size_t item;
        uint32_t scale_off, rows, cols;
        uint32_t group;  // 0: int8 per-row; else int4 group size
        bool zp;         // asymmetric: zero points at the scales' offset in the zero-point buffer
        bool off;        // fractional offsets at the scales' offset in the offset buffer (int4 only)
    };
    struct Part {
        size_t item;
        uint32_t row_begin, rows;
    };
    std::vector<Item> items;
    // the f32 scales buffer: each weight's scales at an offset (in floats), widened from the IR's f16 on upload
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
    // the f32 norms buffer (norm weights and the DeltaNet constants): small, copied from the lowered model
    std::vector<std::pair<const std::vector<float>*, uint64_t>> norm_at;
    uint64_t n_norms = 0;
    auto append = [&](const std::vector<float>& v) -> uint32_t {
        const uint64_t off = n_norms;
        n_norms += v.size();
        if (n_norms > UINT32_MAX)
            throw std::runtime_error("VULKAN: the norm weights exceed 2^32 values");
        norm_at.push_back({&v, off});
        return uint32_t(off);
    };
    // wide: a weight one kernel must bind whole (a layer's MoE expert tensor [E][rows][cols], 162 MiB on
    // Inkling-2-Mini) may exceed the 128 MiB slab; it then gets a buffer of its own, bound whole up to the device's
    // wide limit (kMaxWideBinding). Every other weight keeps the slab limit.
    auto add_lin = [&](const Linear& l, bool wide = false) -> Lin {
        const VkDeviceSize bytes = l.bytes();  // int4 stays packed two per byte
        if (bytes > (wide ? wide_bind : max_bind))
            throw std::runtime_error("VULKAN: " + l.module + " (" + mib(bytes) + ") exceeds one storage binding");
        items.push_back({&l, 0, l.rows, bytes});
        return {items.size() - 1, add_scales(l), l.rows, l.cols, l.group, l.zp != nullptr, l.off != nullptr};
    };
    // a table too large for one binding (embedding / lm_head: 148 MiB for Qwen3-0.6B) is split into row parts
    auto add_parts = [&](const Linear& l, uint32_t& scale_off) {
        std::vector<Part> parts;
        const VkDeviceSize rb = l.row_bytes();
        const uint32_t max_rows = uint32_t(max_bind / rb);  // rb > 0: checked when lowering
        if (max_rows == 0)
            throw std::runtime_error("VULKAN: " + l.module + ": one row (" + std::to_string(rb) +
                                     " bytes) exceeds one storage binding");
        const uint32_t n_parts = (l.rows + max_rows - 1) / max_rows;
        const uint32_t per = (l.rows + n_parts - 1) / n_parts;
        for (uint32_t b = 0; b < l.rows; b += per) {
            const uint32_t n = std::min(per, l.rows - b);
            items.push_back({&l, b, n, VkDeviceSize(n) * rb});
            parts.push_back({items.size() - 1, b, n});
        }
        scale_off = add_scales(l);
        return parts;
    };
    uint32_t embed_soff = 0, lm_soff = 0;
    const std::vector<Part> embed_parts = add_parts(M.embed, embed_soff);
    std::vector<Part> lm_parts = embed_parts;
    lm_soff = embed_soff;
    if (!M.tied)
        lm_parts = add_parts(M.lm_head, lm_soff);
    struct LayerRefs {
        Mixer mixer = Mixer::Attention;
        Lin q{}, k{}, v{}, o{}, qg{}, gate{}, up{}, down{};  // qg: GatedAttention's output gate
        Lin qkv{}, z{}, a{}, b{}, out{};                     // DeltaNet
        uint32_t attn_norm = 0, ffn_norm = 0, q_norm = 0, k_norm = 0;
        bool post = false, rope = true;  // Muse Glimmer: RMSNorms on the branches' outputs; false: q, k not rotated
        uint32_t post_attn = 0, post_ffn = 0;
        uint32_t window = 0;  // keys limited to the last `window` positions (0: all)
        uint32_t conv_w = 0, a_neg = 0, dt_bias = 0, gnorm = 0;  // DeltaNet constants (in the norms buffer)
        VkDeviceSize conv_state = 0, rec_state = 0;               // DeltaNet: offsets in its layer's state buffer
        const Buffer* rec_buf = nullptr;
    };
    std::vector<LayerRefs> lrefs;
    for (const Layer& l : M.layers) {
        LayerRefs r;
        r.mixer = l.mixer;
        if (l.mixer == Mixer::DeltaNet) {
            r.qkv = add_lin(l.qkv), r.z = add_lin(l.z), r.a = add_lin(l.a), r.b = add_lin(l.b), r.out = add_lin(l.out);
        } else {
            r.q = add_lin(l.q), r.k = add_lin(l.k), r.v = add_lin(l.v), r.o = add_lin(l.o);
            if (l.mixer == Mixer::GatedAttention)
                r.qg = add_lin(l.q_gate);
        }
        r.gate = add_lin(l.gate), r.up = add_lin(l.up), r.down = add_lin(l.down);
        r.attn_norm = append(l.attn_norm), r.ffn_norm = append(l.ffn_norm);
        if (l.mixer == Mixer::DeltaNet) {
            r.conv_w = append(l.conv_w), r.a_neg = append(l.a_neg);
            r.dt_bias = append(l.dt_bias), r.gnorm = append(l.gnorm);
        } else {
            r.q_norm = append(l.q_norm), r.k_norm = append(l.k_norm);
            r.rope = l.rope, r.window = l.window;
        }
        if (!l.post_attn_norm.empty()) {
            r.post = true;
            r.post_attn = append(l.post_attn_norm), r.post_ffn = append(l.post_ffn_norm);
        }
        lrefs.push_back(r);
    }
    const uint32_t final_norm_off = append(M.final_norm);
    const bool embed_norm = !M.embed_norm.empty();
    const uint32_t embed_norm_off = embed_norm ? append(M.embed_norm) : 0;
    bool gated = false, any_post = false, any_window = false, no_rope = false;
    for (const LayerRefs& r : lrefs) {
        gated |= r.mixer == Mixer::GatedAttention;
        any_post |= r.post;
        any_window |= r.window != 0;
        no_rope |= !r.rope;
    }

    std::vector<VkDeviceSize> slab_size;
    for (Item& it : items) {
        VkDeviceSize off = slab_size.empty() ? 0 : align_up(slab_size.back(), align);
        // a wide weight (above max_bind) fails this test, so it gets a slab of its own, and so does the next item
        if (slab_size.empty() || off + it.bytes > max_bind) {
            slab_size.push_back(0);
            off = 0;
        }
        it.slab = slab_size.size() - 1;
        it.off = off;
        slab_size.back() = off + it.bytes;
    }
    // ---- sizes, checked before anything large is allocated or uploaded
    const uint32_t H = uint32_t(hp.hidden), HD = uint32_t(hp.head_dim), NH = uint32_t(hp.n_head),
                   NKV = uint32_t(hp.n_kv), F = uint32_t(hp.ffn);
    const uint32_t half_rot = uint32_t(hp.rot_dim / 2);  // RoPE table columns
    const VkDeviceSize kv_bytes = VkDeviceSize(n_ctx) * NKV * HD * 2;  // per layer, K or V, f16 [n_ctx][n_kv][hd]
    // hybrid: KV caches only for the attention layers; per DeltaNet layer a conv state [C][K] and a recurrent state
    // [NV][DK][DV] (f32), all in one buffer
    const uint32_t NK = uint32_t(hp.lin_nk), NV = uint32_t(hp.lin_nv), DK = uint32_t(hp.lin_dk),
                   DV = uint32_t(hp.lin_dv), CK = uint32_t(hp.conv_k);
    const uint32_t CH = 2 * NK * DK + NV * DV;  // conv channels (= in_proj_qkv rows)
    uint32_t n_attn = 0;
    // one buffer per DeltaNet layer: all layers together exceed a 128 MiB binding from Qwen3.5-27B on (151.5 MiB)
    const VkDeviceSize layer_rec = align_up(VkDeviceSize(CH) * CK * 4, align) + VkDeviceSize(NV) * DK * DV * 4;
    VkDeviceSize rec_bytes = 0;
    for (LayerRefs& r : lrefs) {
        if (r.mixer != Mixer::DeltaNet) {
            ++n_attn;
            continue;
        }
        r.conv_state = 0;
        r.rec_state = align_up(VkDeviceSize(CH) * CK * 4, align);
        rec_bytes += layer_rec;
    }
    if (M.hybrid && layer_rec > wide_bind)
        throw std::runtime_error("VULKAN: one layer's recurrent states (" + mib(layer_rec) +
                                 ") exceed one storage binding");
    if (kv_bytes > wide_bind)
        throw std::runtime_error("VULKAN: KV cache of one layer (" + mib(kv_bytes) +
                                 ") exceeds one storage binding (" + mib(wide_bind) + "); lower VULKAN_N_CTX");
    if (VkDeviceSize(n_scales) * 4 > wide_bind || VkDeviceSize(n_norms) * 4 > wide_bind)
        throw std::runtime_error("VULKAN: the weight scales (" + mib(VkDeviceSize(n_scales) * 4) +
                                 ") or norm weights exceed one storage binding (" + mib(wide_bind) + ")");
    const vkrt::AttnPlan ap = vkrt::attn_plan(HD, NH, NKV, n_ctx);
    // Batched prefill (pf_attn.comp needs head_dim % 8 == 0): activations for a chunk of T tokens, each buffer
    // within one storage binding; T shrinks for very wide models.
    uint32_t T = HD % 8 == 0 && !chunk_disabled() ? kChunk : 0;
    const VkDeviceSize widest = 4 * VkDeviceSize(std::max({H, F, NH * HD, CH, NV * DV}));
    while (T > 0 && VkDeviceSize(T) * widest > max_bind)
        T /= 2;
    const VkDeviceSize pf_hybrid =  // per token (the DeltaNet sizes are 0 without such layers)
        gated || M.hybrid ? VkDeviceSize(NH) * HD + CH + 2 * NV + 2 * NV * DV : 0;
    const VkDeviceSize pf_bytes =
        T ? VkDeviceSize(T) * 4 * (2 * H + 2 * NH * HD + 2 * NKV * HD + F + pf_hybrid) + VkDeviceSize(H) * 4 : 0;
    // asymmetric weights: their zero points, one byte per scale slot at the scale's index (symmetric models: none)
    bool any_zp = false, any_off = false;  // fractional offsets: one f32 per scale slot (Muse Glimmer)
    for (const auto& sa : scale_at) {
        any_zp |= sa.first->zp != nullptr;
        any_off |= sa.first->off != nullptr;
    }
    const VkDeviceSize zp_bytes = any_zp ? align_up(VkDeviceSize(n_scales), 4) : 0;
    VkDeviceSize need = 2 * kv_bytes * VkDeviceSize(n_attn) + VkDeviceSize(n_scales + n_norms) * 4 + zp_bytes +
                        (any_off ? VkDeviceSize(n_scales) * 4 : 0) +
                        VkDeviceSize(n_ctx) * half_rot * (no_rope ? 16 : 8) + ap.part_floats * 4 + pf_bytes + rec_bytes;
    for (VkDeviceSize b : slab_size)
        need += b;
    const VkDeviceSize have = d.device_memory_bytes();
    if (need > have)
        throw std::runtime_error("VULKAN: the model needs " + mib(need) + " of device memory (KV cache " +
                                 mib(2 * kv_bytes * VkDeviceSize(n_attn)) + " at n_ctx " + std::to_string(n_ctx) +
                                 "), the device's largest memory heap has " + mib(have) + "; lower VULKAN_N_CTX");

    std::vector<const Buffer*> slabs;
    VkDeviceSize weight_bytes = 0;
    for (size_t i = 0; i < slab_size.size(); ++i) {
        slabs.push_back(make("weights" + std::to_string(i), slab_size[i]));
        weight_bytes += slab_size[i];
    }
    // weights: each item's rows streamed from the model's constant (a split weight run by run)
    for (const Item& it : items) {
        const Linear& l = *it.l;
        const uint64_t rb = l.row_bytes();
        l.for_rows(it.row0, it.rows, [&](uint32_t src, uint32_t row, uint32_t n) {
            stream(d, *slabs[it.slab], it.off + VkDeviceSize(row - it.row0) * rb, l.w + uint64_t(src) * rb,
                   VkDeviceSize(n) * rb);
        });
    }
    auto W = [&](size_t item) { return Range{slabs[items[item].slab], items[item].off, items[item].bytes}; };

    // scales: widened to f32 straight into the staging buffer, at most a staging buffer at a time
    const uint64_t stage_floats = d.staging_size() / 4;
    auto upload_f32 = [&](const Buffer& dst, const Linear& l, uint64_t off,
                          void (Linear::*read)(uint64_t, uint64_t, float*) const) {
        const uint64_t rs = l.row_scales();
        l.for_rows(0, l.rows, [&](uint32_t src, uint32_t row, uint32_t n) {
            const uint64_t count = uint64_t(n) * rs;
            for (uint64_t done = 0; done < count;) {
                const uint64_t k = std::min(count - done, stage_floats);
                auto* f = reinterpret_cast<float*>(d.stage(dst, (off + uint64_t(row) * rs + done) * 4, k * 4));
                (l.*read)(uint64_t(src) * rs + done, k, f);
                done += k;
            }
        });
    };
    const Buffer* b_scales = make("scales", VkDeviceSize(n_scales) * 4);
    for (const auto& [lp, off] : scale_at)
        upload_f32(*b_scales, *lp, off, &Linear::read_scales);
    // fractional offsets, at the scales' indices
    const Buffer* b_off = any_off ? make("offsets", VkDeviceSize(n_scales) * 4) : nullptr;
    for (const auto& [lp, off] : scale_at)
        if (lp->off)
            upload_f32(*b_off, *lp, off, &Linear::read_offsets);
    // zero points (a quarter of the scales' size, so within one binding too): unpacked to one byte each on the way
    const Buffer* b_zp = nullptr;
    if (any_zp) {
        b_zp = make("zero_points", zp_bytes);
        d.fill_zero(*b_zp);  // the slots of symmetric weights (never read)
        const uint64_t stage_bytes = d.staging_size();
        for (const auto& [lp, off] : scale_at) {
            const Linear& l = *lp;
            if (!l.zp)
                continue;
            const uint64_t rs = l.row_scales();
            l.for_rows(0, l.rows, [&](uint32_t src, uint32_t row, uint32_t n) {
                const uint64_t count = uint64_t(n) * rs;
                for (uint64_t done = 0; done < count;) {
                    const uint64_t k = std::min(count - done, stage_bytes);
                    l.read_zero_points(uint64_t(src) * rs + done, k, d.stage(*b_zp, off + uint64_t(row) * rs + done, k));
                    done += k;
                }
            });
        }
    }
    const Buffer* b_norms = make("norms", VkDeviceSize(n_norms) * 4);
    for (const auto& [v, off] : norm_at)
        if (!v->empty())
            stream(d, *b_norms, VkDeviceSize(off) * 4, v->data(), VkDeviceSize(v->size()) * 4);

    // RoPE table [n_ctx][rot_dim/2] (cos, sin): the angle is the f32 product the graph computes
    // (position * inv_freq), its cos/sin evaluated in double, so large positions stay exact. Computed into the
    // staging buffer a block of positions at a time.
    const VkDeviceSize rope_row = VkDeviceSize(half_rot) * 8;
    const uint32_t rope_rows = uint32_t(std::max<VkDeviceSize>(1, d.staging_size() / rope_row));
    auto rope_table = [&](const char* name, bool rotate) {
        const Buffer* b = make(name, VkDeviceSize(n_ctx) * rope_row);
        for (uint32_t p0 = 0; p0 < n_ctx && half_rot; p0 += rope_rows) {
            const uint32_t n = std::min(rope_rows, n_ctx - p0);
            auto* f = reinterpret_cast<float*>(d.stage(*b, VkDeviceSize(p0) * rope_row, VkDeviceSize(n) * rope_row));
            for (uint32_t p = p0; p < p0 + n; ++p)
                for (uint32_t i = 0; i < half_rot; ++i) {
                    const float a = rotate ? float(p) * M.inv_freq[i] : 0.0f;
                    f[(size_t(p - p0) * half_rot + i) * 2] = float(std::cos(double(a)));
                    f[(size_t(p - p0) * half_rot + i) * 2 + 1] = float(std::sin(double(a)));
                }
        }
        return b;
    };
    const Buffer* b_rope = rope_table("rope", true);
    // layers without RoPE run the same kernels on a table of zero angles
    const Buffer* b_rope0 = no_rope ? rope_table("rope_none", false) : nullptr;
    d.flush_staged();

    // activations (device-local, written by kernels, never read by the host)
    const Buffer* x = make("x", H * 4);
    const Buffer* xn = make("xn", H * 4);
    // q, k and v: three ranges of one buffer, so one dispatch (matvec_qkv) can write all three
    const VkDeviceSize al = d.storage_align();
    const VkDeviceSize q_bytes = VkDeviceSize(NH) * HD * 4, kv_act = VkDeviceSize(NKV) * HD * 4;
    const VkDeviceSize k_at = (q_bytes + al - 1) / al * al, v_at = (k_at + kv_act + al - 1) / al * al;
    const Buffer* qkv_act = make("q_k_v", v_at + kv_act);
    const Range q{qkv_act, 0, q_bytes}, k{qkv_act, k_at, kv_act}, v{qkv_act, v_at, kv_act};
    const Buffer* att = make("att", NH * HD * 4);
    const Buffer* h = make("h", F * 4);
    // hybrid: the output gate, the DeltaNet projections (qkv -> conv outputs in place, z, a, b) and its output
    const Buffer *gt = nullptr, *qkv = nullptr, *zb = nullptr, *ab = nullptr, *bb = nullptr, *core = nullptr;
    if (gated || M.hybrid)
        gt = make("gate", NH * HD * 4);
    if (M.hybrid) {
        qkv = make("qkv", CH * 4);
        zb = make("z", NV * DV * 4);
        ab = make("a", NV * 4);
        bb = make("b", NV * 4);
        core = make("core", NV * DV * 4);
        for (size_t l = 0; l < lrefs.size(); ++l)
            if (lrefs[l].mixer == Mixer::DeltaNet) {
                LayerRefs& r = lrefs[l];
                r.rec_buf = make("recurrent" + std::to_string(l), layer_rec);
                d.fill_zero(*r.rec_buf);
                m_recs.push_back(r.rec_buf);
                m_state_at[{int(l), int(StateVar::Kind::Conv), 0}] = {r.rec_buf, r.conv_state, size_t(CH) * CK};
                m_state_at[{int(l), int(StateVar::Kind::Recurrent), 0}] = {r.rec_buf, r.rec_state,
                                                                           size_t(NV) * DK * DV};
            }
    }

    // KV cache: per attention layer, f16, [n_ctx][n_kv][head_dim] (sizes checked above)
    std::vector<const Buffer*> kc, vc;
    for (int64_t l = 0; l < hp.layers; ++l) {
        if (lrefs[size_t(l)].mixer == Mixer::DeltaNet) {
            kc.push_back(nullptr);
            vc.push_back(nullptr);
            continue;
        }
        kc.push_back(make("k_cache" + std::to_string(l), kv_bytes));
        vc.push_back(make("v_cache" + std::to_string(l), kv_bytes));
        d.fill_zero(*kc.back());
        d.fill_zero(*vc.back());
    }

    m_step = d.create_buffer("step", sizeof(vkrt::Step), Device::Mem::HostUpload, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    // greedy look-ahead (engine.hpp): not for hybrid models, whose recurrent states a thrown-away guess would advance.
    // 1 + 2N regions (engine.hpp): the logits, then the argmax's token. Every binding of a region covers it end to end
    // (logits to m_la_slot, token to the stride), so kwvk reads a batch's adjacent regions back as one range.
    const uint32_t depth = M.hybrid ? 0 : look_ahead_depth();
    const bool look_ahead = depth > 0;
    m_la_slot = look_ahead ? align_up(VkDeviceSize(hp.vocab) * 4, align) : 0;
    m_la_stride = look_ahead ? align_up(m_la_slot + 16, align) : 0;
    m_logits = d.create_buffer("logits", look_ahead ? m_la_stride * (1 + 2 * depth) : VkDeviceSize(hp.vocab) * 4,
                               Device::Mem::HostReadback, storage);
    const Range logits_out{&m_logits, 0, m_la_slot};  // size 0 (whole buffer) without the look-ahead, as before

    // ---- the decode step as one list of dispatches
    const vkrt::Kernel& k_embed = d.kernel("embed");
    const vkrt::Kernel& k_norm = d.kernel("rmsnorm");
    const vkrt::Kernel& k_mv = d.kernel("matvec");
    const vkrt::Kernel& k_gu = d.kernel("gateup");
    const vkrt::Kernel& k_rope_packed = d.kernel("qkrope_packed");
    const vkrt::Kernel& k_attn1 = d.kernel("attn");
    const vkrt::Kernel& k_attn = d.kernel("attn_split");
    const vkrt::Kernel& k_merge = d.kernel("attn_merge");
    // The FFN RMSNorm fused into gateup (gateup_norm): its input must fit the kernel's shared memory (H <= 2048
    // floats). Not fused in front of q/k/v or the lm_head: there every one of many more workgroups would redo the
    // norm, which measured slower than the separate rmsnorm dispatch (Brave, M4 Max, kernel replay).
    const bool fuse_norm = H <= 2048 && H % 16 == 0;
    // matvec_qkv and gateup_norm: int8 per-row symmetric weights only (no groups, no zero points), rows % 8 == 0
    auto plain_lin = [&](const Lin& l) { return H % 16 == 0 && l.group == 0 && !l.zp && l.rows % 8 == 0; };
    const vkrt::Kernel& k_qkv = d.kernel("matvec_qkv");
    const vkrt::Kernel* k_gu_norm = fuse_norm ? &d.kernel("gateup_norm") : nullptr;
    // qkrope fused into single-pass attention (attn_rope): plain (not Inkling) attention, head_dim <= 256 and a
    // multiple of 8 (it reads K 8 halves and V 4 halves at a time)
    const vkrt::Kernel* k_attn_rope = HD <= 256 && HD % 8 == 0 ? &d.kernel("attn_rope") : nullptr;
    // attention partials, reused by every layer (the merge reads them before the next layer's split writes them)
    const Buffer* part = make("attn_part", ap.part_floats * 4);
    bool any_int4 = false;
    for (const Layer& l : M.layers)
        for (const Linear* x : {&l.q, &l.k, &l.v, &l.o, &l.q_gate, &l.gate, &l.up, &l.down, &l.qkv, &l.z, &l.a, &l.b,
                                &l.out})
            any_int4 |= x->group != 0;
    m_int4 = any_int4;
    const BatchRule batch = batch_rule(weight_bytes, any_int4, min_chunk_override());
    m_min_batched = batch.min_n;
    m_min_batched_pos = batch.min_pos;
    // int4 kernels are created only for models that have int4 weights (int8 models build exactly what they did)
    const vkrt::Kernel* k_mv4 = any_int4 ? &d.kernel("matvec_q4") : nullptr;
    const vkrt::Kernel* k_gu_mix = any_int4 ? &d.kernel("gateup_mix") : nullptr;
    // zero-point kernels only for models with asymmetric weights (symmetric models build exactly what they did)
    bool zp_dec = M.lm_head.zp != nullptr, zp_q4 = false;  // the lm_head is int8 (lowering)
    for (const Layer& l : M.layers)
        for (const Linear* x : {&l.q, &l.k, &l.v, &l.o, &l.q_gate, &l.gate, &l.up, &l.down, &l.qkv, &l.z, &l.a, &l.b,
                                &l.out})
            (x->group ? zp_q4 : zp_dec) |= x->zp != nullptr;
    const vkrt::Kernel* k_mvz = zp_dec ? &d.kernel("matvec_zp") : nullptr;
    const vkrt::Kernel* k_mv4z = zp_q4 ? &d.kernel("matvec_q4_zp") : nullptr;
    const vkrt::Kernel* k_gu_zp = any_zp ? &d.kernel("gateup_mix_zp") : nullptr;
    const vkrt::Kernel* k_embed_zp = M.embed.zp ? &d.kernel("embed_zp") : nullptr;
    // Muse Glimmer: fractional offsets, post-norms, sliding windows, the logits' softcap
    const vkrt::Kernel* k_mv4_off = any_off ? &d.kernel("matvec_q4_off") : nullptr;
    const vkrt::Kernel* k_gu_off = any_off ? &d.kernel("gateup_off") : nullptr;
    const vkrt::Kernel* k_embed_off = M.embed.off ? &d.kernel("embed_off") : nullptr;
    const vkrt::Kernel* k_norm_add = any_post ? &d.kernel("rmsnorm_add") : nullptr;
    const vkrt::Kernel* k_attn_win = any_window ? &d.kernel("attn_split_win") : nullptr;
    const vkrt::Kernel* k_merge_win = any_window ? &d.kernel("attn_merge_win") : nullptr;
    const vkrt::Kernel* k_conv = M.hybrid ? &d.kernel("conv") : nullptr;
    const vkrt::Kernel* k_dn = M.hybrid ? &d.kernel("deltanet") : nullptr;
    const vkrt::Kernel* k_gm = gated || M.hybrid ? &d.kernel("gate_mul") : nullptr;
    // hybrid kernels' dispatches, shared by the decode (prefill = 0: one token) and the chunk (1: st.n tokens) programs
    auto conv_dispatch = [&](const Buffer* io, const LayerRefs& r, uint32_t prefill) {
        Dispatch z;
        z.kernel = k_conv;
        z.params.u[0] = CH, z.params.u[1] = CK, z.params.u[2] = r.conv_w, z.params.u[3] = prefill;
        z.storage = {{io}, {b_norms}, {r.rec_buf, r.conv_state, VkDeviceSize(CH) * CK * 4}};
        z.groups = (CH + 255) / 256;
        return z;
    };
    auto deltanet_dispatch = [&](const Buffer* in, const Buffer* a, const Buffer* b, const Buffer* zz,
                                 const Buffer* out, const LayerRefs& r, uint32_t prefill) {
        Dispatch z;
        z.kernel = k_dn;
        z.params.u[0] = NK, z.params.u[1] = NV, z.params.u[2] = r.a_neg, z.params.u[3] = r.dt_bias;
        z.params.u[4] = r.gnorm, z.params.u[5] = prefill;
        z.params.f[0] = float(hp.rms_eps), z.params.f[1] = float(hp.l2_eps);
        z.params.f[2] = float(std::sqrt(double(DK)));
        z.storage = {{in}, {a}, {b}, {zz}, {b_norms}, {r.rec_buf, r.rec_state, VkDeviceSize(NV) * DK * DV * 4}, {out}};
        z.groups = NV;
        return z;
    };
    auto gate_dispatch = [&](const Buffer* y, const Buffer* g, uint32_t rows, uint32_t prefill) {
        Dispatch z;
        z.kernel = k_gm;
        z.params.u[0] = NH * HD, z.params.u[1] = prefill;
        z.storage = {{y}, {g}};
        z.groups = (rows * NH * HD + 255) / 256;
        return z;
    };
    const float eps = float(hp.rms_eps);
    std::vector<Dispatch> ds;
    auto rmsnorm = [&](const Buffer* in, uint32_t w_off, const Buffer* out) {
        Dispatch z;
        z.kernel = &k_norm;
        z.params.u[0] = H, z.params.u[1] = w_off, z.params.f[0] = eps;
        z.storage = {{in}, {b_norms}, {out}};
        ds.push_back(z);
    };
    auto matvec = [&](const Buffer* in, Range w, uint32_t scale_off, uint32_t rows, uint32_t cols, Range out,
                      uint32_t out_off, uint32_t add, bool barrier) {
        Dispatch z;
        z.kernel = &k_mv;
        z.params.u[0] = cols, z.params.u[1] = rows, z.params.u[2] = out_off, z.params.u[3] = scale_off;
        z.params.u[4] = add;
        z.storage = {{in}, w, {b_scales}, {out}};
        z.groups = (rows + 7) / 8;
        z.barrier_after = barrier;
        ds.push_back(z);
    };
    // asymmetric: the same dispatch on the zero-point kernel, which also binds the zero points
    auto with_zp = [&](const vkrt::Kernel* k) {
        ds.back().kernel = k;
        ds.back().storage.push_back({b_zp});
    };
    auto linear = [&](const Buffer* in, const Lin& l, Range out, uint32_t add, bool barrier) {
        matvec(in, W(l.item), l.scale_off, l.rows, l.cols, out, 0, add, barrier);
        if (l.group) {  // same bindings and params, plus the group size, on the int4 kernel
            ds.back().kernel = k_mv4;
            ds.back().params.u[5] = l.group;
        }
        if (l.zp)
            with_zp(l.group ? k_mv4z : k_mvz);
        if (l.off) {
            ds.back().kernel = k_mv4_off;
            ds.back().storage.push_back({b_off});
        }
    };
    // x += l(in), or x += post_norm(l(in)) with the layer's output norms: the residual add is fused either way
    auto residual = [&](const Buffer* in, const Lin& l, bool post, uint32_t w_off) {
        linear(in, l, {post ? xn : x}, post ? 0 : 1, true);
        if (!post)
            return;
        rmsnorm(xn, w_off, x);
        ds.back().kernel = k_norm_add;
        ds.back().params.f[0] = float(hp.post_eps);
    };

    for (size_t i = 0; i < embed_parts.size(); ++i) {
        Dispatch z;
        z.kernel = &k_embed;
        z.params.u[0] = embed_parts[i].row_begin, z.params.u[1] = embed_parts[i].rows, z.params.u[2] = H;
        z.params.u[3] = embed_soff;
        z.storage = {W(embed_parts[i].item), {b_scales}, {embed_norm ? xn : x}};
        z.barrier_after = i + 1 == embed_parts.size();  // parts write disjoint cases (only one holds the token)
        ds.push_back(z);
        if (M.embed.zp)
            with_zp(k_embed_zp);
        if (M.embed.off) {
            ds.back().kernel = k_embed_off;
            ds.back().params.u[4] = M.embed.group;
            ds.back().storage.push_back({b_off});
        }
    }
    if (embed_norm) {
        rmsnorm(xn, embed_norm_off, x);
        ds.back().params.f[0] = float(hp.embed_eps);
    }
    for (size_t l = 0; l < lrefs.size(); ++l) {
        const LayerRefs& r = lrefs[l];
        if (r.mixer == Mixer::DeltaNet) {
            rmsnorm(x, r.attn_norm, xn);
            linear(xn, r.qkv, {qkv}, 0, false);  // the four projections only read xn
            linear(xn, r.z, {zb}, 0, false);
            linear(xn, r.a, {ab}, 0, false);
            linear(xn, r.b, {bb}, 0, true);
            ds.push_back(conv_dispatch(qkv, r, 0));
            ds.push_back(deltanet_dispatch(qkv, ab, bb, zb, core, r, 0));
            linear(core, r.out, {x}, 1, true);  // x += out_proj(core)
        } else {
            if (r.mixer == Mixer::Attention && plain_lin(r.q) && plain_lin(r.k) && plain_lin(r.v)) {
                // the attention RMSNorm, then q, k, v in one dispatch (matvec_qkv) writing the q_k_v buffer
                rmsnorm(x, r.attn_norm, xn);
                Dispatch z;
                z.kernel = &k_qkv;
                z.params.u[0] = H, z.params.u[1] = r.q.rows, z.params.u[2] = r.k.rows, z.params.u[3] = r.v.rows;
                z.params.u[4] = r.q.scale_off, z.params.u[5] = r.k.scale_off, z.params.u[6] = r.v.scale_off;
                z.storage = {{xn}, W(r.q.item), {b_scales}, {qkv_act, 0, v_at + kv_act}, W(r.k.item), W(r.v.item)};
                z.groups = (r.q.rows + r.k.rows + r.v.rows) / 8;
                ds.push_back(z);
            } else {
                rmsnorm(x, r.attn_norm, xn);
                linear(xn, r.q, q, 0, false);  // q, k, v (and the gate) only read xn: no barriers between them
                if (r.mixer == Mixer::GatedAttention)
                    linear(xn, r.qg, {gt}, 0, false);
                linear(xn, r.k, k, 0, false);
                linear(xn, r.v, v, 0, true);
            }
            Dispatch z;
            z.params.u[0] = HD, z.params.u[1] = NH, z.params.u[2] = NKV, z.params.u[3] = r.q_norm;
            z.params.u[4] = r.k_norm, z.params.u[5] = hp.rot_dim == hp.head_dim ? 0 : uint32_t(hp.rot_dim);
            z.params.f[0] = eps;
            // q, k, v as one binding (qkrope_packed): WebGPU binds a buffer that is written only once per dispatch
            z.kernel = &k_rope_packed;
            z.params.u[6] = uint32_t(k_at / 4), z.params.u[7] = uint32_t(v_at / 4);
            z.storage = {{qkv_act, 0, v_at + kv_act}, {b_norms}, {r.rope ? b_rope : b_rope0}, {kc[l]}, {vc[l]}};
            z.groups = NH + NKV;
            ds.push_back(z);
            Dispatch a;
            a.kernel = r.window ? k_attn_win : &k_attn;
            a.params.u[5] = r.window;
            a.params.u[0] = HD, a.params.u[1] = NH, a.params.u[2] = NKV, a.params.u[3] = ap.splits;
            a.params.u[4] = ap.heads_per_group, a.params.f[0] = M.attn_scale;
            a.storage = {{q}, {kc[l]}, {vc[l]}, {part}};
            a.groups = ap.split_workgroups;
            ds.push_back(a);
            Dispatch mg;
            mg.kernel = r.window ? k_merge_win : &k_merge;
            mg.params = a.params;
            mg.storage = {{part}, {att}};
            mg.groups = NH;
            ds.push_back(mg);
            if (r.mixer == Mixer::GatedAttention)
                ds.push_back(gate_dispatch(att, gt, 1, 0));  // att *= sigmoid(gate)
            residual(att, r.o, r.post, r.post_attn);  // x += o_proj(att)
        }
        Dispatch g;
        g.kernel = &k_gu;
        g.params.u[0] = H, g.params.u[1] = F, g.params.u[2] = r.gate.scale_off, g.params.u[3] = r.up.scale_off;
        const bool fuse_gu = fuse_norm && plain_lin(r.gate) && plain_lin(r.up);
        if (fuse_gu) {  // the FFN RMSNorm fused in (gateup_norm)
            g.kernel = k_gu_norm;
            g.params.u[4] = r.ffn_norm, g.params.f[0] = eps;
        } else {
            rmsnorm(x, r.ffn_norm, xn);
        }
        if (r.gate.group || r.up.group) {  // int4 in either: the mixed-format kernel
            g.kernel = k_gu_mix;
            g.params.u[4] = r.gate.group, g.params.u[5] = r.up.group;
        }
        g.storage = {{fuse_gu ? x : xn}, W(r.gate.item), W(r.up.item), {b_scales}, {h}};
        if (fuse_gu)
            g.storage.push_back({b_norms});
        g.groups = (F + 7) / 8;
        ds.push_back(g);
        if (r.gate.zp || r.up.zp) {  // zero points in either: the mixed-format kernel with zero points
            ds.back().params.u[4] = r.gate.group, ds.back().params.u[5] = r.up.group;
            ds.back().params.u[8] = r.gate.zp, ds.back().params.u[9] = r.up.zp;
            with_zp(k_gu_zp);
        }
        if (r.gate.off) {  // lowering: gate and up both have offsets or neither
            ds.back().kernel = k_gu_off;
            ds.back().storage.push_back({b_off});
        }
        residual(h, r.down, r.post, r.post_ffn);  // x += down_proj(swiglu)
    }
    const size_t n_prefill = ds.size();
    rmsnorm(x, final_norm_off, xn);
    // the lm_head's dispatches, [lm_begin, lm_end): the prompt chunk's logits program reuses them. Not "the last
    // lm_parts.size() of ds": the greedy look-ahead's argmax dispatches follow them.
    const size_t lm_begin = ds.size();
    for (size_t i = 0; i < lm_parts.size(); ++i) {
        matvec(xn, W(lm_parts[i].item), uint32_t(lm_soff + lm_parts[i].row_begin * M.lm_head.row_scales()),
               lm_parts[i].rows, H, logits_out, lm_parts[i].row_begin, 0, i + 1 == lm_parts.size());
        if (M.lm_head.zp)
            with_zp(k_mvz);
        if (M.lm_head.off) {
            ds.back().kernel = k_mv4_off;
            ds.back().params.u[5] = M.lm_head.group;
            ds.back().storage.push_back({b_off});
        }
    }
    if (M.logit_cap > 0) {  // before the argmax: the host's logits are the graph's output
        Dispatch z;
        z.kernel = &d.kernel("softcap");
        z.params.u[0] = uint32_t(hp.vocab), z.params.u[1] = 0, z.params.f[0] = M.logit_cap;
        z.storage = {logits_out};
        z.groups = uint32_t((hp.vocab + 255) / 256);
        ds.push_back(z);
    }
    const size_t lm_end = ds.size();
    // greedy look-ahead: the logits' argmax into la_tok (device) and the host's slot after the logits
    const Buffer* la_tok = nullptr;
    if (look_ahead) {
        constexpr uint32_t kArgmaxChunk = 4096;  // logits per workgroup: 38 workgroups for Qwen3's 151936
        const uint32_t V = uint32_t(hp.vocab), G = (V + kArgmaxChunk - 1) / kArgmaxChunk;
        const Buffer* la_part = make("argmax_part", VkDeviceSize(G) * 8);
        la_tok = make("argmax_token", 16);
        Dispatch a;
        a.kernel = &d.kernel("argmax");
        a.params.u[0] = V, a.params.u[1] = kArgmaxChunk;
        a.storage = {logits_out, {la_part}};
        a.groups = G;
        ds.push_back(a);
        Dispatch f;
        f.kernel = &d.kernel("argmax_final");
        f.params.u[0] = G;
        f.storage = {{la_part}, {la_tok}, {&m_logits, m_la_slot, m_la_stride - m_la_slot}};
        ds.push_back(f);
    }

    // ---- record once
    m_full = std::make_unique<vkrt::Program>(d, m_step, ds, &m_logits);
    std::vector<Dispatch> pre(ds.begin(), ds.begin() + n_prefill);
    m_prefill = std::make_unique<vkrt::Program>(d, m_step, pre, nullptr);
    // the same two programs for short caches: each layer's attn_split + attn_merge pair becomes one attn dispatch
    // reading the same q and K/V cache and writing the merge's output
    std::vector<Dispatch> ds1;
    size_t n_prefill1 = 0;
    // (a sliding window is at least kSplitFrom positions long, so below that position it hides nothing)
    auto is_split = [&](const Dispatch& z) { return z.kernel == &k_attn || (k_attn_win && z.kernel == k_attn_win); };
    for (size_t i = 0; i < ds.size(); ++i) {
        if (i == n_prefill)
            n_prefill1 = ds1.size();
        if (k_attn_rope && ds[i].kernel == &k_rope_packed && i + 2 < ds.size() && is_split(ds[i + 1])) {
            // qkrope + attn_split + attn_merge -> one attn_rope (qkrope fused into the single-pass attention)
            const Dispatch& rp = ds[i];
            Dispatch a = ds[i + 1];
            a.kernel = k_attn_rope;
            a.params.u[3] = a.params.u[4] = 0;
            a.params.u[4] = rp.params.u[3];  // q norm offset
            a.params.u[5] = rp.params.u[4];  // k norm offset
            a.params.u[6] = rp.params.u[5];  // ROT
            a.params.u[7] = rp.params.u[6], a.params.u[8] = rp.params.u[7];  // where k and v are in q_k_v
            a.params.f[1] = rp.params.f[0];
            a.storage = {rp.storage[0], rp.storage[3], rp.storage[4], ds[i + 2].storage[1], rp.storage[1],
                         rp.storage[2]};
            a.groups = NH;
            a.barrier_after = true;
            ds1.push_back(a);
            i += 2;  // the split and the merge
        } else if (is_split(ds[i])) {
            Dispatch a = ds[i];
            a.kernel = &k_attn1;
            a.params.u[3] = a.params.u[4] = a.params.u[5] = 0;
            a.storage = {ds[i].storage[0], ds[i].storage[1], ds[i].storage[2], ds[i + 1].storage[1]};
            a.groups = NH;
            a.barrier_after = true;
            ds1.push_back(a);
            ++i;  // the merge
        } else {
            ds1.push_back(ds[i]);
        }
    }
    if (vkrt::dump_program_wanted()) {
        vkrt::dump_program(d, "decode_split", ds);  // positions >= the split threshold
        vkrt::dump_program(d, "decode", ds1);       // below it: single-pass attention
    }
    m_full1 = std::make_unique<vkrt::Program>(d, m_step, ds1, &m_logits);
    std::vector<Dispatch> pre1(ds1.begin(), ds1.begin() + n_prefill1);
    m_prefill1 = std::make_unique<vkrt::Program>(d, m_step, pre1, nullptr);
    if (look_ahead) {
        // the guess programs: the same steps with the embedding reading the previous step's argmax (la_tok), and
        // their own Step buffer, so a guess in flight never sees a later host write of the real step's position
        const vkrt::Kernel& k_embed_dev = d.kernel("embed_dev");
        const vkrt::Kernel* k_embed_zp_dev = M.embed.zp ? &d.kernel("embed_zp_dev") : nullptr;
        const vkrt::Kernel* k_embed_off_dev = M.embed.off ? &d.kernel("embed_off_dev") : nullptr;
        // ... and the lm_head + argmax writing the slot's own region of m_logits
        auto guess = [&](std::vector<Dispatch> v, uint32_t region) {
            for (Dispatch& z : v) {
                const vkrt::Kernel* dev = z.kernel == &k_embed ? &k_embed_dev : nullptr;
                if (k_embed_zp && z.kernel == k_embed_zp)
                    dev = k_embed_zp_dev;
                if (k_embed_off && z.kernel == k_embed_off)
                    dev = k_embed_off_dev;
                if (dev) {
                    z.kernel = dev;
                    z.storage.push_back({la_tok});
                }
                for (Range& r : z.storage)
                    if (r.buf == &m_logits)
                        r.off += VkDeviceSize(region) * m_la_stride;  // every logits binding has an explicit size
            }
            return v;
        };
        m_la_slots.resize(2 * size_t(depth));
        for (uint32_t i = 0; i < 2 * depth; ++i) {
            LaSlot& s = m_la_slots[i];
            s.step = d.create_buffer("step_la" + std::to_string(i), sizeof(vkrt::Step), Device::Mem::HostUpload,
                                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            s.full = std::make_unique<vkrt::Program>(d, s.step, guess(ds, i + 1), &m_logits);
            s.full1 = std::make_unique<vkrt::Program>(d, s.step, guess(ds1, i + 1), &m_logits);
        }
        m_la_depth = depth;
        m_la = LookAhead::Ready;
    }

    // ---- batched prefill: the same layers for a chunk of up to T prompt tokens, recorded once. Its own activation
    // buffers ([T][...]); only the weights and the KV cache are shared with the decode programs.
    if (T) {
        const vkrt::Kernel& p_embed = d.kernel("pf_embed");
        const vkrt::Kernel& p_norm = d.kernel("pf_rmsnorm");
        const vkrt::Kernel& p_mm = d.kernel("pf_mm");
        const vkrt::Kernel& p_rope = d.kernel("pf_qkrope");
        const vkrt::Kernel& p_attn = d.kernel("pf_attn");
        const vkrt::Kernel* p_mm_zp = any_zp ? &d.kernel("pf_mm_zp") : nullptr;
        const vkrt::Kernel* p_embed_zp = M.embed.zp ? &d.kernel("pf_embed_zp") : nullptr;
        const vkrt::Kernel* p_mm_off = any_off ? &d.kernel("pf_mm_off") : nullptr;
        const vkrt::Kernel* p_embed_off = M.embed.off ? &d.kernel("pf_embed_off") : nullptr;
        const vkrt::Kernel* p_norm_add = any_post ? &d.kernel("pf_rmsnorm_add") : nullptr;
        const vkrt::Kernel* p_attn_win = any_window ? &d.kernel("pf_attn_win") : nullptr;
        const Buffer* px = make("pf_x", VkDeviceSize(T) * H * 4);
        const Buffer* pxn = make("pf_xn", VkDeviceSize(T) * H * 4);
        const Buffer* pq = make("pf_q", VkDeviceSize(T) * NH * HD * 4);
        const Buffer* pk = make("pf_k", VkDeviceSize(T) * NKV * HD * 4);
        const Buffer* pv = make("pf_v", VkDeviceSize(T) * NKV * HD * 4);
        const Buffer* patt = make("pf_att", VkDeviceSize(T) * NH * HD * 4);
        const Buffer* ph = make("pf_h", VkDeviceSize(T) * F * 4);
        const Buffer* pxl = make("pf_xlast", VkDeviceSize(H) * 4);  // the final norm of the row whose logits are read
        const Buffer *pg = nullptr, *pqkv = nullptr, *pz = nullptr, *pa = nullptr, *pb = nullptr, *pcore = nullptr;
        if (gated || M.hybrid)
            pg = make("pf_gate", VkDeviceSize(T) * NH * HD * 4);
        if (M.hybrid) {
            pqkv = make("pf_qkv", VkDeviceSize(T) * CH * 4);
            pz = make("pf_z", VkDeviceSize(T) * NV * DV * 4);
            pa = make("pf_a", VkDeviceSize(T) * NV * 4);
            pb = make("pf_b", VkDeviceSize(T) * NV * 4);
            pcore = make("pf_core", VkDeviceSize(T) * NV * DV * 4);
        }
        m_ids = d.create_buffer("pf_ids", VkDeviceSize(T) * 4, Device::Mem::HostUpload, storage);
        const uint32_t tok_tiles = (T + 63) / 64;  // pf_mm tiles: 64 rows x 64 tokens
        std::vector<Dispatch> pf;
        auto norm = [&](const Buffer* in, uint32_t w_off, const Buffer* out) {
            Dispatch z;
            z.kernel = &p_norm;
            z.params.u[0] = H, z.params.u[1] = w_off, z.params.u[2] = 0, z.params.f[0] = eps;
            z.storage = {{in}, {b_norms}, {out}};
            z.groups = T;
            pf.push_back(z);
        };
        // mode 0 store, 1 add (the residual), 2 SwiGLU into the gate's output
        auto mm = [&](const Buffer* in, const Lin& l, const Buffer* out, uint32_t mode, bool barrier) {
            Dispatch z;
            z.kernel = &p_mm;
            z.params.u[0] = l.cols, z.params.u[1] = l.rows, z.params.u[3] = l.scale_off, z.params.u[4] = mode;
            z.params.u[5] = l.group;
            z.storage = {{in}, W(l.item), {b_scales}, {out}};
            if (l.zp) {
                z.kernel = p_mm_zp;
                z.storage.push_back({b_zp});
            }
            if (l.off) {
                z.kernel = p_mm_off;
                z.storage.push_back({b_off});
            }
            z.groups = (l.rows + 63) / 64 * tok_tiles;
            z.barrier_after = barrier;
            pf.push_back(z);
        };
        // as the decode step's residual()
        auto pf_residual = [&](const Buffer* in, const Lin& l, bool post, uint32_t w_off) {
            mm(in, l, post ? pxn : px, post ? 0 : 1, true);
            if (!post)
                return;
            norm(pxn, w_off, px);
            pf.back().kernel = p_norm_add;
            pf.back().params.f[0] = float(hp.post_eps);
        };
        for (size_t i = 0; i < embed_parts.size(); ++i) {
            Dispatch z;
            z.kernel = &p_embed;
            z.params.u[0] = embed_parts[i].row_begin, z.params.u[1] = embed_parts[i].rows, z.params.u[2] = H;
            z.params.u[3] = embed_soff;
            z.storage = {W(embed_parts[i].item), {b_scales}, {&m_ids}, {embed_norm ? pxn : px}};
            if (M.embed.zp) {
                z.kernel = p_embed_zp;
                z.storage.push_back({b_zp});
            }
            if (M.embed.off) {
                z.kernel = p_embed_off;
                z.params.u[4] = M.embed.group;
                z.storage.push_back({b_off});
            }
            z.groups = T;
            z.barrier_after = i + 1 == embed_parts.size();  // parts write disjoint rows
            pf.push_back(z);
        }
        if (embed_norm) {
            norm(pxn, embed_norm_off, px);
            pf.back().params.f[0] = float(hp.embed_eps);
        }
        const uint32_t bq = 2048 / HD;  // pf_attn: query tokens per workgroup
        for (size_t l = 0; l < lrefs.size(); ++l) {
            const LayerRefs& r = lrefs[l];
            norm(px, r.attn_norm, pxn);
            if (r.mixer == Mixer::DeltaNet) {
                mm(pxn, r.qkv, pqkv, 0, false);  // the four projections only read xn
                mm(pxn, r.z, pz, 0, false);
                mm(pxn, r.a, pa, 0, false);
                mm(pxn, r.b, pb, 0, true);
                // the conv and the recurrence step through the chunk's tokens one after another
                pf.push_back(conv_dispatch(pqkv, r, 1));
                pf.push_back(deltanet_dispatch(pqkv, pa, pb, pz, pcore, r, 1));
                mm(pcore, r.out, px, 1, true);  // x += out_proj(core)
            } else {
                mm(pxn, r.q, pq, 0, false);  // q, k, v (and the gate) only read xn
                if (r.mixer == Mixer::GatedAttention)
                    mm(pxn, r.qg, pg, 0, false);
                mm(pxn, r.k, pk, 0, false);
                mm(pxn, r.v, pv, 0, true);
                Dispatch z;
                z.kernel = &p_rope;
                z.params.u[0] = HD, z.params.u[1] = NH, z.params.u[2] = NKV, z.params.u[3] = r.q_norm;
                z.params.u[4] = r.k_norm, z.params.u[5] = hp.rot_dim == hp.head_dim ? 0 : uint32_t(hp.rot_dim);
                z.params.f[0] = eps;
                z.storage = {{pq}, {pk}, {pv}, {b_norms}, {r.rope ? b_rope : b_rope0}, {kc[l]}, {vc[l]}};
                z.groups = T * (NH + NKV);
                pf.push_back(z);
                Dispatch a;
                a.kernel = r.window ? p_attn_win : &p_attn;
                a.params.u[5] = r.window;
                a.params.u[0] = HD, a.params.u[1] = NH, a.params.u[2] = NKV, a.params.f[0] = M.attn_scale;
                a.storage = {{pq}, {kc[l]}, {vc[l]}, {patt}};
                a.groups = NH * ((T + bq - 1) / bq);
                pf.push_back(a);
                if (r.mixer == Mixer::GatedAttention)
                    pf.push_back(gate_dispatch(patt, pg, T, 1));  // att *= sigmoid(gate)
                pf_residual(patt, r.o, r.post, r.post_attn);  // x += o_proj(att)
            }
            norm(px, r.ffn_norm, pxn);
            mm(pxn, r.gate, ph, 0, true);
            mm(pxn, r.up, ph, 2, true);   // h = swish(gate) * up
            pf_residual(ph, r.down, r.post, r.post_ffn);  // x += down_proj(h)
        }
        if (vkrt::dump_program_wanted())
            vkrt::dump_program(d, "prefill_chunk", pf);
        m_pf_chunk = std::make_unique<vkrt::Program>(d, m_step, pf, nullptr);

        // logits for one chunk row (Step.row): the final norm of that row, then the decode step's lm_head dispatches
        // rebound to read it
        std::vector<Dispatch> lg;
        Dispatch z;
        z.kernel = &p_norm;
        z.params.u[0] = H, z.params.u[1] = final_norm_off, z.params.u[2] = 1, z.params.f[0] = eps;
        z.storage = {{px}, {b_norms}, {pxl}};
        lg.push_back(z);
        for (size_t i = lm_begin; i < lm_end; ++i) {
            lg.push_back(ds[i]);
            if (lg.back().storage[0].buf == xn)  // not the softcap: it rewrites the logits in place
                lg.back().storage[0] = {pxl};
        }
        m_pf_logits = std::make_unique<vkrt::Program>(d, m_step, lg, &m_logits);
        m_chunk = T;
    }

    VkDeviceSize other = 0;
    for (const Buffer& b : m_buffers)
        other += b.size;
    other -= weight_bytes + 2 * kv_bytes * n_attn + rec_bytes;
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::ostringstream s;
    s << "on " << d.description() << "; n_ctx=" << n_ctx << "; weights " << mib(weight_bytes) << " in "
      << slabs.size() << " buffers (embedding/lm_head in " << embed_parts.size() << " parts), KV cache f16 "
      << mib(2 * kv_bytes * n_attn) << (M.hybrid ? ", recurrent states f32 " + mib(rec_bytes) : std::string())
      << ", other " << mib(other) << ", logits " << mib(m_logits.size)
      << "; decode step = 1 command buffer, " << m_full->n_dispatches() << " dispatches, " << m_full->n_barriers()
      << " barriers (prefill variant " << m_prefill->n_dispatches() << "; below position " << kSplitFrom
      << " single-pass attention: " << m_full1->n_dispatches() << " dispatches); ";
    if (m_chunk)
        s << "batched prefill: " << m_chunk << " tokens per run (while " << m_min_batched << " remain, from position "
          << m_min_batched_pos << "), " << m_pf_chunk->n_dispatches() << " dispatches, " << m_pf_chunk->n_barriers()
          << " barriers; ";
    else
        s << (chunk_disabled() ? "no batched prefill (OV_VULKAN_CHUNK=0); " : "no batched prefill (head_dim % 8 != 0); ");
    s << (m_la_depth ? "greedy look-ahead on (" + std::to_string(m_la_depth) + " steps per batch); "
                    : look_ahead_wanted() ? "greedy look-ahead off (recurrent states); "
                                          : "greedy look-ahead off (OV_VULKAN_LOOKAHEAD=0); ");
    s << "upload+record " << secs << " s";
    m_summary = s.str();
}

Engine::~Engine() {
    release();
}

// Programs and buffers first, then the device (also after a failed build: destroy_buffer skips unset buffers).
void Engine::release() {
    m_la_q.clear();
    m_la_landed = 0;
    m_la = LookAhead::Off;
    for (LaSlot& s : m_la_slots) {
        s.full.reset();
        s.full1.reset();
    }
    m_full.reset();
    m_prefill.reset();
    m_full1.reset();
    m_prefill1.reset();
    m_pf_chunk.reset();
    m_pf_logits.reset();
    if (m_dev) {
        m_dev->destroy_buffer(m_ids);
        for (auto& b : m_buffers)
            m_dev->destroy_buffer(b);
        m_buffers.clear();
        m_dev->destroy_buffer(m_step);
        for (LaSlot& s : m_la_slots)
            m_dev->destroy_buffer(s.step);
        m_dev->destroy_buffer(m_logits);
    }
    m_la_slots.clear();
    m_recs.clear();
    m_state_at.clear();
    m_dev.reset();
}

void Engine::step(int32_t token, uint32_t pos, float* logits) {
    if (token < 0 || token >= m_tokens)
        throw std::runtime_error("VULKAN: token id " + std::to_string(token) + " out of range [0, " +
                                 std::to_string(m_tokens) + ")");
    if (pos >= m_n_ctx)
        throw std::runtime_error("VULKAN: position " + std::to_string(pos) + " >= n_ctx " + std::to_string(m_n_ctx) +
                                 " (set property VULKAN_N_CTX)");
    const bool split = pos >= kSplitFrom;
    run(logits ? *(split ? m_full : m_full1) : *(split ? m_prefill : m_prefill1), vkrt::Step{uint32_t(token), pos, 0, 0},
        logits);
    ++timing.tokens;
}

// One submit of `prog` with `st` in the Step buffer; with `logits`, the logits are copied out after the wait.
void Engine::run(vkrt::Program& prog, const vkrt::Step& st, float* logits) {
    if (m_la == LookAhead::InFlight)  // the guess's fence and logits are still pending: la_resolve() comes first
        throw std::logic_error("VULKAN: a look-ahead step is in flight");
    auto t = Clock::now();
    std::memcpy(m_step.map, &st, sizeof st);  // host-coherent: visible to the submit below
    timing.write_us += us_since(t);
    t = Clock::now();
    prog.submit();
    timing.submit_us += us_since(t);
    t = Clock::now();
    prog.wait();
    timing.wait_us += us_since(t);
    if (logits)
        copy_logits(logits);
    ++timing.submits;
}

void Engine::copy_logits(float* logits) {
    const auto t = Clock::now();
    if (!m_logits.coherent) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = m_logits.mem;
        r.size = VK_WHOLE_SIZE;
        if (vkInvalidateMappedMemoryRanges(m_dev->dev(), 1, &r) != VK_SUCCESS)
            throw std::runtime_error("VULKAN: vkInvalidateMappedMemoryRanges (logits) failed");
    }
    std::memcpy(logits, m_logits.map, size_t(m_hp.vocab) * 4);
    timing.read_us += us_since(t);
}

// ---- greedy look-ahead (engine.hpp)

// the argmax token a region of m_logits holds (after the wait that brought it back)
int32_t Engine::region_token(uint32_t region) const {
    uint32_t t = 0;
    std::memcpy(&t, static_cast<const uint8_t*>(m_logits.map) + VkDeviceSize(region) * m_la_stride + m_la_slot, 4);
    return t < uint32_t(m_tokens) ? int32_t(t) : -1;
}

int32_t Engine::greedy_token() {
    if (!m_logits.coherent) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = m_logits.mem;
        r.size = VK_WHOLE_SIZE;
        if (vkInvalidateMappedMemoryRanges(m_dev->dev(), 1, &r) != VK_SUCCESS)
            throw std::runtime_error("VULKAN: vkInvalidateMappedMemoryRanges (logits) failed");
    }
    return region_token(0);
}

// A batch of min(N, n_ctx - first) guesses at first, first + 1, ..., chained on the GPU through the argmax buffer, in
// the bank the last batch did not use (its slots may still hold logits not yet returned). Each guess is queued as soon
// as it is submitted, so a throw part-way leaves only submitted guesses pending (la_drop() waits for them).
void Engine::la_submit(uint32_t first) {
    if (first >= m_n_ctx)
        return;
    const uint32_t k = uint32_t(std::min<uint64_t>(m_la_depth, uint64_t(m_n_ctx) - first));
    m_la_bank ^= 1u;
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t slot = m_la_bank * m_la_depth + i, pos = first + i;
        LaSlot& s = m_la_slots[slot];
        auto t = Clock::now();
        const vkrt::Step st{0, pos, 0, 0};
        std::memcpy(s.step.map, &st, sizeof st);  // host-coherent; this slot's last guess was waited for
        timing.write_us += us_since(t);
        t = Clock::now();
        vkrt::Program* prog = pos >= kSplitFrom ? s.full.get() : s.full1.get();
        prog->submit();
        timing.submit_us += us_since(t);
        ++timing.submits;
        m_la_q.push_back({pos, slot, prog});
        m_la = LookAhead::InFlight;
    }
}

// Waits for every guess still on the GPU, in submit order. On kwvk the first wait reads back all of them (the readback
// is answered after all submitted work); the later waits find their replies already there. A failed wait still waits
// for the rest (no fence may be reused while pending) and throws every guess away, so nothing is left pending.
void Engine::la_land() {
    const auto t = Clock::now();
    try {
        for (; m_la_landed < m_la_q.size(); ++m_la_landed)
            m_la_q[m_la_landed].prog->wait();
        if (!m_logits.coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            r.memory = m_logits.mem;
            r.size = VK_WHOLE_SIZE;
            if (vkInvalidateMappedMemoryRanges(m_dev->dev(), 1, &r) != VK_SUCCESS)
                throw std::runtime_error("VULKAN: vkInvalidateMappedMemoryRanges (logits) failed");
        }
    } catch (...) {
        for (size_t i = m_la_landed + 1; i < m_la_q.size(); ++i)
            try {
                m_la_q[i].prog->wait();
            } catch (...) {
            }
        m_la_q.clear();
        m_la_landed = 0;
        m_la = LookAhead::Ready;
        throw;
    }
    timing.wait_us += us_since(t);
}

void Engine::la_drop() {
    la_land();
    m_la_q.clear();
    m_la_landed = 0;
    m_la = LookAhead::Ready;
}

void Engine::la_after(uint32_t pos) {
    if (m_la != LookAhead::Ready || m_la_last_hit || uint64_t(pos) + 1 >= m_n_ctx)
        return;  // off, paused, guesses pending, after a hit (its batch chain goes on) or the last slot of the context
    const int32_t tok = greedy_token();
    if (tok < 0)
        return;  // no embedding row for it (GenAI cannot send it back either)
    m_la_token = tok;
    la_submit(pos + 1);
}

bool Engine::la_resolve(bool prompt, int64_t n, int32_t token, uint32_t pos, float* logits) {
    m_la_last_hit = false;
    if (m_la == LookAhead::Off)
        return false;
    if (prompt) {  // a new prompt or a state reset: drop the guesses, end a pause
        if (!m_la_q.empty()) {
            la_drop();
            ++timing.la_drops;
        }
        m_la = LookAhead::Ready;
        m_la_misses = 0;
        return false;
    }
    if (m_la_q.empty())
        return false;  // Ready or Paused
    const Guess g = m_la_q.front();
    if (!(n == 1 && logits && pos == g.pos && token == m_la_token && token >= 0)) {
        // a miss: a different token or position (GenAI sampled another token, or rewound); every pending guess goes
        la_drop();
        ++timing.la_misses;
        if (++m_la_misses >= 2)
            m_la = LookAhead::Paused;
        return false;
    }
    if (m_la_landed == 0) {
        // the first guess of a batch: wait for the whole batch (one readback), then queue the next one right away,
        // chained from the batch's last argmax, so the GPU works while GenAI samples the next N tokens
        const auto t = Clock::now();
        la_land();
        timing.la_wait_us += us_since(t);
        la_submit(m_la_q.back().pos + 1);
    }
    // its logits and argmax are on the host (its region is in the bank no batch on the GPU writes)
    const auto t = Clock::now();
    const uint32_t region = g.slot + 1;
    std::memcpy(logits, static_cast<const uint8_t*>(m_logits.map) + VkDeviceSize(region) * m_la_stride,
                size_t(m_hp.vocab) * 4);
    timing.read_us += us_since(t);
    m_la_token = region_token(region);  // the next guess was computed for this token
    m_la_q.pop_front();
    --m_la_landed;
    if (m_la_q.empty())
        m_la = LookAhead::Ready;
    ++timing.tokens;
    ++timing.la_hits;
    m_la_misses = 0;
    m_la_last_hit = true;
    return true;
}

void Engine::prefill(const int32_t* tokens, uint32_t count, uint32_t p0) {
    if (!m_chunk || count == 0 || count > m_chunk)
        throw std::runtime_error("VULKAN: prefill of " + std::to_string(count) + " tokens (chunk size " +
                                 std::to_string(m_chunk) + ")");
    if (uint64_t(p0) + count > m_n_ctx)
        throw std::runtime_error("VULKAN: positions " + std::to_string(p0) + ".." + std::to_string(p0 + count - 1) +
                                 " exceed n_ctx " + std::to_string(m_n_ctx) + " (set property VULKAN_N_CTX)");
    const auto t = Clock::now();
    auto* ids = static_cast<uint32_t*>(m_ids.map);  // host-coherent, like the Step buffer
    for (uint32_t i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= m_tokens)  // the embedding's rows, as step()
            throw std::runtime_error("VULKAN: token id " + std::to_string(tokens[i]) + " out of range [0, " +
                                     std::to_string(m_tokens) + ")");
        ids[i] = uint32_t(tokens[i]);
    }
    timing.write_us += us_since(t);
    run(*m_pf_chunk, vkrt::Step{0, p0, count, 0}, nullptr);
    timing.tokens += count;
    ++timing.chunks;
}

void Engine::reset_recurrent() {
    for (const vkrt::Buffer* b : m_recs)
        m_dev->fill_zero(*b);
}

const Engine::StateAt& Engine::state_at(const StateVar& sv) const {
    auto it = m_state_at.find({sv.layer, int(sv.kind), sv.sub});
    if (it == m_state_at.end())
        throw std::runtime_error("VULKAN: no recurrent or conv state for " + sv.id);
    return it->second;
}

size_t Engine::state_floats(const StateVar& sv) const {
    return state_at(sv).floats;
}

static void check_state_bytes(const StateVar& sv, size_t have, size_t want) {
    if (have != want)
        throw std::runtime_error("VULKAN: state " + sv.id + " is " + std::to_string(want) + " bytes, the buffer " +
                                 std::to_string(have));
}

void Engine::read_state(const StateVar& sv, float* dst, size_t bytes) {
    const StateAt& at = state_at(sv);
    check_state_bytes(sv, bytes, at.floats * 4);
    m_dev->download(*at.buf, at.off, dst, at.floats * 4);
}

void Engine::write_state(const StateVar& sv, const float* src, size_t bytes) {
    const StateAt& at = state_at(sv);
    check_state_bytes(sv, bytes, at.floats * 4);
    m_dev->upload(*at.buf, at.off, src, at.floats * 4);
}

void Engine::prefill_logits(uint32_t row, float* logits) {
    if (!m_chunk || row >= m_chunk)
        throw std::runtime_error("VULKAN: prefill logits row " + std::to_string(row) + " (chunk size " +
                                 std::to_string(m_chunk) + ")");
    run(*m_pf_logits, vkrt::Step{0, 0, 0, row}, logits);
}


}  // namespace ovvk
