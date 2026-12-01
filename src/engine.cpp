#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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

uint32_t append(std::vector<float>& dst, const std::vector<float>& src) {
    const uint32_t off = uint32_t(dst.size());
    dst.insert(dst.end(), src.begin(), src.end());
    return off;
}

std::string mib(VkDeviceSize b) {
    std::ostringstream s;
    s.precision(1);
    s << std::fixed << double(b) / double(1 << 20) << " MiB";
    return s.str();
}

}  // namespace

Engine::Engine(const Lowered& M, uint32_t n_ctx) : m_hp(M.hp), m_n_ctx(n_ctx) {
    // A throw part-way leaves buffers and programs that must go before the device does (no destructor runs).
    try {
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
    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    auto make = [&](const std::string& name, VkDeviceSize size) -> const Buffer* {
        m_buffers.push_back(d.create_buffer(name, size, Device::Mem::DeviceLocal, storage));
        return &m_buffers.back();
    };

    // ---- int8 weights: each tensor (or row part of a large one) is an item packed into <= 128 MiB slab buffers,
    // bound by range; scales and norm weights go into two f32 buffers addressed by offsets in the Params.
    struct Item {
        const int8_t* p;
        VkDeviceSize bytes;
        size_t slab = 0;
        VkDeviceSize off = 0;
    };
    struct Lin {
        size_t item;
        uint32_t scale_off, rows, cols;
        uint32_t group;  // 0: int8 per-row; else int4 group size
    };
    struct Part {
        size_t item;
        uint32_t row_begin, rows;
    };
    std::vector<Item> items;
    std::vector<float> scales, norms;
    auto add_lin = [&](const Linear& l) -> Lin {
        const VkDeviceSize bytes = l.bytes();  // int4 stays packed two per byte
        if (bytes > max_bind)
            throw std::runtime_error("VULKAN: " + l.module + " (" + mib(bytes) + ") exceeds one storage binding");
        items.push_back({l.w, bytes});
        return {items.size() - 1, append(scales, l.scale), l.rows, l.cols, l.group};
    };
    // a table too large for one binding (embedding / lm_head: 148 MiB for Qwen3-0.6B) is split into row parts
    auto add_parts = [&](const Linear& l, uint32_t& scale_off) {
        std::vector<Part> parts;
        const uint32_t max_rows = uint32_t(max_bind / l.cols);  // l.cols > 0: checked when lowering
        if (max_rows == 0)
            throw std::runtime_error("VULKAN: " + l.module + ": one row (" + std::to_string(l.cols) +
                                     " bytes) exceeds one storage binding");
        const uint32_t n_parts = (l.rows + max_rows - 1) / max_rows;
        const uint32_t per = (l.rows + n_parts - 1) / n_parts;
        for (uint32_t b = 0; b < l.rows; b += per) {
            const uint32_t n = std::min(per, l.rows - b);
            items.push_back({l.w + size_t(b) * l.cols, VkDeviceSize(n) * l.cols});
            parts.push_back({items.size() - 1, b, n});
        }
        scale_off = append(scales, l.scale);
        return parts;
    };
    uint32_t embed_soff = 0, lm_soff = 0;
    const std::vector<Part> embed_parts = add_parts(M.embed, embed_soff);
    std::vector<Part> lm_parts = embed_parts;
    lm_soff = embed_soff;
    if (!M.tied)
        lm_parts = add_parts(M.lm_head, lm_soff);
    struct LayerRefs {
        Lin q, k, v, o, gate, up, down;
        uint32_t attn_norm, ffn_norm, q_norm, k_norm;
    };
    std::vector<LayerRefs> lrefs;
    for (const Layer& l : M.layers)
        lrefs.push_back({add_lin(l.q), add_lin(l.k), add_lin(l.v), add_lin(l.o), add_lin(l.gate), add_lin(l.up),
                         add_lin(l.down), append(norms, l.attn_norm), append(norms, l.ffn_norm),
                         append(norms, l.q_norm), append(norms, l.k_norm)});
    const uint32_t final_norm_off = append(norms, M.final_norm);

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
    // ---- sizes, checked before anything large is allocated or uploaded
    const uint32_t H = uint32_t(hp.hidden), HD = uint32_t(hp.head_dim), NH = uint32_t(hp.n_head),
                   NKV = uint32_t(hp.n_kv), F = uint32_t(hp.ffn);
    const uint32_t half = uint32_t(hp.head_dim / 2);
    const VkDeviceSize kv_bytes = VkDeviceSize(n_ctx) * NKV * HD * 2;  // per layer, K or V, f16 [n_ctx][n_kv][hd]
    if (kv_bytes > max_bind)
        throw std::runtime_error("VULKAN: KV cache of one layer (" + mib(kv_bytes) +
                                 ") exceeds one storage binding (" + mib(max_bind) + "); lower VULKAN_N_CTX");
    if (VkDeviceSize(scales.size()) * 4 > max_bind || VkDeviceSize(norms.size()) * 4 > max_bind)
        throw std::runtime_error("VULKAN: the weight scales (" + mib(VkDeviceSize(scales.size()) * 4) +
                                 ") or norm weights exceed one storage binding (" + mib(max_bind) + ")");
    const vkrt::AttnPlan ap = vkrt::attn_plan(HD, NH, NKV, n_ctx);
    VkDeviceSize need = 2 * kv_bytes * VkDeviceSize(hp.layers) + VkDeviceSize(scales.size() + norms.size()) * 4 +
                        VkDeviceSize(n_ctx) * half * 8 + ap.part_floats * 4;
    for (VkDeviceSize b : slab_size)
        need += b;
    const VkDeviceSize have = d.device_memory_bytes();
    if (need > have)
        throw std::runtime_error("VULKAN: the model needs " + mib(need) + " of device memory (KV cache " +
                                 mib(2 * kv_bytes * VkDeviceSize(hp.layers)) + " at n_ctx " + std::to_string(n_ctx) +
                                 "), the device's largest memory heap has " + mib(have) + "; lower VULKAN_N_CTX");

    std::vector<const Buffer*> slabs;
    VkDeviceSize weight_bytes = 0;
    for (size_t i = 0; i < slab_size.size(); ++i) {
        slabs.push_back(make("weights" + std::to_string(i), slab_size[i]));
        weight_bytes += slab_size[i];
    }
    for (const Item& it : items)
        d.upload(*slabs[it.slab], it.off, it.p, it.bytes);
    auto W = [&](size_t item) { return Range{slabs[items[item].slab], items[item].off, items[item].bytes}; };

    const Buffer* b_scales = make("scales", scales.size() * 4);
    d.upload(*b_scales, 0, scales.data(), scales.size() * 4);
    const Buffer* b_norms = make("norms", norms.size() * 4);
    d.upload(*b_norms, 0, norms.data(), norms.size() * 4);

    // RoPE table [n_ctx][head_dim/2] (cos, sin): the angle is the f32 product the graph computes
    // (position * inv_freq), its cos/sin evaluated in double, so large positions stay exact.
    std::vector<float> rope(size_t(n_ctx) * half * 2);
    for (uint32_t p = 0; p < n_ctx; ++p)
        for (uint32_t i = 0; i < half; ++i) {
            const float a = float(p) * M.inv_freq[i];
            rope[(size_t(p) * half + i) * 2] = float(std::cos(double(a)));
            rope[(size_t(p) * half + i) * 2 + 1] = float(std::sin(double(a)));
        }
    const Buffer* b_rope = make("rope", rope.size() * 4);
    d.upload(*b_rope, 0, rope.data(), rope.size() * 4);

    // activations (device-local, written by kernels, never read by the host)
    const Buffer* x = make("x", H * 4);
    const Buffer* xn = make("xn", H * 4);
    const Buffer* q = make("q", NH * HD * 4);
    const Buffer* k = make("k", NKV * HD * 4);
    const Buffer* v = make("v", NKV * HD * 4);
    const Buffer* att = make("att", NH * HD * 4);
    const Buffer* h = make("h", F * 4);

    // KV cache: per layer, f16, [n_ctx][n_kv][head_dim] (sizes checked above)
    std::vector<const Buffer*> kc, vc;
    for (int64_t l = 0; l < hp.layers; ++l) {
        kc.push_back(make("k_cache" + std::to_string(l), kv_bytes));
        vc.push_back(make("v_cache" + std::to_string(l), kv_bytes));
        d.fill_zero(*kc.back());
        d.fill_zero(*vc.back());
    }

    m_step = d.create_buffer("step", sizeof(vkrt::Step), Device::Mem::HostUpload, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    m_logits = d.create_buffer("logits", VkDeviceSize(hp.vocab) * 4, Device::Mem::HostReadback, storage);

    // ---- the decode step as one list of dispatches
    const vkrt::Kernel& k_embed = d.kernel("embed");
    const vkrt::Kernel& k_norm = d.kernel("rmsnorm");
    const vkrt::Kernel& k_mv = d.kernel("matvec");
    const vkrt::Kernel& k_gu = d.kernel("gateup");
    const vkrt::Kernel& k_rope = d.kernel("qkrope");
    const vkrt::Kernel& k_attn = d.kernel("attn_split");
    const vkrt::Kernel& k_merge = d.kernel("attn_merge");
    // attention partials, reused by every layer (the merge reads them before the next layer's split writes them)
    const Buffer* part = make("attn_part", ap.part_floats * 4);
    bool any_int4 = false;
    for (const Layer& l : M.layers)
        for (const Linear* x : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down})
            any_int4 |= x->group != 0;
    // int4 kernels are created only for models that have int4 weights (int8 models build exactly what they did)
    const vkrt::Kernel* k_mv4 = any_int4 ? &d.kernel("matvec_q4") : nullptr;
    const vkrt::Kernel* k_gu_mix = any_int4 ? &d.kernel("gateup_mix") : nullptr;
    const float eps = float(hp.rms_eps);
    std::vector<Dispatch> ds;
    auto rmsnorm = [&](const Buffer* in, uint32_t w_off, const Buffer* out) {
        Dispatch z;
        z.kernel = &k_norm;
        z.params.u[0] = H, z.params.u[1] = w_off, z.params.f[0] = eps;
        z.storage = {{in}, {b_norms}, {out}};
        ds.push_back(z);
    };
    auto matvec = [&](const Buffer* in, Range w, uint32_t scale_off, uint32_t rows, uint32_t cols, const Buffer* out,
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
    auto linear = [&](const Buffer* in, const Lin& l, const Buffer* out, uint32_t add, bool barrier) {
        matvec(in, W(l.item), l.scale_off, l.rows, l.cols, out, 0, add, barrier);
        if (l.group) {  // same bindings and params, plus the group size, on the int4 kernel
            ds.back().kernel = k_mv4;
            ds.back().params.u[5] = l.group;
        }
    };

    for (size_t i = 0; i < embed_parts.size(); ++i) {
        Dispatch z;
        z.kernel = &k_embed;
        z.params.u[0] = embed_parts[i].row_begin, z.params.u[1] = embed_parts[i].rows, z.params.u[2] = H;
        z.params.u[3] = embed_soff;
        z.storage = {W(embed_parts[i].item), {b_scales}, {x}};
        z.barrier_after = i + 1 == embed_parts.size();  // parts write disjoint cases (only one holds the token)
        ds.push_back(z);
    }
    for (size_t l = 0; l < lrefs.size(); ++l) {
        const LayerRefs& r = lrefs[l];
        rmsnorm(x, r.attn_norm, xn);
        linear(xn, r.q, q, 0, false);  // q, k, v only read xn: no barriers between them
        linear(xn, r.k, k, 0, false);
        linear(xn, r.v, v, 0, true);
        Dispatch z;
        z.kernel = &k_rope;
        z.params.u[0] = HD, z.params.u[1] = NH, z.params.u[2] = NKV, z.params.u[3] = r.q_norm, z.params.u[4] = r.k_norm;
        z.params.f[0] = eps;
        z.storage = {{q}, {k}, {v}, {b_norms}, {b_rope}, {kc[l]}, {vc[l]}};
        z.groups = NH + NKV;
        ds.push_back(z);
        Dispatch a;
        a.kernel = &k_attn;
        a.params.u[0] = HD, a.params.u[1] = NH, a.params.u[2] = NKV, a.params.u[3] = ap.splits;
        a.params.u[4] = ap.heads_per_group, a.params.f[0] = M.attn_scale;
        a.storage = {{q}, {kc[l]}, {vc[l]}, {part}};
        a.groups = ap.split_workgroups;
        ds.push_back(a);
        Dispatch mg;
        mg.kernel = &k_merge;
        mg.params = a.params;
        mg.storage = {{part}, {att}};
        mg.groups = NH;
        ds.push_back(mg);
        linear(att, r.o, x, 1, true);  // x += o_proj(att): the residual add is fused
        rmsnorm(x, r.ffn_norm, xn);
        Dispatch g;
        g.kernel = &k_gu;
        g.params.u[0] = H, g.params.u[1] = F, g.params.u[2] = r.gate.scale_off, g.params.u[3] = r.up.scale_off;
        if (r.gate.group || r.up.group) {  // int4 in either: the mixed-format kernel
            g.kernel = k_gu_mix;
            g.params.u[4] = r.gate.group, g.params.u[5] = r.up.group;
        }
        g.storage = {{xn}, W(r.gate.item), W(r.up.item), {b_scales}, {h}};
        g.groups = (F + 7) / 8;
        ds.push_back(g);
        linear(h, r.down, x, 1, true);  // x += down_proj(swiglu)
    }
    const size_t n_prefill = ds.size();
    rmsnorm(x, final_norm_off, xn);
    for (size_t i = 0; i < lm_parts.size(); ++i)
        matvec(xn, W(lm_parts[i].item), lm_soff + lm_parts[i].row_begin, lm_parts[i].rows, H, &m_logits,
               lm_parts[i].row_begin, 0, i + 1 == lm_parts.size());

    // ---- record once
    m_full = std::make_unique<vkrt::Program>(d, m_step, ds, &m_logits);
    std::vector<Dispatch> pre(ds.begin(), ds.begin() + n_prefill);
    m_prefill = std::make_unique<vkrt::Program>(d, m_step, pre, nullptr);

    VkDeviceSize other = 0;
    for (const Buffer& b : m_buffers)
        other += b.size;
    other -= weight_bytes + 2 * kv_bytes * hp.layers;
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::ostringstream s;
    s << "on " << d.description() << "; n_ctx=" << n_ctx << "; weights " << mib(weight_bytes) << " in "
      << slabs.size() << " buffers (embedding/lm_head in " << embed_parts.size() << " parts), KV cache f16 "
      << mib(2 * kv_bytes * hp.layers) << ", other " << mib(other) << ", logits " << mib(m_logits.size)
      << "; decode step = 1 command buffer, " << m_full->n_dispatches() << " dispatches, " << m_full->n_barriers()
      << " barriers (prefill variant " << m_prefill->n_dispatches() << "); upload+record " << secs << " s";
    m_summary = s.str();
}

Engine::~Engine() {
    release();
}

// Programs and buffers first, then the device (also after a failed build: destroy_buffer skips unset buffers).
void Engine::release() {
    m_full.reset();
    m_prefill.reset();
    if (m_dev) {
        for (auto& b : m_buffers)
            m_dev->destroy_buffer(b);
        m_buffers.clear();
        m_dev->destroy_buffer(m_step);
        m_dev->destroy_buffer(m_logits);
    }
    m_dev.reset();
}

void Engine::step(int32_t token, uint32_t pos, float* logits) {
    if (token < 0 || token >= m_hp.vocab)
        throw std::runtime_error("VULKAN: token id " + std::to_string(token) + " out of range [0, " +
                                 std::to_string(m_hp.vocab) + ")");
    if (pos >= m_n_ctx)
        throw std::runtime_error("VULKAN: position " + std::to_string(pos) + " >= n_ctx " + std::to_string(m_n_ctx) +
                                 " (set property VULKAN_N_CTX)");
    vkrt::Program& prog = logits ? *m_full : *m_prefill;
    auto t = Clock::now();
    const vkrt::Step st{uint32_t(token), pos, 0, 0};
    std::memcpy(m_step.map, &st, sizeof st);  // host-coherent: visible to the submit below
    timing.write_us += us_since(t);
    t = Clock::now();
    prog.submit();
    timing.submit_us += us_since(t);
    t = Clock::now();
    prog.wait();
    timing.wait_us += us_since(t);
    if (logits) {
        t = Clock::now();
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
    ++timing.tokens;
    ++timing.submits;
}

}  // namespace ovvk
