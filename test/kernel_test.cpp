// Kernel unit check: every Vulkan kernel against a CPU reference (double accumulation) on small random tensors.
//   kernel_test            prints one line per check and "KERNELS PASS" / "KERNELS FAIL"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

#include "f16.hpp"
#include "vkrt.hpp"

using namespace vkrt;

namespace {

std::mt19937 rng(1234);
int failures = 0;

std::vector<float> randf(size_t n, float lo = -1.f, float hi = 1.f) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v)
        x = d(rng);
    return v;
}

std::vector<int8_t> randi8(size_t n) {
    std::uniform_int_distribution<int> d(-127, 127);
    std::vector<int8_t> v(n);
    for (auto& x : v)
        x = int8_t(d(rng));
    return v;
}

void report(const char* name, const std::vector<float>& got, const std::vector<double>& want, double tol_rel) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(double(got[i]) - want[i]));
        max_ref = std::max(max_ref, std::fabs(want[i]));
    }
    const bool ok = max_abs <= tol_rel * std::max(1.0, max_ref) && std::isfinite(max_abs);
    std::printf("%-28s n=%-7zu max|ref|=%-10.4g max abs err=%-10.3g %s\n", name, want.size(), max_ref, max_abs,
                ok ? "OK" : "FAIL");
    if (!ok)
        ++failures;
}

struct Ctx {
    Device dev;
    Buffer step;
    std::deque<Buffer> owned;  // deque: Buffer pointers stay valid as it grows
    Ctx() { step = dev.create_buffer("step", sizeof(Step), Device::Mem::HostUpload, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT); }
    ~Ctx() {
        for (auto& b : owned)
            dev.destroy_buffer(b);
        dev.destroy_buffer(step);
    }
    const Buffer* buf(const std::string& name, const void* data, size_t bytes) {
        owned.push_back(dev.create_buffer(name, bytes, Device::Mem::DeviceLocal, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
        if (data)
            dev.upload(owned.back(), 0, data, bytes);
        else
            dev.fill_zero(owned.back());
        return &owned.back();
    }
    template <class T>
    const Buffer* buf(const std::string& name, const std::vector<T>& v) {
        return buf(name, v.data(), v.size() * sizeof(T));
    }
    void run(const std::vector<Dispatch>& ds, uint32_t token, uint32_t pos) {
        Step s{token, pos, 0, 0};
        std::memcpy(step.map, &s, sizeof s);
        Program prog(dev, step, ds, nullptr);
        prog.submit();
        prog.wait();
    }
    template <class T>
    std::vector<T> get(const Buffer* b, size_t n, size_t off = 0) {
        std::vector<T> v(n);
        dev.download(*b, off * sizeof(T), v.data(), n * sizeof(T));
        return v;
    }
};

void test_matvec(Ctx& c, uint32_t in, uint32_t rows, uint32_t mode, const char* name) {
    auto w = randi8(size_t(rows) * in);
    auto sc = randf(rows + 7, 0.001f, 0.02f);  // scale_off 7 checks the offset
    auto x = randf(in);
    const uint32_t out_off = 3;
    auto y0 = randf(rows + out_off);
    const Buffer* bx = c.buf("x", x);
    const Buffer* bw = c.buf("w", w);
    const Buffer* bs = c.buf("s", sc);
    const Buffer* by = c.buf("y", y0);
    Dispatch d;
    d.kernel = &c.dev.kernel("matvec");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = out_off, d.params.u[3] = 7, d.params.u[4] = mode;
    d.storage = {{bx}, {bw}, {bs}, {by}};
    d.groups = (rows + 7) / 8;
    c.run({d}, 0, 0);
    auto got = c.get<float>(by, rows, out_off);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0;
        for (uint32_t k = 0; k < in; ++k)
            acc += double(w[size_t(r) * in + k]) * x[k];
        want[r] = (mode ? y0[out_off + r] : 0.0) + sc[7 + r] * acc;
    }
    report(name, got, want, 1e-5);
    auto before = c.get<float>(by, out_off);
    for (uint32_t i = 0; i < out_off; ++i)
        if (before[i] != y0[i]) {
            std::printf("  %s wrote outside its output range\n", name);
            ++failures;
            break;
        }
}

void test_gateup(Ctx& c, uint32_t in, uint32_t rows) {
    auto wg = randi8(size_t(rows) * in), wu = randi8(size_t(rows) * in);
    auto sc = randf(2 * rows, 0.001f, 0.01f);
    auto x = randf(in);
    const Buffer *bx = c.buf("x", x), *bg = c.buf("wg", wg), *bu = c.buf("wu", wu), *bs = c.buf("s", sc);
    const Buffer* bh = c.buf("h", nullptr, rows * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("gateup");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = 0, d.params.u[3] = rows;
    d.storage = {{bx}, {bg}, {bu}, {bs}, {bh}};
    d.groups = (rows + 7) / 8;
    c.run({d}, 0, 0);
    auto got = c.get<float>(bh, rows);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double g = 0, u = 0;
        for (uint32_t k = 0; k < in; ++k) {
            g += double(wg[size_t(r) * in + k]) * x[k];
            u += double(wu[size_t(r) * in + k]) * x[k];
        }
        g *= sc[r], u *= sc[rows + r];
        want[r] = g / (1.0 + std::exp(-g)) * u;
    }
    report("gateup+swiglu", got, want, 1e-5);
}

void test_rmsnorm(Ctx& c, uint32_t n) {
    auto x = randf(n, -3, 3);
    auto w = randf(n + 5, 0.5f, 1.5f);
    const float eps = 1e-6f;
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w), *by = c.buf("y", nullptr, n * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("rmsnorm");
    d.params.u[0] = n, d.params.u[1] = 5, d.params.f[0] = eps;
    d.storage = {{bx}, {bw}, {by}};
    c.run({d}, 0, 0);
    auto got = c.get<float>(by, n);
    double ss = 0;
    for (float v : x)
        ss += double(v) * v;
    const double r = 1.0 / std::sqrt(ss / n + eps);
    std::vector<double> want(n);
    for (uint32_t i = 0; i < n; ++i)
        want[i] = x[i] * r * w[5 + i];
    report("rmsnorm", got, want, 1e-5);
}

void test_embed(Ctx& c, uint32_t rows, uint32_t cols, uint32_t token) {
    auto w = randi8(size_t(rows) * cols);
    auto sc = randf(rows, 0.001f, 0.02f);
    const uint32_t split = rows / 2;
    const Buffer* wa = c.buf("wa", w.data(), size_t(split) * cols);
    const Buffer* wb = c.buf("wb", w.data() + size_t(split) * cols, size_t(rows - split) * cols);
    const Buffer *bs = c.buf("s", sc), *bx = c.buf("x", nullptr, cols * 4);
    std::vector<Dispatch> ds(2);
    for (int part = 0; part < 2; ++part) {
        ds[part].kernel = &c.dev.kernel("embed");
        ds[part].params.u[0] = part ? split : 0, ds[part].params.u[1] = part ? rows - split : split;
        ds[part].params.u[2] = cols, ds[part].params.u[3] = 0;
        ds[part].storage = {{part ? wb : wa}, {bs}, {bx}};
        ds[part].barrier_after = false;
    }
    c.run(ds, token, 0);
    auto got = c.get<float>(bx, cols);
    std::vector<double> want(cols);
    for (uint32_t i = 0; i < cols; ++i)
        want[i] = double(sc[token]) * w[size_t(token) * cols + i];
    report(("embed (token " + std::to_string(token) + ")").c_str(), got, want, 1e-6);
}

// RMSNorm per head + NeoX RoPE + K/V store into the f16 cache at slot pos
void test_qkrope(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t pos) {
    const uint32_t half = hd / 2;
    auto q = randf(nh * hd, -2, 2), k = randf(nkv * hd, -2, 2), v = randf(nkv * hd, -2, 2);
    auto nw = randf(2 * hd + 3, 0.5f, 1.5f);  // q norm at 3, k norm at 3+hd
    std::vector<float> rope(size_t(n_ctx) * half * 2);
    for (uint32_t p = 0; p < n_ctx; ++p)
        for (uint32_t i = 0; i < half; ++i) {
            const float inv = float(std::pow(1e6, -2.0 * i / hd));
            const float a = float(p) * inv;
            rope[(size_t(p) * half + i) * 2] = float(std::cos(double(a)));
            rope[(size_t(p) * half + i) * 2 + 1] = float(std::sin(double(a)));
        }
    const float eps = 1e-6f;
    const Buffer *bq = c.buf("q", q), *bk = c.buf("k", k), *bv = c.buf("v", v), *bn = c.buf("n", nw),
                 *br = c.buf("rope", rope);
    const Buffer* kc = c.buf("kc", nullptr, size_t(n_ctx) * nkv * hd * 2);
    const Buffer* vc = c.buf("vc", nullptr, size_t(n_ctx) * nkv * hd * 2);
    Dispatch d;
    d.kernel = &c.dev.kernel("qkrope");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = nkv, d.params.u[3] = 3, d.params.u[4] = 3 + hd;
    d.params.f[0] = eps;
    d.storage = {{bq}, {bk}, {bv}, {bn}, {br}, {kc}, {vc}};
    d.groups = nh + nkv;
    c.run({d}, 0, pos);

    auto norm_rope = [&](const float* x, const float* w, std::vector<double>& out) {
        double ss = 0;
        for (uint32_t i = 0; i < hd; ++i)
            ss += double(x[i]) * x[i];
        const double r = 1.0 / std::sqrt(ss / hd + eps);
        std::vector<double> s(hd);
        for (uint32_t i = 0; i < hd; ++i)
            s[i] = x[i] * r * w[i];
        for (uint32_t i = 0; i < half; ++i) {
            const double cs = rope[(size_t(pos) * half + i) * 2], sn = rope[(size_t(pos) * half + i) * 2 + 1];
            out.push_back(s[i] * cs - s[i + half] * sn);
        }
        for (uint32_t i = 0; i < half; ++i) {
            const double cs = rope[(size_t(pos) * half + i) * 2], sn = rope[(size_t(pos) * half + i) * 2 + 1];
            out.push_back(s[i + half] * cs + s[i] * sn);
        }
    };
    std::vector<double> wq, wk, wv;
    for (uint32_t h = 0; h < nh; ++h)
        norm_rope(&q[h * hd], &nw[3], wq);
    for (uint32_t h = 0; h < nkv; ++h)
        norm_rope(&k[h * hd], &nw[3 + hd], wk);
    for (float x : v)
        wv.push_back(x);
    report(("qk_norm+rope hd" + std::to_string(hd) + " (q)").c_str(), c.get<float>(bq, nh * hd), wq, 1e-5);
    // K/V are stored as f16: compare the cache slot (decoded) against the f32 reference with f16 tolerance
    auto kslot = c.get<uint16_t>(kc, nkv * hd, size_t(pos) * nkv * hd);
    auto vslot = c.get<uint16_t>(vc, nkv * hd, size_t(pos) * nkv * hd);
    std::vector<float> kf(nkv * hd), vf(nkv * hd);
    for (size_t i = 0; i < kf.size(); ++i)
        kf[i] = f16::to_f32(kslot[i]), vf[i] = f16::to_f32(vslot[i]);
    report(("qk_norm+rope hd" + std::to_string(hd) + " (K -> cache)").c_str(), kf, wk, 1e-3);
    report(("V -> cache hd" + std::to_string(hd)).c_str(), vf, wv, 1e-3);
    // other slots untouched
    auto other = c.get<uint16_t>(kc, nkv * hd, 0);
    for (auto x : other)
        if (pos != 0 && x != 0) {
            std::printf("  qkrope wrote outside slot %u\n", pos);
            ++failures;
            break;
        }
}

// Split attention (attn_split + attn_merge) as the engine records it, at one position. `splits` > 0 overrides the
// plan's split count (to check the merge with 1 split and uneven tile-to-split assignments).
void test_attn(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t pos, uint32_t splits = 0) {
    auto q = randf(nh * hd, -1, 1);
    std::vector<uint16_t> kc(size_t(n_ctx) * nkv * hd), vc(kc.size());
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < kc.size(); ++i)
        kc[i] = f16::from_f32(nd(rng) * 2.f), vc[i] = f16::from_f32(nd(rng));
    const float scale = 1.f / std::sqrt(float(hd));
    const Buffer *bq = c.buf("q", q), *bk = c.buf("kc", kc), *bv = c.buf("vc", vc);
    const Buffer* bo = c.buf("o", nullptr, nh * hd * 4);
    AttnPlan ap = attn_plan(hd, nh, nkv, n_ctx);
    if (splits) {
        ap.splits = splits;
        ap.split_workgroups = nkv * ap.groups_per_kv * splits;
        ap.part_floats = uint64_t(nh) * splits * (hd + 2);
    }
    const Buffer* bp = c.buf("part", nullptr, ap.part_floats * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("attn_split");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = nkv, d.params.u[3] = ap.splits;
    d.params.u[4] = ap.heads_per_group, d.params.f[0] = scale;
    d.storage = {{bq}, {bk}, {bv}, {bp}};
    d.groups = ap.split_workgroups;
    Dispatch m;
    m.kernel = &c.dev.kernel("attn_merge");
    m.params = d.params;
    m.storage = {{bp}, {bo}};
    m.groups = nh;
    c.run({d, m}, 0, pos);
    std::vector<double> want;
    const uint32_t L = pos + 1;
    for (uint32_t h = 0; h < nh; ++h) {
        const uint32_t kvh = h / (nh / nkv);
        std::vector<double> s(L);
        double m = -1e300;
        for (uint32_t t = 0; t < L; ++t) {
            double acc = 0;
            for (uint32_t i = 0; i < hd; ++i)
                acc += double(q[h * hd + i]) * f16::to_f32(kc[(size_t(t) * nkv + kvh) * hd + i]);
            s[t] = acc * scale;
            m = std::max(m, s[t]);
        }
        double sum = 0;
        for (auto& x : s)
            sum += (x = std::exp(x - m));
        for (uint32_t i = 0; i < hd; ++i) {
            double acc = 0;
            for (uint32_t t = 0; t < L; ++t)
                acc += s[t] * f16::to_f32(vc[(size_t(t) * nkv + kvh) * hd + i]);
            want.push_back(acc / sum);
        }
    }
    const std::string name = "attention hd" + std::to_string(hd) + " " + std::to_string(nh) + "/" +
                             std::to_string(nkv) + " kv_len " + std::to_string(L) + " ns " + std::to_string(ap.splits);
    report(name.c_str(), c.get<float>(bo, nh * hd), want, 1e-5);
}

// A test weight in either format: group 0 = int8 per-row, else int4 grouped (packed two per byte, element 2b in
// the low nibble of byte b, as OpenVINO stores i4).
struct QWeight {
    uint32_t rows, cols, group;
    std::vector<int8_t> vals;    // unpacked values
    std::vector<uint8_t> bytes;  // as uploaded
    std::vector<float> scale;    // per row, or [rows][cols/group]
    double sc(uint32_t r, uint32_t c) const { return group ? scale[size_t(r) * (cols / group) + c / group] : scale[r]; }
};

QWeight make_weight(uint32_t rows, uint32_t cols, uint32_t group) {
    QWeight w{rows, cols, group, {}, {}, {}};
    if (!group) {
        w.vals = randi8(size_t(rows) * cols);
        w.bytes.assign(reinterpret_cast<uint8_t*>(w.vals.data()), reinterpret_cast<uint8_t*>(w.vals.data()) + w.vals.size());
        w.scale = randf(rows, 0.001f, 0.02f);
        return w;
    }
    std::uniform_int_distribution<int> d(-8, 7);
    w.vals.resize(size_t(rows) * cols);
    for (auto& v : w.vals)
        v = int8_t(d(rng));
    w.bytes.resize(w.vals.size() / 2);
    for (size_t b = 0; b < w.bytes.size(); ++b)
        w.bytes[b] = uint8_t((w.vals[2 * b] & 0xf) | ((w.vals[2 * b + 1] & 0xf) << 4));
    w.scale = randf(size_t(rows) * (cols / group), 0.005f, 0.05f);
    return w;
}

double ref_dot(const QWeight& w, uint32_t r, const std::vector<float>& x) {
    double acc = 0;
    for (uint32_t k = 0; k < w.cols; ++k)
        acc += w.sc(r, k) * double(w.vals[size_t(r) * w.cols + k]) * x[k];
    return acc;
}

void test_matvec_q4(Ctx& c, uint32_t in, uint32_t rows, uint32_t gs, uint32_t mode, const char* name) {
    QWeight w = make_weight(rows, in, gs);
    std::vector<float> sc(7, 0.f);  // scale_off 7 checks the offset
    sc.insert(sc.end(), w.scale.begin(), w.scale.end());
    auto x = randf(in);
    const uint32_t out_off = 3;
    auto y0 = randf(rows + out_off);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w.bytes), *bs = c.buf("s", sc), *by = c.buf("y", y0);
    Dispatch d;
    d.kernel = &c.dev.kernel("matvec_q4");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = out_off, d.params.u[3] = 7, d.params.u[4] = mode;
    d.params.u[5] = gs;
    d.storage = {{bx}, {bw}, {bs}, {by}};
    d.groups = (rows + 7) / 8;
    c.run({d}, 0, 0);
    auto got = c.get<float>(by, rows, out_off);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r)
        want[r] = (mode ? y0[out_off + r] : 0.0) + ref_dot(w, r, x);
    report(name, got, want, 1e-5);
    auto before = c.get<float>(by, out_off);
    for (uint32_t i = 0; i < out_off; ++i)
        if (before[i] != y0[i]) {
            std::printf("  %s wrote outside its output range\n", name);
            ++failures;
            break;
        }
}

void test_gateup_mix(Ctx& c, uint32_t in, uint32_t rows, uint32_t gs_g, uint32_t gs_u, const char* name) {
    QWeight wg = make_weight(rows, in, gs_g), wu = make_weight(rows, in, gs_u);
    std::vector<float> sc = wg.scale;
    const uint32_t soff_u = uint32_t(sc.size());
    sc.insert(sc.end(), wu.scale.begin(), wu.scale.end());
    auto x = randf(in);
    const Buffer *bx = c.buf("x", x), *bg = c.buf("wg", wg.bytes), *bu = c.buf("wu", wu.bytes), *bs = c.buf("s", sc);
    const Buffer* bh = c.buf("h", nullptr, rows * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("gateup_mix");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = 0, d.params.u[3] = soff_u;
    d.params.u[4] = gs_g, d.params.u[5] = gs_u;
    d.storage = {{bx}, {bg}, {bu}, {bs}, {bh}};
    d.groups = (rows + 7) / 8;
    c.run({d}, 0, 0);
    auto got = c.get<float>(bh, rows);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const double g = ref_dot(wg, r, x), u = ref_dot(wu, r, x);
        want[r] = g / (1.0 + std::exp(-g)) * u;
    }
    report(name, got, want, 1e-5);
}

}  // namespace

int main() {
    try {
        Ctx c;
        std::printf("device: %s\n", c.dev.description().c_str());
        test_matvec(c, 1024, 1000, 0, "matvec int8 1024->1000");
        test_matvec(c, 3072, 1024, 1, "matvec int8 3072->1024 +=");
        test_matvec(c, 16, 600000, 0, "matvec 16->600000 (2D grid)");
        test_gateup(c, 1024, 3072);
        test_rmsnorm(c, 1024);
        test_embed(c, 1000, 1024, 3);
        test_embed(c, 1000, 1024, 777);
        test_qkrope(c, 128, 16, 8, 64, 0);
        test_qkrope(c, 128, 16, 8, 64, 37);
        test_attn(c, 128, 16, 8, 1024, 0);
        test_attn(c, 128, 16, 8, 1024, 200);
        test_attn(c, 128, 16, 8, 1024, 700);
        // Qwen3-0.6B shape at n_ctx 4096: tile edges (32 keys), split edges (32 splits x 32 keys = 1024) and long
        // contexts up to the last slot
        for (uint32_t pos : {1u, 31u, 32u, 255u, 256u, 257u, 1000u, 1023u, 1024u, 2857u, 4095u})
            test_attn(c, 128, 16, 8, 4096, pos);
        test_attn(c, 128, 16, 8, 4096, 2857, 1);   // one split: the merge passes one partial through
        test_attn(c, 128, 16, 8, 4096, 2857, 7);   // tiles spread unevenly over the splits
        test_attn(c, 128, 40, 8, 1024, 900);      // 5 query heads per KV head: head groups of 4 and 1
        test_attn(c, 128, 8, 8, 1024, 900);       // no GQA
        test_attn(c, 128, 16, 8, 1000, 999);      // n_ctx not a multiple of the tile
        // the other head sizes the kernels support (256 % (head_dim / 2) == 0)
        test_qkrope(c, 64, 8, 4, 64, 21);
        test_qkrope(c, 256, 8, 2, 64, 33);
        test_attn(c, 64, 8, 4, 1024, 300);
        test_attn(c, 256, 8, 2, 1024, 300);
        for (uint32_t pos : {0u, 255u, 256u, 257u, 2857u, 4095u}) {
            test_attn(c, 64, 8, 4, 4096, pos);
            test_attn(c, 256, 8, 2, 4096, pos);
        }
        test_attn(c, 64, 32, 4, 2048, 1500);      // 8 query heads per KV head (head groups of 4)
        test_attn(c, 256, 16, 2, 2048, 1500);     // 8 query heads per KV head (head groups of 2)
        // int4 (symmetric, per group), as in the int4-sym-g64 export: q_proj 1024->2048, down 3072->1024 +=
        test_matvec_q4(c, 1024, 2048, 64, 0, "matvec int4 g64 1024->2048");
        test_matvec_q4(c, 3072, 1024, 64, 1, "matvec int4 g64 3072->1024 +=");
        test_matvec_q4(c, 1024, 1000, 128, 0, "matvec int4 g128 1024->1000");
        test_matvec_q4(c, 1024, 1000, 32, 1, "matvec int4 g32 1024->1000 +=");
        test_gateup_mix(c, 1024, 3072, 64, 64, "gateup_mix int4/int4");
        test_gateup_mix(c, 1024, 3072, 64, 0, "gateup_mix int4/int8");
        test_gateup_mix(c, 1024, 3072, 0, 64, "gateup_mix int8/int4");
        test_gateup_mix(c, 1024, 3072, 0, 0, "gateup_mix int8/int8");
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
    std::printf(failures ? "KERNELS FAIL (%d)\n" : "KERNELS PASS\n", failures);
    return failures ? 1 : 0;
}
