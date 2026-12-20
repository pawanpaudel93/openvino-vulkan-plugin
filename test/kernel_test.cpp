// Kernel unit check: every Vulkan kernel against a CPU reference (double accumulation) on small random tensors.
//   kernel_test            prints one line per check and "KERNELS PASS" / "KERNELS FAIL"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <stdexcept>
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
    void run(const std::vector<Dispatch>& ds, uint32_t token, uint32_t pos, uint32_t n = 0, uint32_t row = 0) {
        Step s{token, pos, n, row};
        std::memcpy(step.map, &s, sizeof s);
        Program prog(dev, step, ds, nullptr);
        prog.submit();
        prog.wait();
    }
    // frees the buffers created since owned.size() was `mark` (tests with large caches)
    void release_from(size_t mark) {
        while (owned.size() > mark) {
            dev.destroy_buffer(owned.back());
            owned.pop_back();
        }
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

void test_rmsnorm(Ctx& c, uint32_t n, bool add = false) {
    auto x = randf(n, -3, 3);
    auto w = randf(n + 5, 0.5f, 1.5f);
    const float eps = 1e-6f;
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w), *by = c.buf("y", nullptr, n * 4);
    std::vector<float> y0(n, 0.f);
    if (add)
        y0 = randf(n), by = c.buf("y", y0);
    Dispatch d;
    d.kernel = &c.dev.kernel(add ? "rmsnorm_add" : "rmsnorm");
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
        want[i] = y0[i] + x[i] * r * w[5 + i];
    report(add ? "rmsnorm_add" : "rmsnorm", got, want, 1e-5);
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

// The greedy look-ahead's embedding: embed.comp -DDEV_TOKEN reads the token from a device buffer (the argmax's), over
// two row parts as the engine binds them
void test_embed_dev(Ctx& c, uint32_t rows, uint32_t cols, uint32_t token) {
    auto w = randi8(size_t(rows) * cols);
    auto sc = randf(rows, 0.001f, 0.02f);
    const uint32_t split = rows / 2;
    const Buffer* wa = c.buf("wa", w.data(), size_t(split) * cols);
    const Buffer* wb = c.buf("wb", w.data() + size_t(split) * cols, size_t(rows - split) * cols);
    const Buffer *bs = c.buf("s", sc), *bx = c.buf("x", nullptr, cols * 4);
    const std::vector<uint32_t> tv = {token, 0, 0, 0};
    const Buffer* bt = c.buf("tok", tv);
    std::vector<Dispatch> ds(2);
    for (int part = 0; part < 2; ++part) {
        ds[part].kernel = &c.dev.kernel("embed_dev");
        ds[part].params.u[0] = part ? split : 0, ds[part].params.u[1] = part ? rows - split : split;
        ds[part].params.u[2] = cols, ds[part].params.u[3] = 0;
        ds[part].storage = {{part ? wb : wa}, {bs}, {bx}, {bt}};
        ds[part].barrier_after = false;
    }
    c.run(ds, rows + 5, 0);  // the Step token is out of range: only the device token may be used
    auto got = c.get<float>(bx, cols);
    std::vector<double> want(cols);
    for (uint32_t i = 0; i < cols; ++i)
        want[i] = double(sc[token]) * w[size_t(token) * cols + i];
    report(("embed_dev (token " + std::to_string(token) + ")").c_str(), got, want, 1e-6);
}

// The greedy look-ahead's argmax (argmax.comp + argmax_final): the index of the largest logit, the lowest on ties
// (std::max_element, GenAI's greedy pick), written to the device token and the host slot
void test_argmax(Ctx& c, uint32_t n, const char* kind) {
    std::vector<float> l = randf(n, -30.f, 30.f);
    const std::string k = kind;
    if (k == "ties") {  // the maximum three times, in different workgroups and in one
        const float m = 40.f;
        for (uint32_t i : {n - 1, n / 2 + 1, n / 2, 4097u % n})
            l[i] = m;
    } else if (k == "equal") {
        std::fill(l.begin(), l.end(), -3.5f);
    } else if (k == "negative") {
        for (float& x : l)
            x = -std::fabs(x) - 1e4f;
    } else if (k == "last") {
        l[n - 1] = 1e9f;
    }
    const uint32_t chunk = 4096, G = (n + chunk - 1) / chunk;
    const Buffer* bl = c.buf("logits", l);
    const Buffer* bp = c.buf("part", nullptr, size_t(G) * 8);
    const std::vector<uint32_t> init = {0xdeadu, 0, 0, 0};
    const Buffer* bt = c.buf("tok", init);
    const Buffer* bo = c.buf("out", init);
    Dispatch a, f;
    a.kernel = &c.dev.kernel("argmax");
    a.params.u[0] = n, a.params.u[1] = chunk;
    a.storage = {{bl}, {bp}};
    a.groups = G;
    f.kernel = &c.dev.kernel("argmax_final");
    f.params.u[0] = G;
    f.storage = {{bp}, {bt}, {bo}};
    c.run({a, f}, 0, 0);
    const uint32_t want = uint32_t(std::max_element(l.begin(), l.end()) - l.begin());
    const uint32_t got_t = c.get<uint32_t>(bt, 1)[0], got_o = c.get<uint32_t>(bo, 1)[0];
    const bool ok = got_t == want && got_o == want;
    std::printf("%-28s n=%-7u want %-8u got %u / %u %s\n", ("argmax " + k).c_str(), n, want, got_t, got_o,
                ok ? "OK" : "FAIL");
    failures += !ok;
}

// RMSNorm per head + NeoX RoPE + K/V store into the f16 cache at slot pos
// rot < hd: partial rotary (the first rot dims rotate with pairs (i, i + rot/2), the rest pass through)
void test_qkrope(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t pos, uint32_t rot = 0) {
    const bool partial = rot != 0;
    if (!rot)
        rot = hd;
    const uint32_t half = rot / 2;
    auto q = randf(nh * hd, -2, 2), k = randf(nkv * hd, -2, 2), v = randf(nkv * hd, -2, 2);
    auto nw = randf(2 * hd + 3, 0.5f, 1.5f);  // q norm at 3, k norm at 3+hd
    std::vector<float> rope(size_t(n_ctx) * half * 2);
    for (uint32_t p = 0; p < n_ctx; ++p)
        for (uint32_t i = 0; i < half; ++i) {
            const float inv = float(std::pow(1e6, -2.0 * i / rot));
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
    d.params.u[5] = partial ? rot : 0;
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
        for (uint32_t i = rot; i < hd; ++i)
            out.push_back(s[i]);
    };
    std::vector<double> wq, wk, wv;
    for (uint32_t h = 0; h < nh; ++h)
        norm_rope(&q[h * hd], &nw[3], wq);
    for (uint32_t h = 0; h < nkv; ++h)
        norm_rope(&k[h * hd], &nw[3 + hd], wk);
    for (float x : v)
        wv.push_back(x);
    const std::string tag = "hd" + std::to_string(hd) + (partial ? " rot" + std::to_string(rot) : "");
    report(("qk_norm+rope " + tag + " (q)").c_str(), c.get<float>(bq, nh * hd), wq, 1e-5);
    // K/V are stored as f16: compare the cache slot (decoded) against the f32 reference with f16 tolerance
    auto kslot = c.get<uint16_t>(kc, nkv * hd, size_t(pos) * nkv * hd);
    auto vslot = c.get<uint16_t>(vc, nkv * hd, size_t(pos) * nkv * hd);
    std::vector<float> kf(nkv * hd), vf(nkv * hd);
    for (size_t i = 0; i < kf.size(); ++i)
        kf[i] = f16::to_f32(kslot[i]), vf[i] = f16::to_f32(vslot[i]);
    report(("qk_norm+rope " + tag + " (K -> cache)").c_str(), kf, wk, 1e-3);
    report(("V -> cache " + tag).c_str(), vf, wv, 1e-3);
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
// plan's split count (to check the merge with 1 split and uneven tile-to-split assignments). `single`: the
// single-pass attn kernel the engine uses below kSplitFrom instead. `win` > 0: the sliding-window pair (*_win).
void test_attn(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t pos, uint32_t splits = 0,
               bool single = false, uint32_t win = 0) {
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
    d.kernel = &c.dev.kernel(win ? "attn_split_win" : "attn_split");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = nkv, d.params.u[3] = ap.splits;
    d.params.u[4] = ap.heads_per_group, d.params.u[5] = win, d.params.f[0] = scale;
    d.storage = {{bq}, {bk}, {bv}, {bp}};
    d.groups = ap.split_workgroups;
    Dispatch m;
    m.kernel = &c.dev.kernel(win ? "attn_merge_win" : "attn_merge");
    m.params = d.params;
    m.storage = {{bp}, {bo}};
    m.groups = nh;
    if (single) {
        Dispatch a;
        a.kernel = &c.dev.kernel("attn");
        a.params.u[0] = hd, a.params.u[1] = nh, a.params.u[2] = nkv, a.params.f[0] = scale;
        a.storage = {{bq}, {bk}, {bv}, {bo}};
        a.groups = nh;
        c.run({a}, 0, pos);
    } else {
        c.run({d, m}, 0, pos);
    }
    std::vector<double> want;
    const uint32_t L = pos + 1, lo = win && L > win ? L - win : 0;  // keys lo .. pos
    for (uint32_t h = 0; h < nh; ++h) {
        const uint32_t kvh = h / (nh / nkv);
        std::vector<double> s(L);
        double m = -1e300;
        for (uint32_t t = lo; t < L; ++t) {
            double acc = 0;
            for (uint32_t i = 0; i < hd; ++i)
                acc += double(q[h * hd + i]) * f16::to_f32(kc[(size_t(t) * nkv + kvh) * hd + i]);
            s[t] = acc * scale;
            m = std::max(m, s[t]);
        }
        double sum = 0;
        for (uint32_t t = lo; t < L; ++t)
            sum += (s[t] = std::exp(s[t] - m));
        for (uint32_t i = 0; i < hd; ++i) {
            double acc = 0;
            for (uint32_t t = lo; t < L; ++t)
                acc += s[t] * f16::to_f32(vc[(size_t(t) * nkv + kvh) * hd + i]);
            want.push_back(acc / sum);
        }
    }
    const std::string name = "attention hd" + std::to_string(hd) + " " + std::to_string(nh) + "/" +
                             std::to_string(nkv) + " kv_len " + std::to_string(L) +
                             (single ? std::string(" single-pass") : " ns " + std::to_string(ap.splits)) +
                             (win ? " win " + std::to_string(win) : std::string());
    report(name.c_str(), c.get<float>(bo, nh * hd), want, 1e-5);
}

// A test weight in either format: group 0 = int8 per-row, else int4 grouped (packed two per byte, element 2b in
// the low nibble of byte b, as OpenVINO stores i4).
struct QWeight {
    uint32_t rows, cols, group;
    std::vector<int8_t> vals;    // unpacked values
    std::vector<uint8_t> bytes;  // as uploaded
    std::vector<float> scale;    // per row, or [rows][cols/group]
    std::vector<float> off{};    // int4, the *_off kernels: added to q * scale, one per scale (empty: none)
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
        acc += (w.sc(r, k) * double(w.vals[size_t(r) * w.cols + k]) +
                (w.off.empty() ? 0.0 : double(w.off[size_t(r) * (w.cols / w.group) + k / w.group]))) * x[k];
    return acc;
}

// Fractional offsets of -6 .. 6 scale steps (Muse Glimmer's range), and an offset without a scale in the first group
void add_offsets(QWeight& w) {
    w.off = randf(w.scale.size(), -6, 6);
    for (size_t i = 0; i < w.off.size(); ++i)
        w.off[i] *= w.scale[i];
    w.scale[0] = 0.f;
}

// the offsets as the engine uploads them: at the scales' indices
std::vector<float> off_at(uint32_t soff, const QWeight& w) {
    std::vector<float> o(soff, 1e6f);  // read only by a wrong index
    o.insert(o.end(), w.off.begin(), w.off.end());
    return o;
}

void test_matvec_q4(Ctx& c, uint32_t in, uint32_t rows, uint32_t gs, uint32_t mode, const char* name,
                    bool off = false) {
    QWeight w = make_weight(rows, in, gs);
    if (off)
        add_offsets(w);
    std::vector<float> sc(7, 0.f);  // scale_off 7 checks the offset
    sc.insert(sc.end(), w.scale.begin(), w.scale.end());
    auto x = randf(in);
    const uint32_t out_off = 3;
    auto y0 = randf(rows + out_off);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w.bytes), *bs = c.buf("s", sc), *by = c.buf("y", y0);
    Dispatch d;
    d.kernel = &c.dev.kernel(off ? "matvec_q4_off" : "matvec_q4");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = out_off, d.params.u[3] = 7, d.params.u[4] = mode;
    d.params.u[5] = gs;
    d.storage = {{bx}, {bw}, {bs}, {by}};
    if (off)
        d.storage.push_back({c.buf("o", off_at(7, w))});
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

void test_gateup_mix(Ctx& c, uint32_t in, uint32_t rows, uint32_t gs_g, uint32_t gs_u, const char* name,
                     bool off = false) {
    QWeight wg = make_weight(rows, in, gs_g), wu = make_weight(rows, in, gs_u);
    if (off)
        add_offsets(wg), add_offsets(wu);
    std::vector<float> sc = wg.scale;
    const uint32_t soff_u = uint32_t(sc.size());
    sc.insert(sc.end(), wu.scale.begin(), wu.scale.end());
    auto x = randf(in);
    const Buffer *bx = c.buf("x", x), *bg = c.buf("wg", wg.bytes), *bu = c.buf("wu", wu.bytes), *bs = c.buf("s", sc);
    const Buffer* bh = c.buf("h", nullptr, rows * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel(off ? "gateup_off" : "gateup_mix");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = 0, d.params.u[3] = soff_u;
    d.params.u[4] = gs_g, d.params.u[5] = gs_u;
    d.storage = {{bx}, {bg}, {bu}, {bs}, {bh}};
    if (off) {
        auto o = wg.off;
        o.insert(o.end(), wu.off.begin(), wu.off.end());
        d.storage.push_back({c.buf("o", o)});
    }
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

void check_untouched(const char* name, const std::vector<float>& got, const std::vector<float>& before, uint32_t cnt,
                     uint32_t T, uint32_t width);

// ---- asymmetric weights (the *_zp kernels): u8 per row / u4 per group, w = (q - zero_point) * scale, the zero points
// one byte per scale slot at the scale's index. Zero points cycle through 0, the maximum (255 / 15), the middle and a
// random value, so every test sees all of them.
struct ZWeight {
    uint32_t rows, cols, group;
    bool asym;
    std::vector<int> vals;       // q as stored (unsigned for asym, signed for sym)
    std::vector<uint8_t> bytes;  // as uploaded
    std::vector<float> scale;    // per row, or [rows][cols/group]
    std::vector<uint8_t> zp;     // one per scale (asym)
    size_t si(uint32_t r, uint32_t c) const { return group ? size_t(r) * (cols / group) + c / group : r; }
    double w(uint32_t r, uint32_t c) const {
        const size_t i = si(r, c);
        return double(scale[i]) * (vals[size_t(r) * cols + c] - (asym ? double(zp[i]) : 0.0));
    }
};

ZWeight make_zweight(uint32_t rows, uint32_t cols, uint32_t group, bool asym = true) {
    ZWeight w{rows, cols, group, asym, {}, {}, {}, {}};
    const int qmax = group ? 15 : 255;
    std::uniform_int_distribution<int> dq(asym ? 0 : (group ? -8 : -127), asym ? qmax : (group ? 7 : 127));
    w.vals.resize(size_t(rows) * cols);
    for (auto& v : w.vals)
        v = dq(rng);
    if (group) {
        w.bytes.resize(w.vals.size() / 2);
        for (size_t b = 0; b < w.bytes.size(); ++b)
            w.bytes[b] = uint8_t((w.vals[2 * b] & 0xf) | ((w.vals[2 * b + 1] & 0xf) << 4));
    } else {
        w.bytes.resize(w.vals.size());
        for (size_t b = 0; b < w.bytes.size(); ++b)
            w.bytes[b] = uint8_t(w.vals[b] & 0xff);
    }
    const size_t ns = group ? size_t(rows) * (cols / group) : rows;
    w.scale = randf(ns, group ? 0.005f : 0.001f, group ? 0.05f : 0.02f);
    if (asym) {
        std::uniform_int_distribution<int> dz(0, qmax);
        w.zp.resize(ns);
        for (size_t i = 0; i < ns; ++i)
            w.zp[i] = uint8_t(i % 4 == 0 ? 0 : i % 4 == 1 ? qmax : i % 4 == 2 ? (qmax + 1) / 2 : dz(rng));
    }
    return w;
}

double ref_zdot(const ZWeight& w, uint32_t r, const float* x) {
    double acc = 0;
    for (uint32_t k = 0; k < w.cols; ++k)
        acc += w.w(r, k) * x[k];
    return acc;
}

// scales and zero points of several weights in shared buffers, each at an offset (zero points padded to whole uints)
struct ScaleZp {
    std::vector<float> sc;
    std::vector<uint8_t> zp;
    uint32_t add(const ZWeight& w, uint32_t pad = 0) {
        sc.resize(sc.size() + pad, 0.f);
        zp.resize(sc.size(), 0xa5);  // filler: must never be read
        const uint32_t off = uint32_t(sc.size());
        sc.insert(sc.end(), w.scale.begin(), w.scale.end());
        if (w.asym)
            zp.insert(zp.end(), w.zp.begin(), w.zp.end());
        else
            zp.resize(sc.size(), 0xa5);
        return off;
    }
    std::vector<uint8_t> zp_words() const {
        std::vector<uint8_t> z(zp);
        z.resize((z.size() + 3) / 4 * 4, 0xa5);
        return z;
    }
};

void test_matvec_zp(Ctx& c, uint32_t in, uint32_t rows, uint32_t gs, uint32_t mode) {
    ZWeight w = make_zweight(rows, in, gs);
    ScaleZp sz;
    const uint32_t soff = sz.add(w, 7);  // scale_off 7 checks the offset
    auto x = randf(in);
    const uint32_t out_off = 3;
    auto y0 = randf(rows + out_off);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w.bytes), *bs = c.buf("s", sz.sc), *by = c.buf("y", y0);
    const Buffer* bz = c.buf("z", sz.zp_words());
    Dispatch d;
    d.kernel = &c.dev.kernel(gs ? "matvec_q4_zp" : "matvec_zp");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = out_off, d.params.u[3] = soff, d.params.u[4] = mode;
    d.params.u[5] = gs;
    d.storage = {{bx}, {bw}, {bs}, {by}, {bz}};
    d.groups = (rows + 7) / 8;
    c.run({d}, 0, 0);
    auto got = c.get<float>(by, rows, out_off);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r)
        want[r] = (mode ? y0[out_off + r] : 0.0) + ref_zdot(w, r, x.data());
    const std::string name = std::string(gs ? "matvec_q4_zp u4 g" + std::to_string(gs) : "matvec_zp u8") + " " +
                             std::to_string(in) + "->" + std::to_string(rows) + (mode ? " +=" : "");
    report(name.c_str(), got, want, 1e-5);
    auto before = c.get<float>(by, out_off);
    for (uint32_t i = 0; i < out_off; ++i)
        if (before[i] != y0[i]) {
            std::printf("  %s wrote outside its output range\n", name.c_str());
            ++failures;
            break;
        }
}

// the lm_head as the engine records it: row parts of one u8 table, each part's dispatch at its scale / output offset
void test_lm_parts_zp(Ctx& c, uint32_t in, uint32_t rows) {
    ZWeight w = make_zweight(rows, in, 0);
    ScaleZp sz;
    const uint32_t soff = sz.add(w, 5);
    auto x = randf(in);
    const uint32_t split = rows / 2 + 1;
    const Buffer* bx = c.buf("x", x);
    const Buffer* wa = c.buf("wa", w.bytes.data(), size_t(split) * in);
    const Buffer* wb = c.buf("wb", w.bytes.data() + size_t(split) * in, size_t(rows - split) * in);
    const Buffer *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words()), *by = c.buf("y", nullptr, rows * 4);
    std::vector<Dispatch> ds(2);
    for (int part = 0; part < 2; ++part) {
        const uint32_t r0 = part ? split : 0, n = part ? rows - split : split;
        ds[part].kernel = &c.dev.kernel("matvec_zp");
        ds[part].params.u[0] = in, ds[part].params.u[1] = n, ds[part].params.u[2] = r0, ds[part].params.u[3] = soff + r0;
        ds[part].storage = {{bx}, {part ? wb : wa}, {bs}, {by}, {bz}};
        ds[part].groups = (n + 7) / 8;
        ds[part].barrier_after = false;
    }
    c.run(ds, 0, 0);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r)
        want[r] = ref_zdot(w, r, x.data());
    report(("lm_head parts u8 zp " + std::to_string(in) + "->" + std::to_string(rows)).c_str(), c.get<float>(by, rows),
           want, 1e-5);
}

// gs 0: int8 per row; asym false: the symmetric format of the same kernel
void test_gateup_zp(Ctx& c, uint32_t in, uint32_t rows, uint32_t gs_g, bool zp_g, uint32_t gs_u, bool zp_u) {
    ZWeight wg = make_zweight(rows, in, gs_g, zp_g), wu = make_zweight(rows, in, gs_u, zp_u);
    ScaleZp sz;
    const uint32_t soff_g = sz.add(wg, 3), soff_u = sz.add(wu, 1);
    auto x = randf(in);
    const Buffer *bx = c.buf("x", x), *bg = c.buf("wg", wg.bytes), *bu = c.buf("wu", wu.bytes), *bs = c.buf("s", sz.sc);
    const Buffer *bh = c.buf("h", nullptr, rows * 4), *bz = c.buf("z", sz.zp_words());
    Dispatch d;
    d.kernel = &c.dev.kernel("gateup_mix_zp");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = soff_g, d.params.u[3] = soff_u;
    d.params.u[4] = gs_g, d.params.u[5] = gs_u, d.params.u[8] = zp_g, d.params.u[9] = zp_u;
    d.storage = {{bx}, {bg}, {bu}, {bs}, {bh}, {bz}};
    d.groups = (rows + 7) / 8;
    c.run({d}, 0, 0);
    std::vector<double> want(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const double g = ref_zdot(wg, r, x.data()), u = ref_zdot(wu, r, x.data());
        want[r] = g / (1.0 + std::exp(-g)) * u;
    }
    auto fmt = [](uint32_t gs, bool zp) {
        return std::string(gs ? (zp ? "u4" : "i4") : (zp ? "u8" : "i8"));
    };
    report(("gateup_mix_zp " + fmt(gs_g, zp_g) + "/" + fmt(gs_u, zp_u) + " ->" + std::to_string(rows)).c_str(),
           c.get<float>(bh, rows), want, 1e-5);
}

void test_embed_zp(Ctx& c, uint32_t rows, uint32_t cols, uint32_t token) {
    ZWeight w = make_zweight(rows, cols, 0);
    ScaleZp sz;
    const uint32_t soff = sz.add(w, 2);
    const uint32_t split = rows / 2;
    const Buffer* wa = c.buf("wa", w.bytes.data(), size_t(split) * cols);
    const Buffer* wb = c.buf("wb", w.bytes.data() + size_t(split) * cols, size_t(rows - split) * cols);
    const Buffer *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words()), *bx = c.buf("x", nullptr, cols * 4);
    std::vector<Dispatch> ds(2);
    for (int part = 0; part < 2; ++part) {
        ds[part].kernel = &c.dev.kernel("embed_zp");
        ds[part].params.u[0] = part ? split : 0, ds[part].params.u[1] = part ? rows - split : split;
        ds[part].params.u[2] = cols, ds[part].params.u[3] = soff;
        ds[part].storage = {{part ? wb : wa}, {bs}, {bx}, {bz}};
        ds[part].barrier_after = false;
    }
    c.run(ds, token, 0);
    std::vector<double> want(cols);
    for (uint32_t i = 0; i < cols; ++i)
        want[i] = w.w(token, i);
    report(("embed_zp u8 (token " + std::to_string(token) + ", zp " + std::to_string(w.zp[token]) + ")").c_str(),
           c.get<float>(bx, cols), want, 1e-6);
}

void test_pf_embed_zp(Ctx& c, uint32_t rows, uint32_t cols, uint32_t T, const std::vector<uint32_t>& ids) {
    const uint32_t cnt = uint32_t(ids.size());
    ZWeight w = make_zweight(rows, cols, 0);
    ScaleZp sz;
    const uint32_t soff = sz.add(w, 6);
    const uint32_t split = rows / 2;
    const Buffer* wa = c.buf("wa", w.bytes.data(), size_t(split) * cols);
    const Buffer* wb = c.buf("wb", w.bytes.data() + size_t(split) * cols, size_t(rows - split) * cols);
    std::vector<uint32_t> idv(ids);
    idv.resize(T, 0);
    auto x0 = randf(size_t(T) * cols);
    const Buffer *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words()), *bi = c.buf("ids", idv), *bx = c.buf("x", x0);
    std::vector<Dispatch> ds(2);
    for (int part = 0; part < 2; ++part) {
        ds[part].kernel = &c.dev.kernel("pf_embed_zp");
        ds[part].params.u[0] = part ? split : 0, ds[part].params.u[1] = part ? rows - split : split;
        ds[part].params.u[2] = cols, ds[part].params.u[3] = soff;
        ds[part].storage = {{part ? wb : wa}, {bs}, {bi}, {bx}, {bz}};
        ds[part].groups = T;
        ds[part].barrier_after = false;
    }
    c.run(ds, 0, 0, cnt);
    auto all = c.get<float>(bx, size_t(T) * cols);
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t)
        for (uint32_t i = 0; i < cols; ++i)
            want.push_back(w.w(ids[t], i));
    report(("pf_embed_zp u8 T" + std::to_string(T) + " n" + std::to_string(cnt)).c_str(),
           std::vector<float>(all.begin(), all.begin() + size_t(cnt) * cols), want, 1e-6);
    check_untouched("pf_embed_zp", all, x0, cnt, T, cols);
}

// the exact bits of a kernel's output (FNV-1a), printed as "  bits <hash> <name>", to compare two builds of a shader bit
// for bit on the same inputs
void print_bits(const char* name, const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        for (int k = 0; k < 4; ++k)
            h = (h ^ ((u >> (8 * k)) & 0xffu)) * 1099511628211ull;
    }
    std::printf("  bits %016llx %s\n", (unsigned long long)h, name);
}

// pf_mm_zp (64 x 64 tiles) and pf_mm_zpr (128 x 64 tiles, weights in registers: Inkling's chunk) on the same inputs,
// each vs the CPU; the same sum order, so the same bits: pf_mm_zpr's whole [T][rows] output is compared with pf_mm_zp's
// word for word (PFMMZPR-VS-ZP; a blocking change of pf_mm_zpr must keep it), and both print the same bits hash
void test_pf_mm_zp(Ctx& c, uint32_t in, uint32_t rows, uint32_t T, uint32_t cnt, uint32_t group, uint32_t mode) {
    ZWeight w = make_zweight(rows, in, group);
    ScaleZp sz;
    const uint32_t soff = sz.add(w, 7);
    auto x = randf(size_t(T) * in);
    auto y0 = randf(size_t(T) * rows, -2, 2);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w.bytes), *bs = c.buf("s", sz.sc), *by = c.buf("y", y0);
    const Buffer* bz = c.buf("z", sz.zp_words());
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t)
        for (uint32_t r = 0; r < rows; ++r) {
            const double v = ref_zdot(w, r, x.data() + size_t(t) * in), y = y0[size_t(t) * rows + r];
            want.push_back(mode == 0 ? v : mode == 1 ? y + v : y / (1.0 + std::exp(-y)) * v);
        }
    std::vector<float> zp_all;  // pf_mm_zp's output
    for (const char* k : {"pf_mm_zp", "pf_mm_zpr"}) {
        const uint32_t bm = std::string(k) == "pf_mm_zpr" ? 128 : 64;  // row tile
        c.dev.upload(*by, 0, y0.data(), y0.size() * 4);
        Dispatch d;
        d.kernel = &c.dev.kernel(k);
        d.params.u[0] = in, d.params.u[1] = rows, d.params.u[3] = soff, d.params.u[4] = mode, d.params.u[5] = group;
        d.storage = {{bx}, {bw}, {bs}, {by}, {bz}};
        d.groups = (rows + bm - 1) / bm * ((T + 63) / 64);
        c.run({d}, 0, 0, cnt);
        auto all = c.get<float>(by, size_t(T) * rows);
        std::vector<float> got(all.begin(), all.begin() + size_t(cnt) * rows);
        const std::string name = std::string(k) + " " + (group ? "u4 g" + std::to_string(group) : "u8") + " " +
                                 std::to_string(in) + "->" + std::to_string(rows) + " T" + std::to_string(T) + " n" +
                                 std::to_string(cnt) + (mode == 1 ? " +=" : mode == 2 ? " swiglu" : "");
        report(name.c_str(), got, want, 1e-5);
        check_untouched(name.c_str(), all, y0, cnt, T, rows);
        print_bits(name.c_str(), all);
        if (std::string(k) == "pf_mm_zp") {
            zp_all = all;
            continue;
        }
        size_t nd = 0;
        for (size_t i = 0; i < all.size(); ++i)
            nd += std::memcmp(&all[i], &zp_all[i], 4) != 0;
        std::printf("PFMMZPR-VS-ZP %s: %zu/%zu differ  [%s]\n", nd ? "BITS-DIFF" : "BITS-SAME", nd, all.size(),
                    name.c_str());
        if (nd)
            ++failures;
    }
}

// ---- batched prefill kernels (pf_*.comp): a chunk buffer of T rows of which the first cnt are live

// rows >= cnt of a [T][width] output must be left as they were
void check_untouched(const char* name, const std::vector<float>& got, const std::vector<float>& before, uint32_t cnt,
                     uint32_t T, uint32_t width) {
    for (size_t i = size_t(cnt) * width; i < size_t(T) * width; ++i)
        if (got[i] != before[i]) {
            std::printf("  %s wrote past the chunk's %u tokens (index %zu)\n", name, cnt, i);
            ++failures;
            return;
        }
}

void test_pf_mm(Ctx& c, uint32_t in, uint32_t rows, uint32_t T, uint32_t cnt, uint32_t group, uint32_t mode,
                bool off = false) {
    QWeight w = make_weight(rows, in, group);
    if (off)
        add_offsets(w);
    std::vector<float> sc(7, 0.f);  // scale_off 7 checks the offset
    sc.insert(sc.end(), w.scale.begin(), w.scale.end());
    auto x = randf(size_t(T) * in);
    auto y0 = randf(size_t(T) * rows, -2, 2);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w.bytes), *bs = c.buf("s", sc), *by = c.buf("y", y0);
    Dispatch d;
    d.kernel = &c.dev.kernel(off ? "pf_mm_off" : "pf_mm");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[3] = 7, d.params.u[4] = mode, d.params.u[5] = group;
    d.storage = {{bx}, {bw}, {bs}, {by}};
    if (off)
        d.storage.push_back({c.buf("o", off_at(7, w))});
    d.groups = (rows + 63) / 64 * ((T + 63) / 64);
    c.run({d}, 0, 0, cnt);
    auto all = c.get<float>(by, size_t(T) * rows);
    std::vector<float> got(all.begin(), all.begin() + size_t(cnt) * rows);
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t) {
        std::vector<float> xt(x.begin() + size_t(t) * in, x.begin() + size_t(t + 1) * in);
        for (uint32_t r = 0; r < rows; ++r) {
            const double v = ref_dot(w, r, xt), y = y0[size_t(t) * rows + r];
            want.push_back(mode == 0 ? v : mode == 1 ? y + v : y / (1.0 + std::exp(-y)) * v);
        }
    }
    const std::string name = std::string(off ? "pf_mm_off " : "pf_mm ") + (group ? "int4 g" + std::to_string(group) : "int8") + " " +
                             std::to_string(in) + "->" + std::to_string(rows) + " T" + std::to_string(T) + " n" +
                             std::to_string(cnt) + (mode == 1 ? " +=" : mode == 2 ? " swiglu" : "");
    report(name.c_str(), got, want, 1e-5);
    check_untouched(name.c_str(), all, y0, cnt, T, rows);
    print_bits(name.c_str(), all);
}

void test_pf_rmsnorm(Ctx& c, uint32_t n, uint32_t T, uint32_t cnt, bool add = false) {
    auto x = randf(size_t(T) * n, -3, 3);
    auto w = randf(n + 5, 0.5f, 1.5f);
    const float eps = 1e-6f;
    auto y0 = randf(size_t(T) * n);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w), *by = c.buf("y", y0);
    auto ref_row = [&](uint32_t row, std::vector<double>& out) {
        double ss = 0;
        for (uint32_t i = 0; i < n; ++i)
            ss += double(x[size_t(row) * n + i]) * x[size_t(row) * n + i];
        const double r = 1.0 / std::sqrt(ss / n + eps);
        for (uint32_t i = 0; i < n; ++i)
            out.push_back(x[size_t(row) * n + i] * r * w[5 + i]);
    };
    Dispatch d;
    d.kernel = &c.dev.kernel(add ? "pf_rmsnorm_add" : "pf_rmsnorm");
    d.params.u[0] = n, d.params.u[1] = 5, d.params.u[2] = 0, d.params.f[0] = eps;
    d.storage = {{bx}, {bw}, {by}};
    d.groups = T;
    c.run({d}, 0, 0, cnt);
    auto all = c.get<float>(by, size_t(T) * n);
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t)
        ref_row(t, want);
    if (add)
        for (size_t i = 0; i < want.size(); ++i)
            want[i] += y0[i];
    report(((add ? "pf_rmsnorm_add T" : "pf_rmsnorm T") + std::to_string(T) + " n" + std::to_string(cnt)).c_str(),
           std::vector<float>(all.begin(), all.begin() + size_t(cnt) * n), want, 1e-5);
    check_untouched("pf_rmsnorm", all, y0, cnt, T, n);
    if (add)
        return;
    // one selected row -> output row 0 (the final norm before the lm_head)
    const uint32_t row = cnt - 1;
    const Buffer* bl = c.buf("yl", nullptr, n * 4);
    d.params.u[2] = 1;
    d.storage = {{bx}, {bw}, {bl}};
    c.run({d}, 0, 0, 0, row);
    want.clear();
    ref_row(row, want);
    report(("pf_rmsnorm row " + std::to_string(row)).c_str(), c.get<float>(bl, n), want, 1e-5);
}

void test_pf_embed(Ctx& c, uint32_t rows, uint32_t cols, uint32_t T, const std::vector<uint32_t>& ids) {
    const uint32_t cnt = uint32_t(ids.size());
    auto w = randi8(size_t(rows) * cols);
    auto sc = randf(rows, 0.001f, 0.02f);
    const uint32_t split = rows / 2;
    const Buffer* wa = c.buf("wa", w.data(), size_t(split) * cols);
    const Buffer* wb = c.buf("wb", w.data() + size_t(split) * cols, size_t(rows - split) * cols);
    std::vector<uint32_t> idv(ids);
    idv.resize(T, 0);  // ids past cnt: token 0, which must not be gathered
    auto x0 = randf(size_t(T) * cols);
    const Buffer *bs = c.buf("s", sc), *bi = c.buf("ids", idv), *bx = c.buf("x", x0);
    std::vector<Dispatch> ds(2);
    for (int part = 0; part < 2; ++part) {
        ds[part].kernel = &c.dev.kernel("pf_embed");
        ds[part].params.u[0] = part ? split : 0, ds[part].params.u[1] = part ? rows - split : split;
        ds[part].params.u[2] = cols, ds[part].params.u[3] = 0;
        ds[part].storage = {{part ? wb : wa}, {bs}, {bi}, {bx}};
        ds[part].groups = T;
        ds[part].barrier_after = false;
    }
    c.run(ds, 0, 0, cnt);
    auto all = c.get<float>(bx, size_t(T) * cols);
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t)
        for (uint32_t i = 0; i < cols; ++i)
            want.push_back(double(sc[ids[t]]) * w[size_t(ids[t]) * cols + i]);
    report(("pf_embed T" + std::to_string(T) + " n" + std::to_string(cnt)).c_str(),
           std::vector<float>(all.begin(), all.begin() + size_t(cnt) * cols), want, 1e-6);
    check_untouched("pf_embed", all, x0, cnt, T, cols);
}

std::vector<float> rope_table(uint32_t hd, uint32_t n_ctx) {  // hd: the rotated dims
    const uint32_t half = hd / 2;
    std::vector<float> rope(size_t(n_ctx) * half * 2);
    for (uint32_t p = 0; p < n_ctx; ++p)
        for (uint32_t i = 0; i < half; ++i) {
            const float a = float(p) * float(std::pow(1e6, -2.0 * i / hd));
            rope[(size_t(p) * half + i) * 2] = float(std::cos(double(a)));
            rope[(size_t(p) * half + i) * 2 + 1] = float(std::sin(double(a)));
        }
    return rope;
}

// Muse Glimmer's embedding: u4 codes (low nibble first) plus a fractional offset, times a scale, per group; two row
// parts. embed_off, embed_off_dev (token from a device buffer) and pf_embed_off read the same table.
void test_embed_off(Ctx& c, uint32_t rows, uint32_t cols, uint32_t gs, uint32_t T, const std::vector<uint32_t>& ids) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> w(size_t(rows) * cols / 2);
    for (auto& b : w)
        b = uint8_t(byte(rng));
    const uint32_t soff = 5, split = rows / 2, cnt = uint32_t(ids.size());
    auto sc = randf(soff + size_t(rows) * (cols / gs), 0.007f, 0.2f), off = randf(sc.size(), -14.5f, -0.5f);
    const Buffer* part[2] = {c.buf("wa", w.data(), size_t(split) * cols / 2),
                             c.buf("wb", w.data() + size_t(split) * cols / 2, size_t(rows - split) * cols / 2)};
    const Buffer *bs = c.buf("s", sc), *bo = c.buf("o", off);
    auto want_row = [&](uint32_t token, std::vector<double>& out) {
        for (uint32_t i = 0; i < cols; ++i) {
            const size_t e = size_t(token) * cols + i, g = soff + size_t(token) * (cols / gs) + i / gs;
            out.push_back((double((w[e / 2] >> (e % 2 * 4)) & 15) + off[g]) * sc[g]);
        }
    };
    auto dispatches = [&](const char* kernel, const std::vector<vkrt::Range>& after_scales, uint32_t groups) {
        std::vector<Dispatch> ds(2);
        for (int p = 0; p < 2; ++p) {
            ds[p].kernel = &c.dev.kernel(kernel);
            ds[p].params.u[0] = p ? split : 0, ds[p].params.u[1] = p ? rows - split : split;
            ds[p].params.u[2] = cols, ds[p].params.u[3] = soff, ds[p].params.u[4] = gs;
            ds[p].storage = {{part[p]}, {bs}};
            ds[p].storage.insert(ds[p].storage.end(), after_scales.begin(), after_scales.end());
            ds[p].groups = groups;
            ds[p].barrier_after = false;
        }
        return ds;
    };
    for (uint32_t token : {ids[0], ids[1]}) {
        std::vector<double> want;
        want_row(token, want);
        const Buffer *x1 = c.buf("x1", nullptr, cols * 4), *x2 = c.buf("x2", nullptr, cols * 4);
        const Buffer* bt = c.buf("tok", std::vector<uint32_t>{token, 0, 0, 0});
        c.run(dispatches("embed_off", {{x1}, {bo}}, 1), token, 0);
        c.run(dispatches("embed_off_dev", {{x2}, {bo}, {bt}}, 1), rows + 5, 0);  // the Step token must not be used
        report(("embed_off (token " + std::to_string(token) + ")").c_str(), c.get<float>(x1, cols), want, 1e-6);
        report(("embed_off_dev (token " + std::to_string(token) + ")").c_str(), c.get<float>(x2, cols), want, 1e-6);
    }
    std::vector<uint32_t> idv(ids);
    idv.resize(T, 0);
    auto x0 = randf(size_t(T) * cols);
    const Buffer *bi = c.buf("ids", idv), *bx = c.buf("x", x0);
    c.run(dispatches("pf_embed_off", {{bi}, {bx}, {bo}}, T), 0, 0, cnt);
    auto all = c.get<float>(bx, size_t(T) * cols);
    std::vector<double> want;
    for (uint32_t id : ids)
        want_row(id, want);
    report(("pf_embed_off T" + std::to_string(T) + " n" + std::to_string(cnt)).c_str(),
           std::vector<float>(all.begin(), all.begin() + size_t(cnt) * cols), want, 1e-6);
    check_untouched("pf_embed_off", all, x0, cnt, T, cols);
}

// per-token q/k norm + RoPE at positions p0 .. p0+cnt-1, K/V into the cache at those slots
void test_pf_qkrope(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t p0, uint32_t T,
                    uint32_t cnt, uint32_t rot = 0) {
    const bool partial = rot != 0;
    if (!rot)
        rot = hd;
    const uint32_t half = rot / 2, qw = nh * hd, kw = nkv * hd;
    auto q = randf(size_t(T) * qw, -2, 2), k = randf(size_t(T) * kw, -2, 2), v = randf(size_t(T) * kw, -2, 2);
    auto nw = randf(2 * hd + 3, 0.5f, 1.5f);
    auto rope = rope_table(rot, n_ctx);
    const float eps = 1e-6f;
    const Buffer *bq = c.buf("q", q), *bk = c.buf("k", k), *bv = c.buf("v", v), *bn = c.buf("n", nw),
                 *br = c.buf("rope", rope);
    const Buffer* kc = c.buf("kc", nullptr, size_t(n_ctx) * kw * 2);
    const Buffer* vc = c.buf("vc", nullptr, size_t(n_ctx) * kw * 2);
    Dispatch d;
    d.kernel = &c.dev.kernel("pf_qkrope");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = nkv, d.params.u[3] = 3, d.params.u[4] = 3 + hd;
    d.params.u[5] = partial ? rot : 0;
    d.params.f[0] = eps;
    d.storage = {{bq}, {bk}, {bv}, {bn}, {br}, {kc}, {vc}};
    d.groups = T * (nh + nkv);
    c.run({d}, 0, p0, cnt);
    auto norm_rope = [&](const float* x, const float* w, uint32_t pos, std::vector<double>& out) {
        double ss = 0;
        for (uint32_t i = 0; i < hd; ++i)
            ss += double(x[i]) * x[i];
        const double r = 1.0 / std::sqrt(ss / hd + eps);
        std::vector<double> s(hd);
        for (uint32_t i = 0; i < hd; ++i)
            s[i] = x[i] * r * w[i];
        for (uint32_t i = 0; i < hd; ++i) {
            const uint32_t j = i % half;
            const double cs = rope[(size_t(pos) * half + j) * 2], sn = rope[(size_t(pos) * half + j) * 2 + 1];
            out.push_back(i >= rot ? s[i] : i < half ? s[i] * cs - s[i + half] * sn : s[i] * cs + s[i - half] * sn);
        }
    };
    std::vector<double> wq, wk, wv;
    for (uint32_t t = 0; t < cnt; ++t) {
        for (uint32_t h = 0; h < nh; ++h)
            norm_rope(&q[size_t(t) * qw + h * hd], &nw[3], p0 + t, wq);
        for (uint32_t h = 0; h < nkv; ++h)
            norm_rope(&k[size_t(t) * kw + h * hd], &nw[3 + hd], p0 + t, wk);
        for (uint32_t i = 0; i < kw; ++i)
            wv.push_back(v[size_t(t) * kw + i]);
    }
    const std::string tag = "hd" + std::to_string(hd) + (partial ? " rot" + std::to_string(rot) : "") + " p0 " +
                            std::to_string(p0) + " n" + std::to_string(cnt);
    auto qall = c.get<float>(bq, size_t(T) * qw);
    report(("pf_qkrope (q) " + tag).c_str(), std::vector<float>(qall.begin(), qall.begin() + size_t(cnt) * qw), wq,
           1e-5);
    check_untouched("pf_qkrope q", qall, q, cnt, T, qw);
    auto kall = c.get<uint16_t>(kc, size_t(n_ctx) * kw), vall = c.get<uint16_t>(vc, size_t(n_ctx) * kw);
    std::vector<float> kf, vf;
    for (size_t i = size_t(p0) * kw; i < size_t(p0 + cnt) * kw; ++i)
        kf.push_back(f16::to_f32(kall[i])), vf.push_back(f16::to_f32(vall[i]));
    report(("pf_qkrope (K -> cache) " + tag).c_str(), kf, wk, 1e-3);
    report(("pf_qkrope (V -> cache) " + tag).c_str(), vf, wv, 1e-3);
    for (size_t i = 0; i < kall.size(); ++i)
        if ((i < size_t(p0) * kw || i >= size_t(p0 + cnt) * kw) && (kall[i] != 0 || vall[i] != 0)) {
            std::printf("  pf_qkrope wrote outside slots %u..%u\n", p0, p0 + cnt - 1);
            ++failures;
            break;
        }
}

// causal chunk attention: query t (position p0 + t) over cache slots 0 .. p0 + t
void test_pf_attn(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t p0, uint32_t T,
                  uint32_t cnt, uint32_t win = 0) {
    const uint32_t qw = nh * hd, kw = nkv * hd;
    auto q = randf(size_t(T) * qw, -1, 1);
    std::vector<uint16_t> kc(size_t(n_ctx) * kw), vc(kc.size());
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < kc.size(); ++i)
        kc[i] = f16::from_f32(nd(rng) * 2.f), vc[i] = f16::from_f32(nd(rng));
    const float scale = 1.f / std::sqrt(float(hd));
    auto o0 = randf(size_t(T) * qw);
    const Buffer *bq = c.buf("q", q), *bk = c.buf("kc", kc), *bv = c.buf("vc", vc), *bo = c.buf("o", o0);
    Dispatch d;
    d.kernel = &c.dev.kernel(win ? "pf_attn_win" : "pf_attn");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = nkv, d.params.u[5] = win, d.params.f[0] = scale;
    d.storage = {{bq}, {bk}, {bv}, {bo}};
    const uint32_t bq_rows = 2048 / hd;
    d.groups = nh * ((T + bq_rows - 1) / bq_rows);
    c.run({d}, 0, p0, cnt);
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t)
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / (nh / nkv), L = p0 + t + 1, lo = win && L > win ? L - win : 0;
            std::vector<double> s(L);
            double m = -1e300;
            for (uint32_t j = lo; j < L; ++j) {
                double acc = 0;
                for (uint32_t i = 0; i < hd; ++i)
                    acc += double(q[size_t(t) * qw + h * hd + i]) * f16::to_f32(kc[(size_t(j) * nkv + kvh) * hd + i]);
                s[j] = acc * scale;
                m = std::max(m, s[j]);
            }
            double sum = 0;
            for (uint32_t j = lo; j < L; ++j)
                sum += (s[j] = std::exp(s[j] - m));
            for (uint32_t i = 0; i < hd; ++i) {
                double acc = 0;
                for (uint32_t j = lo; j < L; ++j)
                    acc += s[j] * f16::to_f32(vc[(size_t(j) * nkv + kvh) * hd + i]);
                want.push_back(acc / sum);
            }
        }
    auto all = c.get<float>(bo, size_t(T) * qw);
    const std::string name = "pf_attn hd" + std::to_string(hd) + " p0 " + std::to_string(p0) + " T" +
                             std::to_string(T) + " n" + std::to_string(cnt) +
                             (win ? " win " + std::to_string(win) : std::string());
    report(name.c_str(), std::vector<float>(all.begin(), all.begin() + size_t(cnt) * qw), want, 1e-5);
    check_untouched(name.c_str(), all, o0, cnt, T, qw);
}

// Gated DeltaNet conv: per channel, the window of the last k inputs (conv state, then each token), silu of its dot
// with the weight, in place; the state becomes the last k inputs. `prefill`: st.n tokens, else one.
void test_conv(Ctx& c, uint32_t ch, uint32_t k, uint32_t T, uint32_t cnt, bool prefill) {
    auto x = randf(size_t(T) * ch, -2, 2);
    auto cn = randf(5 + size_t(ch) * k, -0.6f, 0.6f);  // the weight at offset 5
    auto st0 = randf(size_t(ch) * k, -2, 2);
    const Buffer *bx = c.buf("x", x), *bn = c.buf("cn", cn), *bs = c.buf("cs", st0);
    Dispatch d;
    d.kernel = &c.dev.kernel("conv");
    d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = 5, d.params.u[3] = prefill ? 1 : 0;
    d.storage = {{bx}, {bn}, {bs}};
    d.groups = (ch + 255) / 256;
    c.run({d}, 0, 0, prefill ? cnt : 0);
    const uint32_t n = prefill ? cnt : 1;
    std::vector<double> want, want_state;
    std::vector<std::vector<double>> win(ch);
    for (uint32_t cc = 0; cc < ch; ++cc)
        for (uint32_t j = 0; j < k; ++j)
            win[cc].push_back(st0[size_t(cc) * k + j]);
    for (uint32_t t = 0; t < n; ++t)
        for (uint32_t cc = 0; cc < ch; ++cc) {
            win[cc].erase(win[cc].begin());
            win[cc].push_back(x[size_t(t) * ch + cc]);
            double a = 0;
            for (uint32_t j = 0; j < k; ++j)
                a += double(cn[5 + size_t(cc) * k + j]) * win[cc][j];
            want.push_back(a / (1 + std::exp(-a)));
        }
    for (uint32_t cc = 0; cc < ch; ++cc)
        for (uint32_t j = 0; j < k; ++j)
            want_state.push_back(win[cc][j]);
    const std::string tag = "conv+silu C" + std::to_string(ch) + " k" + std::to_string(k) + " n" + std::to_string(n);
    auto all = c.get<float>(bx, size_t(T) * ch);
    report(tag.c_str(), std::vector<float>(all.begin(), all.begin() + size_t(n) * ch), want, 1e-5);
    report((tag + " (state)").c_str(), c.get<float>(bs, size_t(ch) * k), want_state, 1e-6);
    check_untouched(tag.c_str(), all, x, n, T, ch);
}

// Gated DeltaNet recurrence + gated RMSNorm (deltanet.comp) for n tokens against a double reference of the graph's
// per-token Loop (transformers' torch_recurrent_gated_delta_rule) and Qwen3_5RMSNormGated.
void test_deltanet(Ctx& c, uint32_t nk, uint32_t nv, uint32_t T, uint32_t cnt, bool prefill) {
    const uint32_t D = 128, ch = 2 * nk * D + nv * D;
    const double eps = 1e-6, l2eps = 1e-6;
    auto qkv = randf(size_t(T) * ch, -1, 1);
    auto av = randf(size_t(T) * nv, -3, 3), bv = randf(size_t(T) * nv, -3, 3);
    auto zv = randf(size_t(T) * nv * D, -2, 2);
    // constants: a_neg [nv] at 3, dt_bias [nv] at 3 + nv, gnorm [128] at 3 + 2 nv
    auto cn = randf(3 + 2 * nv + D, 0.5f, 1.5f);
    for (uint32_t h = 0; h < nv; ++h)
        cn[3 + h] = -std::exp(randf(1, -2, 2)[0]), cn[3 + nv + h] = randf(1, -1, 1)[0];
    auto s0 = randf(size_t(nv) * D * D, -0.3f, 0.3f);
    auto o0 = randf(size_t(T) * nv * D);
    const Buffer *bq = c.buf("qkv", qkv), *ba = c.buf("a", av), *bb = c.buf("b", bv), *bz = c.buf("z", zv),
                 *bn = c.buf("cn", cn), *bs = c.buf("S", s0), *bo = c.buf("o", o0);
    Dispatch d;
    d.kernel = &c.dev.kernel("deltanet");
    d.params.u[0] = nk, d.params.u[1] = nv, d.params.u[2] = 3, d.params.u[3] = 3 + nv, d.params.u[4] = 3 + 2 * nv;
    d.params.u[5] = prefill ? 1 : 0;
    d.params.f[0] = float(eps), d.params.f[1] = float(l2eps), d.params.f[2] = float(std::sqrt(128.0));
    d.storage = {{bq}, {ba}, {bb}, {bz}, {bn}, {bs}, {bo}};
    d.groups = nv;
    c.run({d}, 0, 0, prefill ? cnt : 0);
    const uint32_t n = prefill ? cnt : 1;
    std::vector<double> S(s0.begin(), s0.end()), want(size_t(n) * nv * D);
    for (uint32_t t = 0; t < n; ++t)
        for (uint32_t h = 0; h < nv; ++h) {
            const uint32_t hk = h / (nv / nk);
            const float* row = &qkv[size_t(t) * ch];
            std::vector<double> q(D), k(D), o(D, 0.0);
            double sq = 0, sk = 0;
            for (uint32_t i = 0; i < D; ++i)
                sq += double(row[hk * D + i]) * row[hk * D + i], sk += double(row[nk * D + hk * D + i]) * row[nk * D + hk * D + i];
            for (uint32_t i = 0; i < D; ++i) {
                q[i] = row[hk * D + i] / std::sqrt(sq + l2eps) / std::sqrt(128.0);
                k[i] = row[nk * D + hk * D + i] / std::sqrt(sk + l2eps);
            }
            const double x = double(av[size_t(t) * nv + h]) + cn[3 + nv + h];
            const double g = cn[3 + h] * std::log1p(std::exp(x));
            const double beta = 1 / (1 + std::exp(-double(bv[size_t(t) * nv + h])));
            double* Sh = &S[size_t(h) * D * D];
            for (size_t i = 0; i < size_t(D) * D; ++i)
                Sh[i] *= std::exp(g);
            for (uint32_t j = 0; j < D; ++j) {
                double kv = 0;
                for (uint32_t i = 0; i < D; ++i)
                    kv += Sh[i * D + j] * k[i];
                const double delta = (row[2 * nk * D + h * D + j] - kv) * beta;
                for (uint32_t i = 0; i < D; ++i) {
                    Sh[i * D + j] += k[i] * delta;
                    o[j] += Sh[i * D + j] * q[i];
                }
            }
            double ss = 0;
            for (double y : o)
                ss += y * y;
            const double r = 1 / std::sqrt(ss / D + eps);
            for (uint32_t j = 0; j < D; ++j) {
                const double z = zv[size_t(t) * nv * D + h * D + j];
                want[(size_t(t) * nv + h) * D + j] = cn[3 + 2 * nv + j] * o[j] * r * z / (1 + std::exp(-z));
            }
        }
    const std::string tag = "deltanet nk" + std::to_string(nk) + " nv" + std::to_string(nv) + " n" + std::to_string(n);
    auto all = c.get<float>(bo, size_t(T) * nv * D);
    report(tag.c_str(), std::vector<float>(all.begin(), all.begin() + size_t(n) * nv * D), want, 2e-5);
    report((tag + " (state)").c_str(), c.get<float>(bs, size_t(nv) * D * D), S, 2e-5);
    check_untouched(tag.c_str(), all, o0, n, T, nv * D);
}

// the gated attention's output gate: y *= sigmoid(g) over n tokens of `len` values
void test_gate_mul(Ctx& c, uint32_t len, uint32_t T, uint32_t cnt, bool prefill) {
    auto y = randf(size_t(T) * len, -2, 2), g = randf(size_t(T) * len, -6, 6);
    const Buffer *by = c.buf("y", y), *bg = c.buf("g", g);
    Dispatch d;
    d.kernel = &c.dev.kernel("gate_mul");
    d.params.u[0] = len, d.params.u[1] = prefill ? 1 : 0;
    d.storage = {{by}, {bg}};
    d.groups = (T * len + 255) / 256;
    c.run({d}, 0, 0, prefill ? cnt : 0);
    const uint32_t n = prefill ? cnt : 1;
    std::vector<double> want;
    for (size_t i = 0; i < size_t(n) * len; ++i)
        want.push_back(y[i] / (1 + std::exp(-double(g[i]))));
    const std::string tag = "gate_mul len" + std::to_string(len) + " n" + std::to_string(n);
    auto all = c.get<float>(by, size_t(T) * len);
    report(tag.c_str(), std::vector<float>(all.begin(), all.begin() + size_t(n) * len), want, 1e-6);
    check_untouched(tag.c_str(), all, y, n, T, len);
}

// ==== Inkling-2 kernels. Each CPU reference is written from the HF code (transformers 5.24.0,
// models/inkling2_loop/modeling_inkling2_loop.py; line numbers below), in double unless a test says otherwise.

void check_exact(bool ok, const std::string& name, const std::string& detail) {
    std::printf("%-28s %s %s\n", name.c_str(), detail.c_str(), ok ? "OK" : "FAIL");
    if (!ok)
        ++failures;
}

// values in [from, to) of a buffer must still be `want` (a kernel wrote outside its range otherwise)
void check_kept(const char* name, const std::vector<float>& got, const std::vector<float>& want, size_t from,
                size_t to) {
    for (size_t i = from; i < to; ++i)
        if (got[i] != want[i]) {
            std::printf("  %s wrote outside its range (index %zu)\n", name, i);
            ++failures;
            return;
        }
}

// ---- D8 matvec_f32: nn.Linear with f32 weights: the router (HF 1158, 1167), the message gate projections (86-87,
// 94-95; forget and message weights adjacent = one dispatch of 2H rows), the relative-bias bank (258, 267: per head
// relative_states [d_rel] @ proj [d_rel][extent], the transposed form)
void test_matvec_f32(Ctx& c, uint32_t in, uint32_t rows, uint32_t nb, bool trans, bool add) {
    const uint32_t w_off = 5, x_off = 3, out_off = 7, tail = 4;
    auto w = randf(w_off + size_t(rows) * in);
    auto x = randf(x_off + size_t(nb) * in, -2, 2);
    auto y0 = randf(out_off + size_t(nb) * rows + tail);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", w), *by = c.buf("y", y0);
    Dispatch d;
    d.kernel = &c.dev.kernel("matvec_f32");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = out_off, d.params.u[3] = w_off;
    d.params.u[4] = (add ? 1u : 0u) | (trans ? 2u : 0u), d.params.u[5] = x_off, d.params.u[6] = nb;
    d.storage = {{bx}, {bw}, {by}};
    d.groups = nb * (trans ? (rows + 255) / 256 : (rows + 7) / 8);
    c.run({d}, 0, 0);
    auto all = c.get<float>(by, y0.size());
    std::vector<float> got(all.begin() + out_off, all.begin() + out_off + size_t(nb) * rows);
    std::vector<double> want(size_t(nb) * rows);
    for (uint32_t b = 0; b < nb; ++b)
        for (uint32_t r = 0; r < rows; ++r) {
            double acc = 0;
            for (uint32_t k = 0; k < in; ++k)
                acc += double(trans ? w[w_off + size_t(k) * rows + r] : w[w_off + size_t(r) * in + k]) *
                       x[x_off + size_t(b) * in + k];
            const size_t o = size_t(b) * rows + r;
            want[o] = (add ? y0[out_off + o] : 0.0) + acc;
        }
    const std::string name = std::string("matvec_f32 ") + (trans ? "T " : "") + std::to_string(in) + "->" +
                             std::to_string(rows) + " x" + std::to_string(nb) + (add ? " +=" : "");
    report(name.c_str(), got, want, 1e-5);
    check_kept(name.c_str(), all, y0, 0, out_off);
    check_kept(name.c_str(), all, y0, out_off + size_t(nb) * rows, all.size());
}

// ---- D9 qprep: Inkling2LoopScaledL2Clip (HF 190-202) and Inkling2LoopLogScaledL2Clip (223-236, log scale 205-220):
//   v = x * scale; v *= min(thr / (|v| + 1e-6), 1); full layers: v *= 1 + alpha * log(max((pos + 1) / n_floor, 1))
// Heads alternate small / large norms so the clip is both hit and not hit; head 2 is all zeros (norm 0).
void test_qprep(Ctx& c, uint32_t hd, uint32_t nh, uint32_t pos, bool logsc, float thr, float alpha, float nfloor) {
    const uint32_t s_off = 6, x_off = 4;
    std::vector<float> x(x_off + size_t(nh) * hd);
    for (uint32_t h = 0; h < nh; ++h) {
        const float m = h == 2 ? 0.f : (h % 2 ? 4.f : 0.5f);
        auto v = randf(hd, -m, m);
        std::copy(v.begin(), v.end(), x.begin() + x_off + size_t(h) * hd);
    }
    auto cn = randf(s_off + size_t(nh) * hd, 0.5f, 1.5f);
    const Buffer *bx = c.buf("x", x), *bn = c.buf("n", cn);
    Dispatch d;
    d.kernel = &c.dev.kernel("qprep");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = s_off, d.params.u[3] = logsc ? 1 : 0, d.params.u[4] = x_off;
    d.params.f[0] = thr, d.params.f[1] = alpha, d.params.f[2] = nfloor, d.params.f[3] = 1e-6f;
    d.storage = {{bx}, {bn}};
    d.groups = nh;
    c.run({d}, 0, pos);
    auto all = c.get<float>(bx, x.size());
    std::vector<float> got(all.begin() + x_off, all.end());
    std::vector<double> want(size_t(nh) * hd);
    uint32_t clipped = 0;
    const double tau = logsc ? 1.0 + double(alpha) * std::log(std::max((pos + 1.0) / nfloor, 1.0)) : 1.0;
    for (uint32_t h = 0; h < nh; ++h) {
        double ss = 0;
        std::vector<double> v(hd);
        for (uint32_t i = 0; i < hd; ++i) {
            v[i] = double(x[x_off + size_t(h) * hd + i]) * cn[s_off + size_t(h) * hd + i];
            ss += v[i] * v[i];
        }
        const double f = std::min(thr / (std::sqrt(ss) + 1e-6), 1.0);
        clipped += f < 1.0;
        for (uint32_t i = 0; i < hd; ++i)
            want[size_t(h) * hd + i] = v[i] * f * tau;
    }
    char name[96];
    std::snprintf(name, sizeof name, "qprep hd%u x%u pos %u%s (clip %u/%u)", hd, nh, pos, logsc ? " log" : "", clipped,
                  nh);
    report(name, got, want, 1e-5);
    if (clipped == 0 || clipped == nh) {
        std::printf("  %s: the clip must be both hit and not hit\n", name);
        ++failures;
    }
    check_kept(name, all, x, 0, x_off);
}

// ---- D10 / D17 / D18 sconv: Inkling2LoopShortConvolution's decode path (HF 362-393 with causal_conv1d_update
// 286-302), several tokens in a row so the state carries. The reference keeps HF's own cache form: conv_state of K
// columns (lazy_initialization / update_conv_state in cache_utils.py); the GPU keeps the K-1 columns the conv reads.
// ADD: the residual add that follows (HF 899-905 block residual, 909-910 the MLP residual).
void test_sconv(Ctx& c, uint32_t ch, uint32_t k, uint32_t steps, bool add) {
    const uint32_t w_off = 3, s_off = 5, x_off = 2, r_off = 1, km = k - 1;
    auto cn = randf(w_off + size_t(ch) * k);
    auto s0 = randf(s_off + size_t(ch) * km + 3, -2, 2);  // a state as left by earlier tokens
    const Buffer *bn = c.buf("n", cn), *bs = c.buf("s", s0);
    std::vector<std::vector<double>> hf(ch, std::vector<double>(k, 0.0));  // HF conv_state [C][K]
    for (uint32_t i = 0; i < ch; ++i)
        for (uint32_t j = 0; j < km; ++j)
            hf[i][1 + j] = s0[s_off + size_t(i) * km + j];  // HF's first column is never read again
    const float div = float(std::sqrt(double(k + 1)));
    const std::string tag = "sconv C" + std::to_string(ch) + " K" + std::to_string(k) + (add ? " +res" : "");
    for (uint32_t t = 0; t < steps; ++t) {
        auto x = randf(x_off + ch + 2, -3, 3);
        auto r = randf(r_off + ch, -1, 1);
        const Buffer *bx = c.buf("x", x), *br = c.buf("r", r);
        Dispatch d;
        d.kernel = &c.dev.kernel("sconv");
        d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = w_off, d.params.u[3] = s_off;
        d.params.u[4] = x_off, d.params.u[5] = add ? 1 : 0, d.params.u[6] = r_off;
        d.params.f[0] = div;
        d.storage = {{bx}, {bn}, {bs}, {br}};
        d.groups = (ch + 255) / 256;
        c.run({d}, 0, 7 + t);
        auto all = c.get<float>(bx, x.size());
        std::vector<float> got(all.begin() + x_off, all.begin() + x_off + ch);
        std::vector<double> want(ch);
        for (uint32_t i = 0; i < ch; ++i) {
            // hidden_states_new = cat(conv_state, x); conv_state = its last K columns; out = conv1d(...)[-1]
            std::vector<double> nw(hf[i]);
            nw.push_back(x[x_off + i]);
            hf[i].assign(nw.end() - k, nw.end());
            double o = 0;
            for (uint32_t j = 0; j < k; ++j)
                o += double(cn[w_off + size_t(i) * k + j]) * nw[1 + j];
            want[i] = (o + x[x_off + i]) / std::sqrt(double(k + 1)) + (add ? double(r[r_off + i]) : 0.0);
        }
        report((tag + " token " + std::to_string(t)).c_str(), got, want, 1e-5);
        check_kept(tag.c_str(), all, x, 0, x_off);
        check_kept(tag.c_str(), all, x, x_off + ch, all.size());
    }
    auto sall = c.get<float>(bs, s0.size());
    std::vector<float> got(sall.begin() + s_off, sall.begin() + s_off + size_t(ch) * km);
    std::vector<double> want(size_t(ch) * km);
    for (uint32_t i = 0; i < ch; ++i)
        for (uint32_t j = 0; j < km; ++j)
            want[size_t(i) * km + j] = hf[i][1 + j];
    report((tag + " (state)").c_str(), got, want, 0);
    check_kept((tag + " (state)").c_str(), sall, s0, 0, s_off);
    check_kept((tag + " (state)").c_str(), sall, s0, s_off + size_t(ch) * km, sall.size());
}

// ---- D12 kvstore: the key's Inkling2LoopL2Clip (HF 176-187), the value's Inkling2LoopUnweightedRMSNorm (67-76),
// as Inkling2LoopKeyValueProjection.norm applies them per head (509-513, 527-528), then the f16 store at the slot.
// Key heads alternate small / large norms (clip hit / not hit); value heads have very different scales.
void test_kvstore(Ctx& c, uint32_t hd, uint32_t nkv, uint32_t slots, uint32_t pos, uint32_t ring) {
    const uint32_t k_off = 3, v_off = 5;
    const float thr = 22.627416997969522f, eps = 1e-6f;
    std::vector<float> k(k_off + size_t(nkv) * hd), v(v_off + size_t(nkv) * hd);
    for (uint32_t h = 0; h < nkv; ++h) {
        auto a = randf(hd, h % 2 ? -8.f : -1.f, h % 2 ? 8.f : 1.f);
        auto b = randf(hd, -0.01f * float(1 + 30 * h), 0.01f * float(1 + 30 * h));
        std::copy(a.begin(), a.end(), k.begin() + k_off + size_t(h) * hd);
        std::copy(b.begin(), b.end(), v.begin() + v_off + size_t(h) * hd);
    }
    const size_t words = size_t(slots) * nkv * hd / 2;
    const Buffer *bk = c.buf("k", k), *bv = c.buf("v", v);
    const Buffer *bkc = c.buf("kc", nullptr, words * 4), *bvc = c.buf("vc", nullptr, words * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("kvstore");
    d.params.u[0] = hd, d.params.u[1] = nkv, d.params.u[2] = ring, d.params.u[3] = k_off, d.params.u[4] = v_off;
    d.params.f[0] = thr, d.params.f[1] = eps, d.params.f[2] = 1e-6f;
    d.storage = {{bk}, {bv}, {bkc}, {bvc}};
    d.groups = 2 * nkv;
    c.run({d}, 0, pos);
    const uint32_t slot = ring ? pos % ring : pos;
    std::vector<double> wk(size_t(nkv) * hd), wv(size_t(nkv) * hd);
    uint32_t clipped = 0;
    for (uint32_t h = 0; h < nkv; ++h) {
        double sk = 0, sv = 0;
        for (uint32_t i = 0; i < hd; ++i) {
            sk += double(k[k_off + size_t(h) * hd + i]) * k[k_off + size_t(h) * hd + i];
            sv += double(v[v_off + size_t(h) * hd + i]) * v[v_off + size_t(h) * hd + i];
        }
        const double fk = std::min(thr / (std::sqrt(sk) + 1e-6), 1.0), fv = 1.0 / std::sqrt(sv / hd + eps);
        clipped += fk < 1.0;
        for (uint32_t i = 0; i < hd; ++i) {
            wk[size_t(h) * hd + i] = k[k_off + size_t(h) * hd + i] * fk;
            wv[size_t(h) * hd + i] = v[v_off + size_t(h) * hd + i] * fv;
        }
    }
    auto dec = [&](const Buffer* b, std::vector<float>& at_slot, bool& rest_zero) {
        auto u = c.get<uint32_t>(b, words);
        rest_zero = true;
        for (size_t i = 0; i < words; ++i) {
            const size_t s = i / (size_t(nkv) * hd / 2);
            if (s == slot) {
                const size_t j = i - s * nkv * hd / 2;
                at_slot[2 * j] = f16::to_f32(uint16_t(u[i] & 0xffff));
                at_slot[2 * j + 1] = f16::to_f32(uint16_t(u[i] >> 16));
            } else if (u[i]) {
                rest_zero = false;
            }
        }
    };
    std::vector<float> gk(size_t(nkv) * hd), gv(size_t(nkv) * hd);
    bool zk, zv;
    dec(bkc, gk, zk);
    dec(bvc, gv, zv);
    char tag[96];
    std::snprintf(tag, sizeof tag, "kvstore hd%u kv%u pos %u%s", hd, nkv, pos,
                  ring ? (" ring " + std::to_string(ring)).c_str() : "");
    report((std::string(tag) + " K clip " + std::to_string(clipped) + "/" + std::to_string(nkv)).c_str(), gk, wk,
           1e-3);
    report((std::string(tag) + " V norm").c_str(), gv, wv, 1e-3);
    check_exact(zk && zv, std::string(tag), "(other slots untouched)");
    if (clipped == 0 || clipped == nkv) {
        std::printf("  %s: the key clip must be both hit and not hit\n", tag);
        ++failures;
    }
}

// ---- D19 router: Inkling2LoopTopKRouter.forward (HF 1163-1172): scores = sigmoid(logits) (f32), topk of
// scores + e_score_correction_bias (sorted=False), weights = gathered scores / (sum + 1e-20) * route_scale.
// The kernel orders the picks by falling rank, ties to the lower expert index (see the report for how this compares
// with OpenVINO CPU TopK and torch.topk).
struct RouterOut {
    std::vector<uint32_t> ids;
    std::vector<float> w;
};

RouterOut run_router(Ctx& c, const std::vector<float>& logits, const std::vector<float>& bias, uint32_t topk) {
    const uint32_t E = uint32_t(logits.size()), l_off = 3, b_off = 2, o_off = 4;
    std::vector<float> lb(l_off, 9.f), nb(b_off, 9.f);
    lb.insert(lb.end(), logits.begin(), logits.end());
    nb.insert(nb.end(), bias.begin(), bias.end());
    // the output: `uint ids[8]; float weights[8];` at o_off (the expert kernels' layout), two guard words after it
    const Buffer *bl = c.buf("l", lb), *bn = c.buf("n", nb), *bo = c.buf("o", nullptr, (o_off + 16 + 2) * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("router");
    d.params.u[0] = E, d.params.u[1] = topk, d.params.u[2] = l_off, d.params.u[3] = b_off, d.params.u[4] = o_off;
    d.params.f[0] = 1e-20f, d.params.f[1] = 8.0f;
    d.storage = {{bl}, {bn}, {bo}};
    c.run({d}, 0, 0);
    auto u = c.get<uint32_t>(bo, o_off + 16 + 2);
    RouterOut r;
    for (uint32_t s = 0; s < topk; ++s) {
        r.ids.push_back(u[o_off + s]);
        float f;
        std::memcpy(&f, &u[o_off + 8 + s], 4);
        r.w.push_back(f);
    }
    bool kept = true;  // nothing written before the output, after it, or in the unused slots
    for (uint32_t i = 0; i < o_off; ++i)
        kept &= u[i] == 0;
    for (uint32_t s = topk; s < 8; ++s)
        kept &= u[o_off + s] == 0 && u[o_off + 8 + s] == 0;
    kept &= u[o_off + 16] == 0 && u[o_off + 17] == 0;
    if (!kept) {
        std::printf("  router wrote outside its output range\n");
        ++failures;
    }
    return r;
}

// top-k ids by rank, falling, ties to the lower index; `f32`: scores and ranks rounded to f32 as the IR computes them
// on the CPU plugin, else in double
std::vector<uint32_t> ref_topk(const std::vector<float>& logits, const std::vector<float>& bias, uint32_t topk,
                               bool f32) {
    const size_t E = logits.size();
    std::vector<double> rank(E);
    for (size_t e = 0; e < E; ++e) {
        if (f32) {
            const float s = 1.f / (1.f + std::exp(-logits[e]));
            rank[e] = double(s + bias[e]);
        } else {
            rank[e] = 1.0 / (1.0 + std::exp(-double(logits[e]))) + double(bias[e]);
        }
    }
    std::vector<uint32_t> ids(E);
    for (size_t e = 0; e < E; ++e)
        ids[e] = uint32_t(e);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return rank[a] > rank[b]; });
    ids.resize(topk);
    return ids;
}

std::vector<double> ref_route_w(const std::vector<float>& logits, const std::vector<uint32_t>& ids) {
    std::vector<double> w;
    double sum = 0;
    for (uint32_t id : ids)
        sum += 1.0 / (1.0 + std::exp(-double(logits[id])));
    for (uint32_t id : ids)
        w.push_back(1.0 / (1.0 + std::exp(-double(logits[id]))) / (sum + 1e-20) * 8.0);
    return w;
}

std::string ids_str(const std::vector<uint32_t>& ids) {
    std::string s;
    for (uint32_t i : ids)
        s += (s.empty() ? "" : ",") + std::to_string(i);
    return s;
}

// one router case: ids must equal `want` exactly (order included), weights within 1e-6 of the double reference
void router_case(Ctx& c, const std::string& name, const std::vector<float>& logits, const std::vector<float>& bias,
                 const std::vector<uint32_t>& want) {
    RouterOut r = run_router(c, logits, bias, uint32_t(want.size()));
    const bool same = r.ids == want;
    check_exact(same, "router " + name, "ids " + ids_str(r.ids) + (same ? "" : " want " + ids_str(want)));
    if (same)
        report(("router " + name + " weights").c_str(), r.w, ref_route_w(logits, r.ids), 1e-6);
}

void test_router(Ctx& c) {
    const uint32_t E = 128, K = 8;
    // random logits and biases (no near ties): the double and the f32 reference agree
    for (int trial = 0; trial < 3; ++trial) {
        auto l = randf(E, -4, 4), b = randf(E, -0.1f, 0.1f);
        auto want = ref_topk(l, b, K, false);
        check_exact(want == ref_topk(l, b, K, true), "router ref", "(double and f32 references agree)");
        router_case(c, "random " + std::to_string(trial), l, b, want);
    }
    // exact ties across the 8th place: 6 clear winners, then 4 tied experts for 2 places -> the lower indices
    {
        std::vector<float> l(E, -3.f), b(E, 0.f);
        for (uint32_t e : {120u, 121u, 122u, 123u, 124u, 125u})
            l[e] = 5.f;
        for (uint32_t e : {99u, 7u, 41u, 40u})
            l[e] = 1.f;
        router_case(c, "exact ties at 8th", l, b, {120, 121, 122, 123, 124, 125, 7, 40});
    }
    // all experts equal: the first 8, weights 1.0 each
    router_case(c, "all equal", std::vector<float>(E, 0.25f), std::vector<float>(E, 0.f), {0, 1, 2, 3, 4, 5, 6, 7});
    // the tiny test model: 8 experts, top-2 (the weights still at slot 8 of the output)
    for (int trial = 0; trial < 3; ++trial) {
        auto l = randf(8, -4, 4), b = randf(8, -0.1f, 0.1f);
        router_case(c, "8 experts top-2 " + std::to_string(trial), l, b, ref_topk(l, b, 2, false));
    }
    // ties made by the bias: equal ranks from different scores pick by index; the weights still use the scores
    {
        std::vector<float> l(E, -3.f), b(E, 0.f);
        for (uint32_t e = 0; e < 7; ++e)
            l[60 + e] = 4.f;
        l[90] = -2.f, b[90] = 0.5f;  // rank sigmoid(-2) + 0.5 = 0.6192
        l[10] = 1.f, b[10] = -0.1f;  // rank 0.6311: above 90
        l[30] = -1.f, b[30] = 0.f;   // rank 0.2689: below both
        router_case(c, "bias ranks", l, b, {60, 61, 62, 63, 64, 65, 66, 10});
        b[90] = 0.6f;  // now 0.7192: 90 beats 10, and its weight uses sigmoid(-2) only
        router_case(c, "bias ranks 2", l, b, {60, 61, 62, 63, 64, 65, 66, 90});
    }
    // near tie decided by the bias: experts 30 and 50 have the same logit; 50's bias is 2e-7 higher (about 3 ulps of
    // the rank), so 50 wins the 8th place although its index is higher
    {
        std::vector<float> l(E, -3.f), b(E, 0.f);
        for (uint32_t e = 0; e < 7; ++e)
            l[100 + e] = 4.f;
        l[30] = l[50] = 0.7f;
        b[50] = 2e-7f;
        auto want = ref_topk(l, b, K, true);
        check_exact(want == ref_topk(l, b, K, false) && want.back() == 50, "router ref", "(near tie by bias: 50)");
        router_case(c, "near tie by bias", l, b, want);
    }
    // Near ties below f32 resolution: which of two experts whose f32 ranks are within a few ulps gets picked depends
    // on the last bit of each implementation's sigmoid (GPU exp, OpenVINO CPU's vectorized exp, std::exp all
    // differ), so no implementation can match another there. The kernel must still pick a valid top 8: every picked
    // expert's exact (double) rank at least every unpicked one's minus a few f32 ulps, in falling order within that
    // tolerance. The counts of exact agreement with an f32 std::exp reference are printed (risk 3, measured).
    // Case: 50's logit is one f32 ulp above 30's, both competing for the 8th place.
    {
        std::vector<float> l(E, -3.f), b(E, 0.f);
        for (uint32_t e = 0; e < 7; ++e)
            l[100 + e] = 4.f;
        l[30] = 0.7f;
        l[50] = std::nextafter(0.7f, 1.f);
        auto d = ref_topk(l, b, K, false), f = ref_topk(l, b, K, true);
        RouterOut r = run_router(c, l, b, K);
        const uint32_t last = r.ids.back();
        std::vector<uint32_t> first7(r.ids.begin(), r.ids.end() - 1);
        check_exact(first7 == std::vector<uint32_t>(d.begin(), d.end() - 1) && (last == 30 || last == 50),
                    "router near tie by logit",
                    "8th = " + std::to_string(last) + " (double ref " + std::to_string(d.back()) + ", f32 std::exp ref " +
                        std::to_string(f.back()) + ")");
    }
    // many random near-tie draws: 16 experts share 3 logit values (+ 0..2 ulps), biases 0 or 1-2e-7
    {
        int invalid = 0, same_f32 = 0, f32_vs_double = 0;
        const int trials = 300;
        for (int t = 0; t < trials; ++t) {
            auto l = randf(E, -6, -2), b = std::vector<float>(E, 0.f);
            std::uniform_int_distribution<int> de(0, E - 1), dv(0, 2), du(0, 2);
            const float base[3] = {0.3f, 0.31f, 1.2f};
            for (int j = 0; j < 16; ++j) {
                const int e = de(rng);
                float v = base[dv(rng)];
                for (int u = du(rng); u > 0; --u)
                    v = std::nextafter(v, 2.f);
                l[e] = v;
                if (t % 2)
                    b[e] = float(du(rng)) * 1e-7f;
            }
            auto f = ref_topk(l, b, K, true);
            f32_vs_double += f != ref_topk(l, b, K, false);
            RouterOut r = run_router(c, l, b, K);
            same_f32 += r.ids == f;
            std::vector<double> rank(E);
            for (uint32_t e = 0; e < E; ++e)
                rank[e] = 1.0 / (1.0 + std::exp(-double(l[e]))) + double(b[e]);
            const double tol = 8 * 1.2e-7;  // 8 ulps of a rank in [1, 2)
            std::vector<bool> picked(E, false);
            bool ok = true;
            for (uint32_t s = 0; s < K; ++s) {
                ok &= r.ids[s] < E && !picked[r.ids[s]];
                if (r.ids[s] < E)
                    picked[r.ids[s]] = true;
                if (s && r.ids[s] < E && r.ids[s - 1] < E)
                    ok &= rank[r.ids[s]] <= rank[r.ids[s - 1]] + tol;
            }
            double min_in = 1e300, max_out = -1e300;
            for (uint32_t e = 0; e < E; ++e) {
                if (picked[e])
                    min_in = std::min(min_in, rank[e]);
                else
                    max_out = std::max(max_out, rank[e]);
            }
            ok &= max_out <= min_in + tol;
            if (!ok) {
                if (invalid < 3)
                    std::printf("  near-tie draw %d: got %s (f32 ref %s)\n", t, ids_str(r.ids).c_str(), ids_str(f).c_str());
                ++invalid;
            }
        }
        check_exact(invalid == 0, "router near-tie draws",
                    std::to_string(trials) + " draws: " + std::to_string(invalid) + " invalid, " +
                        std::to_string(same_f32) + " identical to the f32 std::exp ref (which differs from double in " +
                        std::to_string(f32_vs_double) + ")");
    }
    // the router as recorded: matvec_f32 logits (router weight [128][2304]) then router, against a double reference
    {
        const uint32_t H = 2304;
        auto x = randf(H, -2, 2), w = randf(size_t(E) * H, -0.05f, 0.05f), b = randf(E, -0.05f, 0.05f);
        std::vector<float> cn(b);  // bias at 0, router weight at E
        cn.insert(cn.end(), w.begin(), w.end());
        const Buffer *bx = c.buf("x", x), *bn = c.buf("n", cn), *bl = c.buf("l", nullptr, E * 4);
        const Buffer* bo = c.buf("o", nullptr, 2 * K * 4);
        Dispatch m;
        m.kernel = &c.dev.kernel("matvec_f32");
        m.params.u[0] = H, m.params.u[1] = E, m.params.u[2] = 0, m.params.u[3] = E, m.params.u[4] = 0;
        m.params.u[5] = 0, m.params.u[6] = 1;
        m.storage = {{bx}, {bn}, {bl}};
        m.groups = E / 8;
        Dispatch r;
        r.kernel = &c.dev.kernel("router");
        r.params.u[0] = E, r.params.u[1] = K, r.params.u[2] = 0, r.params.u[3] = 0, r.params.u[4] = 0;
        r.params.f[0] = 1e-20f, r.params.f[1] = 8.0f;
        r.storage = {{bl}, {bn}, {bo}};
        c.run({m, r}, 0, 0);
        std::vector<double> ld(E);
        std::vector<float> lf(E);
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0;
            for (uint32_t i = 0; i < H; ++i)
                acc += double(w[size_t(e) * H + i]) * x[i];
            ld[e] = acc, lf[e] = float(acc);
        }
        auto want = ref_topk(lf, b, K, false);
        auto u = c.get<uint32_t>(bo, 2 * K);
        std::vector<uint32_t> ids(u.begin(), u.begin() + K);
        std::vector<float> wt(K);
        std::memcpy(wt.data(), u.data() + K, K * 4);
        check_exact(ids == want, "router after matvec_f32", "ids " + ids_str(ids));
        report("router after matvec_f32 weights", wt, ref_route_w(lf, want), 1e-5);
    }
}

// ---- D26 softcap: Inkling2LoopSoftcap (HF 751-757) on the logits (1534-1535): tanh(x / 30) * 30
void test_softcap(Ctx& c, uint32_t len) {
    const uint32_t off = 5, tail = 3;
    auto y = randf(off + len + tail, -200, 200);
    const float special[] = {0.f, 1e-7f, -1e-7f, 0.03f, -0.03f, 30.f, -30.f, 89.f, -89.f, 1e4f, -1e4f, 3e38f, -3e38f};
    for (size_t i = 0; i < sizeof special / sizeof *special; ++i)
        y[off + 1 + 7 * i] = special[i];
    for (uint32_t i = 0; i < len; i += 997)  // a slow sweep over the whole range
        y[off + i] = -3000.f + 6000.f * float(i) / float(len);
    const Buffer* by = c.buf("y", y);
    Dispatch d;
    d.kernel = &c.dev.kernel("softcap");
    d.params.u[0] = len, d.params.u[1] = off, d.params.f[0] = 30.f;
    d.storage = {{by}};
    d.groups = (len + 255) / 256;
    c.run({d}, 0, 0);
    auto all = c.get<float>(by, y.size());
    std::vector<float> got(all.begin() + off, all.begin() + off + len);
    std::vector<double> want(len);
    for (uint32_t i = 0; i < len; ++i)
        want[i] = std::tanh(double(y[off + i]) / 30.0) * 30.0;
    report(("softcap 30 n=" + std::to_string(len)).c_str(), got, want, 5e-7);  // tolerance x |ref| max (30)
    check_kept("softcap", all, y, 0, off);
    check_kept("softcap", all, y, off + len, all.size());
}

// ---- D11 dynconv: Inkling2LoopDynamicShortConvolution (HF 396-455) for one token at a time: taps
// static_weight.T.view(heads, -1, K) + weight_proj(input).view(heads, 1, K), windows flipped so tap l is l tokens
// back (446), (sum + x) / sqrt(2K + 1) (454); the state is the conv cache (update_conv_state)
void test_dynconv(Ctx& c, uint32_t ch, uint32_t nh, uint32_t k, uint32_t steps) {
    const uint32_t w_off = 4, s_off = 3, x_off = 2, d_off = 5, km = k - 1;
    auto cn = randf(w_off + size_t(k) * ch, -0.5f, 0.5f);  // static_weight [K][C]
    auto s0 = randf(s_off + size_t(ch) * km + 2, -2, 2);
    const Buffer *bn = c.buf("n", cn), *bs = c.buf("s", s0);
    std::vector<std::vector<double>> st(ch);  // the last K-1 inputs, oldest first
    for (uint32_t i = 0; i < ch; ++i)
        for (uint32_t j = 0; j < km; ++j)
            st[i].push_back(s0[s_off + size_t(i) * km + j]);
    const std::string tag = "dynconv C" + std::to_string(ch) + " H" + std::to_string(nh) + " K" + std::to_string(k);
    for (uint32_t t = 0; t < steps; ++t) {
        auto x = randf(x_off + ch + 1, -3, 3);
        auto dw = randf(d_off + size_t(nh) * k, -1, 1);  // weight_proj output [heads * K]
        const Buffer *bx = c.buf("x", x), *bd = c.buf("d", dw);
        Dispatch d;
        d.kernel = &c.dev.kernel("dynconv");
        d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = nh, d.params.u[3] = w_off;
        d.params.u[4] = s_off, d.params.u[5] = d_off, d.params.u[6] = x_off;
        d.params.f[0] = float(std::sqrt(double(2 * k + 1)));
        d.storage = {{bx}, {bn}, {bd}, {bs}};
        d.groups = (ch + 255) / 256;
        c.run({d}, 0, t);
        auto all = c.get<float>(bx, x.size());
        std::vector<float> got(all.begin() + x_off, all.begin() + x_off + ch);
        std::vector<double> want(ch);
        const uint32_t per = ch / nh;
        for (uint32_t i = 0; i < ch; ++i) {
            // context = cat(state, x); windows[..., lag] = context[K-1-lag]
            std::vector<double> ctx(st[i]);
            ctx.push_back(x[x_off + i]);
            double o = 0;
            for (uint32_t l = 0; l < k; ++l) {
                const double wl = double(cn[w_off + size_t(l) * ch + i]) + dw[d_off + (i / per) * k + l];
                o += wl * ctx[km - l];
            }
            want[i] = (o + x[x_off + i]) / std::sqrt(double(2 * k + 1));
            st[i].assign(ctx.end() - km, ctx.end());
        }
        report((tag + " token " + std::to_string(t)).c_str(), got, want, 1e-5);
        check_kept(tag.c_str(), all, x, 0, x_off);
        check_kept(tag.c_str(), all, x, x_off + ch, all.size());
    }
    auto sall = c.get<float>(bs, s0.size());
    std::vector<float> got(sall.begin() + s_off, sall.begin() + s_off + size_t(ch) * km);
    std::vector<double> want;
    for (uint32_t i = 0; i < ch; ++i)
        want.insert(want.end(), st[i].begin(), st[i].end());
    report((tag + " (state)").c_str(), got, want, 0);
    check_kept((tag + " (state)").c_str(), sall, s0, 0, s_off);
    check_kept((tag + " (state)").c_str(), sall, s0, s_off + size_t(ch) * km, sall.size());
}

// ---- D3 / D4 blockres: Inkling2LoopBlockAttentionResidual (HF 828-853) and Inkling2LoopMessageAttentionResidual
// (145-173): stacked = cat(block_states, partial); unweighted RMSNorm (67-76, eps 1e-6); eager_attention_forward
// (111-142) with the learned queries, keys = values = the normed stack, scaling H^-0.5, f32 softmax
void test_blockres(Ctx& c, uint32_t H, uint32_t nb, uint32_t nq, float qmag) {
    const uint32_t bs_off = 3, p_off = 5, q_off = 7, o_off = 2, tail = 3;
    std::vector<float> bsv(bs_off);
    for (uint32_t n = 0; n < nb; ++n) {
        auto r = randf(H, -0.7f * (n + 1), 0.7f * (n + 1));
        bsv.insert(bsv.end(), r.begin(), r.end());
    }
    bsv.push_back(1.f);  // a non-empty buffer when nb = 0
    auto part = randf(p_off + H, -5, 5);
    auto cn = randf(q_off + size_t(nq) * H, -qmag, qmag);
    auto o0 = randf(o_off + size_t(nq) * H + tail);
    const Buffer *bb = c.buf("bs", bsv), *bp = c.buf("p", part), *bn = c.buf("n", cn), *bo = c.buf("o", o0);
    const float scale = float(1.0 / std::sqrt(double(H)));
    Dispatch d;
    d.kernel = &c.dev.kernel("blockres");
    d.params.u[0] = H, d.params.u[1] = nb, d.params.u[2] = nq, d.params.u[3] = bs_off;
    d.params.u[4] = p_off, d.params.u[5] = q_off, d.params.u[6] = o_off;
    d.params.f[0] = 1e-6f, d.params.f[1] = scale;
    d.storage = {{bb}, {bp}, {bn}, {bo}};
    c.run({d}, 0, 0);
    auto all = c.get<float>(bo, o0.size());
    std::vector<float> got(all.begin() + o_off, all.begin() + o_off + size_t(nq) * H);
    // reference
    const uint32_t N = nb + 1;
    std::vector<std::vector<double>> s(N, std::vector<double>(H));
    for (uint32_t n = 0; n < N; ++n) {
        double ss = 0;
        for (uint32_t i = 0; i < H; ++i) {
            const double v = n < nb ? bsv[bs_off + size_t(n) * H + i] : part[p_off + i];
            s[n][i] = v;
            ss += v * v;
        }
        const double r = 1.0 / std::sqrt(ss / H + 1e-6);
        for (auto& v : s[n])
            v *= r;
    }
    std::vector<double> want(size_t(nq) * H);
    double pmax = 0;
    for (uint32_t q = 0; q < nq; ++q) {
        std::vector<double> a(N);
        double m = -1e300;
        for (uint32_t n = 0; n < N; ++n) {
            double dt = 0;
            for (uint32_t i = 0; i < H; ++i)
                dt += double(cn[q_off + size_t(q) * H + i]) * s[n][i];
            a[n] = dt / std::sqrt(double(H));
            m = std::max(m, a[n]);
        }
        double sum = 0;
        for (auto& v : a)
            sum += (v = std::exp(v - m));
        for (uint32_t n = 0; n < N; ++n) {
            pmax = std::max(pmax, a[n] / sum);
            for (uint32_t i = 0; i < H; ++i)
                want[size_t(q) * H + i] += a[n] / sum * s[n][i];
        }
    }
    char name[96];
    std::snprintf(name, sizeof name, "blockres H%u blocks %u q%u (max p %.3f)", H, nb, nq, pmax);
    report(name, got, want, 1e-5);
    check_kept(name, all, o0, 0, o_off);
    check_kept(name, all, o0, o_off + size_t(nq) * H, all.size());
    // the output's exact bits (FNV-1a), to compare two builds of the shader bit for bit on the same inputs
    uint64_t h = 1469598103934665603ull;
    for (float f : got) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        for (int k = 0; k < 4; ++k)
            h = (h ^ ((u >> (8 * k)) & 0xffu)) * 1099511628211ull;
    }
    std::printf("  bits %016llx %s\n", (unsigned long long)h, name);
}

// ---- D5 msg_gate: Inkling2LoopMessageGate (HF 79-96) as recorded: msg_gate prep (the two unweighted RMSNorms,
// concatenated), the u8 down_proj (matvec_zp), the f32 forget / message projections (one matvec_f32 over both,
// adjacent), msg_gate mix ((1 - tanh f) * h + tanh g * m). `inplace`: the mix writes over h.
void test_msg_gate(Ctx& c, uint32_t H, uint32_t rank, bool inplace) {
    const uint32_t h_off = 3, m_off = 1, y_off = inplace ? h_off : 2, w_off = 5;
    auto h = randf(h_off + H + 2, -3, 3), m = randf(m_off + H, -0.2f, 0.2f);
    ZWeight down = make_zweight(rank, 2 * H, 0);
    ScaleZp sz;
    const uint32_t soff = sz.add(down, 3);
    auto cn = randf(w_off + size_t(2) * H * rank, -0.004f, 0.004f);  // forget [H][rank], then message [H][rank]
    auto y0 = randf(y_off + H + 2);
    const Buffer *bh = c.buf("h", h), *bm = c.buf("m", m), *bn = c.buf("n", cn);
    const Buffer *bw = c.buf("w", down.bytes), *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words());
    const Buffer *bzin = c.buf("zin", nullptr, 2 * H * 4), *bzr = c.buf("zr", nullptr, rank * 4);
    const Buffer* bfg = c.buf("fg", nullptr, 2 * H * 4);
    const Buffer* by = inplace ? bh : c.buf("y", y0);
    std::vector<Dispatch> ds(4);
    ds[0].kernel = &c.dev.kernel("msg_gate");
    ds[0].params.u[0] = H, ds[0].params.u[1] = 0, ds[0].params.u[2] = h_off, ds[0].params.u[3] = m_off;
    ds[0].params.u[4] = 0, ds[0].params.u[5] = 0, ds[0].params.f[0] = 1e-6f;
    ds[0].storage = {{bh}, {bm}, {bfg}, {bzin}};
    ds[1].kernel = &c.dev.kernel("matvec_zp");
    ds[1].params.u[0] = 2 * H, ds[1].params.u[1] = rank, ds[1].params.u[2] = 0, ds[1].params.u[3] = soff;
    ds[1].storage = {{bzin}, {bw}, {bs}, {bzr}, {bz}};
    ds[1].groups = (rank + 7) / 8;
    ds[2].kernel = &c.dev.kernel("matvec_f32");
    ds[2].params.u[0] = rank, ds[2].params.u[1] = 2 * H, ds[2].params.u[2] = 0, ds[2].params.u[3] = w_off;
    ds[2].params.u[6] = 1;
    ds[2].storage = {{bzr}, {bn}, {bfg}};
    ds[2].groups = (2 * H + 7) / 8;
    ds[3].kernel = &c.dev.kernel("msg_gate");
    ds[3].params.u[0] = H, ds[3].params.u[1] = 1, ds[3].params.u[2] = h_off, ds[3].params.u[3] = m_off;
    ds[3].params.u[4] = 0, ds[3].params.u[5] = y_off, ds[3].params.f[0] = 1e-6f;
    ds[3].storage = {{bh}, {bm}, {bfg}, {by}};
    ds[3].groups = (H + 255) / 256;
    c.run(ds, 0, 0);
    // reference (HF 89-96)
    double sh = 0, sm = 0;
    for (uint32_t i = 0; i < H; ++i)
        sh += double(h[h_off + i]) * h[h_off + i], sm += double(m[m_off + i]) * m[m_off + i];
    const double rh = 1.0 / std::sqrt(sh / H + 1e-6), rm = 1.0 / std::sqrt(sm / H + 1e-6);
    std::vector<double> zin(2 * H);
    std::vector<float> zin_f(2 * H);
    for (uint32_t i = 0; i < H; ++i) {
        zin[i] = h[h_off + i] * rh, zin[H + i] = m[m_off + i] * rm;
        zin_f[i] = float(zin[i]), zin_f[H + i] = float(zin[H + i]);
    }
    std::vector<double> z(rank);
    for (uint32_t r = 0; r < rank; ++r)
        for (uint32_t i = 0; i < 2 * H; ++i)
            z[r] += down.w(r, i) * zin[i];
    std::vector<double> want(H);
    double fmax = 0;
    for (uint32_t i = 0; i < H; ++i) {
        double fa = 0, ga = 0;
        for (uint32_t r = 0; r < rank; ++r) {
            fa += double(cn[w_off + size_t(i) * rank + r]) * z[r];
            ga += double(cn[w_off + size_t(H + i) * rank + r]) * z[r];
        }
        const double f = std::tanh(fa), g = std::tanh(ga);
        fmax = std::max(fmax, std::fabs(f));
        want[i] = (1 - f) * h[h_off + i] + g * m[m_off + i];
    }
    const std::string tag = "msg_gate H" + std::to_string(H) + " r" + std::to_string(rank) + (inplace ? " in place" : "");
    report((tag + " prep").c_str(), c.get<float>(bzin, 2 * H), zin, 1e-5);
    report((tag + " down_proj").c_str(), c.get<float>(bzr, rank), z, 1e-5);
    auto all = c.get<float>(by, inplace ? h.size() : y0.size());
    std::vector<float> got(all.begin() + y_off, all.begin() + y_off + H);
    char name[128];
    std::snprintf(name, sizeof name, "%s out (max|tanh f| %.2f)", tag.c_str(), fmax);
    report(name, got, want, 1e-5);
    const auto& before = inplace ? h : y0;
    check_kept(name, all, before, 0, y_off);
    check_kept(name, all, before, y_off + H, all.size());
}

// ---- Inkling attention (D13 relative-position bias, D14 sink, D15 attention). The CPU references follow the HF
// code (transformers 5.24.0, models/inkling2_loop/modeling_inkling2_loop.py), not the kernels:
//   Inkling2LoopRelativePositionBias.forward (239-270): relative_states = linear(h).view(.., NH, DR), then the norm:
//     ScaledL2Clip (195-202; sliding layers) x = states * scale; x *= clamp(thr / (|x| + 1e-6), max=1), or
//     LogScaledL2Clip (225-236; full layers): the same, then LogScale (205-220): x *= 1 + alpha * log(clamp((pos + 1)
//     / n_floor, min=1)); rel_logits = x @ proj [DR, REL]; bias = rel_logits[clamp(dist, 0, REL - 1)], 0 where
//     dist < 0 or dist >= REL; dist = q_pos - kv_pos (get_relative_distance, 1249-1268).
//   eager_attention_forward (110-142): w = q.k * scaling + position_bias + attention_mask (bias not scaled); sinks
//     (sink_proj(h), unscaled) concatenated as one extra logit, softmax over keys + sink, the sink column dropped.
//   Masks (1332-1344, masking_utils.py sliding_window_overlay): full = causal (kv <= q); sliding = causal and
//     kv > q - sliding_window, so the window is the last 1024 positions including the query's own.
//   scaling = head_dim ** -0.5 (558, 651); rel_extent = sliding_window_size on sliding layers, config.rel_extent on
//     full layers (557, 650).
struct RelRef {
    std::vector<double> logits;  // [nh][rel]
};

RelRef relbias_ref(const std::vector<float>& r, const std::vector<float>& scale, const std::vector<float>& proj,
                   uint32_t nh, uint32_t dr, uint32_t rel, uint32_t pos, float clip, float alpha, float nfloor) {
    RelRef out;
    out.logits.assign(size_t(nh) * rel, 0.0);
    for (uint32_t h = 0; h < nh; ++h) {
        std::vector<double> x(dr);
        double ss = 0;
        for (uint32_t k = 0; k < dr; ++k) {
            x[k] = double(r[h * dr + k]) * scale[h * dr + k];
            ss += x[k] * x[k];
        }
        const double f = std::min(double(clip) / (std::sqrt(ss) + 1e-6), 1.0);
        const double tau = alpha != 0 ? 1.0 + alpha * std::log(std::max((double(pos) + 1) / nfloor, 1.0)) : 1.0;
        for (auto& v : x)
            v = v * f * tau;
        for (uint32_t d = 0; d < rel; ++d) {
            double acc = 0;
            for (uint32_t k = 0; k < dr; ++k)
                acc += x[k] * proj[size_t(k) * rel + d];
            out.logits[size_t(h) * rel + d] = acc;
        }
    }
    return out;
}

Dispatch relbias_dispatch(Ctx& c, const Buffer* br, const Buffer* bs, const Buffer* bp, const Buffer* bb, uint32_t nh,
                          uint32_t dr, uint32_t rel, float clip, float alpha, float nfloor) {
    Dispatch d;
    d.kernel = &c.dev.kernel("relbias");
    d.params.u[0] = nh, d.params.u[1] = dr, d.params.u[2] = rel;
    d.params.f[0] = clip, d.params.f[1] = alpha, d.params.f[2] = nfloor;
    d.storage = {{br}, {bs}, {bp}, {bb}};
    d.groups = nh * ((rel + 255) / 256);
    return d;
}

// relbias alone. `big`: relative states far above the clip threshold (the clip is hit) or well below it.
void test_relbias(Ctx& c, uint32_t nh, uint32_t dr, uint32_t rel, uint32_t pos, float alpha, float nfloor, bool big) {
    const size_t mark = c.owned.size();
    const float clip = 8.f;
    // big: |r| in [10, 12] with a random sign, so |r * scale| >= 5 per element and every head's norm is >= 10 > 8
    auto r = randf(size_t(nh) * dr, big ? 10.f : -0.3f, big ? 12.f : 0.3f);
    if (big)
        for (auto& v : r)
            v = randf(1)[0] < 0 ? -v : v;
    auto scale = randf(size_t(nh) * dr, 0.5f, 1.5f);
    auto proj = randf(size_t(dr) * rel, -1.f, 1.f);
    const Buffer *br = c.buf("r", r), *bs = c.buf("rs", scale), *bp = c.buf("proj", proj);
    const Buffer* bb = c.buf("bias", nullptr, size_t(nh) * rel * 4);
    c.run({relbias_dispatch(c, br, bs, bp, bb, nh, dr, rel, clip, alpha, nfloor)}, 0, pos);
    RelRef ref = relbias_ref(r, scale, proj, nh, dr, rel, pos, clip, alpha, nfloor);
    // how many heads hit the clip (the case must exercise what it claims)
    uint32_t hit = 0;
    for (uint32_t h = 0; h < nh; ++h) {
        double ss = 0;
        for (uint32_t k = 0; k < dr; ++k)
            ss += std::pow(double(r[h * dr + k]) * scale[h * dr + k], 2);
        hit += std::sqrt(ss) + 1e-6 > clip;
    }
    if ((big && hit != nh) || (!big && hit != 0)) {
        std::printf("  relbias case does not test what it claims: %u of %u heads clipped\n", hit, nh);
        ++failures;
    }
    const std::string name = "relbias " + std::to_string(nh) + "x" + std::to_string(dr) + " rel " + std::to_string(rel) +
                             " pos " + std::to_string(pos) + (alpha != 0 ? " log" : "") + (big ? " clip" : " noclip");
    report(name.c_str(), c.get<float>(bb, size_t(nh) * rel), ref.logits, 1e-5);
    c.release_from(mark);
}

// relbias + Inkling attention as the engine would record them at one position: single-pass attn_ink, or
// attn_split_ink + attn_merge_ink (`splits` > 0 overrides the plan's split count). win 0 = full attention (log-scaled
// rel states, alpha), else a sliding window of `win` positions (no log scaling). ring: the KV buffer holds `slots`
// slots used as a ring (position p in slot p % slots, older positions overwritten), else `slots` = n_ctx positions.
// sink_mode: 0 random in [-3, 3], 1 large (+30: absorbs nearly everything), 2 very negative (-1e4: no effect).
void test_attn_ink(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t slots, uint32_t pos, uint32_t win,
                   uint32_t rel, uint32_t dr, bool ring, bool single, uint32_t splits = 0, int sink_mode = 0,
                   float nfloor = 8192.f) {
    const size_t mark = c.owned.size();
    const float clip = 8.f, alpha = win ? 0.f : 0.1f;
    const uint32_t L = pos + 1;  // positions 0 .. pos exist
    // q, k as the model produces them (L2-clipped to about 22.6), random v
    auto q = randf(size_t(nh) * hd, -1, 1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kpos(size_t(L) * nkv * hd), vpos(kpos.size());
    for (size_t i = 0; i < kpos.size(); ++i)
        kpos[i] = f16::from_f32(nd(rng) * 2.f), vpos[i] = f16::from_f32(nd(rng));
    std::vector<uint16_t> kc(size_t(slots) * nkv * hd, 0), vc(kc.size(), 0);
    for (uint32_t t = 0; t < L; ++t) {
        if (!ring && t >= slots)
            break;
        const size_t s = ring ? t % slots : t;
        std::memcpy(&kc[s * nkv * hd], &kpos[size_t(t) * nkv * hd], nkv * hd * 2);
        std::memcpy(&vc[s * nkv * hd], &vpos[size_t(t) * nkv * hd], nkv * hd * 2);
    }
    auto r = randf(size_t(nh) * dr, -3.f, 3.f);  // some heads clipped, some not
    auto rscale = randf(size_t(nh) * dr, 0.5f, 1.5f);
    auto proj = randf(size_t(dr) * rel, -1.f, 1.f);
    std::vector<float> sink(nh);
    for (auto& v : sink)
        v = sink_mode == 1 ? 30.f : sink_mode == 2 ? -1e4f : randf(1, -3.f, 3.f)[0];
    const float scale = 1.f / std::sqrt(float(hd));
    const Buffer *bq = c.buf("q", q), *bk = c.buf("kc", kc), *bv = c.buf("vc", vc);
    const Buffer *br = c.buf("r", r), *brs = c.buf("rs", rscale), *bpj = c.buf("proj", proj), *bsk = c.buf("sink", sink);
    const Buffer* bb = c.buf("bias", nullptr, size_t(nh) * rel * 4);
    const Buffer* bo = c.buf("o", nullptr, size_t(nh) * hd * 4);
    std::vector<Dispatch> ds{relbias_dispatch(c, br, brs, bpj, bb, nh, dr, rel, clip, alpha, nfloor)};
    // the plan covers the most keys one query sees: the window on sliding layers, else the cache
    const uint32_t max_keys = win ? std::min(win, ring ? win : slots) : slots;
    AttnPlan ap = attn_plan(hd, nh, nkv, max_keys);
    if (splits) {
        ap.splits = splits;
        ap.split_workgroups = nkv * ap.groups_per_kv * splits;
        ap.part_floats = uint64_t(nh) * splits * (hd + 2);
    }
    const Buffer* bp = c.buf("part", nullptr, ap.part_floats * 4);
    Params pr;
    pr.u[0] = hd, pr.u[1] = nh, pr.u[2] = nkv, pr.u[3] = ap.splits, pr.u[4] = ap.heads_per_group;
    pr.u[5] = win, pr.u[6] = rel, pr.u[7] = ring ? slots : 0;
    pr.f[0] = scale;
    if (single) {
        Dispatch a;
        a.kernel = &c.dev.kernel("attn_ink");
        a.params = pr;
        a.storage = {{bq}, {bk}, {bv}, {bo}, {bb}, {bsk}};
        a.groups = nh;
        ds.push_back(a);
    } else {
        Dispatch d;
        d.kernel = &c.dev.kernel("attn_split_ink");
        d.params = pr;
        d.storage = {{bq}, {bk}, {bv}, {bp}, {bb}};
        d.groups = ap.split_workgroups;
        Dispatch m;
        m.kernel = &c.dev.kernel("attn_merge_ink");
        m.params = pr;
        m.storage = {{bp}, {bo}, {bsk}};
        m.groups = nh;
        ds.push_back(d);
        ds.push_back(m);
    }
    c.run(ds, 0, pos);
    // reference, in the HF order: logits = q.k * scaling + bias + mask; softmax over [logits, sink]; drop the sink
    RelRef rb = relbias_ref(r, rscale, proj, nh, dr, rel, pos, clip, alpha, nfloor);
    std::vector<double> want;
    double sink_mass = 0;  // the largest share of probability the sink took (the case checks what it claims)
    for (uint32_t h = 0; h < nh; ++h) {
        const uint32_t kvh = h / (nh / nkv);
        std::vector<double> w(L);
        std::vector<bool> keep(L);
        double m = sink[h];
        for (uint32_t t = 0; t < L; ++t) {
            const int64_t dist = int64_t(pos) - int64_t(t);
            keep[t] = win ? dist < int64_t(win) : true;  // causal holds: t <= pos
            if (!keep[t])
                continue;
            double acc = 0;
            for (uint32_t i = 0; i < hd; ++i)
                acc += double(q[h * hd + i]) * f16::to_f32(kpos[(size_t(t) * nkv + kvh) * hd + i]);
            const double bias = dist >= 0 && dist < int64_t(rel) ? rb.logits[size_t(h) * rel + dist] : 0.0;
            w[t] = acc * scale + bias;
            m = std::max(m, w[t]);
        }
        double sum = std::exp(double(sink[h]) - m);
        const double sink_e = sum;
        for (uint32_t t = 0; t < L; ++t)
            sum += keep[t] ? (w[t] = std::exp(w[t] - m)) : (w[t] = 0);
        sink_mass = std::max(sink_mass, sink_e / sum);
        for (uint32_t i = 0; i < hd; ++i) {
            double acc = 0;
            for (uint32_t t = 0; t < L; ++t)
                if (keep[t])
                    acc += w[t] * f16::to_f32(vpos[(size_t(t) * nkv + kvh) * hd + i]);
            want.push_back(acc / sum);
        }
    }
    if (sink_mode == 1 && sink_mass < 0.99) {
        std::printf("  large-sink case: the sink took only %.3f of the mass\n", sink_mass);
        ++failures;
    }
    const std::string name = std::string("attn_ink hd") + std::to_string(hd) + " " + std::to_string(nh) + "/" +
                             std::to_string(nkv) + (win ? " win " + std::to_string(win) : std::string(" full")) +
                             (ring ? " ring " + std::to_string(slots) : std::string()) + " pos " + std::to_string(pos) +
                             (single ? std::string(" single") : " ns " + std::to_string(ap.splits)) +
                             (sink_mode == 1 ? " sink+30" : sink_mode == 2 ? " sink-1e4" : "");
    report(name.c_str(), c.get<float>(bo, size_t(nh) * hd), want, 1e-5);
    c.release_from(mark);
}

// pf_attn_ink (pf_attn.comp -DINK): Inkling attention for a chunk of `cnt` tokens at positions p0 .. p0 + cnt - 1 (the
// buffers hold T rows), RING 0 (n_ctx slots, position = slot). Inputs as relbias_pf and sink_proj produce them: bias
// [T][NH][REL] by distance, sink [T][NH]. Checked against a double reference written from HF (logits = q.k * scaling
// + bias, sliding window pi - key < win, softmax over [logits, sink], sink dropped), then against attn_ink run once
// per token on the same data (same math at pos = p0 + t; the largest difference is printed). Inputs come from their
// own generator so the cases after these see the same random numbers as before.
// sink_mode: 0 random in [-3, 3], 1 large (+30), 2 very negative (-1e4).
void test_pf_attn_ink(Ctx& c, uint32_t hd, uint32_t nh, uint32_t nkv, uint32_t n_ctx, uint32_t p0, uint32_t T,
                      uint32_t cnt, uint32_t win, uint32_t rel, int sink_mode = 0, bool vs_decode = true) {
    const size_t mark = c.owned.size();
    std::mt19937 g(p0 * 7919u + cnt * 131u + win * 17u + rel + hd + uint32_t(sink_mode) * 3u);
    auto rf = [&](size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<float> v(n);
        for (auto& x : v)
            x = d(g);
        return v;
    };
    const uint32_t qw = nh * hd, kw = nkv * hd;
    auto q = rf(size_t(T) * qw, -1, 1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kc(size_t(n_ctx) * kw), vc(kc.size());
    for (size_t i = 0; i < kc.size(); ++i)
        kc[i] = f16::from_f32(nd(g) * 2.f), vc[i] = f16::from_f32(nd(g));
    auto bias = rf(size_t(T) * nh * rel, -4.f, 4.f);
    std::vector<float> sink(size_t(T) * nh);
    {
        auto r = rf(sink.size(), -3.f, 3.f);
        for (size_t i = 0; i < sink.size(); ++i)
            sink[i] = sink_mode == 1 ? 30.f : sink_mode == 2 ? -1e4f : r[i];
    }
    const float scale = 1.f / std::sqrt(float(hd));
    auto o0 = rf(size_t(T) * qw, -1, 1);
    const Buffer *bq = c.buf("q", q), *bk = c.buf("kc", kc), *bv = c.buf("vc", vc), *bo = c.buf("o", o0);
    const Buffer *bb = c.buf("bias", bias), *bs = c.buf("sink", sink);
    Params pr;
    pr.u[0] = hd, pr.u[1] = nh, pr.u[2] = nkv, pr.u[5] = win, pr.u[6] = rel;
    pr.f[0] = scale;
    Dispatch d;
    d.kernel = &c.dev.kernel("pf_attn_ink");
    d.params = pr;
    d.storage = {{bq}, {bk}, {bv}, {bo}, {bb}, {bs}};
    const uint32_t bq_rows = 2048 / hd;
    d.groups = nh * ((T + bq_rows - 1) / bq_rows);
    c.run({d}, 0, p0, cnt);
    std::vector<double> want;
    double sink_mass = 0;
    uint32_t masked_rows = 0;  // rows the window cuts (the case must cross the window edge when it claims to)
    for (uint32_t t = 0; t < cnt; ++t) {
        const uint32_t pi = p0 + t, lo = win && pi + 1 > win ? pi + 1 - win : 0;
        masked_rows += lo > 0;
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / (nh / nkv);
            const double sk = sink[size_t(t) * nh + h];
            std::vector<double> w(pi + 1 - lo);
            double m = sk;
            for (uint32_t key = lo; key <= pi; ++key) {
                double acc = 0;
                for (uint32_t i = 0; i < hd; ++i)
                    acc += double(q[size_t(t) * qw + h * hd + i]) * f16::to_f32(kc[(size_t(key) * nkv + kvh) * hd + i]);
                const uint32_t dist = pi - key;
                const double b = dist < rel ? bias[(size_t(t) * nh + h) * rel + dist] : 0.0;
                w[key - lo] = acc * scale + b;
                m = std::max(m, w[key - lo]);
            }
            double sum = std::exp(sk - m);
            const double se = sum;
            for (auto& x : w)
                sum += (x = std::exp(x - m));
            sink_mass = std::max(sink_mass, se / sum);
            for (uint32_t i = 0; i < hd; ++i) {
                double acc = 0;
                for (uint32_t key = lo; key <= pi; ++key)
                    acc += w[key - lo] * f16::to_f32(vc[(size_t(key) * nkv + kvh) * hd + i]);
                want.push_back(acc / sum);
            }
        }
    }
    if (sink_mode == 1 && sink_mass < 0.99) {
        std::printf("  large-sink case: the sink took only %.3f of the mass\n", sink_mass);
        ++failures;
    }
    const std::string name = "pf_attn_ink hd" + std::to_string(hd) + " " + std::to_string(nh) + "/" +
                             std::to_string(nkv) + (win ? " win " + std::to_string(win) : std::string(" full")) +
                             " rel " + std::to_string(rel) + " p0 " + std::to_string(p0) + " T" + std::to_string(T) +
                             " n" + std::to_string(cnt) +
                             (sink_mode == 1 ? " sink+30" : sink_mode == 2 ? " sink-1e4" : "");
    std::printf("  %s: %u of %u rows window-cut\n", name.c_str(), masked_rows, cnt);
    auto all = c.get<float>(bo, size_t(T) * qw);
    std::vector<float> got(all.begin(), all.begin() + size_t(cnt) * qw);
    report(name.c_str(), got, want, 1e-5);
    check_untouched(name.c_str(), all, o0, cnt, T, qw);
    if (vs_decode) {
        // attn_ink at pos = p0 + t on token t's q, bias and sink rows (their own small buffers)
        std::vector<double> dec;
        for (uint32_t t = 0; t < cnt; ++t) {
            const size_t m2 = c.owned.size();
            const Buffer* tq = c.buf("tq", q.data() + size_t(t) * qw, size_t(qw) * 4);
            const Buffer* tb = c.buf("tb", bias.data() + size_t(t) * nh * rel, size_t(nh) * rel * 4);
            const Buffer* ts = c.buf("ts", sink.data() + size_t(t) * nh, size_t(nh) * 4);
            const Buffer* to = c.buf("to", nullptr, size_t(qw) * 4);
            Dispatch a;
            a.kernel = &c.dev.kernel("attn_ink");
            a.params = pr;  // u3/u4 (splits) unused by the single pass, u7 RING 0
            a.storage = {{tq}, {bk}, {bv}, {to}, {tb}, {ts}};
            a.groups = nh;
            c.run({a}, 0, p0 + t);
            for (float v : c.get<float>(to, qw))
                dec.push_back(v);
            c.release_from(m2);
        }
        double mx = 0;
        for (size_t i = 0; i < dec.size(); ++i)
            mx = std::max(mx, std::fabs(double(got[i]) - dec[i]));
        std::printf("  %s vs attn_ink per token: max abs diff %.3g\n", name.c_str(), mx);
        report((name + " vs attn_ink").c_str(), got, dec, 1e-5);
    }
    c.release_from(mark);
}

// ---- Inkling routed experts (moe_gateup.comp = D21, moe_down.comp = D22) against a CPU reference written from HF
// modeling_inkling2_loop.py: Softcap 757 (tanh(v / cap) * cap), SoftcappedSwiGLU 771 (gate softcap x sigmoid(raw gate)
// x up softcap; caps 4 and 25 from the config), Experts.forward 795-805 (per routed expert: gate/up, act, down_proj,
// x routing weight, summed in f32; the `num_experts` slot skipped, 798). Weights as the IR stores them: u4
// [E][rows][1][cols] packed two per byte, one f16 scale and one u4 zero point per (expert, row, group), group = row.
struct MoeW {
    uint32_t E, rows, cols, gs;
    std::vector<uint8_t> bytes;  // u4 [E][rows][cols], element 2b in the low nibble of byte b
    std::vector<float> scale;    // [E][rows][cols / gs]
    std::vector<uint8_t> zp;     // one per scale, 0..15
    uint32_t ng() const { return cols / gs; }
    double dot(uint32_t e, uint32_t r, const float* x) const {
        double acc = 0;
        const size_t row0 = (size_t(e) * rows + r) * cols;
        for (uint32_t g = 0; g < ng(); ++g) {
            const size_t si = (size_t(e) * rows + r) * ng() + g;
            double part = 0;
            for (uint32_t c = g * gs; c < (g + 1) * gs; ++c) {
                const size_t i = row0 + c;
                const int q = (i & 1) ? bytes[i >> 1] >> 4 : bytes[i >> 1] & 15;
                part += double(q - int(zp[si])) * x[c];
            }
            acc += part * scale[si];
        }
        return acc;
    }
};

enum class MoeZp { Mixed, AllZero, AllMax };

MoeW make_moew(uint32_t E, uint32_t rows, uint32_t cols, uint32_t gs, MoeZp z) {
    MoeW w{E, rows, cols, gs ? gs : cols, {}, {}, {}};
    w.bytes.resize(size_t(E) * rows * cols / 2);
    for (size_t i = 0; i < w.bytes.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&w.bytes[i], &v, std::min<size_t>(4, w.bytes.size() - i));
    }
    const size_t ns = size_t(E) * rows * w.ng();
    w.scale = randf(ns, 0.005f, 0.05f);
    w.zp.resize(ns);
    std::uniform_int_distribution<int> dz(0, 15);
    for (size_t i = 0; i < ns; ++i)
        w.zp[i] = uint8_t(z == MoeZp::AllZero ? 0 : z == MoeZp::AllMax ? 15
                          : i % 4 == 0 ? 0 : i % 4 == 1 ? 15 : i % 4 == 2 ? 8 : dz(rng));
    return w;
}

// one scale / zero-point slot per scale, after `pad` filler slots (the filler zero point 0xa5 must never be read)
uint32_t add_moe_sz(ScaleZp& sz, const MoeW& w, uint32_t pad) {
    sz.sc.resize(sz.sc.size() + pad, 0.f);
    sz.zp.resize(sz.sc.size(), 0xa5);
    const uint32_t off = uint32_t(sz.sc.size());
    sz.sc.insert(sz.sc.end(), w.scale.begin(), w.scale.end());
    sz.zp.insert(sz.zp.end(), w.zp.begin(), w.zp.end());
    return off;
}

// The router's output buffer (std430 `uint ids[8]; float weights[8];`). Slots >= K hold id 0 and weight 1e30: a
// kernel that read them would blow up the result.
struct Route {
    uint32_t ids[8];
    float w[8];
};

double ref_softcap(double v, double cap) { return std::tanh(v / cap) * cap; }
double ref_act(double g, double u) { return ref_softcap(g, 4.0) * (1.0 / (1.0 + std::exp(-g))) * ref_softcap(u, 25.0); }

double ms_per_run(Ctx& c, const std::vector<Dispatch>& ds, int iters) {
    Program prog(c.dev, c.step, ds, nullptr);
    for (int i = 0; i < 2; ++i)
        prog.submit(), prog.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        prog.submit(), prog.wait();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}

struct MoeCase {
    const char* name;
    uint32_t E, I, H, gs, K;  // gs 0: one group per row (the Inkling export)
    std::vector<uint32_t> ids;  // empty: K distinct random experts
    MoeZp zp = MoeZp::Mixed;
    float xamp = 1.f;
    uint32_t mode = 0;
    bool timing = false;
    // gate, up and down in ONE buffer, each bound by range at a non-zero storage-aligned offset (as the engine binds
    // an expert tensor placed in its own wide buffer or after other items), with filler bytes between them
    bool shared = false;
};

void test_moe(Ctx& c, const MoeCase& mc) {
    const uint32_t E = mc.E, I = mc.I, H = mc.H, K = mc.K;
    MoeW gate = make_moew(E, I, H, mc.gs, mc.zp), up = make_moew(E, I, H, mc.gs, mc.zp),
         down = make_moew(E, H, I, mc.gs, mc.zp);
    const VkDeviceSize tensor = gate.bytes.size();
    const std::string tag = std::string(mc.name) + " E" + std::to_string(E) + " I" + std::to_string(I) + " H" +
                            std::to_string(H) + " K" + std::to_string(K);
    if (tensor > c.dev.max_binding()) {
        std::printf("SKIP %s: one expert tensor is %.1f MiB, the device binds at most %.1f MiB\n", tag.c_str(),
                    tensor / 1048576.0, c.dev.max_binding() / 1048576.0);
        return;
    }
    if (tensor > kMaxBinding)
        std::printf("%s: expert tensors %.1f MiB each, bound whole (wide binding; slab %.0f MiB, device max %.0f MiB)\n",
                    tag.c_str(), tensor / 1048576.0, kMaxBinding / 1048576.0, c.dev.max_binding() / 1048576.0);
    Route rt{};
    std::vector<uint32_t> ids = mc.ids;
    if (ids.empty()) {
        std::vector<uint32_t> all(E);
        for (uint32_t e = 0; e < E; ++e)
            all[e] = e;
        std::shuffle(all.begin(), all.end(), rng);
        ids.assign(all.begin(), all.begin() + K);
    }
    auto rw = randf(K, 0.05f, 2.f);
    for (uint32_t k = 0; k < 8; ++k)
        rt.ids[k] = k < K ? ids[k] : 0u, rt.w[k] = k < K ? rw[k] : 1e30f;
    ScaleZp sz;
    const uint32_t soff_g = add_moe_sz(sz, gate, 5), soff_u = add_moe_sz(sz, up, 3), soff_d = add_moe_sz(sz, down, 7);
    auto x = randf(H, -mc.xamp, mc.xamp);
    auto hin = randf(size_t(K) * I);  // moe_down's input when tested alone
    const uint32_t out_off = 3;
    auto y0 = randf(H + out_off);
    Range rwg, rwu, rwd;
    if (mc.shared) {
        // [filler a][gate][filler][up][filler][down]: offsets a, b, d all non-zero multiples of storage_align()
        const VkDeviceSize al = c.dev.storage_align(), a = 3 * al;
        const VkDeviceSize b = (a + tensor + al) / al * al + al, dd = (b + tensor + al) / al * al;
        std::vector<uint8_t> all(dd + down.bytes.size(), 0x5a);  // filler 0x5a: read by mistake, it shows
        std::memcpy(&all[a], gate.bytes.data(), tensor);
        std::memcpy(&all[b], up.bytes.data(), tensor);
        std::memcpy(&all[dd], down.bytes.data(), down.bytes.size());
        const Buffer* bw = c.buf("experts", all);
        rwg = {bw, a, tensor}, rwu = {bw, b, tensor}, rwd = {bw, dd, down.bytes.size()};
        std::printf("%s: one buffer of %zu bytes, gate / up / down at offsets %llu / %llu / %llu (align %llu)\n",
                    tag.c_str(), all.size(), (unsigned long long)a, (unsigned long long)b, (unsigned long long)dd,
                    (unsigned long long)al);
    } else {
        rwg = {c.buf("wg", gate.bytes)}, rwu = {c.buf("wu", up.bytes)}, rwd = {c.buf("wd", down.bytes)};
    }
    const Buffer *bx = c.buf("x", x), *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words()),
                 *br = c.buf("route", &rt, sizeof rt), *bh = c.buf("h", randf(size_t(K) * I)),
                 *bhin = c.buf("hin", hin), *by = c.buf("y", y0);
    Dispatch gu;
    gu.kernel = &c.dev.kernel("moe_gateup");
    gu.params.u[0] = H, gu.params.u[1] = I, gu.params.u[2] = soff_g, gu.params.u[3] = soff_u;
    gu.params.u[4] = gate.gs, gu.params.u[5] = E, gu.params.u[6] = K;
    gu.params.f[0] = 4.f, gu.params.f[1] = 25.f;
    gu.storage = {{bx}, rwg, rwu, {bs}, {bz}, {br}, {bh}};
    gu.groups = (K * I + 7) / 8;
    Dispatch dn;
    dn.kernel = &c.dev.kernel("moe_down");
    dn.params.u[0] = I, dn.params.u[1] = H, dn.params.u[2] = out_off, dn.params.u[3] = soff_d;
    dn.params.u[4] = mc.mode, dn.params.u[5] = down.gs, dn.params.u[6] = E, dn.params.u[7] = K;
    dn.storage = {{bhin}, rwd, {bs}, {bz}, {br}, {by}};
    dn.groups = (H + 7) / 8;

    // D21 alone
    c.run({gu}, 0, 0);
    std::vector<double> want_h(size_t(K) * I, 0.0);
    std::vector<double> act(size_t(K) * I, 0.0);  // HF's activation, before the routing weight
    size_t sat_g = 0, sat_u = 0, neg_g = 0, live = 0;
    for (uint32_t k = 0; k < K; ++k) {
        if (ids[k] >= E)
            continue;
        for (uint32_t r = 0; r < I; ++r) {
            const double g = gate.dot(ids[k], r, x.data()), u = up.dot(ids[k], r, x.data());
            sat_g += std::fabs(g / 4.0) > 10.0, sat_u += std::fabs(u / 25.0) > 10.0, neg_g += g < 0, ++live;
            act[size_t(k) * I + r] = ref_act(g, u);
            want_h[size_t(k) * I + r] = act[size_t(k) * I + r] * rw[k];
        }
    }
    report(("moe_gateup " + tag).c_str(), c.get<float>(bh, size_t(K) * I), want_h, 1e-5);
    if (mc.xamp > 10.f) {
        std::printf("  saturation: |g/4| > 10 in %zu, |u/25| > 10 in %zu, g < 0 in %zu of %zu rows\n", sat_g, sat_u,
                    neg_g, live);
        if (sat_g == 0 || sat_u == 0 || neg_g == 0 || neg_g == live) {
            std::printf("  the saturation case did not saturate both softcaps with both gate signs\n");
            ++failures;
        }
    }

    // D22 alone, on a random h
    c.run({dn}, 0, 0);
    std::vector<double> want_y(H);
    for (uint32_t r = 0; r < H; ++r) {
        double acc = mc.mode ? y0[out_off + r] : 0.0;
        for (uint32_t k = 0; k < K; ++k)
            if (ids[k] < E)
                acc += down.dot(ids[k], r, hin.data() + size_t(k) * I);
        want_y[r] = acc;
    }
    report(("moe_down " + tag + (mc.mode ? " +=" : "")).c_str(), c.get<float>(by, H, out_off), want_y, 1e-5);

    // D21 -> D22 against HF's order: down_proj of the activation, then x routing weight, summed over the experts
    dn.storage[0] = {bh};
    c.dev.upload(*by, 0, y0.data(), y0.size() * 4);
    c.run({gu, dn}, 0, 0);
    std::vector<float> a32(I);
    for (uint32_t r = 0; r < H; ++r) {
        double acc = mc.mode ? y0[out_off + r] : 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            if (ids[k] >= E)
                continue;
            for (uint32_t i = 0; i < I; ++i)
                a32[i] = float(act[size_t(k) * I + i]);
            acc += down.dot(ids[k], r, a32.data()) * rw[k];
        }
        want_y[r] = acc;
    }
    report(("moe chain " + tag + (mc.mode ? " +=" : "")).c_str(), c.get<float>(by, H, out_off), want_y, 1e-5);
    auto before = c.get<float>(by, out_off);
    for (uint32_t i = 0; i < out_off; ++i)
        if (before[i] != y0[i]) {
            std::printf("  %s: moe_down wrote outside its output range\n", tag.c_str());
            ++failures;
            break;
        }

    if (mc.timing) {
        const int iters = 20;
        const double mg = ms_per_run(c, {gu}, iters), md = ms_per_run(c, {dn}, iters);
        const double bytes_gu = 2.0 * K * I * H / 2, bytes_dn = double(K) * H * I / 2;  // the K experts' u4 weights
        std::printf("timing moe_gateup %s: %.3f ms/run (%.2f GB/s of expert weights)\n", tag.c_str(), mg,
                    bytes_gu / (mg * 1e6));
        std::printf("timing moe_down   %s: %.3f ms/run (%.2f GB/s of expert weights)\n", tag.c_str(), md,
                    bytes_dn / (md * 1e6));
    }
}


// ---- Inkling chunked prompt reading (Stage 2)

// bit compare of two runs (the kernels have one writer per output and fixed sum orders)
template <class T>
void check_rerun(const std::string& name, const std::vector<T>& a, const std::vector<T>& b) {
    const bool same = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
    std::printf("%-28s rerun %s\n", name.c_str(), same ? "BIT-IDENTICAL" : "DIFFERS");
    if (!same)
        ++failures;
}

// pf_mmk / pf_mm_f32 tiles as CMakeLists.txt builds them (pf_mmk.comp's default TM 4, TN 4: 64 rows x 64 tokens)
constexpr uint32_t kMmkBM = 64, kMmkBN = 64;

// Split-K prefill linear layer (pf_mmk.comp; -DF32W pf_mm_f32): Y[t][r] (=|+=|swiglu) sum_c W[r][c] X[t][c] over a
// chunk buffer of T rows of which cnt are live, the input split into slices of kc columns (NSPLIT = ceil(in / kc),
// pf_mmk_sum.comp adds the slices when NSPLIT > 1), against a double reference; rows >= cnt untouched; a second run
// bit-identical. NSPLIT == 1 with u8 / u4 weights is also compared bit for bit with pf_mm_zp (the same tile and order).
void test_pf_mmk(Ctx& c, bool f32w, uint32_t in, uint32_t rows, uint32_t T, uint32_t cnt, uint32_t group,
                 uint32_t kc, uint32_t mode) {
    const uint32_t ns = (in + kc - 1) / kc, w_off = 5;
    ZWeight zw;
    std::vector<float> wf;
    ScaleZp sz;
    uint32_t soff = 0;
    if (f32w) {
        wf = randf(w_off + size_t(rows) * in, -0.1f, 0.1f);
    } else {
        zw = make_zweight(rows, in, group);
        soff = sz.add(zw, 7);
    }
    auto x = randf(size_t(T) * in);
    auto y0 = randf(size_t(T) * rows, -2, 2);
    const Buffer *bx = c.buf("x", x), *by = c.buf("y", y0);
    const Buffer* bp = c.buf("partials", nullptr, std::max<size_t>(4, size_t(ns) * cnt * rows * 4));
    const Buffer *bw = f32w ? c.buf("w", wf) : c.buf("w", zw.bytes), *bs = f32w ? nullptr : c.buf("s", sz.sc);
    const Buffer* bz = f32w ? nullptr : c.buf("z", sz.zp_words());
    const Buffer* bdummy = c.buf("noscale", nullptr, 16);
    Dispatch d;
    d.kernel = &c.dev.kernel(f32w ? "pf_mm_f32" : "pf_mmk");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = kc, d.params.u[3] = f32w ? w_off : soff;
    d.params.u[4] = mode, d.params.u[5] = group, d.params.u[6] = ns;
    const Buffer* out = ns > 1 ? bp : by;
    d.storage = f32w ? std::vector<Range>{{bx}, {bw}, {out}} : std::vector<Range>{{bx}, {bw}, {bs}, {out}, {bz}};
    d.groups = (rows + kMmkBM - 1) / kMmkBM * ns * ((T + kMmkBN - 1) / kMmkBN);
    std::vector<Dispatch> ds{d};
    if (ns > 1) {
        Dispatch s;
        s.kernel = &c.dev.kernel("pf_mmk_sum");
        s.params.u[0] = rows, s.params.u[1] = ns, s.params.u[2] = soff, s.params.u[3] = (!f32w && group == 0) ? 1 : 0;
        s.params.u[4] = mode;
        s.storage = {{bp}, {f32w ? bdummy : bs}, {by}};
        s.groups = (T * rows + 255) / 256;
        ds.push_back(s);
    }
    c.run(ds, 0, 0, cnt);
    auto all = c.get<float>(by, size_t(T) * rows);
    std::vector<float> got(all.begin(), all.begin() + size_t(cnt) * rows);
    std::vector<double> want;
    for (uint32_t t = 0; t < cnt; ++t)
        for (uint32_t r = 0; r < rows; ++r) {
            double v = 0;
            if (f32w)
                for (uint32_t k = 0; k < in; ++k)
                    v += double(wf[w_off + size_t(r) * in + k]) * x[size_t(t) * in + k];
            else
                v = ref_zdot(zw, r, x.data() + size_t(t) * in);
            const double y = y0[size_t(t) * rows + r];
            want.push_back(mode == 0 ? v : mode == 1 ? y + v : y / (1.0 + std::exp(-y)) * v);
        }
    const std::string name = std::string(f32w ? "pf_mm_f32 " : group ? "pf_mmk u4 g" + std::to_string(group) + " "
                                                                     : "pf_mmk u8 ") +
                             std::to_string(in) + "->" + std::to_string(rows) + " T" + std::to_string(T) + " n" +
                             std::to_string(cnt) + " KC" + std::to_string(kc) + "x" + std::to_string(ns) +
                             (mode == 1 ? " +=" : mode == 2 ? " swiglu" : "");
    report(name.c_str(), got, want, 1e-5);
    check_untouched(name.c_str(), all, y0, cnt, T, rows);
    c.dev.upload(*by, 0, y0.data(), y0.size() * 4);
    c.run(ds, 0, 0, cnt);
    check_rerun(name, all, c.get<float>(by, size_t(T) * rows));
    if (!f32w && ns == 1) {  // the same tile and sum order as pf_mm_zp: the same bits
        c.dev.upload(*by, 0, y0.data(), y0.size() * 4);
        Dispatch b;
        b.kernel = &c.dev.kernel("pf_mm_zp");
        b.params.u[0] = in, b.params.u[1] = rows, b.params.u[3] = soff, b.params.u[4] = mode, b.params.u[5] = group;
        b.storage = {{bx}, {bw}, {bs}, {by}, {bz}};
        b.groups = (rows + 63) / 64 * ((T + 63) / 64);
        c.run({b}, 0, 0, cnt);
        auto base = c.get<float>(by, size_t(T) * rows);
        const bool same = std::memcmp(base.data(), all.data(), all.size() * 4) == 0;
        std::printf("%-28s vs pf_mm_zp %s\n", name.c_str(), same ? "BIT-IDENTICAL" : "DIFFERS");
        if (!same)
            ++failures;
    }
}

// ---- the chunk MoE pipeline: pf_route -> pf_moe gate (MODE 0) -> up (MODE 3) -> down -> pf_moe_combine
enum class RouteKind { Random, Same8, Zipf, Half, Skip, Skew, OnePer };
const char* route_name(RouteKind k) {
    return k == RouteKind::Random ? "random" : k == RouteKind::Same8 ? "same8" : k == RouteKind::Zipf ? "zipf"
         : k == RouteKind::Half ? "upper half empty" : k == RouteKind::Skip ? "skipped ids"
         : k == RouteKind::Skew ? "skew" : "one token per expert";
}

// The real run's uneven routing (Inkling-2-Mini route stats, 512-token chunks, E 128, K 8: ~190 tiles of 32 rows per
// layer, ~105 live experts, one hot expert on ~300 tokens, a tail with 1..3 tokens, ~33% padding rows): partial expert
// tiles everywhere. The same algorithm, integer-only, as skewRoutes() in the browser replay
// (vulkan-scope/perf/chunk-replay.mjs, ?route=skew, layer L = seed 0x5eed0000 + L), so a seed here is the routing the
// replay uses for that layer.
uint32_t mulberry32(uint32_t& a) {
    a += 0x6d2b79f5u;
    uint32_t t = a;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    return t ^ (t >> 14);
}
std::vector<std::vector<uint32_t>> skew_routes(uint32_t n, uint32_t E, uint32_t K, uint32_t seed) {
    uint32_t st = seed;
    auto r = [&] { return mulberry32(st); };
    auto shuffle = [&](std::vector<uint32_t>& v) {
        for (size_t i = v.size(); i-- > 1;)
            std::swap(v[i], v[r() % uint32_t(i + 1)]);
    };
    auto has = [](const std::vector<uint32_t>& v, uint32_t e) { return std::find(v.begin(), v.end(), e) != v.end(); };
    std::vector<uint32_t> perm(E);
    for (uint32_t e = 0; e < E; ++e)
        perm[e] = e;
    shuffle(perm);
    const uint32_t live = std::min(E, (E * (102 + r() % 7) + 64) / 128), nt = (live * 64 + 105) / 210;
    const uint32_t nb = live - 1 - nt;
    if (nb < K)
        throw std::runtime_error("skew_routes: E too small for K");
    const uint32_t hot = perm[0];
    std::vector<std::vector<uint32_t>> picks(n);
    std::vector<uint32_t> toks(n);
    for (uint32_t t = 0; t < n; ++t)
        toks[t] = t;
    shuffle(toks);
    const uint32_t H = std::min(n, (n * (250 + r() % 101) + 256) / 512);
    for (uint32_t i = 0; i < H; ++i)
        picks[toks[i]].push_back(hot);
    for (uint32_t j = 1 + nb; j < live; ++j) {
        const uint32_t e = perm[j], c = 1 + r() % 3;
        for (uint32_t got = 0, tries = 0; got < c && tries < 64; ++tries) {
            const uint32_t t = r() % n;
            if (picks[t].size() < K - 1 && !has(picks[t], e))
                picks[t].push_back(e), ++got;
        }
    }
    std::vector<uint32_t> w(nb);
    uint32_t W = 0;
    for (uint32_t j = 0; j < nb; ++j)
        W += w[j] = 1048576u / (j + 3);
    for (uint32_t t = 0; t < n; ++t)
        while (picks[t].size() < K) {
            uint32_t u = r() % W, j = 0;
            while (u >= w[j])
                u -= w[j++];
            if (!has(picks[t], perm[1 + j]))
                picks[t].push_back(perm[1 + j]);
        }
    for (auto& p : picks)
        shuffle(p);  // the hot expert in any slot
    return picks;
}

// router_pf's output for n tokens: records of `uint ids[8]; float weights[8];` (slots >= K: id 0, weight 1e30)
std::vector<uint32_t> make_routes(RouteKind kind, uint32_t n, uint32_t E, uint32_t K, uint32_t seed = 0x5eed0000u) {
    std::vector<uint32_t> ro(size_t(n) * 16, 0u);
    const auto skew = kind == RouteKind::Skew ? skew_routes(n, E, K, seed) : std::vector<std::vector<uint32_t>>();
    std::vector<double> zw(E);
    double zs = 0;
    for (uint32_t e = 0; e < E; ++e)
        zs += zw[e] = 1.0 / std::pow(e + 1.0, 1.2);
    std::uniform_real_distribution<double> u01(0, 1);
    std::vector<uint32_t> same(E);
    for (uint32_t e = 0; e < E; ++e)
        same[e] = e;
    std::shuffle(same.begin(), same.end(), rng);
    same.resize(K);
    for (uint32_t t = 0; t < n; ++t) {
        std::vector<uint32_t> pick;
        if (kind == RouteKind::Skew)
            pick = skew[t];
        if (kind == RouteKind::OnePer)  // token t on experts t K .. t K + K - 1 (mod E): one token each while n K <= E
            for (uint32_t k = 0; k < K; ++k)
                pick.push_back((t * K + k) % E);
        if (kind == RouteKind::Same8) {
            pick = same;
            std::shuffle(pick.begin(), pick.end(), rng);  // the same experts in another slot order
        }
        while (pick.size() < K) {
            uint32_t e;
            if (kind == RouteKind::Zipf) {
                double v = u01(rng) * zs;
                e = 0;
                while (e + 1 < E && (v -= zw[e]) > 0)
                    ++e;
            } else {
                e = uint32_t(rng() % (kind == RouteKind::Half ? E / 2 : E));
            }
            if (std::find(pick.begin(), pick.end(), e) == pick.end())
                pick.push_back(e);
        }
        if (kind == RouteKind::Skip && t % 3 == 0)
            pick[t % K] = E;  // HF's skipped `num_experts` slot: no pick
        if (kind == RouteKind::Skip && t % 5 == 1)
            pick[(t + 1) % K] = E + 7;
        auto w = randf(K, 0.05f, 2.f);
        for (uint32_t k = 0; k < 8; ++k) {
            ro[size_t(t) * 16 + k] = k < K ? pick[k] : 0u;
            const float wk = k < K ? w[k] : 1e30f;
            std::memcpy(&ro[size_t(t) * 16 + 8 + k], &wk, 4);
        }
    }
    return ro;
}

// the plan pf_route.comp writes (its header is the spec), for n tokens; regions sized for T rows
struct MoePlan {
    uint32_t S, tile_off, gather_off, wrow_off, inv_off, words;
    std::vector<uint32_t> p;
};
MoePlan cpu_plan(const std::vector<uint32_t>& ro, uint32_t n, uint32_t T, uint32_t E, uint32_t K) {
    MoePlan m;
    m.S = (T * K + 31) / 32 + E;
    m.tile_off = E + 1, m.gather_off = m.tile_off + m.S, m.wrow_off = m.gather_off + T * K;
    m.inv_off = m.wrow_off + T * K, m.words = m.inv_off + T * K;
    m.p.assign(m.words, 0u);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> lists(E);
    for (uint32_t t = 0; t < n; ++t)
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t id = ro[size_t(t) * 16 + k];
            m.p[m.inv_off + t * K + k] = 0xFFFFFFFFu;
            if (id >= E)
                continue;
            bool dup = false;
            for (auto& q : lists[id])
                dup |= q.first == t;
            if (!dup)
                lists[id].push_back({t, k});
        }
    uint32_t g = 0, tiles = 0;
    for (uint32_t e = 0; e < E; ++e) {
        m.p[e] = g;
        for (auto& q : lists[e]) {
            m.p[m.gather_off + g] = q.first;
            m.p[m.wrow_off + g] = ro[size_t(q.first) * 16 + 8 + q.second];
            m.p[m.inv_off + q.first * K + q.second] = g;
            ++g;
        }
        for (uint32_t j = 0; j < lists[e].size(); j += 32)
            if (tiles < m.S)
                m.p[m.tile_off + tiles++] = (e << 16) | j;
    }
    m.p[E] = g;
    for (uint32_t s = tiles; s < m.S; ++s)
        m.p[m.tile_off + s] = 0xFFFFFFFFu;
    return m;
}

struct ChunkMoeCase {
    const char* name;
    uint32_t E, I, H, K, T, n;
    RouteKind kind;
    uint32_t ref_every = 1;  // CPU double reference on tokens t % ref_every == 0 (and the last); the per-token GPU
                             // comparison covers every token
    uint32_t mode = 0;       // combine: 0 store, 1 add
    uint32_t layer = 0;      // RouteKind::Skew: the replay's layer (seed 0x5eed0000 + layer)
};

void test_chunk_moe(Ctx& c, const ChunkMoeCase& mc) {
    const uint32_t E = mc.E, I = mc.I, H = mc.H, K = mc.K, T = mc.T, n = mc.n;
    const std::string tag = std::string("chunk moe ") + mc.name + " E" + std::to_string(E) + " I" + std::to_string(I) +
                            " H" + std::to_string(H) + " K" + std::to_string(K) + " T" + std::to_string(T) + " n" +
                            std::to_string(n) + " " + route_name(mc.kind) +
                            (mc.kind == RouteKind::Skew ? " layer " + std::to_string(mc.layer) : "") +
                            (mc.mode ? " +=" : "");
    MoeW gate = make_moew(E, I, H, 0, MoeZp::Mixed), up = make_moew(E, I, H, 0, MoeZp::Mixed),
         down = make_moew(E, H, I, 0, MoeZp::Mixed);
    if (gate.bytes.size() > c.dev.max_binding()) {
        std::printf("SKIP %s: one expert tensor is %.1f MiB, the device binds at most %.1f MiB\n", tag.c_str(),
                    gate.bytes.size() / 1048576.0, c.dev.max_binding() / 1048576.0);
        return;
    }
    const size_t mark = c.owned.size();
    ScaleZp sz;
    const uint32_t soff_g = add_moe_sz(sz, gate, 5), soff_u = add_moe_sz(sz, up, 3), soff_d = add_moe_sz(sz, down, 7);
    auto x = randf(size_t(T) * H);
    auto ro = make_routes(mc.kind, n, E, K, 0x5eed0000u + mc.layer);
    MoePlan mp = cpu_plan(ro, n, T, E, K);
    std::vector<uint32_t> ro_pad(ro);
    ro_pad.resize(size_t(T) * 16, 0u);
    const Buffer *bx = c.buf("x", x), *bwg = c.buf("wg", gate.bytes), *bwu = c.buf("wu", up.bytes),
                 *bwd = c.buf("wd", down.bytes), *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words()),
                 *bro = c.buf("ro", ro_pad), *bplan = c.buf("plan", nullptr, size_t(mp.words) * 4),
                 *bh = c.buf("h", nullptr, size_t(T) * K * I * 4), *bd = c.buf("d", nullptr, size_t(T) * K * H * 4);
    auto y0 = randf(size_t(T) * H, -2, 2);
    const Buffer* by = c.buf("y", y0);
    const uint32_t S = mp.S;
    Dispatch rt;
    rt.kernel = &c.dev.kernel("pf_route");
    rt.params.u[0] = E, rt.params.u[1] = K, rt.params.u[2] = S, rt.params.u[3] = 0;
    rt.params.u[4] = mp.tile_off, rt.params.u[5] = mp.gather_off, rt.params.u[6] = mp.wrow_off, rt.params.u[7] = mp.inv_off;
    rt.storage = {{bro}, {bplan}};
    rt.groups = 1;
    auto moe = [&](const Buffer* in, const Buffer* w, uint32_t soff, const Buffer* out, uint32_t cols, uint32_t rows,
                   uint32_t mode, bool gather) {
        Dispatch d;
        d.kernel = &c.dev.kernel("pf_moe");
        d.params.u[0] = cols, d.params.u[1] = rows, d.params.u[2] = mp.tile_off, d.params.u[3] = soff;
        d.params.u[4] = mode, d.params.u[5] = cols, d.params.u[6] = mp.wrow_off, d.params.u[7] = gather ? mp.gather_off : 0;
        d.params.u[8] = S, d.params.f[0] = 4.f, d.params.f[1] = 25.f;
        d.storage = {{in}, {w}, {bs}, {out}, {bz}, {bplan}};
        d.groups = (rows + 127) / 128 * S;
        return d;
    };
    Dispatch cb;
    cb.kernel = &c.dev.kernel("pf_moe_combine");
    cb.params.u[0] = H, cb.params.u[1] = K, cb.params.u[2] = mp.inv_off, cb.params.u[3] = 0, cb.params.u[4] = mc.mode;
    cb.storage = {{bd}, {bplan}, {by}};
    cb.groups = (T * H / 4 + 255) / 256;
    const std::vector<Dispatch> ds{rt, moe(bx, bwg, soff_g, bh, H, I, 0, true), moe(bx, bwu, soff_u, bh, H, I, 3, true),
                                   moe(bh, bwd, soff_d, bd, I, H, 0, false), cb};
    c.run(ds, 0, 0, n);
    auto plan = c.get<uint32_t>(bplan, mp.words);
    auto out = c.get<float>(by, size_t(T) * H);
    // bits hashes of pf_moe's outputs, h (gate / up), d (down) over the plan's gathered rows, and y (combined): a
    // change of pf_moe's blocking must print the same hashes as the kernel before it (diff two kernel_test logs)
    {
        const uint32_t G = mp.p[E];
        print_bits(("pf_moe h " + tag).c_str(), c.get<float>(bh, size_t(G) * I));
        print_bits(("pf_moe d " + tag).c_str(), c.get<float>(bd, size_t(G) * H));
        print_bits(("pf_moe y " + tag).c_str(), out);
    }
    // the plan, exactly (regions as far as n tokens fill them)
    {
        size_t bad = 0, first = 0;
        auto cmp = [&](uint32_t from, uint32_t len) {
            for (uint32_t i = from; i < from + len; ++i)
                if (plan[i] != mp.p[i] && bad++ == 0)
                    first = i;
        };
        cmp(0, E + 1), cmp(mp.tile_off, S), cmp(mp.gather_off, n * K), cmp(mp.wrow_off, n * K), cmp(mp.inv_off, n * K);
        uint32_t live = 0;
        while (live < S && mp.p[mp.tile_off + live] != 0xFFFFFFFFu)
            ++live;
        uint32_t used = 0, hot = 0;
        for (uint32_t e = 0; e < E; ++e)
            used += mp.p[e + 1] > mp.p[e], hot = std::max(hot, mp.p[e + 1] - mp.p[e]);
        std::printf("%-28s plan %s (%u rows, %u of %u slots live, %u experts live, hot %u, padding %.1f%%)",
                    ("pf_route " + std::string(mc.name)).c_str(), bad ? "DIFFERS" : "EXACT", mp.p[E], live, S, used,
                    hot, live ? 100.0 * (1.0 - double(mp.p[E]) / (32.0 * live)) : 0.0);
        if (bad)
            std::printf(": %zu words, first at %zu (got %u want %u)", bad, first, plan[first], mp.p[first]);
        std::printf("  [%s]\n", tag.c_str());
        if (bad)
            ++failures;
    }
    // vs the CPU (double; HF order: down_proj of the activation, x routing weight, summed over the picks)
    std::vector<float> got;
    std::vector<double> want;
    std::vector<float> a32(I);
    for (uint32_t t = 0; t < n; ++t) {
        if (t % mc.ref_every != 0 && t + 1 != n)
            continue;
        std::vector<double> acc(H, 0.0);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = ro[size_t(t) * 16 + k];
            if (e >= E || mp.p[mp.inv_off + t * K + k] == 0xFFFFFFFFu)
                continue;
            float wk;
            std::memcpy(&wk, &ro[size_t(t) * 16 + 8 + k], 4);
            for (uint32_t i = 0; i < I; ++i)
                a32[i] = float(ref_act(gate.dot(e, i, x.data() + size_t(t) * H), up.dot(e, i, x.data() + size_t(t) * H)));
            for (uint32_t r = 0; r < H; ++r)
                acc[r] += down.dot(e, r, a32.data()) * wk;
        }
        for (uint32_t r = 0; r < H; ++r) {
            got.push_back(out[size_t(t) * H + r]);
            want.push_back((mc.mode ? y0[size_t(t) * H + r] : 0.0) + acc[r]);
        }
    }
    report(("chunk moe vs CPU " + std::string(mc.name)).c_str(), got, want, 1e-5);
    check_untouched(tag.c_str(), out, y0, n, T, H);
    // vs the decode kernels token by token (moe_gateup + moe_down, each token's record and input bound by range)
    {
        const VkDeviceSize al = c.dev.storage_align();
        auto up_to = [&](VkDeviceSize v) { return (v + al - 1) / al * al; };
        const VkDeviceSize rs = up_to(64), xs = up_to(VkDeviceSize(H) * 4), hs = up_to(VkDeviceSize(K) * I * 4);
        std::vector<uint8_t> rbytes(rs * n, 0), xbytes(xs * n, 0);
        for (uint32_t t = 0; t < n; ++t) {
            std::memcpy(&rbytes[rs * t], &ro[size_t(t) * 16], 64);
            std::memcpy(&xbytes[xs * t], &x[size_t(t) * H], size_t(H) * 4);
        }
        const Buffer *brr = c.buf("routes spaced", rbytes), *bxx = c.buf("x spaced", xbytes),
                     *bhh = c.buf("h per token", nullptr, hs * n), *byy = c.buf("y per token", y0);
        std::vector<Dispatch> dd;
        for (uint32_t t = 0; t < n; ++t) {
            Dispatch gu;
            gu.kernel = &c.dev.kernel("moe_gateup");
            gu.params.u[0] = H, gu.params.u[1] = I, gu.params.u[2] = soff_g, gu.params.u[3] = soff_u;
            gu.params.u[4] = H, gu.params.u[5] = E, gu.params.u[6] = K;
            gu.params.f[0] = 4.f, gu.params.f[1] = 25.f;
            gu.storage = {{bxx, xs * t, VkDeviceSize(H) * 4}, {bwg}, {bwu}, {bs}, {bz}, {brr, rs * t, 64},
                          {bhh, hs * t, VkDeviceSize(K) * I * 4}};
            gu.groups = (K * I + 7) / 8;
            Dispatch dn;
            dn.kernel = &c.dev.kernel("moe_down");
            dn.params.u[0] = I, dn.params.u[1] = H, dn.params.u[2] = t * H, dn.params.u[3] = soff_d;
            dn.params.u[4] = mc.mode, dn.params.u[5] = I, dn.params.u[6] = E, dn.params.u[7] = K;
            dn.storage = {{bhh, hs * t, VkDeviceSize(K) * I * 4}, {bwd}, {bs}, {bz}, {brr, rs * t, 64}, {byy}};
            dn.groups = (H + 7) / 8;
            dd.push_back(gu), dd.push_back(dn);
        }
        c.run(dd, 0, 0);
        auto per = c.get<float>(byy, size_t(n) * H);
        double max_abs = 0, max_ref = 0;
        size_t same = 0;
        for (size_t i = 0; i < per.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(per[i]) - out[i]));
            max_ref = std::max(max_ref, std::fabs(double(per[i])));
            same += per[i] == out[i];
        }
        const bool ok = max_abs <= 1e-5 * std::max(1.0, max_ref) && std::isfinite(max_abs);
        std::printf("%-28s n=%-7zu max|ref|=%-10.4g max abs err=%-10.3g (rel %.3g, %zu bit-equal) %s\n",
                    ("chunk moe vs per-token " + std::string(mc.name)).c_str(), per.size(), max_ref, max_abs,
                    max_abs / std::max(max_ref, 1e-30), same, ok ? "OK" : "FAIL");
        if (!ok)
            ++failures;
    }
    // a second run: the same bits (plan and output)
    c.dev.upload(*by, 0, y0.data(), y0.size() * 4);
    c.dev.fill_zero(*bplan);
    c.run(ds, 0, 0, n);
    check_rerun("chunk moe plan " + std::string(mc.name), plan, c.get<uint32_t>(bplan, mp.words));
    check_rerun("chunk moe out " + std::string(mc.name), out, c.get<float>(by, size_t(T) * H));
    c.release_from(mark);
}

// ---- Inkling-2 prefill chunk kernels (Stage 1a): each <k>_pf / pf_sconv / pf_dynconv run once over a chunk of n
// tokens from position p0 must give the same bits as its decode kernel stepped token by token (st.pos = p0 + tok),
// over the whole output buffers (the rows past n, the padding between rows and the other cache slots included).
int pf_cases = 0, pf_diffs = 0;

void bits_same(const std::string& name, const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
    ++pf_cases;
    size_t diff = 0, first = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (got[i] != want[i] && diff++ == 0)
            first = i;
    if (got.size() != want.size() || diff) {
        std::printf("%-72s BITS-DIFF (%zu of %zu words; first at %zu: %08x vs %08x)\n", name.c_str(), diff,
                    want.size(), first, got.empty() ? 0u : got[first], want.empty() ? 0u : want[first]);
        ++failures, ++pf_diffs;
    } else {
        std::printf("%-72s BITS-SAME (%zu words)\n", name.c_str(), want.size());
    }
}

std::string pf_tag(const char* k, uint32_t T, uint32_t n, uint32_t p0) {
    return std::string(k) + " T" + std::to_string(T) + " n" + std::to_string(n) + " p0 " + std::to_string(p0);
}

// D9 qprep_pf: x rows of x_ts floats (padding after the heads); heads alternate small / large norms, so the clip is
// both hit and not hit; with LOGSC the chunk may cross the log-scaling floor (pos + 1 = NFLOOR)
void test_qprep_pf(Ctx& c, uint32_t hd, uint32_t nh, uint32_t T, uint32_t n, uint32_t p0, bool logsc, float nfloor) {
    const size_t mark = c.owned.size();
    const uint32_t s_off = 6, x_off = 4, x_ts = nh * hd + 3;
    const float thr = 22.627416997969522f, alpha = 0.1f;
    std::vector<float> x = randf(x_off + size_t(T) * x_ts + 2, -0.5f, 0.5f);
    for (uint32_t tok = 0; tok < T; ++tok)
        for (uint32_t h = 1; h < nh; h += 2)
            for (uint32_t i = 0; i < hd; ++i)
                x[x_off + size_t(tok) * x_ts + h * hd + i] *= 8.f;
    auto cn = randf(s_off + size_t(nh) * hd, 0.5f, 1.5f);
    const Buffer *ba = c.buf("xa", x), *bb = c.buf("xb", x), *bn = c.buf("n", cn);
    Dispatch d;
    d.kernel = &c.dev.kernel("qprep");
    d.params.u[0] = hd, d.params.u[1] = nh, d.params.u[2] = s_off, d.params.u[3] = logsc ? 1 : 0;
    d.params.f[0] = thr, d.params.f[1] = alpha, d.params.f[2] = nfloor, d.params.f[3] = 1e-6f;
    d.storage = {{ba}, {bn}};
    d.groups = nh;
    for (uint32_t tok = 0; tok < n; ++tok) {
        d.params.u[4] = x_off + tok * x_ts;
        c.run({d}, 0, p0 + tok);
    }
    d.kernel = &c.dev.kernel("qprep_pf");
    d.params.u[4] = x_off, d.params.u[5] = x_ts;
    d.storage = {{bb}, {bn}};
    d.groups = T * nh;
    c.run({d}, 0, p0, n);
    bits_same(pf_tag("qprep_pf", T, n, p0) + " hd" + std::to_string(hd) + "x" + std::to_string(nh) +
                  (logsc ? " log floor " + std::to_string(int(nfloor)) : ""),
              c.get<uint32_t>(bb, x.size()), c.get<uint32_t>(ba, x.size()));
    c.release_from(mark);
}

// D13 relbias_pf: relative states [T][r_ts]; output bias[tok][h][d]. The decode kernel runs per token on that
// token's states copied out; the rows past n must stay as they were (the buffer starts with random bits).
void test_relbias_pf(Ctx& c, uint32_t nh, uint32_t dr, uint32_t rel, uint32_t T, uint32_t n, uint32_t p0, float alpha,
                     float nfloor) {
    const size_t mark = c.owned.size();
    const float clip = 8.f;
    const uint32_t r_ts = nh * dr + 2;
    auto r = randf(size_t(T) * r_ts, -0.3f, 0.3f);
    for (uint32_t tok = 0; tok < T; ++tok)  // every other head far above the clip
        for (uint32_t h = 0; h < nh; h += 2)
            for (uint32_t k = 0; k < dr; ++k)
                r[size_t(tok) * r_ts + h * dr + k] *= 40.f;
    auto scale = randf(size_t(nh) * dr, 0.5f, 1.5f);
    auto proj = randf(size_t(dr) * rel, -1.f, 1.f);
    const size_t per = size_t(nh) * rel;
    auto b0 = randf(size_t(T) * per);
    std::vector<uint32_t> want(b0.size());
    std::memcpy(want.data(), b0.data(), b0.size() * 4);
    const Buffer *bs = c.buf("rs", scale), *bp = c.buf("proj", proj);
    const Buffer *bt = c.buf("bias1", nullptr, per * 4);
    for (uint32_t tok = 0; tok < n; ++tok) {
        std::vector<float> rt(r.begin() + size_t(tok) * r_ts, r.begin() + size_t(tok) * r_ts + size_t(nh) * dr);
        const Buffer* br = c.buf("r1", rt);
        c.run({relbias_dispatch(c, br, bs, bp, bt, nh, dr, rel, clip, alpha, nfloor)}, 0, p0 + tok);
        auto got = c.get<uint32_t>(bt, per);
        std::copy(got.begin(), got.end(), want.begin() + tok * per);
    }
    const Buffer *br = c.buf("r", r), *bb = c.buf("bias", b0);
    Dispatch d = relbias_dispatch(c, br, bs, bp, bb, nh, dr, rel, clip, alpha, nfloor);
    d.kernel = &c.dev.kernel("relbias_pf");
    d.params.u[3] = r_ts;
    d.groups = T * nh * ((rel + 255) / 256);
    c.run({d}, 0, p0, n);
    bits_same(pf_tag("relbias_pf", T, n, p0) + " " + std::to_string(nh) + "x" + std::to_string(dr) + " rel " +
                  std::to_string(rel) + (alpha != 0 ? " log floor " + std::to_string(int(nfloor)) : ""),
              c.get<uint32_t>(bb, b0.size()), want);
    c.release_from(mark);
}

// D12 kvstore_pf: k [T][k_ts], v [T][v_ts]; both caches compared whole (slots outside the chunk stay zero); with a
// RING the chunk may cross the ring's wrap
void test_kvstore_pf(Ctx& c, uint32_t hd, uint32_t nkv, uint32_t slots, uint32_t ring, uint32_t T, uint32_t n,
                     uint32_t p0) {
    const size_t mark = c.owned.size();
    const uint32_t k_off = 3, v_off = 5, k_ts = nkv * hd + 1, v_ts = nkv * hd + 4;
    auto k = randf(k_off + size_t(T) * k_ts, -1, 1), v = randf(v_off + size_t(T) * v_ts, -0.05f, 0.05f);
    for (uint32_t tok = 0; tok < T; ++tok)
        for (uint32_t h = 1; h < nkv; h += 2)
            for (uint32_t i = 0; i < hd; ++i)
                k[k_off + size_t(tok) * k_ts + h * hd + i] *= 8.f;
    const size_t words = size_t(slots) * nkv * hd / 2;
    const Buffer *bk = c.buf("k", k), *bv = c.buf("v", v);
    const Buffer *ka = c.buf("kca", nullptr, words * 4), *va = c.buf("vca", nullptr, words * 4);
    const Buffer *kb = c.buf("kcb", nullptr, words * 4), *vb = c.buf("vcb", nullptr, words * 4);
    Dispatch d;
    d.kernel = &c.dev.kernel("kvstore");
    d.params.u[0] = hd, d.params.u[1] = nkv, d.params.u[2] = ring;
    d.params.f[0] = 22.627416997969522f, d.params.f[1] = 1e-6f, d.params.f[2] = 1e-6f;
    d.storage = {{bk}, {bv}, {ka}, {va}};
    d.groups = 2 * nkv;
    for (uint32_t tok = 0; tok < n; ++tok) {
        d.params.u[3] = k_off + tok * k_ts, d.params.u[4] = v_off + tok * v_ts;
        c.run({d}, 0, p0 + tok);
    }
    d.kernel = &c.dev.kernel("kvstore_pf");
    d.params.u[3] = k_off, d.params.u[4] = v_off, d.params.u[5] = k_ts, d.params.u[6] = v_ts;
    d.storage = {{bk}, {bv}, {kb}, {vb}};
    d.groups = T * 2 * nkv;
    c.run({d}, 0, p0, n);
    const std::string tag = pf_tag("kvstore_pf", T, n, p0) + " hd" + std::to_string(hd) + " kv" + std::to_string(nkv) +
                            (ring ? " ring " + std::to_string(ring) : " slots " + std::to_string(slots));
    bits_same(tag + " K", c.get<uint32_t>(kb, words), c.get<uint32_t>(ka, words));
    bits_same(tag + " V", c.get<uint32_t>(vb, words), c.get<uint32_t>(va, words));
    c.release_from(mark);
}

// D19 router_pf: logits [T][E]; per token one `uint ids[8]; float weights[8];` record. Rows: random, exact ties at
// the 8th place, all equal, bias-made ties; the output starts with random bits (untouched slots must stay)
void test_router_pf(Ctx& c, uint32_t E, uint32_t topk, uint32_t T, uint32_t n) {
    const size_t mark = c.owned.size();
    const uint32_t l_off = 3, b_off = 2, o_off = 4;
    auto bias = randf(E, -0.1f, 0.1f);
    const uint32_t tie0 = E / 2;  // experts tie0 .. tie0 + 3 have bias 0: equal logits there are exact rank ties
    for (uint32_t e = tie0; e < tie0 + 4 && e < E; ++e)
        bias[e] = 0.f;
    std::vector<float> nb(b_off, 9.f);
    nb.insert(nb.end(), bias.begin(), bias.end());
    std::vector<float> lg = randf(l_off + size_t(T) * E, -4, 4);
    for (uint32_t tok = 0; tok < T; ++tok) {
        float* l = &lg[l_off + size_t(tok) * E];
        if (tok % 4 == 1 && E >= 16) {  // topk - 2 clear winners, then 4 exactly tied experts for the last 2 places
            for (uint32_t e = 0; e < E; ++e)
                l[e] = -3.f;
            for (uint32_t e = 0; e + 2 < topk; ++e)
                l[(e * 5 + tok) % tie0] = 5.f;
            for (uint32_t e = tie0; e < tie0 + 4; ++e)
                l[e] = 1.f;
        } else if (tok % 4 == 2) {  // all equal
            for (uint32_t e = 0; e < E; ++e)
                l[e] = 0.25f;
        }
    }
    auto o0 = randi8(4 * (o_off + size_t(T) * 16 + 2));
    std::vector<uint32_t> ow(o0.size() / 4);
    std::memcpy(ow.data(), o0.data(), o0.size());
    const Buffer *bl = c.buf("l", lg), *bn = c.buf("n", nb), *ba = c.buf("oa", ow), *bb = c.buf("ob", ow);
    Dispatch d;
    d.kernel = &c.dev.kernel("router");
    d.params.u[0] = E, d.params.u[1] = topk, d.params.u[3] = b_off;
    d.params.f[0] = 1e-20f, d.params.f[1] = 8.0f;
    d.storage = {{bl}, {bn}, {ba}};
    for (uint32_t tok = 0; tok < n; ++tok) {
        d.params.u[2] = l_off + tok * E, d.params.u[4] = o_off + tok * 16;
        c.run({d}, 0, 77 + tok);
    }
    d.kernel = &c.dev.kernel("router_pf");
    d.params.u[2] = l_off, d.params.u[4] = o_off;
    d.storage = {{bl}, {bn}, {bb}};
    d.groups = T;
    c.run({d}, 0, 77, n);
    bits_same("router_pf T" + std::to_string(T) + " n" + std::to_string(n) + " E" + std::to_string(E) + " top" +
                  std::to_string(topk) + " (ids + weights)",
              c.get<uint32_t>(bb, ow.size()), c.get<uint32_t>(ba, ow.size()));
    c.release_from(mark);
}

// D3 / D4 blockres_pf: block states [nb][T][ts] (rows of ts >= H floats, blocks bs_ns apart), partial state [T][ts],
// output [nq][T][ts] (queries o_qs apart). The decode kernel runs per token on that token's rows gathered into its
// own layout. row >= 0: the ROW mode (token `row` into output row 0, one workgroup).
void test_blockres_pf(Ctx& c, uint32_t H, uint32_t nb, uint32_t nq, uint32_t T, uint32_t n, int row = -1) {
    const size_t mark = c.owned.size();
    const uint32_t bs_off = 3, p_off = 5, q_off = 7, o_off = 2, ts = H + 5, bs_ns = T * ts + 7, o_qs = T * ts + 3;
    std::vector<float> bsv = randf(bs_off + size_t(std::max(nb, 1u)) * bs_ns, -1, 1);
    for (uint32_t b = 0; b < nb; ++b)
        for (size_t i = 0; i < bs_ns; ++i)
            bsv[bs_off + b * bs_ns + i] *= 0.7f * (b + 1);
    auto part = randf(p_off + size_t(T) * ts, -5, 5);
    auto cn = randf(q_off + size_t(nq) * H, -4, 4);
    auto o0 = randf(o_off + size_t(nq) * o_qs + 3);
    std::vector<uint32_t> want(o0.size());
    std::memcpy(want.data(), o0.data(), o0.size() * 4);
    const Buffer* bn = c.buf("n", cn);
    const float scale = float(1.0 / std::sqrt(double(H)));
    Dispatch d;
    d.kernel = &c.dev.kernel("blockres");
    d.params.u[0] = H, d.params.u[1] = nb, d.params.u[2] = nq, d.params.u[3] = 0;
    d.params.u[4] = 0, d.params.u[5] = q_off, d.params.u[6] = 0;
    d.params.f[0] = 1e-6f, d.params.f[1] = scale;
    const Buffer* bo1 = c.buf("o1", nullptr, size_t(nq) * H * 4);
    for (uint32_t tok = 0; tok < (row >= 0 ? 1u : n); ++tok) {
        const uint32_t src = row >= 0 ? uint32_t(row) : tok, dst = row >= 0 ? 0u : tok;
        std::vector<float> b1(size_t(nb) * H + 1), p1(part.begin() + p_off + size_t(src) * ts,
                                                       part.begin() + p_off + size_t(src) * ts + H);
        for (uint32_t b = 0; b < nb; ++b)
            std::copy_n(bsv.begin() + bs_off + b * bs_ns + size_t(src) * ts, H, b1.begin() + size_t(b) * H);
        const Buffer *bb1 = c.buf("bs1", b1), *bp1 = c.buf("p1", p1);
        d.storage = {{bb1}, {bp1}, {bn}, {bo1}};
        c.run({d}, 0, 0);
        auto got = c.get<uint32_t>(bo1, size_t(nq) * H);
        for (uint32_t q = 0; q < nq; ++q)
            std::copy_n(got.begin() + size_t(q) * H, H, want.begin() + o_off + size_t(q) * o_qs + size_t(dst) * ts);
    }
    const Buffer *bb = c.buf("bs", bsv), *bp = c.buf("p", part), *bo = c.buf("o", o0);
    d.kernel = &c.dev.kernel("blockres_pf");
    d.params.u[3] = bs_off, d.params.u[4] = p_off, d.params.u[6] = o_off;
    d.params.u[7] = bs_ns, d.params.u[8] = o_qs, d.params.u[9] = ts, d.params.u[10] = row >= 0 ? 1 : 0;
    d.storage = {{bb}, {bp}, {bn}, {bo}};
    d.groups = row >= 0 ? 1 : T;
    c.run({d}, 0, 0, n, row >= 0 ? uint32_t(row) : 0);
    bits_same("blockres_pf T" + std::to_string(T) + " n" + std::to_string(n) + " H" + std::to_string(H) + " blocks " +
                  std::to_string(nb) + " q" + std::to_string(nq) + (row >= 0 ? " ROW " + std::to_string(row) : ""),
              c.get<uint32_t>(bo, o0.size()), want);
    c.release_from(mark);
}

// D5 msg_gate_pf: MODE 0 (h, m [T][H] -> y [T][2H]) and MODE 1 (fg [T][fg_ts], forget then message; y [T][H], or h
// itself in place)
void test_msg_gate_pf(Ctx& c, uint32_t H, uint32_t T, uint32_t n, bool inplace) {
    const size_t mark = c.owned.size();
    const uint32_t h_off = 3, m_off = 1, y_off = 2, fg_off = 4, fg_ts = 2 * H + 3;
    auto h = randf(h_off + size_t(T) * H + 2, -3, 3), m = randf(m_off + size_t(T) * H, -0.2f, 0.2f);
    auto fg = randf(fg_off + size_t(T) * fg_ts, -4, 4);
    auto y0 = randf(y_off + size_t(T) * 2 * H + 2);
    const Buffer *bm = c.buf("m", m), *bfg = c.buf("fg", fg);
    const std::string tag = "msg_gate_pf T" + std::to_string(T) + " n" + std::to_string(n) + " H" + std::to_string(H);
    // MODE 0
    {
        const Buffer *bh = c.buf("h", h), *ya = c.buf("ya", y0), *yb = c.buf("yb", y0);
        Dispatch d;
        d.kernel = &c.dev.kernel("msg_gate");
        d.params.u[0] = H, d.params.u[1] = 0, d.params.u[4] = fg_off;
        d.params.f[0] = 1e-6f;
        d.storage = {{bh}, {bm}, {bfg}, {ya}};
        for (uint32_t tok = 0; tok < n; ++tok) {
            d.params.u[2] = h_off + tok * H, d.params.u[3] = m_off + tok * H, d.params.u[5] = y_off + tok * 2 * H;
            c.run({d}, 0, 0);
        }
        d.kernel = &c.dev.kernel("msg_gate_pf");
        d.params.u[2] = h_off, d.params.u[3] = m_off, d.params.u[5] = y_off;
        d.storage = {{bh}, {bm}, {bfg}, {yb}};
        d.groups = T;
        c.run({d}, 0, 0, n);
        bits_same(tag + " MODE 0", c.get<uint32_t>(yb, y0.size()), c.get<uint32_t>(ya, y0.size()));
    }
    // MODE 1
    {
        const Buffer *ha = c.buf("ha", h), *hb = c.buf("hb", h);
        const Buffer *ya = inplace ? ha : c.buf("ya", y0), *yb = inplace ? hb : c.buf("yb", y0);
        const uint32_t yo = inplace ? h_off : y_off;
        Dispatch d;
        d.kernel = &c.dev.kernel("msg_gate");
        d.params.u[0] = H, d.params.u[1] = 1;
        d.params.f[0] = 1e-6f;
        d.storage = {{ha}, {bm}, {bfg}, {ya}};
        d.groups = (H + 255) / 256;
        for (uint32_t tok = 0; tok < n; ++tok) {
            d.params.u[2] = h_off + tok * H, d.params.u[3] = m_off + tok * H;
            d.params.u[4] = fg_off + tok * fg_ts, d.params.u[5] = yo + tok * H;
            c.run({d}, 0, 0);
        }
        d.kernel = &c.dev.kernel("msg_gate_pf");
        d.params.u[2] = h_off, d.params.u[3] = m_off, d.params.u[4] = fg_off, d.params.u[5] = yo, d.params.u[6] = fg_ts;
        d.storage = {{hb}, {bm}, {bfg}, {yb}};
        d.groups = (T * H + 255) / 256;
        c.run({d}, 0, 0, n);
        const size_t ny = inplace ? h.size() : y0.size();
        bits_same(tag + " MODE 1" + (inplace ? " in place" : ""), c.get<uint32_t>(yb, ny), c.get<uint32_t>(ya, ny));
    }
    c.release_from(mark);
}

// D10 / D17 / D18 pf_sconv and D11 pf_dynconv: a run of chunks (sizes `chunks`, each one pf dispatch) against the
// decode kernel over every token in turn; x rows of x_ts floats; the conv state carries across chunks and starts
// random (a state left by earlier tokens). Compared: all of x and the state.
void test_pf_conv(Ctx& c, bool dyn, uint32_t ch, uint32_t k, uint32_t nh, bool add, const std::vector<uint32_t>& chunks) {
    const size_t mark = c.owned.size();
    uint32_t total = 0;
    for (uint32_t n : chunks)
        total += n;
    const uint32_t w_off = 3, s_off = 5, x_off = 2, r_off = 1, d_off = 4, km = k - 1, x_ts = ch + 3, r_ts = ch + 1,
                   d_ts = nh * k + 2;
    auto cn = randf(w_off + size_t(ch) * k, -0.5f, 0.5f);
    auto s0 = randf(s_off + size_t(ch) * km + 3, -2, 2);
    auto x = randf(x_off + size_t(total) * x_ts + 2, -3, 3);
    auto r = randf(r_off + size_t(total) * r_ts, -1, 1);
    auto dw = randf(d_off + size_t(total) * d_ts, -1, 1);
    const Buffer *bn = c.buf("n", cn), *br = c.buf("r", r), *bd = c.buf("d", dw);
    const Buffer *xa = c.buf("xa", x), *xb = c.buf("xb", x), *sa = c.buf("sa", s0), *sb = c.buf("sb", s0);
    const float div = float(std::sqrt(double(dyn ? 2 * k + 1 : k + 1)));
    Dispatch d;
    d.kernel = &c.dev.kernel(dyn ? "dynconv" : "sconv");
    d.params.u[0] = ch, d.params.u[1] = k;
    if (dyn)
        d.params.u[2] = nh, d.params.u[3] = w_off, d.params.u[4] = s_off;
    else
        d.params.u[2] = w_off, d.params.u[3] = s_off, d.params.u[5] = add ? 1 : 0;
    d.params.f[0] = div;
    d.storage = dyn ? std::vector<Range>{{xa}, {bn}, {bd}, {sa}} : std::vector<Range>{{xa}, {bn}, {sa}, {br}};
    d.groups = (ch + 255) / 256;
    for (uint32_t tok = 0; tok < total; ++tok) {
        if (dyn)
            d.params.u[5] = d_off + tok * d_ts, d.params.u[6] = x_off + tok * x_ts;
        else
            d.params.u[4] = x_off + tok * x_ts, d.params.u[6] = r_off + tok * r_ts;
        c.run({d}, 0, 9 + tok);
    }
    d.kernel = &c.dev.kernel(dyn ? "pf_dynconv" : "pf_sconv");
    d.storage = dyn ? std::vector<Range>{{xb}, {bn}, {bd}, {sb}} : std::vector<Range>{{xb}, {bn}, {sb}, {br}};
    d.params.u[7] = x_ts, d.params.u[8] = dyn ? d_ts : r_ts;
    d.groups = (ch + 63) / 64;
    std::string sizes;
    uint32_t start = 0;
    for (uint32_t n : chunks) {
        if (dyn)
            d.params.u[5] = d_off + start * d_ts, d.params.u[6] = x_off + start * x_ts;
        else
            d.params.u[4] = x_off + start * x_ts, d.params.u[6] = r_off + start * r_ts;
        c.run({d}, 0, 9 + start, n);
        start += n;
        sizes += (sizes.empty() ? "" : ",") + std::to_string(n);
    }
    const std::string tag = std::string(dyn ? "pf_dynconv C" : "pf_sconv C") + std::to_string(ch) + " K" +
                            std::to_string(k) + (dyn ? " H" + std::to_string(nh) : "") + (add ? " +res" : "") +
                            " chunks " + sizes;
    bits_same(tag + " (x)", c.get<uint32_t>(xb, x.size()), c.get<uint32_t>(xa, x.size()));
    bits_same(tag + " (state)", c.get<uint32_t>(sb, s0.size()), c.get<uint32_t>(sa, s0.size()));
    c.release_from(mark);
}

// pf_copy: a contiguous range, bit for bit (NaN payloads included: random words), nothing outside it written
void test_pf_copy(Ctx& c, uint32_t cnt, uint32_t s_off, uint32_t d_off) {
    const size_t mark = c.owned.size();
    auto sb8 = randi8(4 * (s_off + size_t(cnt) + 5)), db8 = randi8(4 * (d_off + size_t(cnt) + 5));
    std::vector<uint32_t> src(sb8.size() / 4), dst(db8.size() / 4);
    std::memcpy(src.data(), sb8.data(), sb8.size());
    std::memcpy(dst.data(), db8.data(), db8.size());
    const Buffer *bs = c.buf("s", src), *bd = c.buf("d", dst);
    Dispatch d;
    d.kernel = &c.dev.kernel("pf_copy");
    d.params.u[0] = cnt, d.params.u[1] = s_off, d.params.u[2] = d_off;
    d.storage = {{bs}, {bd}};
    d.groups = (cnt + 255) / 256;
    c.run({d}, 0, 0, 1);
    std::vector<uint32_t> want(dst);
    std::copy_n(src.begin() + s_off, cnt, want.begin() + d_off);
    bits_same("pf_copy " + std::to_string(cnt) + " words", c.get<uint32_t>(bd, dst.size()), want);
    c.release_from(mark);
}

void test_pf_chunk_kernels(Ctx& c) {
    // chunk sizes 1, 7, 40, 256 in a T = 256 chunk buffer (rows past n must stay untouched)
    const uint32_t T = 256;
    const uint32_t ns[] = {1u, 7u, 40u, 256u};
    for (uint32_t n : ns) {
        // D9: sliding layer (no log), full layer mid-cache, full layer chunks crossing the floor (pos + 1 = 8192)
        test_qprep_pf(c, 128, 24, T, n, 5000, false, 8192.f);
        test_qprep_pf(c, 128, 24, T, n, 8192 - 1 - n / 2, true, 8192.f);
        test_qprep_pf(c, 128, 24, T, n, 20000, true, 8192.f);
        test_qprep_pf(c, 16, 6, T, n, 0, true, 4.f);  // the tiny config's floor 4, from position 0
        // D13: sliding (no log), full layers across the floor
        test_relbias_pf(c, 24, 16, 1024, T, n, 300, 0.f, 8192.f);
        test_relbias_pf(c, 24, 16, 1024, T, n, 8192 - 1 - n / 2, 0.1f, 8192.f);
        // D12: from position 0, mid-cache, a 1024-slot ring across its wrap, and the cache's last slots
        test_kvstore_pf(c, 128, 8, 4096, 0, T, n, 0);
        test_kvstore_pf(c, 128, 8, 4096, 0, T, n, 1500);
        test_kvstore_pf(c, 128, 8, 1024, 1024, T, n, 1024 - n / 2);
        test_kvstore_pf(c, 128, 8, 4096, 0, T, n, 4096 - n);
        // D19
        test_router_pf(c, 128, 8, T, n);
        // D3 / D4: every (blocks, queries) shape the decode runs
        const uint32_t shapes[][2] = {{0, 1}, {1, 1}, {4, 1}, {1, 3}, {3, 3}, {4, 3}, {2, 4}, {4, 4}, {0, 4}};
        for (const auto& sh : shapes)
            if (n != 256 || sh[0] == 4)
                test_blockres_pf(c, 2304, sh[0], sh[1], T, n);
        // D5
        test_msg_gate_pf(c, 2304, T, n, false);
        test_msg_gate_pf(c, 2304, T, n, true);
        // D10 / D17 / D18 and D11: one chunk from the initial state, then the same size again (state carried)
        test_pf_conv(c, false, 2304, 4, 1, true, {n, n});
        test_pf_conv(c, false, 1024, 4, 1, false, {n});
        test_pf_conv(c, true, 1024, 4, 8, false, {n, n});
    }
    // the tiny config and odd shapes
    test_router_pf(c, 8, 2, 64, 37);
    test_router_pf(c, 96, 8, 64, 64);
    test_relbias_pf(c, 4, 4, 8, 64, 40, 2, 0.1f, 4.f);
    test_relbias_pf(c, 4, 4, 6, 64, 7, 0, 0.f, 4.f);
    test_relbias_pf(c, 3, 5, 300, 16, 9, 1000, 0.1f, 1004.f);
    test_kvstore_pf(c, 16, 2, 6, 6, 64, 6, 3);         // the tiny sliding ring (6 slots): a chunk of 6 across the wrap
    test_kvstore_pf(c, 64, 4, 128, 0, 64, 33, 17);
    test_qprep_pf(c, 300, 5, 16, 9, 9000, true, 8192.f);  // head dim above 256
    test_blockres_pf(c, 64, 2, 2, 64, 40);
    test_blockres_pf(c, 777, 4, 4, 16, 9);
    test_blockres_pf(c, 64, 4, 4, 64, 0);              // n = 0: nothing written
    // the prefill logits program's ROW mode (final_input: 1 query): rows 0, middle, last
    for (int row : {0, 101, 255})
        test_blockres_pf(c, 2304, 4, 1, 256, 256, row);
    test_blockres_pf(c, 777, 2, 3, 16, 16, 5);
    test_msg_gate_pf(c, 1000, 16, 9, false);
    test_msg_gate_pf(c, 64, 64, 33, true);
    // convs: chunks shorter than K - 1 (state and chunk mixed in the window), lanes shorter than K - 1 (a lane's
    // window spans earlier lanes), a run of different chunk sizes, K 2 / 3 / 8, odd channel counts (a partial
    // workgroup), the tiny model (C 16 or 32)
    test_pf_conv(c, false, 2304, 4, 1, true, {1, 2, 1, 3, 7, 5, 40, 256, 13});
    test_pf_conv(c, true, 1024, 4, 8, false, {1, 2, 1, 3, 7, 5, 40, 256, 13});
    test_pf_conv(c, false, 1001, 3, 1, true, {2, 9, 4});
    test_pf_conv(c, false, 300, 2, 1, false, {1, 6, 33});
    test_pf_conv(c, false, 130, 8, 1, true, {3, 6, 29, 1, 64});
    test_pf_conv(c, true, 96, 3, 3, false, {2, 9, 4});
    test_pf_conv(c, true, 64, 2, 1, false, {1, 6, 33});
    test_pf_conv(c, true, 136, 8, 17, false, {3, 6, 29, 1, 64});
    test_pf_conv(c, false, 32, 4, 1, true, {5, 1, 64});
    test_pf_conv(c, true, 16, 4, 2, false, {5, 1, 64});
    test_pf_copy(c, 1, 0, 3);
    test_pf_copy(c, 100003, 7, 2);
    test_pf_copy(c, 24 * 256 * 2304 / 8, 0, 0);
    std::printf(pf_diffs ? "PF BITS-DIFF %d of %d cases\n" : "PF BITS-SAME %d of %d cases\n", pf_cases - pf_diffs,
                pf_cases);
}

}  // namespace

// ---- matvec_zp_multi: N matvec_zp linears in one dispatch (a job table, as engine_ink.cpp records Inkling's attention
// projections) must give the same bits as one matvec_zp dispatch per linear, over the whole output buffer (the gaps
// between the outputs included), and match the CPU reference. Weights at 256-byte-aligned offsets of one slab bound
// from the first job's offset (not the slab's start); inputs and outputs at different offsets of one buffer each.
struct MJob {
    uint32_t rows, cols, in;  // in: which of the 3 inputs
};

void test_matvec_zp_multi(Ctx& c, const std::string& tag, const std::vector<MJob>& js) {
    uint32_t xs = 0;  // floats per input slot
    for (const MJob& j : js)
        xs = std::max(xs, (j.cols + 63) / 64 * 64);
    auto x = randf(size_t(3) * xs);
    std::vector<ZWeight> ws;
    ScaleZp sz;
    std::vector<uint32_t> soff, woff, yoff;
    std::vector<uint8_t> slab(256, 0x5a);  // the jobs start at 256: the binding's offset is not the slab's start
    uint32_t ylen = 64;                    // the outputs start at 64 floats
    for (size_t i = 0; i < js.size(); ++i) {
        ws.push_back(make_zweight(js[i].rows, js[i].cols, 0));
        soff.push_back(sz.add(ws.back(), uint32_t(3 + i)));
        woff.push_back(uint32_t(slab.size()));
        slab.insert(slab.end(), ws.back().bytes.begin(), ws.back().bytes.end());
        slab.resize((slab.size() + 255) / 256 * 256, 0x5a);
        yoff.push_back(ylen);
        ylen = (ylen + js[i].rows + 63) / 64 * 64;
    }
    auto y0 = randf(ylen);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", slab), *bs = c.buf("s", sz.sc), *bz = c.buf("z", sz.zp_words());
    const Buffer *ysep = c.buf("ysep", y0), *ybat = c.buf("ybat", y0);
    // one matvec_zp per job, inputs and weights bound by range as the engine's linear() does
    std::vector<Dispatch> ds(js.size());
    for (size_t i = 0; i < js.size(); ++i) {
        Dispatch& d = ds[i];
        d.kernel = &c.dev.kernel("matvec_zp");
        d.params.u[0] = js[i].cols, d.params.u[1] = js[i].rows, d.params.u[2] = yoff[i], d.params.u[3] = soff[i];
        d.storage = {{bx, VkDeviceSize(js[i].in) * xs * 4, VkDeviceSize(js[i].cols) * 4},
                     {bw, woff[i], VkDeviceSize(ws[i].bytes.size())},
                     {bs},
                     {ysep},
                     {bz}};
        d.groups = (js[i].rows + 7) / 8;
        d.barrier_after = i + 1 == js.size();
    }
    c.run(ds, 0, 0);
    // the batched dispatch: job table (first workgroup, x / 4, w / 16, rows), (cols, scale, y, 0)
    std::vector<uint32_t> table;
    uint32_t groups = 0;
    for (size_t i = 0; i < js.size(); ++i) {
        table.insert(table.end(), {groups, js[i].in * xs / 4, (woff[i] - 256) / 16, js[i].rows, js[i].cols, soff[i],
                                   yoff[i], 0u});
        groups += (js[i].rows + 7) / 8;
    }
    std::vector<uint32_t> padded(64, 0xdeadbeefu);  // the table at offset 256 of its buffer
    padded.insert(padded.end(), table.begin(), table.end());
    const Buffer* bt = c.buf("jobs", padded);
    Dispatch m;
    m.kernel = &c.dev.kernel("matvec_zp_multi");
    m.params.u[0] = uint32_t(js.size());
    m.storage = {{bx}, {bw, 256, VkDeviceSize(slab.size() - 256)}, {bs}, {ybat}, {bz}, {bt, 256, table.size() * 4}};
    m.groups = groups;
    c.run({m}, 0, 0);
    std::string name = "matvec_zp_multi " + tag + " (" + std::to_string(js.size()) + " jobs:";
    for (const MJob& j : js)
        name += " " + std::to_string(j.cols) + "->" + std::to_string(j.rows);
    name += ")";
    bits_same(name + " vs matvec_zp", c.get<uint32_t>(ybat, ylen), c.get<uint32_t>(ysep, ylen));
    auto got = c.get<float>(ybat, ylen);
    std::vector<float> g;
    std::vector<double> want;
    for (size_t i = 0; i < js.size(); ++i)
        for (uint32_t r = 0; r < js[i].rows; ++r) {
            g.push_back(got[yoff[i] + r]);
            want.push_back(ref_zdot(ws[i], r, x.data() + size_t(js[i].in) * xs));
        }
    report((name + " vs CPU").c_str(), g, want, 1e-5);
}

// ---- <k>_multi (Inkling decode kernels, several independent calls in one dispatch): the batched dispatch must give
// the same bits as one dispatch per call (recorded as the engine does, no barrier between them), over the whole output
// buffers. Offsets are given per call; the strides are the differences, as the engine passes them.

// msg_gate_multi: nj gates, h at h0 + j * hs (hs 0: one input for all), m at m0 + j * H (a loop layer's messages),
// MODE 0 into y[j * 2H], MODE 1 from fg[j * 2H] into y[y0 + j * H]
void test_msg_gate_multi(Ctx& c, uint32_t H, uint32_t nj, uint32_t hs) {
    const size_t mark = c.owned.size();
    const uint32_t h0 = 5, m0 = 3 * H, y1 = 7;
    auto h = randf(h0 + size_t(nj) * H + 3, -3, 3), m = randf(m0 + size_t(nj) * H + 1, -0.2f, 0.2f);
    auto fg = randf(size_t(nj) * 2 * H + 2, -4, 4);
    auto y0 = randf(size_t(nj) * 2 * H + 9);
    const Buffer *bh = c.buf("h", h), *bm = c.buf("m", m), *bfg = c.buf("fg", fg);
    const std::string tag = "msg_gate_multi H" + std::to_string(H) + " x" + std::to_string(nj) + " hs " +
                            std::to_string(hs);
    for (uint32_t mode = 0; mode < 2; ++mode) {
        const Buffer *ya = c.buf("ya", y0), *yb = c.buf("yb", y0);
        std::vector<Dispatch> ds;
        for (uint32_t j = 0; j < nj; ++j) {
            Dispatch d;
            d.kernel = &c.dev.kernel("msg_gate");
            d.params.u[0] = H, d.params.u[1] = mode, d.params.u[2] = h0 + j * hs, d.params.u[3] = m0 + j * H;
            d.params.u[4] = mode ? j * 2 * H : 0, d.params.u[5] = mode ? y1 + j * H : j * 2 * H;
            d.params.f[0] = 1e-6f;
            d.storage = {{bh}, {bm}, {bfg}, {ya}};
            d.groups = mode ? (H + 255) / 256 : 1;
            d.barrier_after = j + 1 == nj;
            ds.push_back(d);
        }
        c.run(ds, 0, 0);
        Dispatch d;
        d.kernel = &c.dev.kernel("msg_gate_multi");
        d.params.u[0] = H, d.params.u[1] = mode, d.params.u[2] = h0, d.params.u[3] = m0;
        d.params.u[4] = 0, d.params.u[5] = mode ? y1 : 0;
        d.params.u[6] = hs, d.params.u[7] = H, d.params.u[8] = mode ? 2 * H : 0, d.params.u[9] = mode ? H : 2 * H;
        d.params.u[10] = nj, d.params.f[0] = 1e-6f;
        d.storage = {{bh}, {bm}, {bfg}, {yb}};
        d.groups = nj * (mode ? (H + 255) / 256 : 1);
        c.run({d}, 0, 0);
        bits_same(tag + " MODE " + std::to_string(mode), c.get<uint32_t>(yb, y0.size()), c.get<uint32_t>(ya, y0.size()));
    }
    c.release_from(mark);
}

// rmsnorm_multi: nj norms of x[(1 + j * xs_h) * H ..] (xs_h 0: one input for all; x bound by range per norm, as the
// engine's rms() does) with their own weights, into y[j * H]
void test_rmsnorm_multi(Ctx& c, uint32_t H, uint32_t nj, uint32_t xs_h) {
    const size_t mark = c.owned.size();
    auto x = randf(size_t(2 + nj) * H, -3, 3), nw = randf(size_t(4) * H + 11, 0.5f, 1.5f), y0 = randf(size_t(nj) * H + 5);
    const uint32_t w[4] = {0, 11 + H, 3, 2 * H + 1};  // the norms' weights, overlapping or not, unaligned
    const Buffer *bx = c.buf("x", x), *bn = c.buf("nw", nw), *ya = c.buf("ya", y0), *yb = c.buf("yb", y0);
    std::vector<Dispatch> ds;
    for (uint32_t j = 0; j < nj; ++j) {
        Dispatch d;
        d.kernel = &c.dev.kernel("rmsnorm");
        d.params.u[0] = H, d.params.u[1] = w[j], d.params.f[0] = 1e-6f;
        d.storage = {{bx, VkDeviceSize(1 + j * xs_h) * H * 4, VkDeviceSize(H) * 4}, {bn},
                     {ya, VkDeviceSize(j) * H * 4, VkDeviceSize(H) * 4}};
        d.barrier_after = j + 1 == nj;
        ds.push_back(d);
    }
    c.run(ds, 0, 0);
    Dispatch d;
    d.kernel = &c.dev.kernel("rmsnorm_multi");
    d.params.u[0] = H, d.params.u[1] = nj, d.params.u[4] = H, d.params.u[5] = xs_h * H, d.params.u[6] = 0;
    d.params.u[7] = H, d.params.f[0] = 1e-6f;
    for (uint32_t j = 0; j < nj; ++j)
        d.params.u[8 + j] = w[j];
    d.storage = {{bx}, {bn}, {yb}};
    d.groups = nj;
    c.run({d}, 0, 0);
    bits_same("rmsnorm_multi H" + std::to_string(H) + " x" + std::to_string(nj) + " xs " + std::to_string(xs_h * H),
              c.get<uint32_t>(yb, y0.size()), c.get<uint32_t>(ya, y0.size()));
    c.release_from(mark);
}

// matvec_f32_multi: nj row-major calls [rows][in], x[j * in ..] -> y[j * rows ..] (as the message gates' forget and
// message projections: x gate_z, y gate_fg), each with its own weights at unaligned offsets of one buffer
void test_matvec_f32_multi(Ctx& c, uint32_t in, uint32_t rows, uint32_t nj) {
    const size_t mark = c.owned.size();
    const size_t wn = size_t(rows) * in;
    const uint32_t w[3] = {5, uint32_t(2 * wn + 9), uint32_t(wn + 7)};
    auto x = randf(size_t(nj) * in + 3), wt = randf(3 * wn + 16), y0 = randf(size_t(nj) * rows + 4);
    const Buffer *bx = c.buf("x", x), *bw = c.buf("w", wt), *ya = c.buf("ya", y0), *yb = c.buf("yb", y0);
    std::vector<Dispatch> ds;
    for (uint32_t j = 0; j < nj; ++j) {
        Dispatch d;
        d.kernel = &c.dev.kernel("matvec_f32");
        d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = j * rows, d.params.u[3] = w[j];
        d.params.u[4] = 0, d.params.u[5] = j * in, d.params.u[6] = 1;
        d.storage = {{bx}, {bw}, {ya}};
        d.groups = (rows + 7) / 8;
        d.barrier_after = j + 1 == nj;
        ds.push_back(d);
    }
    c.run(ds, 0, 0);
    Dispatch d;
    d.kernel = &c.dev.kernel("matvec_f32_multi");
    d.params.u[0] = in, d.params.u[1] = rows, d.params.u[2] = 0, d.params.u[3] = w[0];
    d.params.u[4] = 0, d.params.u[5] = 0, d.params.u[6] = 1, d.params.u[7] = nj;
    d.params.u[8] = in, d.params.u[9] = rows, d.params.u[10] = w[1], d.params.u[11] = w[2];
    d.storage = {{bx}, {bw}, {yb}};
    d.groups = nj * ((rows + 7) / 8);
    c.run({d}, 0, 0);
    bits_same("matvec_f32_multi " + std::to_string(in) + "->" + std::to_string(rows) + " x" + std::to_string(nj),
              c.get<uint32_t>(yb, y0.size()), c.get<uint32_t>(ya, y0.size()));
    c.release_from(mark);
}

// sconv_multi: the k and v convs of a sliding layer, x in two 256-byte-aligned ranges of one buffer (as proj's k and
// v), states at two offsets of one buffer, own weights each; `steps` tokens, then all of x and the states compared
void test_sconv_multi(Ctx& c, uint32_t ch, uint32_t k, uint32_t steps, bool add) {
    const size_t mark = c.owned.size();
    const uint32_t km = k - 1, x1 = 64 + (ch + 63) / 64 * 64, nx = x1 + (ch + 63) / 64 * 64 + 64;  // floats
    const uint32_t w[2] = {3, 3 + ch * k + 5}, so[2] = {1, 1 + ch * km}, ro[2] = {2, 2 + ch};
    auto cn = randf(w[1] + size_t(ch) * k + 1), s0 = randf(so[1] + size_t(ch) * km + 3, -2, 2);
    auto r = randf(ro[1] + ch + 1);
    const Buffer *bn = c.buf("n", cn), *br = c.buf("r", r), *sa = c.buf("sa", s0), *sb = c.buf("sb", s0);
    const float div = float(std::sqrt(double(k + 1)));
    const std::string tag = "sconv_multi C" + std::to_string(ch) + " K" + std::to_string(k) + (add ? " +res" : "");
    for (uint32_t t = 0; t < steps; ++t) {
        auto x = randf(nx, -3, 3);
        const Buffer *xa = c.buf("xa", x), *xb = c.buf("xb", x);
        std::vector<Dispatch> ds;
        for (uint32_t j = 0; j < 2; ++j) {
            Dispatch d;
            d.kernel = &c.dev.kernel("sconv");
            d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = w[j], d.params.u[3] = so[j];
            d.params.u[4] = 0, d.params.u[5] = add ? 1 : 0, d.params.u[6] = ro[j];
            d.params.f[0] = div;
            d.storage = {{xa, VkDeviceSize(j ? x1 : 64) * 4, VkDeviceSize(ch) * 4}, {bn}, {sa}, {br}};
            d.groups = (ch + 255) / 256;
            d.barrier_after = j == 1;
            ds.push_back(d);
        }
        c.run(ds, 0, 7 + t);
        Dispatch d;
        d.kernel = &c.dev.kernel("sconv_multi");
        d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = w[0], d.params.u[3] = so[0];
        d.params.u[4] = 0, d.params.u[5] = add ? 1 : 0, d.params.u[6] = ro[0];
        d.params.u[8] = w[1], d.params.u[9] = so[1], d.params.u[10] = x1 - 64, d.params.u[11] = ro[1];
        d.params.f[0] = div;
        d.storage = {{xb, 64 * 4, VkDeviceSize(x1 - 64 + ch) * 4}, {bn}, {sb}, {br}};
        d.groups = 2 * ((ch + 255) / 256);
        c.run({d}, 0, 7 + t);
        bits_same(tag + " token " + std::to_string(t), c.get<uint32_t>(xb, nx), c.get<uint32_t>(xa, nx));
    }
    bits_same(tag + " (states)", c.get<uint32_t>(sb, s0.size()), c.get<uint32_t>(sa, s0.size()));
    c.release_from(mark);
}

// blockres_multi: the message inputs of nj loop layers (nb block states bound by range, the partial state, 4 queries
// each, layer j's queries and output 4H further on), one blockres per layer vs one dispatch
void test_blockres_multi(Ctx& c, uint32_t H, uint32_t nb, uint32_t nq, uint32_t nj) {
    const size_t mark = c.owned.size();
    const uint32_t q_off = 7, o_off = 2;
    auto bsv = randf(size_t(nb + 1) * H + 1, -2, 2), part = randf(H, -5, 5);
    auto cn = randf(q_off + size_t(nj) * nq * H + 3, -4, 4), o0 = randf(o_off + size_t(nj) * nq * H + 3);
    const Buffer *bb = c.buf("bs", bsv), *bp = c.buf("p", part), *bn = c.buf("n", cn);
    const Buffer *oa = c.buf("oa", o0), *ob = c.buf("ob", o0);
    const float scale = float(1.0 / std::sqrt(double(H)));
    Dispatch d;
    d.kernel = &c.dev.kernel("blockres");
    d.params.u[0] = H, d.params.u[1] = nb, d.params.u[2] = nq, d.params.u[3] = 0, d.params.u[4] = 0;
    d.params.f[0] = 1e-6f, d.params.f[1] = scale;
    d.storage = {{bb, VkDeviceSize(H) * 4, VkDeviceSize(nb) * H * 4}, {bp}, {bn}, {oa}};  // rows 1 .. nb
    if ((H * 4) % 256)  // not a range offset: the whole buffer, rows from BS_OFF
        d.storage[0] = {bb}, d.params.u[3] = H;
    std::vector<Dispatch> ds;
    for (uint32_t j = 0; j < nj; ++j) {
        d.params.u[5] = q_off + j * nq * H, d.params.u[6] = o_off + j * nq * H;
        d.barrier_after = j + 1 == nj;
        ds.push_back(d);
    }
    c.run(ds, 0, 0);
    d.kernel = &c.dev.kernel("blockres_multi");
    d.params.u[5] = q_off, d.params.u[6] = o_off;
    d.params.u[7] = nj, d.params.u[8] = nq * H, d.params.u[9] = nq * H;
    d.storage[3] = {ob};
    d.groups = nj;
    d.barrier_after = true;
    c.run({d}, 0, 0);
    bits_same("blockres_multi H" + std::to_string(H) + " blocks " + std::to_string(nb) + " q" + std::to_string(nq) +
                  " x" + std::to_string(nj),
              c.get<uint32_t>(ob, o0.size()), c.get<uint32_t>(oa, o0.size()));
    c.release_from(mark);
}

// dynconv_multi: the k and v convs of a full layer, laid out as in proj: x (k, v) and the dynamic weights (k_dyn,
// v_dyn) in 256-byte-aligned ranges of ONE buffer (two bindings of it, ranges apart), states at two offsets of one
// buffer, own static weights each; `steps` tokens, then the whole buffer and the states compared
void test_dynconv_multi(Ctx& c, uint32_t ch, uint32_t nh, uint32_t k, uint32_t steps) {
    const size_t mark = c.owned.size();
    auto up = [](uint32_t n) { return (n + 63) / 64 * 64; };
    const uint32_t km = k - 1, xk = 64, xv = xk + up(ch), dk = xv + up(ch), dv = dk + up(nh * k), np = dv + up(nh * k);
    const uint32_t w[2] = {4, 4 + k * ch + 3}, so[2] = {3, 3 + ch * km};
    auto cn = randf(w[1] + size_t(k) * ch + 1, -0.5f, 0.5f), s0 = randf(so[1] + size_t(ch) * km + 2, -2, 2);
    const Buffer *bn = c.buf("n", cn), *sa = c.buf("sa", s0), *sb = c.buf("sb", s0);
    const float div = float(std::sqrt(double(2 * k + 1)));
    const std::string tag = "dynconv_multi C" + std::to_string(ch) + " H" + std::to_string(nh) + " K" + std::to_string(k);
    for (uint32_t t = 0; t < steps; ++t) {
        auto pv = randf(np, -3, 3);
        const Buffer *pa = c.buf("pa", pv), *pb = c.buf("pb", pv);
        std::vector<Dispatch> ds;
        for (uint32_t j = 0; j < 2; ++j) {
            Dispatch d;
            d.kernel = &c.dev.kernel("dynconv");
            d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = nh, d.params.u[3] = w[j];
            d.params.u[4] = so[j], d.params.u[5] = 0, d.params.u[6] = 0;
            d.params.f[0] = div;
            d.storage = {{pa, VkDeviceSize(j ? xv : xk) * 4, VkDeviceSize(ch) * 4}, {bn},
                         {pa, VkDeviceSize(j ? dv : dk) * 4, VkDeviceSize(nh) * k * 4}, {sa}};
            d.groups = (ch + 255) / 256;
            d.barrier_after = j == 1;
            ds.push_back(d);
        }
        c.run(ds, 0, t);
        Dispatch d;
        d.kernel = &c.dev.kernel("dynconv_multi");
        d.params.u[0] = ch, d.params.u[1] = k, d.params.u[2] = nh, d.params.u[3] = w[0];
        d.params.u[4] = so[0], d.params.u[5] = 0, d.params.u[6] = 0;
        d.params.u[8] = w[1], d.params.u[9] = so[1], d.params.u[10] = dv - dk, d.params.u[11] = xv - xk;
        d.params.f[0] = div;
        d.storage = {{pb, VkDeviceSize(xk) * 4, VkDeviceSize(xv - xk + ch) * 4}, {bn},
                     {pb, VkDeviceSize(dk) * 4, VkDeviceSize(dv - dk + nh * k) * 4}, {sb}};
        d.groups = 2 * ((ch + 255) / 256);
        c.run({d}, 0, t);
        bits_same(tag + " token " + std::to_string(t), c.get<uint32_t>(pb, np), c.get<uint32_t>(pa, np));
    }
    bits_same(tag + " (states)", c.get<uint32_t>(sb, s0.size()), c.get<uint32_t>(sa, s0.size()));
    c.release_from(mark);
}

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
        test_embed_dev(c, 1000, 1024, 3);
        test_embed_dev(c, 1000, 1024, 777);
        for (const char* kind : {"random", "ties", "equal", "negative", "last"})
            for (uint32_t n : {151936u, 4096u, 4097u, 1000u, 262144u})
                test_argmax(c, n, kind);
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
        // the single-pass kernel (decode below kSplitFrom), across its 256-key chunk edge and beyond
        for (uint32_t pos : {0u, 1u, 200u, 255u, 256u, 700u})
            test_attn(c, 128, 16, 8, 4096, pos, 0, true);
        // the other head sizes the kernels support (256 % (head_dim / 2) == 0)
        test_qkrope(c, 64, 8, 4, 64, 21);
        test_qkrope(c, 256, 8, 2, 64, 33);
        test_attn(c, 64, 8, 4, 1024, 300);
        test_attn(c, 256, 8, 2, 1024, 300);
        test_attn(c, 64, 8, 4, 1024, 255, 0, true);
        test_attn(c, 256, 8, 2, 1024, 255, 0, true);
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
        // batched prefill: chunk buffers of T rows, cnt live (full, odd, partial, a single token, two token tiles)
        test_pf_mm(c, 1024, 1000, 64, 64, 0, 0);
        test_pf_mm(c, 1024, 1000, 64, 37, 0, 1);
        test_pf_mm(c, 1024, 2048, 64, 64, 64, 0);
        test_pf_mm(c, 3072, 1024, 64, 5, 64, 1);
        test_pf_mm(c, 1024, 1000, 64, 17, 128, 0);
        test_pf_mm(c, 1024, 100, 64, 1, 32, 1);
        test_pf_mm(c, 1024, 100, 128, 70, 0, 0);
        test_pf_mm(c, 1024, 3072, 64, 33, 0, 2);
        test_pf_mm(c, 1024, 3072, 64, 64, 64, 2);
        test_pf_mm(c, 16, 70, 32, 3, 0, 0);
        test_pf_rmsnorm(c, 1024, 64, 64);
        test_pf_rmsnorm(c, 1024, 64, 23);
        test_pf_embed(c, 1000, 1024, 64, {3, 777, 500, 499, 3, 999, 0});
        test_pf_qkrope(c, 128, 16, 8, 256, 0, 64, 64);
        test_pf_qkrope(c, 128, 16, 8, 256, 100, 64, 37);
        test_pf_qkrope(c, 64, 8, 4, 256, 7, 64, 1);
        test_pf_qkrope(c, 256, 8, 2, 256, 33, 64, 50);
        test_pf_attn(c, 128, 16, 8, 1024, 0, 64, 64);
        test_pf_attn(c, 128, 16, 8, 1024, 0, 64, 1);
        test_pf_attn(c, 128, 16, 8, 1024, 100, 64, 37);
        test_pf_attn(c, 128, 16, 8, 1024, 129, 128, 100);
        test_pf_attn(c, 128, 16, 8, 4096, 4096 - 50, 64, 50);
        test_pf_attn(c, 128, 16, 8, 4096, 4096 - 64, 64, 64);
        test_pf_attn(c, 64, 8, 4, 1024, 300, 64, 64);
        test_pf_attn(c, 64, 8, 4, 1024, 0, 64, 45);
        test_pf_attn(c, 256, 8, 2, 1024, 77, 64, 13);
        test_pf_attn(c, 256, 8, 2, 1024, 0, 64, 64);
        // hybrid (Qwen3.5) kernels: partial rotary (64 of 256 dims), the DeltaNet conv and recurrence, the output gate
        test_qkrope(c, 256, 8, 2, 64, 33, 64);
        test_qkrope(c, 256, 8, 2, 4096, 4095, 64);
        test_pf_qkrope(c, 256, 8, 2, 256, 33, 64, 50, 64);
        // Qwen3.5-27B's gated attention: head_dim 256, 24 query heads over 4 KV heads (6 per KV head), n_ctx 4096
        for (uint32_t pos : {0u, 255u, 256u, 1023u, 2857u, 4095u})
            test_attn(c, 256, 24, 4, 4096, pos);
        for (uint32_t pos : {0u, 1u, 200u, 255u})
            test_attn(c, 256, 24, 4, 4096, pos, 0, true);
        test_pf_attn(c, 256, 24, 4, 4096, 0, 64, 64);
        test_pf_attn(c, 256, 24, 4, 4096, 1000, 64, 37);
        test_pf_attn(c, 256, 24, 4, 4096, 4096 - 50, 64, 50);
        test_conv(c, 6144, 4, 1, 1, false);
        test_conv(c, 1000, 4, 64, 37, true);
        test_conv(c, 300, 2, 8, 8, true);
        test_deltanet(c, 16, 16, 1, 1, false);
        test_deltanet(c, 16, 16, 64, 23, true);
        test_deltanet(c, 4, 8, 16, 5, true);    // 2 value heads per key head (repeat_interleave)
        test_deltanet(c, 2, 6, 1, 1, false);    // 3 value heads per key head
        test_gate_mul(c, 2048, 1, 1, false);
        test_gate_mul(c, 2048, 64, 37, true);
        // asymmetric weights (zero points): odd row counts, zero points 0 / max / middle / random in every test
        test_matvec_zp(c, 1024, 1001, 0, 0);
        test_matvec_zp(c, 3072, 1023, 0, 1);
        test_matvec_zp(c, 16, 7, 0, 0);
        test_matvec_zp(c, 1024, 2049, 64, 0);
        test_matvec_zp(c, 3072, 1023, 64, 1);
        test_matvec_zp(c, 1024, 1001, 128, 0);
        test_matvec_zp(c, 1024, 999, 32, 1);
        test_lm_parts_zp(c, 1024, 2001);
        test_gateup_zp(c, 1024, 3071, 64, true, 64, true);
        test_gateup_zp(c, 1024, 3071, 64, true, 0, true);
        test_gateup_zp(c, 1024, 3071, 0, true, 64, true);
        test_gateup_zp(c, 1024, 3071, 0, true, 0, true);
        test_gateup_zp(c, 1024, 1001, 64, true, 0, false);  // a symmetric weight beside an asymmetric one
        test_gateup_zp(c, 1024, 1001, 32, false, 0, true);
        test_gateup_zp(c, 1024, 1001, 0, false, 128, true);
        test_embed_zp(c, 1001, 1024, 0);
        // matvec_zp_multi (Inkling's attention projections in one dispatch) vs one matvec_zp per job: the real shapes
        // (H 2304: q / o_gate 3072, k / v 1024, rel 384, sink 24, k_dyn / v_dyn 32 rows) of a sliding layer (one
        // input) and a full one (q, k, v inputs); odd row counts (partial workgroups); row counts that are all
        // multiples of 8 (no partial workgroup: every job ends exactly at a workgroup edge); mixed column counts;
        // a single job
        test_matvec_zp_multi(c, "sliding", {{3072, 2304, 0}, {1024, 2304, 0}, {1024, 2304, 0}, {384, 2304, 0},
                                            {24, 2304, 0}, {3072, 2304, 0}});
        test_matvec_zp_multi(c, "full", {{3072, 2304, 0}, {1024, 2304, 1}, {1024, 2304, 2}, {384, 2304, 0},
                                         {24, 2304, 0}, {32, 2304, 1}, {32, 2304, 2}, {3072, 2304, 0}});
        test_matvec_zp_multi(c, "odd rows", {{7, 64, 0}, {1, 64, 1}, {9, 64, 2}, {15, 64, 0}, {3, 64, 1}});
        test_matvec_zp_multi(c, "rows % 8 == 0", {{8, 128, 0}, {16, 128, 1}, {64, 128, 2}});
        test_matvec_zp_multi(c, "mixed cols", {{13, 16, 0}, {100, 1024, 1}, {5, 48, 2}, {1001, 2304, 0}});
        test_matvec_zp_multi(c, "single job", {{1001, 1024, 1}});
        // the message gates' down projections (rank 64 <- 2H 4608, inputs side by side at 2H), and the tiny model's
        test_matvec_zp_multi(c, "msg_down", {{64, 4608, 0}, {64, 4608, 1}, {64, 4608, 2}});
        test_matvec_zp_multi(c, "msg_down tiny", {{8, 128, 0}, {8, 128, 1}, {8, 128, 2}});
        // msg_gate_multi: the 3 attention-input gates of a loop layer (inputs side by side or one shared input),
        // real H 2304 (9 workgroups per gate in MODE 1), tiny H 64, an H that is not a multiple of 256, 2 and 4 gates
        test_msg_gate_multi(c, 2304, 3, 2304);
        test_msg_gate_multi(c, 2304, 3, 0);
        test_msg_gate_multi(c, 64, 3, 64);
        test_msg_gate_multi(c, 1001, 2, 1001);
        test_msg_gate_multi(c, 300, 4, 0);
        // rmsnorm_multi: the q, k, v input norms (full layers: three weights; sliding layers with three inputs: one),
        // real H 2304, tiny H 64, H 320 (not a multiple of 256), a shared input, 2 and 4 norms
        test_rmsnorm_multi(c, 2304, 3, 1);
        test_rmsnorm_multi(c, 2304, 3, 0);
        test_rmsnorm_multi(c, 64, 3, 1);
        test_rmsnorm_multi(c, 320, 2, 1);
        test_rmsnorm_multi(c, 320, 4, 1);
        // matvec_f32_multi: the gates' forget + message projections (2H <- rank: real 4608 <- 64, tiny 128 <- 8),
        // odd rows (a partial workgroup per call), 2 calls
        test_matvec_f32_multi(c, 64, 4608, 3);
        test_matvec_f32_multi(c, 8, 128, 3);
        test_matvec_f32_multi(c, 37, 1001, 3);
        test_matvec_f32_multi(c, 64, 13, 2);
        // sconv_multi: the k, v convs of a sliding layer (real C = n_kv * hd 1024, tiny 32, K 4), odd C, K 2, +res
        test_sconv_multi(c, 1024, 4, 3, false);
        test_sconv_multi(c, 32, 4, 3, false);
        test_sconv_multi(c, 1001, 3, 2, false);
        test_sconv_multi(c, 300, 2, 2, true);
        // blockres_multi: the message inputs of the 12 loop layers (real H 2304, 4 queries; 1 .. 3 block states read),
        // tiny H 64, odd H, 2 layers
        test_blockres_multi(c, 2304, 1, 4, 12);
        test_blockres_multi(c, 2304, 3, 4, 12);
        test_blockres_multi(c, 64, 2, 4, 12);
        test_blockres_multi(c, 1001, 4, 3, 2);
        // dynconv_multi: the k, v convs of a full layer (real C 1024 with 8 kv heads, tiny 32 with 2, K 4), C 96 with 3 heads K 3, one head K 2
        test_dynconv_multi(c, 1024, 8, 4, 3);
        test_dynconv_multi(c, 32, 2, 4, 3);
        test_dynconv_multi(c, 96, 3, 3, 2);
        test_dynconv_multi(c, 64, 1, 2, 2);
        test_embed_zp(c, 1001, 1024, 1);
        test_embed_zp(c, 1001, 1024, 2);
        test_embed_zp(c, 1001, 1024, 777);
        test_pf_embed_zp(c, 1001, 1024, 64, {3, 777, 500, 499, 3, 1000, 0, 1, 2});
        test_pf_mm_zp(c, 1024, 1001, 64, 64, 0, 0);
        test_pf_mm_zp(c, 1024, 1001, 64, 37, 0, 1);
        test_pf_mm_zp(c, 1024, 3071, 64, 33, 0, 2);
        test_pf_mm_zp(c, 1024, 2049, 64, 64, 64, 0);
        test_pf_mm_zp(c, 3072, 1023, 64, 5, 64, 1);
        test_pf_mm_zp(c, 1024, 3071, 64, 64, 64, 2);
        test_pf_mm_zp(c, 1024, 1001, 128, 70, 128, 0);
        test_pf_mm_zp(c, 1024, 99, 64, 1, 32, 1);
        test_pf_mm_zp(c, 16, 71, 32, 3, 0, 0);
        // the shapes of Inkling's prompt chunk (u8, MODE 0, T 512), a partial last chunk, and u4 at a real size
        test_pf_mm_zp(c, 2304, 3072, 512, 512, 0, 0);
        test_pf_mm_zp(c, 2304, 1024, 512, 512, 0, 0);
        test_pf_mm_zp(c, 3072, 2304, 512, 512, 0, 0);
        test_pf_mm_zp(c, 2304, 1024, 512, 426, 0, 0);
        test_pf_mm_zp(c, 3072, 2304, 512, 300, 128, 1);
        // Inkling-2 (real shapes: H 2304, 24 heads / 8 KV heads of 128, K 4, 128 experts top-8, rank 64; plus odd sizes)
        // D8 f32 linears: router 2304->128, gate projections 64->2304 / 64->4608 (forget + message adjacent),
        // rel-bias bank per head (16 -> 1024 transposed, 24 heads), odd sizes and batches
        test_matvec_f32(c, 2304, 128, 1, false, false);
        test_matvec_f32(c, 64, 2304, 1, false, false);
        test_matvec_f32(c, 64, 4608, 1, false, true);
        test_matvec_f32(c, 2304, 127, 3, false, false);
        test_matvec_f32(c, 7, 5, 2, false, true);
        test_matvec_f32(c, 16, 1024, 24, true, false);
        test_matvec_f32(c, 16, 1023, 3, true, true);
        test_matvec_f32(c, 64, 300, 1, true, false);
        // D9 q prep: sliding (no log) and full layers around the log-scaling floor (n_floor 8192: factor 1 up to
        // position 8191), the tiny config's floor 4, and the relative states (d_rel 16, clip 8)
        test_qprep(c, 128, 24, 0, false, 22.627416997969522f, 0.1f, 8192.f);
        test_qprep(c, 128, 24, 5000, false, 22.627416997969522f, 0.1f, 8192.f);
        for (uint32_t pos : {0u, 8190u, 8191u, 8192u, 50000u, 1000000u})
            test_qprep(c, 128, 24, pos, true, 22.627416997969522f, 0.1f, 8192.f);
        for (uint32_t pos : {2u, 3u, 4u, 100u})
            test_qprep(c, 128, 6, pos, true, 22.627416997969522f, 0.1f, 4.f);
        test_qprep(c, 16, 24, 77, false, 8.f, 0.1f, 8192.f);
        test_qprep(c, 16, 24, 9000, true, 8.f, 0.1f, 8192.f);
        test_qprep(c, 300, 5, 9000, true, 22.627416997969522f, 0.1f, 8192.f);  // head dim above 256
        // D10 k/v static conv (C 1024), D17 / D18 post-attention / post-MLP conv with the residual add (C 2304)
        test_sconv(c, 1024, 4, 5, false);
        test_sconv(c, 2304, 4, 5, true);
        test_sconv(c, 2304, 4, 2, false);
        test_sconv(c, 1001, 3, 4, true);
        test_sconv(c, 300, 2, 3, false);
        // D12 key clip / value norm / f16 store: positions 0, mid, last slot, and a 1024-slot ring
        test_kvstore(c, 128, 8, 64, 0, 0);
        test_kvstore(c, 128, 8, 64, 37, 0);
        test_kvstore(c, 128, 8, 64, 63, 0);
        test_kvstore(c, 128, 8, 1024, 1500, 1024);
        // the ring across its wrap (slot = pos % 1024), and the same positions with RING 0 (slot = pos)
        for (uint32_t pos : {1023u, 1024u, 3000u}) {
            test_kvstore(c, 128, 8, 1024, pos, 1024);
            test_kvstore(c, 128, 8, 3001, pos, 0);
        }
        test_kvstore(c, 64, 4, 16, 5, 0);
        // D19 router (f32, top 8 of 128)
        test_router(c);
        // D26 logits softcap over the real head's 200058 rows
        test_softcap(c, 200058);
        test_softcap(c, 1000);
        // D11 dynamic k/v conv of the full layers (C 1024 = 8 heads x 128)
        test_dynconv(c, 1024, 8, 4, 5);
        test_dynconv(c, 96, 3, 3, 4);
        test_dynconv(c, 64, 1, 2, 3);
        // D3 / D4 block attention residual (1 query: attention_input on sliding layers, mlp_input, final_input;
        // 3: attention_input on full layers; 4: message_input) over 1..5 stacked states; D5 message gates
        test_blockres(c, 2304, 0, 1, 4.f);
        test_blockres(c, 2304, 1, 1, 4.f);
        test_blockres(c, 2304, 4, 1, 4.f);
        test_blockres(c, 2304, 3, 3, 4.f);
        test_blockres(c, 2304, 4, 3, 4.f);
        test_blockres(c, 2304, 2, 4, 4.f);
        test_blockres(c, 2304, 4, 4, 60.f);  // sharp softmax
        test_blockres(c, 1001, 4, 4, 4.f);
        test_blockres(c, 64, 2, 2, 4.f);
        // every (rows, queries) the Inkling-2-Mini decode step runs (rows = blocks + 1) not covered above, and edges:
        // one row (no block state), 4 queries over 5 rows (25 values: two reduction batches), the tiny H 64, odd H
        const uint32_t shapes[][2] = {{1, 3}, {1, 4}, {2, 1}, {2, 3}, {3, 1}, {0, 4}};
        for (const auto& sh : shapes)
            test_blockres(c, 2304, sh[0], sh[1], 4.f);
        test_blockres(c, 2304, 4, 4, 4.f);
        test_blockres(c, 64, 0, 1, 4.f);
        test_blockres(c, 64, 1, 4, 4.f);
        test_blockres(c, 64, 4, 4, 4.f);
        test_blockres(c, 777, 2, 3, 4.f);
        test_blockres(c, 777, 0, 4, 4.f);
        test_msg_gate(c, 2304, 64, false);
        test_msg_gate(c, 2304, 64, true);
        test_msg_gate(c, 1000, 16, false);
        // Inkling-2-Mini attention: GQA 24/8, head_dim 128, d_rel 16, rel_extent 1024, window 1024 on sliding layers
        test_relbias(c, 24, 16, 1024, 0, 0.f, 8192.f, false);
        test_relbias(c, 24, 16, 1024, 0, 0.f, 8192.f, true);
        test_relbias(c, 24, 16, 1024, 8190, 0.1f, 8192.f, true);    // full layer, tau = 1 (pos + 1 < n_floor)
        test_relbias(c, 24, 16, 1024, 8191, 0.1f, 8192.f, true);    // tau = 1 exactly at pos + 1 = n_floor
        test_relbias(c, 24, 16, 1024, 20000, 0.1f, 8192.f, false);  // tau > 1, clip not hit
        test_relbias(c, 24, 16, 1024, 20000, 0.1f, 8192.f, true);   // tau > 1, clip hit
        test_relbias(c, 4, 4, 8, 9, 0.1f, 4.f, true);               // the tiny config: d_rel 4, rel_extent 8
        test_relbias(c, 4, 4, 6, 2, 0.f, 4.f, false);
        for (uint32_t pos : {0u, 1u, 1023u, 1024u, 1025u, 3000u})
            for (bool single : {true, false}) {
                test_attn_ink(c, 128, 24, 8, 4096, pos, 1024, 1024, 16, false, single);  // sliding, full cache
                test_attn_ink(c, 128, 24, 8, 4096, pos, 0, 1024, 16, false, single);     // full
                test_attn_ink(c, 128, 24, 8, 1024, pos, 1024, 1024, 16, true, single);   // sliding, 1024-slot ring
            }
        // split edges for the window (32-key tiles, 1024 keys = 32 tiles) and forced split counts
        for (uint32_t pos : {31u, 32u, 255u, 256u, 1055u, 1056u, 4095u})
            test_attn_ink(c, 128, 24, 8, 4096, pos, 1024, 1024, 16, false, false);
        test_attn_ink(c, 128, 24, 8, 4096, 3000, 1024, 1024, 16, false, false, 1);
        test_attn_ink(c, 128, 24, 8, 4096, 3000, 1024, 1024, 16, false, false, 7);
        test_attn_ink(c, 128, 24, 8, 4096, 3000, 0, 1024, 16, false, false, 7);
        test_attn_ink(c, 128, 24, 8, 1024, 3000, 1024, 1024, 16, true, false, 5);
        // full layers past n_floor: log-scaled rel states (q's log scale is qprep's, D9), bias 0 beyond 1024
        test_attn_ink(c, 128, 24, 8, 12288, 9000, 0, 1024, 16, false, false);
        test_attn_ink(c, 128, 24, 8, 12288, 12287, 0, 1024, 16, false, true);
        // sinks: absorbing nearly all mass, and none
        for (bool single : {true, false}) {
            test_attn_ink(c, 128, 24, 8, 4096, 1500, 1024, 1024, 16, false, single, 0, 1);
            test_attn_ink(c, 128, 24, 8, 4096, 1500, 0, 1024, 16, false, single, 0, 2);
            test_attn_ink(c, 128, 24, 8, 4096, 0, 0, 1024, 16, false, single, 0, 1);
        }
        // the tiny config (head_dim 16, 4/2 heads, window 6, rel_extent 6 sliding / 8 full, d_rel 4, n_floor 4)
        for (uint32_t pos : {0u, 4u, 5u, 6u, 7u, 8u, 9u, 40u, 103u})
            for (bool single : {true, false}) {
                test_attn_ink(c, 16, 4, 2, 128, pos, 6, 6, 4, false, single, 0, 0, 4.f);
                test_attn_ink(c, 16, 4, 2, 128, pos, 0, 8, 4, false, single, 0, 0, 4.f);
                test_attn_ink(c, 16, 4, 2, 6, pos, 6, 6, 4, true, single, 0, 0, 4.f);
            }
        // pf_attn_ink (chunked prompt reading): the chunk kernel against a double reference and against attn_ink per
        // token. Real shape (head_dim 128, 24/8 heads, 16 queries x 16 keys per tile): sliding window 1024 (rel 1024)
        // with chunks at position 0, crossing the window edge, mid-cache and near n_ctx, partial chunks; full layers
        // (rel 1024, bias 0 beyond); a window that is not a multiple of the 16-key tile; sinks.
        test_pf_attn_ink(c, 128, 24, 8, 4096, 0, 64, 64, 1024, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 0, 64, 1, 1024, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 1000, 64, 64, 1024, 1024);   // window edge at position 1024
        test_pf_attn_ink(c, 128, 24, 8, 4096, 900, 256, 256, 1024, 1024);  // T = 256 across the edge
        test_pf_attn_ink(c, 128, 24, 8, 4096, 1500, 64, 37, 1024, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 4096 - 50, 64, 50, 1024, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 4096 - 64, 64, 64, 1024, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 1203, 64, 45, 1000, 1000);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 0, 64, 64, 0, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 1000, 64, 64, 0, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 3000, 64, 37, 0, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 4096 - 50, 64, 50, 0, 1024);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 1500, 64, 64, 1024, 1024, 1);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 1500, 64, 64, 1024, 1024, 2);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 0, 64, 40, 0, 1024, 1);
        test_pf_attn_ink(c, 128, 24, 8, 4096, 0, 64, 40, 0, 1024, 2);
        // the tiny config (head_dim 16: 128 queries x 2 keys per tile): window 6 (rel 6), full (rel 8)
        for (uint32_t p0 : {0u, 3u, 5u, 6u, 40u, 100u})
            for (uint32_t n : {1u, 7u, 28u}) {
                test_pf_attn_ink(c, 16, 4, 2, 128, p0, 128, n, 6, 6);
                test_pf_attn_ink(c, 16, 4, 2, 128, p0, 128, n, 0, 8);
            }
        test_pf_attn_ink(c, 16, 4, 2, 384, 0, 256, 256, 6, 6);  // two query blocks
        test_pf_attn_ink(c, 16, 4, 2, 384, 100, 256, 200, 0, 8, 2);
        // Inkling routed experts (D21 moe_gateup, D22 moe_down): u4 asymmetric, one group per row
        test_moe(c, {"moe tiny-model shape", 8, 32, 64, 0, 2, {3, 6}});
        test_moe(c, {"moe random experts", 16, 96, 256, 0, 8, {}, MoeZp::Mixed, 1.f, 1});
        test_moe(c, {"moe repeated ids", 16, 96, 256, 0, 8, {5, 5, 5, 5, 2, 2, 9, 5}});
        test_moe(c, {"moe all ids equal", 16, 96, 256, 0, 8, {15, 15, 15, 15, 15, 15, 15, 15}, MoeZp::Mixed, 1.f, 1});
        test_moe(c, {"moe skipped id (=E)", 16, 96, 256, 0, 8, {1, 16, 3, 16, 0, 15, 16, 7}});
        test_moe(c, {"moe zero points 0", 16, 96, 256, 0, 8, {}, MoeZp::AllZero});
        test_moe(c, {"moe zero points 15", 16, 96, 256, 0, 8, {}, MoeZp::AllMax});
        test_moe(c, {"moe softcap saturation", 16, 96, 256, 0, 8, {}, MoeZp::Mixed, 300.f});
        test_moe(c, {"moe groups of 32", 16, 96, 256, 32, 8, {}, MoeZp::Mixed, 1.f, 1});
        test_moe(c, {"moe shared buffer offsets", 16, 96, 256, 0, 8, {}, MoeZp::Mixed, 1.f, 1, false, true});
        test_moe(c, {"moe shared buffer tiny", 8, 32, 64, 0, 2, {7, 0}, MoeZp::Mixed, 1.f, 0, false, true});
        // the real Inkling-2-Mini layer: 128 experts, 1152 x 2304, each tensor 162 MiB (a wide binding; SKIPs where
        // the device binds at most 128 MiB, as lavapipe does), then the real row sizes with the most experts that fit
        // in 128 MiB (96: 121.5 MiB per tensor), timed
        test_moe(c, {"moe full size", 128, 1152, 2304, 0, 8, {}, MoeZp::Mixed, 1.f, 1, true});
        test_moe(c, {"moe real rows", 96, 1152, 2304, 0, 8, {}, MoeZp::Mixed, 1.f, 1, true});
        // Inkling chunked prompt reading (Stage 2): split-K small matmuls (pf_mmk u8 / u4, pf_mm_f32) at the real shapes
        // (sink 24, dynamic conv 32, message down 64 x 4608, relative bias 384, router f32 128, message gates f32
        // 4608 x 64) and edges (a partial last slice, n 1, odd rows, NSPLIT 1 = pf_mm_zp bit for bit)
        test_pf_mmk(c, false, 2304, 24, 512, 512, 0, 256, 0);
        test_pf_mmk(c, false, 2304, 32, 512, 255, 0, 256, 0);
        test_pf_mmk(c, false, 4608, 64, 512, 512, 0, 512, 0);
        test_pf_mmk(c, false, 2304, 384, 512, 33, 0, 576, 1);
        test_pf_mmk(c, false, 2304, 24, 512, 1, 0, 1008, 0);
        test_pf_mmk(c, false, 1024, 99, 128, 70, 32, 128, 2);
        test_pf_mmk(c, false, 1024, 1001, 64, 37, 0, 1024, 1);
        test_pf_mmk(c, false, 1024, 2049, 64, 64, 64, 1024, 0);
        test_pf_mmk(c, false, 1024, 3071, 64, 33, 0, 1024, 2);
        test_pf_mmk(c, true, 2304, 128, 512, 512, 0, 256, 0);
        test_pf_mmk(c, true, 2304, 128, 512, 511, 0, 2304, 0);
        test_pf_mmk(c, true, 2304, 127, 512, 1, 0, 768, 1);
        test_pf_mmk(c, true, 64, 4608, 256, 256, 0, 64, 0);
        test_pf_mmk(c, true, 64, 4608, 512, 300, 0, 64, 1);
        // the chunk MoE pipeline (pf_route, pf_moe gate / up / down, pf_moe_combine) vs a CPU reference and vs the
        // decode kernels token by token; plans exact, reruns bit-identical. Chunk buffers of T = 512 rows, n live.
        for (uint32_t n : {1u, 33u, 255u, 256u, 511u, 512u})
            test_chunk_moe(c, {"random", 128, 96, 256, 8, 512, n, RouteKind::Random});
        test_chunk_moe(c, {"same8", 128, 96, 256, 8, 512, 512, RouteKind::Same8});
        test_chunk_moe(c, {"zipf", 128, 96, 256, 8, 512, 512, RouteKind::Zipf});
        test_chunk_moe(c, {"empty experts", 128, 96, 256, 8, 512, 256, RouteKind::Half});
        test_chunk_moe(c, {"skipped ids", 128, 96, 256, 8, 512, 255, RouteKind::Skip});
        test_chunk_moe(c, {"combine +=", 128, 96, 256, 8, 512, 33, RouteKind::Zipf, 1, 1});
        test_chunk_moe(c, {"E96", 96, 96, 256, 8, 512, 512, RouteKind::Random});
        test_chunk_moe(c, {"E96 same8", 96, 160, 128, 8, 256, 33, RouteKind::Same8});
        test_chunk_moe(c, {"tiny model", 8, 32, 64, 2, 64, 40, RouteKind::Random});
        test_chunk_moe(c, {"T256 zipf", 128, 96, 256, 8, 256, 256, RouteKind::Zipf});
        // the real rows (I 1152, H 2304): 128 experts SKIP where the device binds at most 128 MiB (lavapipe); 96 fit
        test_chunk_moe(c, {"full size", 128, 1152, 2304, 8, 512, 512, RouteKind::Random, 32});
        test_chunk_moe(c, {"real rows", 96, 1152, 2304, 8, 512, 512, RouteKind::Random, 32});
        test_chunk_moe(c, {"real rows zipf", 96, 1152, 2304, 8, 512, 33, RouteKind::Zipf, 4});
        // the real run's uneven routing (partial expert tiles everywhere: pf_moe's skip of dead token quads) and its
        // extremes: (a) skew, E 128 (the replay's layers 0 and 7; the small shape fits any device, full size SKIPs on
        // lavapipe), (b) every token on 8 experts, (c) one token per expert, (d) a partial chunk (n 424) with the skew
        test_chunk_moe(c, {"skew", 128, 96, 256, 8, 512, 512, RouteKind::Skew, 1, 0, 0});
        test_chunk_moe(c, {"skew L7", 128, 96, 256, 8, 512, 512, RouteKind::Skew, 1, 0, 7});
        test_chunk_moe(c, {"skew n424", 128, 96, 256, 8, 512, 424, RouteKind::Skew, 1, 0, 3});
        test_chunk_moe(c, {"one per expert", 128, 96, 256, 8, 512, 16, RouteKind::OnePer});
        test_chunk_moe(c, {"one per expert n17", 128, 96, 256, 8, 512, 17, RouteKind::OnePer});
        test_chunk_moe(c, {"full size skew", 128, 1152, 2304, 8, 512, 512, RouteKind::Skew, 32, 0, 0});
        test_chunk_moe(c, {"full size skew n424", 128, 1152, 2304, 8, 512, 424, RouteKind::Skew, 32, 0, 3});
        test_chunk_moe(c, {"full size same8", 128, 1152, 2304, 8, 512, 512, RouteKind::Same8, 32});
        test_chunk_moe(c, {"full size one per expert", 128, 1152, 2304, 8, 512, 16, RouteKind::OnePer});
        // the real rows where 128 experts do not bind (E 96: the skew scaled to 96 experts, ~79 live)
        test_chunk_moe(c, {"real rows skew", 96, 1152, 2304, 8, 512, 512, RouteKind::Skew, 32, 0, 0});
        test_chunk_moe(c, {"real rows skew n424", 96, 1152, 2304, 8, 512, 424, RouteKind::Skew, 32, 0, 3});
        test_chunk_moe(c, {"real rows same8", 96, 1152, 2304, 8, 512, 512, RouteKind::Same8, 32});
        test_chunk_moe(c, {"real rows one per expert", 96, 1152, 2304, 8, 512, 12, RouteKind::OnePer});
        // Inkling-2 prefill chunk kernels vs their decode kernels token by token, bit for bit
        test_pf_chunk_kernels(c);
        // a kernel the engine did not create for a model is an error, not a null dereference
        bool refused = false;
        try {
            c.run({Dispatch{}}, 0, 0);
        } catch (const std::exception&) {
            refused = true;
        }
        check_exact(refused, "dispatch without a kernel refused", "");
        // Muse Glimmer 1.5: int4 with fractional offsets, post-norms added to the residual, a sliding window. The real
        // shapes (hidden 6656, ffn 19968, 32 heads over 2 KV heads of 128, group 256, window 2048) and small ones.
        const size_t mark = c.owned.size();
        test_matvec_q4(c, 6656, 4096, 256, 0, "matvec_q4_off g256 6656->4096", true);
        test_matvec_q4(c, 19968, 1001, 256, 1, "matvec_q4_off g256 19968->1001 +=", true);
        test_matvec_q4(c, 96, 1001, 32, 0, "matvec_q4_off g32 96->1001", true);
        test_gateup_mix(c, 6656, 2001, 256, 256, "gateup_off g256 6656->2001", true);
        test_gateup_mix(c, 768, 1280, 256, 64, "gateup_off g256/g64 768->1280", true);
        test_pf_mm(c, 6656, 256, 256, 256, 256, 0, true);
        test_pf_mm(c, 6656, 1000, 64, 37, 256, 2, true);
        test_pf_mm(c, 19968, 100, 128, 70, 256, 1, true);
        test_pf_mm(c, 96, 100, 64, 1, 32, 0, true);
        test_embed_off(c, 1001, 6656, 256, 64, {3, 777, 500, 499, 3, 1000, 0});
        test_embed_off(c, 101, 64, 32, 64, {100, 0, 50});
        test_rmsnorm(c, 6656, true);
        test_rmsnorm(c, 300, true);
        test_pf_rmsnorm(c, 6656, 64, 64, true);
        test_pf_rmsnorm(c, 300, 64, 23, true);
        c.release_from(mark);
        // the window's edge: not reached, just reached, on and off a tile edge (32 keys), and the last slot
        for (uint32_t pos : {0u, 255u, 2046u, 2047u, 2048u, 2079u, 2080u, 3000u, 4095u})
            test_attn(c, 128, 32, 2, 4096, pos, 0, false, 2048);
        for (uint32_t pos : {256u, 299u, 300u, 331u, 999u})
            test_attn(c, 128, 4, 2, 1000, pos, 0, false, 300);
        test_attn(c, 128, 32, 2, 4096, 3000);  // the full layers, and the single pass below kSplitFrom
        test_attn(c, 128, 32, 2, 4096, 255, 0, true);
        c.release_from(mark);
        // chunks: before, across and after the edge; p0 around a tile edge leaves later queries whole masked tiles
        test_pf_attn(c, 128, 32, 2, 4096, 0, 256, 256, 2048);
        test_pf_attn(c, 128, 32, 2, 4096, 1900, 256, 256, 2048);
        test_pf_attn(c, 128, 32, 2, 4096, 4096 - 50, 64, 50, 2048);
        for (uint32_t p0 : {250u, 299u, 320u, 323u, 331u, 345u, 900u})
            test_pf_attn(c, 128, 4, 2, 1000, p0, 64, 64, 300);
        test_pf_attn(c, 128, 4, 2, 1000, 600, 64, 1, 300);
        test_pf_attn(c, 64, 4, 2, 1000, 600, 64, 37, 300);   // the other head sizes the kernels support
        test_pf_attn(c, 256, 4, 2, 1000, 600, 64, 37, 300);
        test_attn(c, 64, 4, 2, 1000, 600, 0, false, 300);
        test_attn(c, 256, 4, 2, 1000, 600, 0, false, 300);
        c.release_from(mark);
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
    std::printf(failures ? "KERNELS FAIL (%d)\n" : "KERNELS PASS\n", failures);
    return failures ? 1 : 0;
}
