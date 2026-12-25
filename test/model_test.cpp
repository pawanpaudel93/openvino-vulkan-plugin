// Model check: the same token ids through the OpenVINO runtime on CPU (f32, no dynamic quantization) as reference
// and on VULKAN; stateful loop: prefill the templated prompt, then greedy steps.
//   model_test <model_dir> <path to libopenvino_vulkan_plugin.so> [n_steps=64] [prompt index, -1 = all, long]
//              [kvf32 | kvf16] [noeos] [forced] [vscpu=f16|f32] [prompts=<file>] [stepdiff]
// "long" runs only the long-prompt check: a fixed public-domain paragraph (the Gettysburg Address) repeated until the
// chat-templated prompt reaches kLongTokens tokens, then a question about it. It is the playground's slow case
// (~2,800 prompt tokens), so it exercises attention over long contexts; run it with OV_VULKAN_VERBOSE=1 for the
// plugin's per-token timing split.
// Like GenAI (which the playground uses), long mode slices the last position in front of the lm_head, so both devices
// compute logits for that row only and the prefill time is the playground's.
// "kvf32" also sets KV_CACHE_PRECISION=f32 on CPU: the f32 hint alone keeps the CPU plugin's u8-compressed KV cache,
// which on its own flips near-ties in the reference (VULKAN keeps an f16 KV cache).
// "kvf16" sets KV_CACHE_PRECISION=f16 instead: the same KV rounding as VULKAN's f16 cache, so what remains is the
// engine's own arithmetic.
// "noeos" keeps generating through end-of-sequence tokens (a random-weight test model emits them anywhere).
// "vscpu=f16|f32" compares the CPU reference with a second CPU run whose KV_CACHE_PRECISION is f16 or f32 instead of
// VULKAN (the CPU's own disagreement baseline); the output still labels that second run "VULKAN".
// "prompts=<file>" takes the prompts from a file, one per line, instead of the four built-in ones.
// "lookahead" (in place of the prompt index) runs only the greedy look-ahead check (lookahead_test below): no CPU
// reference, VULKAN with OV_VULKAN_LOOKAHEAD=0 against =1, =2 and =3 (or only "depth=N") over a script of hits, a miss
// at every index of a batch, a pause, a rewind, a reset and the end of the context.
// "stepdiff" prints every compared step's max |logit diff| with the position whose logits it is (decode attention
// switches to the split path from kSplitFrom = 256).
// Prints per prompt: first-step top-5 (ids, probs) on both, max |logit diff| at step 1 and over every step both devices
// computed from the same tokens (the greedy common prefix + 1), greedy common prefix, and VULKAN decode ms/token (wall
// time around infer()).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "openvino/genai/tokenizer.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/openvino.hpp"

namespace {

const std::vector<std::string> kPrompts = {
    "What is the capital of France? Answer in one sentence.",
    "Name three primary colors.",
    "Write a haiku about the sea.",
    "Explain in two sentences why the sky is blue.",
};
// GenAI's "slice before matmul": logits for the last position only (input 0 of the lm_head MatMul, axis 1).
void slice_last_position(const std::shared_ptr<ov::Model>& model) {
    ov::Node* n = model->get_results().at(0)->get_input_node_ptr(0);
    for (int i = 0; i < 6 && !ov::as_type<ov::op::v0::MatMul>(n) && n->get_input_size() > 0; ++i)
        n = n->get_input_node_ptr(0);
    if (!ov::as_type<ov::op::v0::MatMul>(n))
        throw std::runtime_error("model_test: no lm_head MatMul in front of the logits");
    auto c = [](int64_t v) { return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {v}); };
    auto sl = std::make_shared<ov::op::v8::Slice>(n->input_value(0), c(-1), c(std::numeric_limits<int64_t>::max()),
                                                  c(1), c(1));
    n->input(0).replace_source_output(sl);
    model->validate_nodes_and_infer_types();
}

// Qwen3's <|im_end|> and <|endoftext|>; main() adds the tokenizer's EOS and <|im_end|> (other vocabularies: Qwen3.5)
std::vector<int64_t> kEos = {151645, 151643};

const char* kLongParagraph =
    "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in "
    "Liberty, and dedicated to the proposition that all men are created equal. Now we are engaged in a great civil "
    "war, testing whether that nation, or any nation so conceived and so dedicated, can long endure. We are met on "
    "a great battle-field of that war. We have come to dedicate a portion of that field, as a final resting place "
    "for those who here gave their lives that that nation might live. It is altogether fitting and proper that we "
    "should do this. But, in a larger sense, we can not dedicate -- we can not consecrate -- we can not hallow -- "
    "this ground. The brave men, living and dead, who struggled here, have consecrated it, far above our poor power "
    "to add or detract. The world will little note, nor long remember what we say here, but it can never forget "
    "what they did here. It is for us the living, rather, to be dedicated here to the unfinished work which they "
    "who fought here have thus far so nobly advanced. It is rather for us to be here dedicated to the great task "
    "remaining before us -- that from these honored dead we take increased devotion to that cause for which they "
    "gave the last full measure of devotion -- that we here highly resolve that these dead shall not have died in "
    "vain -- that this nation, under God, shall have a new birth of freedom -- and that government of the people, "
    "by the people, for the people, shall not perish from the earth.";
const char* kLongQuestion = "In one sentence: what does the speech above ask the living to do?";
const size_t kLongTokens = 2800;

struct Run {
    std::vector<float> first;  // step-1 logits
    std::vector<std::vector<float>> steps;  // every step's (last-row) logits
    std::vector<int64_t> gen;
    double prefill_ms = 0, decode_ms = 0;
    size_t decode_steps = 0;
};

bool g_noeos = false;

// force: feed these tokens instead of the device's own greedy picks (r.gen still records the picks)
Run run(ov::CompiledModel& cm, const std::vector<int64_t>& prompt, int n_steps,
        const std::vector<int64_t>* force = nullptr) {
    using Clock = std::chrono::steady_clock;
    Run r;
    ov::InferRequest req = cm.create_infer_request();
    req.reset_state();
    std::vector<int64_t> cur = prompt;
    int64_t pos = 0;
    for (int step = 0; step < n_steps; ++step) {
        const size_t n = cur.size();
        ov::Tensor ids(ov::element::i64, {1, n}), mask(ov::element::i64, {1, size_t(pos) + n}),
            pids(ov::element::i64, {1, n}), beam(ov::element::i32, {1});
        std::copy(cur.begin(), cur.end(), ids.data<int64_t>());
        std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
        for (size_t i = 0; i < n; ++i)
            pids.data<int64_t>()[i] = pos + int64_t(i);
        beam.data<int32_t>()[0] = 0;
        req.set_tensor("input_ids", ids);
        req.set_tensor("attention_mask", mask);
        req.set_tensor("position_ids", pids);
        req.set_tensor("beam_idx", beam);
        const auto t = Clock::now();
        req.infer();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        if (step == 0) {
            r.prefill_ms = ms;
        } else {
            r.decode_ms += ms;
            ++r.decode_steps;
        }
        ov::Tensor logits = req.get_tensor("logits");
        const size_t V = logits.get_shape()[2], rows = logits.get_shape()[1];
        const float* last = logits.data<const float>() + (rows - 1) * V;
        if (step == 0)
            r.first.assign(last, last + V);
        r.steps.emplace_back(last, last + V);
        const int64_t next = std::max_element(last, last + V) - last;
        r.gen.push_back(next);
        pos += int64_t(n);
        const int64_t fed = force ? (*force)[size_t(step)] : next;
        cur = {fed};
        if (force ? size_t(step) + 1 >= force->size()
                  : !g_noeos && std::find(kEos.begin(), kEos.end(), next) != kEos.end())
            break;
    }
    return r;
}

std::vector<std::pair<int64_t, double>> top5(const std::vector<float>& l) {
    const double m = *std::max_element(l.begin(), l.end());
    double sum = 0;
    for (float x : l)
        sum += std::exp(double(x) - m);
    std::vector<int64_t> idx(l.size());
    for (size_t i = 0; i < idx.size(); ++i)
        idx[i] = int64_t(i);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int64_t a, int64_t b) { return l[a] > l[b]; });
    std::vector<std::pair<int64_t, double>> r;
    for (int i = 0; i < 5; ++i)
        r.push_back({idx[i], std::exp(double(l[idx[i]]) - m) / sum});
    return r;
}

std::string fmt(const std::vector<std::pair<int64_t, double>>& t) {
    std::string s = "[";
    char b[48];
    for (const auto& [id, p] : t) {
        std::snprintf(b, sizeof b, "%s(%lld, %.4f)", s.size() > 1 ? " " : "", (long long)id, p);
        s += b;
    }
    return s + "]";
}

// The greedy look-ahead (engine.hpp) against the plugin without it: a VULKAN compile with OV_VULKAN_LOOKAHEAD=0 and one
// per depth N in `depths` (VULKAN_N_CTX=n_ctx), each fed the same inputs as the off one. Every infer's logits must be
// bit-identical, and the VULKAN_LOOKAHEAD property must walk through the expected states and counts: hits, a miss at
// every index of a batch (the first guess still on the GPU; a later one served from the host while the next batch
// runs), a pause, a rewind, a reset, and the end of the context (both attention programs).
int lookahead_test(ov::Core& core, const std::shared_ptr<ov::Model>& model, const std::vector<int64_t>& prompt,
                   uint32_t n_ctx, const std::vector<int>& depths) {
    int fails = 0, n_infer = 0;
    auto compile = [&](const std::string& on) {
        setenv("OV_VULKAN_LOOKAHEAD", on.c_str(), 1);
        auto m = core.compile_model(model, "VULKAN", {{"VULKAN_N_CTX", std::to_string(n_ctx)}});
        unsetenv("OV_VULKAN_LOOKAHEAD");
        return m;
    };
    ov::CompiledModel off = compile("0");
    ov::InferRequest r_off = off.create_infer_request();
    const std::string off_state = off.get_property("VULKAN_LOOKAHEAD").as<std::string>();
    std::printf("lookahead: off model says '%s'\n", off_state.c_str());
    if (off_state.rfind("off ", 0) != 0) {
        std::printf("  FAIL: OV_VULKAN_LOOKAHEAD=0 must build no look-ahead\n");
        ++fails;
    }
    for (const char* bad : {"5", "x", "11"}) {
        try {
            compile(bad);
            std::printf("  FAIL: OV_VULKAN_LOOKAHEAD=%s must be refused\n", bad);
            ++fails;
        } catch (const std::exception&) {
            std::printf("  OV_VULKAN_LOOKAHEAD=%s refused                                                       OK\n",
                        bad);
        }
    }
    for (const int N : depths) {
        std::printf("lookahead depth %d:\n", N);
        ov::CompiledModel on = compile(std::to_string(N));
        ov::InferRequest r_on = on.create_infer_request();
        r_off.reset_state();
        int64_t pos = 0;
        std::vector<float> last;  // the last logits (both models agree, or the test failed)
        // one infer of `ids` at `p0` on both; the logits must be bit-identical
        auto infer = [&](const std::vector<int64_t>& ids, int64_t p0) {
            const size_t n = ids.size();
            for (ov::InferRequest* r : {&r_off, &r_on}) {
                ov::Tensor t_ids(ov::element::i64, {1, n}), mask(ov::element::i64, {1, size_t(p0) + n}),
                    pids(ov::element::i64, {1, n}), beam(ov::element::i32, {1});
                std::copy(ids.begin(), ids.end(), t_ids.data<int64_t>());
                std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
                for (size_t i = 0; i < n; ++i)
                    pids.data<int64_t>()[i] = p0 + int64_t(i);
                beam.data<int32_t>()[0] = 0;
                r->set_tensor("input_ids", t_ids);
                r->set_tensor("attention_mask", mask);
                r->set_tensor("position_ids", pids);
                r->set_tensor("beam_idx", beam);
                r->infer();
            }
            ov::Tensor a = r_off.get_tensor("logits"), b = r_on.get_tensor("logits");
            const size_t V = a.get_shape()[2], rows = a.get_shape()[1];
            const float* la = a.data<const float>() + (rows - 1) * V;
            const float* lb = b.data<const float>() + (rows - 1) * V;
            ++n_infer;
            if (b.get_shape() != a.get_shape() || std::memcmp(la, lb, V * 4) != 0) {
                double d = 0;
                for (size_t i = 0; i < V; ++i)
                    d = std::max(d, double(std::fabs(la[i] - lb[i])));
                std::printf("  FAIL: depth %d infer %d (%zu tokens at %lld): logits differ, max |diff| %g\n", N,
                            n_infer, n, (long long)p0, d);
                ++fails;
            }
            last.assign(lb, lb + V);
            pos = p0 + int64_t(n);
        };
        auto rank = [&](int r) {  // the token of rank r (0: greedy) in the last logits
            std::vector<int64_t> idx(last.size());
            for (size_t i = 0; i < idx.size(); ++i)
                idx[i] = int64_t(i);
            std::partial_sort(idx.begin(), idx.begin() + r + 1, idx.end(), [&](int64_t x, int64_t y) {
                return last[size_t(x)] > last[size_t(y)] || (last[size_t(x)] == last[size_t(y)] && x < y);
            });
            return idx[size_t(r)];
        };
        int64_t H = 0, M = 0, D = 0;  // the counts the property must show
        auto expect = [&](const std::string& what, const char* state) {
            const std::string want = std::string(state) + " hits=" + std::to_string(H) +
                                     " misses=" + std::to_string(M) + " drops=" + std::to_string(D);
            const std::string got = on.get_property("VULKAN_LOOKAHEAD").as<std::string>();
            const bool ok = got == want;
            std::printf("  %-48s %-44s %s\n", what.c_str(), got.c_str(), ok ? "OK" : ("FAIL, want '" + want + "'").c_str());
            fails += !ok;
        };
        auto greedy = [&](int k) {
            for (int i = 0; i < k; ++i)
                infer({rank(0)}, pos);
        };
        infer(prompt, 0);
        expect("prompt: no guess after a prompt", "ready");
        greedy(20);
        H += 19;
        expect("20 greedy steps: 19 hits", "in flight");
        infer({rank(1)}, pos);
        M += 1;
        expect("the second-best token: a miss, then a batch", "in flight");
        // after a miss (a real step) the k-th request is guess k, index (k - 1) % N of its batch: N + j greedy steps
        // (all hits), then the second-best token misses guess index j
        for (int j = 0; j < N; ++j) {
            greedy(N + j);
            H += N + j;
            infer({rank(1)}, pos);
            M += 1;
            expect("a miss at index " + std::to_string(j) + " of a batch of " + std::to_string(N), "in flight");
        }
        greedy(1);
        H += 1;
        expect("greedy again: a hit", "in flight");
        infer({rank(1)}, pos);
        infer({rank(1)}, pos);
        M += 2;
        expect("two misses in a row: paused", "paused");
        greedy(3);
        expect("paused: no guesses", "paused");
        greedy(5);
        expect("8 greedy steps while paused: guessing again", "in flight");
        infer({rank(1)}, pos);
        infer({rank(1)}, pos);
        M += 2;
        expect("and two more misses: paused again", "paused");
        infer({rank(0), 13, 29}, pos);  // a 3-token request (a new prompt) ends the pause
        expect("a multi-token request: ready again", "ready");
        greedy(3);
        H += 2;
        expect("3 greedy steps: 2 hits", "in flight");
        infer({rank(0)}, pos - 2);  // GenAI rewinds: the right token at the wrong position
        M += 1;
        expect("a rewind: a miss", "in flight");
        r_off.reset_state();
        r_on.reset_state();
        infer({prompt[0]}, 0);  // one token at 0 after a reset: the guesses are dropped, not a miss
        D += 1;
        expect("reset_state: the guesses are dropped", "in flight");
        // to the last slot of the context: the split attention's guess programs from position 256, a last batch cut
        // short at n_ctx, no guess past it
        const int64_t steps = int64_t(n_ctx) - pos;
        greedy(int(steps));
        H += steps;
        expect("greedy to the last slot (" + std::to_string(n_ctx - 1) + ")", "ready");
    }
    std::printf("lookahead: %d infers compared, %s\n", n_infer, fails ? "FAIL" : "all logits bit-identical");
    std::printf(fails ? "MODEL TEST FAIL (%d)\n" : "MODEL TEST PASS\n", fails);
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <model_dir> <libopenvino_vulkan_plugin.so> [n_steps=64] [prompt index, -1 = all, long] "
                     "[kvf32 | kvf16] [noeos] [forced]\n  long: only the ~%zu-token long prompt\n"
                     "  kvf32: also set KV_CACHE_PRECISION=f32 on the CPU reference\n"
                     "  kvf16: KV_CACHE_PRECISION=f16 on the CPU reference (the precision VULKAN keeps Inkling's K/V in)\n"
                     "  noeos: generate through end-of-sequence tokens\n"
                     "  forced: VULKAN is fed the CPU's tokens; compare logits and top-1 at every step\n"
                     "  vscpu=f16|f32: a second CPU run with that KV_CACHE_PRECISION replaces VULKAN (labelled VULKAN)\n"
                     "  prompts=<file>: one prompt per line instead of the built-in four\n"
                     "  stepdiff: print each compared step's max |logit diff| and position\n",
                     argv[0], kLongTokens);
        return 2;
    }
    const std::string mdir = argv[1];
    const int n_steps = argc > 3 ? std::atoi(argv[3]) : 64;
    const bool long_mode = argc > 4 && std::string(argv[4]) == "long";
    const int only = argc > 4 && !long_mode ? std::atoi(argv[4]) : -1;
    bool kv_f32 = false, kv_f16 = false, forced = false, stepdiff = false;
    std::string vscpu, prompts_file;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("vscpu=", 0) == 0)
            vscpu = a.substr(6);
        if (a.rfind("prompts=", 0) == 0)
            prompts_file = a.substr(8);
        kv_f32 |= std::string(argv[i]) == "kvf32";
        kv_f16 |= std::string(argv[i]) == "kvf16";
        forced |= std::string(argv[i]) == "forced";
        stepdiff |= std::string(argv[i]) == "stepdiff";
        g_noeos |= std::string(argv[i]) == "noeos";
    }
    ov::Core core;
    // Register only if plugins.xml next to libopenvino.so (stage.sh) doesn't list VULKAN already. Since 2026.5 a second,
    // different library under a registered name doesn't throw: it joins a dispatch group, which needs a device probe.
    const bool listed = !core.get_versions("VULKAN").empty();  // empty, not a throw, for an unregistered name
    if (listed)
        std::printf("note: VULKAN already registered by plugins.xml; using that entry, not %s\n", argv[2]);
    else
        core.register_plugin(argv[2], "VULKAN");
    ov::genai::Tokenizer tok(mdir);
    {
        kEos.push_back(tok.get_eos_token_id());
        ov::Tensor im_end = tok.encode("<|im_end|>", ov::genai::add_special_tokens(false)).input_ids;
        if (im_end.get_size() == 1)
            kEos.push_back(im_end.data<int64_t>()[0]);
    }
    ov::AnyMap cpu_cfg{{"INFERENCE_PRECISION_HINT", "f32"}, {"DYNAMIC_QUANTIZATION_GROUP_SIZE", "0"}};
    if (kv_f32)
        cpu_cfg["KV_CACHE_PRECISION"] = "f32";
    else if (kv_f16)
        cpu_cfg["KV_CACHE_PRECISION"] = "f16";
    auto model = core.read_model(mdir + "/openvino_model.xml");
    if (argc > 4 && std::string(argv[4]) == "lookahead") {
        ov::genai::ChatHistory h({{{"role", "user"}, {"content", kPrompts[0]}}});
        ov::Tensor enc = tok.encode(tok.apply_chat_template(h, true), ov::genai::add_special_tokens(false)).input_ids;
        const std::vector<int64_t> p(enc.data<int64_t>(), enc.data<int64_t>() + enc.get_size());
        // "lookahead" checks depths 1 .. 3; with "depth=N" after it, only depth N
        std::vector<int> depths = {1, 2, 3};
        for (int i = 5; i < argc; ++i)
            if (std::string(argv[i]).rfind("depth=", 0) == 0)
                depths = {std::atoi(argv[i] + 6)};
        return lookahead_test(core, model, p, uint32_t(n_steps), depths);
    }
    if (long_mode)
        slice_last_position(model);
    auto cpu = core.compile_model(model, "CPU", cpu_cfg);
    std::printf("CPU reference: INFERENCE_PRECISION_HINT=f32 DYNAMIC_QUANTIZATION_GROUP_SIZE=0 KV_CACHE_PRECISION=%s\n",
                cpu.get_property("KV_CACHE_PRECISION").as<std::string>().c_str());
    const auto t0 = std::chrono::steady_clock::now();
    ov::CompiledModel vk;
    if (!vscpu.empty()) {
        if (vscpu != "f16" && vscpu != "f32")
            throw std::runtime_error("model_test: vscpu= takes f16 or f32");
        ov::AnyMap b_cfg{{"INFERENCE_PRECISION_HINT", "f32"}, {"DYNAMIC_QUANTIZATION_GROUP_SIZE", "0"},
                         {"KV_CACHE_PRECISION", vscpu}};
        vk = core.compile_model(model, "CPU", b_cfg);
        std::printf("COMPARED DEVICE IS CPU, not VULKAN (labelled VULKAN below): INFERENCE_PRECISION_HINT=f32 "
                    "DYNAMIC_QUANTIZATION_GROUP_SIZE=0 KV_CACHE_PRECISION=%s\n",
                    vk.get_property("KV_CACHE_PRECISION").as<std::string>().c_str());
    } else {
        vk = core.compile_model(model, "VULKAN");
        std::printf("VULKAN compile_model: %.1f s; device: %s\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                    core.get_property("VULKAN", ov::device::full_name).c_str());
    }

    int fails = 0;
    double dec_ms = 0;
    size_t dec_n = 0;
    auto encode = [&](const std::string& content) {
        ov::genai::ChatHistory h({{{"role", "user"}, {"content", content}}});
        const std::string text = tok.apply_chat_template(h, true);
        ov::Tensor enc = tok.encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(enc.data<int64_t>(), enc.data<int64_t>() + enc.get_size());
    };
    std::vector<std::string> prompts = kPrompts;
    if (!prompts_file.empty()) {
        std::ifstream f(prompts_file);
        if (!f)
            throw std::runtime_error("model_test: cannot read " + prompts_file);
        prompts.clear();
        for (std::string line; std::getline(f, line);)
            if (!line.empty())
                prompts.push_back(line);
    }
    if (long_mode) {
        // whole paragraphs until the templated prompt reaches kLongTokens: deterministic for a given tokenizer
        std::string body;
        do
            body += std::string(body.empty() ? "" : "\n\n") + kLongParagraph;
        while (encode(body + "\n\n" + kLongQuestion).size() < kLongTokens);
        prompts = {body + "\n\n" + kLongQuestion};
    }
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        if (only >= 0 && size_t(only) != pi)
            continue;
        const std::vector<int64_t> ids = encode(prompts[pi]);

        Run a = run(cpu, ids, n_steps);
        Run b = forced ? run(vk, ids, n_steps, &a.gen) : run(vk, ids, n_steps);
        double maxdiff = 0;
        for (size_t i = 0; i < a.first.size(); ++i)
            maxdiff = std::max(maxdiff, double(std::fabs(a.first[i] - b.first[i])));
        auto ta = top5(a.first), tb = top5(b.first);
        // Ranks whose probability is below 1e-3 on both devices are near-ties of practically impossible tokens (a long
        // prompt's int4 run swaps two 0.0000 entries on the unchanged v0.1.0 kernels too), so only ranks that carry
        // probability must match. ids_eq_all reports the strict comparison.
        bool ids_eq = true, ids_eq_all = true;
        for (int i = 0; i < 5; ++i) {
            const bool same_id = ta[i].first == tb[i].first;
            ids_eq_all &= same_id;
            if (ta[i].second >= 1e-3 || tb[i].second >= 1e-3)
                ids_eq &= same_id;
        }
        size_t same = 0;
        while (same < a.gen.size() && same < b.gen.size() && a.gen[same] == b.gen[same])
            ++same;
        std::string forced_report;  // printed under the prompt header
        if (forced) {
            // every step saw the same inputs; a differing top-1 is reported with both devices' margins
            same = std::min(a.gen.size(), b.gen.size());
            size_t agree = 0, n_f = std::min(a.gen.size(), b.gen.size());
            for (size_t s = 0; s < n_f; ++s) {
                if (a.gen[s] == b.gen[s]) {
                    ++agree;
                    continue;
                }
                const auto &ca = a.steps[s], &cb = b.steps[s];
                double d = 0;
                for (size_t i = 0; i < ca.size(); ++i)
                    d = std::max(d, double(std::fabs(ca[i] - cb[i])));
                const int64_t x = a.gen[s], y = b.gen[s];
                char line[256];
                std::snprintf(line, sizeof line,
                              "  forced step %zu: top-1 differs: CPU %lld by %.3g on CPU, VULKAN %lld by %.3g on VULKAN; "
                              "this step's max|logit diff| %.4g\n",
                              s + 1, (long long)x, double(ca[x] - ca[y]), (long long)y, double(cb[y] - cb[x]), d);
                forced_report += line;
            }
            forced_report +=
                "  forced: top-1 agrees on " + std::to_string(agree) + " / " + std::to_string(n_f) + " steps\n";
        }
        // steps 0 .. same saw the same tokens on both devices
        double maxall = 0, maxabs = 0;
        const size_t n_cmp = std::min({same + 1, a.steps.size(), b.steps.size()});
        std::string step_report;
        for (size_t s = 0; s < n_cmp; ++s) {
            double d = 0;
            for (size_t i = 0; i < a.steps[s].size(); ++i) {
                d = std::max(d, double(std::fabs(a.steps[s][i] - b.steps[s][i])));
                maxabs = std::max(maxabs, double(std::fabs(a.steps[s][i])));
            }
            maxall = std::max(maxall, d);
            if (stepdiff) {
                // step s's logits are those of position n_prompt - 1 + s
                char line[160];
                std::snprintf(line, sizeof line, "  stepdiff step %zu pos %zu max|logit diff| %.4g top1 %lld/%lld\n",
                              s + 1, ids.size() - 1 + s, d, (long long)a.gen[s], (long long)b.gen[s]);
                step_report += line;
            }
        }
        const bool top1 = ta[0].first == tb[0].first;
        fails += !top1 || !ids_eq;
        std::printf("PROMPT %zu %-48.48s n_prompt=%zu\n", pi + 1, ("'" + (long_mode ? std::string("long: ") + kLongQuestion : prompts[pi]) + "'").c_str(), ids.size());
        std::printf("  CPU    top5 %s\n  VULKAN top5 %s\n", fmt(ta).c_str(), fmt(tb).c_str());
        std::printf("  step1 max|logit diff|=%.4g top1_equal=%d top5_ids_equal=%d (all 5 ranks: %d)\n", maxdiff, top1,
                    ids_eq, ids_eq_all);
        std::printf("  max|logit diff| over %zu steps with the same inputs = %.4g (max|CPU logit| %.4g)\n", n_cmp, maxall,
                    maxabs);
        std::fputs(forced_report.c_str(), stdout);
        std::fputs(step_report.c_str(), stdout);
        if (same < a.gen.size() && same < b.gen.size() && same < a.steps.size() && same < b.steps.size()) {
            // the first differing step saw the same inputs: how close the two picks were on each device
            const auto& ca = a.steps[same];
            const auto& cb = b.steps[same];
            const int64_t x = a.gen[same], y = b.gen[same];
            std::printf("  first difference at step %zu: CPU picks %lld (CPU %.6f, VULKAN %.6f), VULKAN picks %lld (CPU "
                        "%.6f, VULKAN %.6f): CPU margin %.3g, VULKAN margin %.3g\n",
                        same + 1, (long long)x, ca[x], cb[x], (long long)y, ca[y], cb[y], double(ca[x] - ca[y]),
                        double(cb[y] - cb[x]));
        }
        if (!forced)
            std::printf("  greedy common prefix %zu / %zu (CPU %zu tokens, VULKAN %zu tokens)%s\n", same,
                        std::min(a.gen.size(), b.gen.size()), a.gen.size(), b.gen.size(),
                        a.gen == b.gen ? " IDENTICAL" : "");
        std::printf("  CPU    text: %s\n", tok.decode(a.gen).c_str());
        std::printf("  VULKAN text: %s\n", tok.decode(b.gen).c_str());
        std::printf("  VULKAN prefill %.1f ms (%zu tokens), decode %.2f ms/token over %zu steps; CPU decode %.2f ms/token\n",
                    b.prefill_ms, ids.size(), b.decode_ms / std::max<size_t>(1, b.decode_steps), b.decode_steps,
                    a.decode_ms / std::max<size_t>(1, a.decode_steps));
        std::fflush(stdout);
        dec_ms += b.decode_ms;
        dec_n += b.decode_steps;
    }
    std::printf("VULKAN mean decode %.2f ms/token\n", dec_ms / std::max<size_t>(1, dec_n));
    std::printf(fails ? "MODEL TEST FAIL (%d)\n" : "MODEL TEST PASS\n", fails);
    return fails ? 1 : 0;
}
