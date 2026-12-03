// End-to-end check of the VULKAN plugin through OpenVINO GenAI: the same greedy generations on CPU and on VULKAN,
// compared token by token, plus a reused pipeline (state reset) and multi-turn chat.
//   genai_test <model_dir> [device ...]      (default devices: CPU VULKAN)
// VULKAN must be registered in the plugins.xml next to libopenvino.so (see stage.sh).
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "openvino/genai/llm_pipeline.hpp"

namespace {

const std::vector<std::string> kPrompts = {
    "What is the capital of France? Answer in one sentence.",
    "Name three primary colors.",
    "Write a haiku about the sea.",
    "Explain in two sentences why the sky is blue.",
};

struct Gen {
    std::vector<int64_t> tokens;
    std::string text;
    double tpot_ms = 0, ttft_ms = 0;
};

std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n')
            c = '|';
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model_dir> [device ...]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    std::vector<std::string> devices(argv + 2, argv + argc);
    if (devices.empty())
        devices = {"CPU", "VULKAN"};

    std::map<std::string, std::vector<Gen>> results;
    std::map<std::string, std::vector<std::string>> nothink;  // per device: the texts of the no-thinking chat turns
    int failures = 0;
    for (const auto& dev : devices) {
        std::printf("=== device %s\n", dev.c_str());
        std::fflush(stdout);
        try {
            // CPU is the reference, so run it at full precision: with its defaults (reduced-precision inference,
            // dynamic quantization, u8 KV cache) near-ties flip on the CPU side alone.
            ov::AnyMap props;
            // ATTENTION_BACKEND=SDPA: the stateful graph VULKAN runs. GenAI's CPU default is the paged-attention
            // backend, a different graph whose rounding flips near-ties (measured on a Qwen3.5-0.8B int4 asym export:
            // chat turn 2 '9' vs '6', 0.09 apart on the stateful graph; with SDPA the CPU answers as VULKAN does).
            if (dev == "CPU")
                props = {{"INFERENCE_PRECISION_HINT", "f32"}, {"DYNAMIC_QUANTIZATION_GROUP_SIZE", "0"},
                         {"KV_CACHE_PRECISION", "f32"}, {"ATTENTION_BACKEND", "SDPA"}};
            ov::genai::LLMPipeline pipe(model_dir, dev, props);
            auto tok = pipe.get_tokenizer();
            auto cfg = pipe.get_generation_config();
            cfg.max_new_tokens = 64;
            cfg.do_sample = false;
            cfg.num_beams = 1;
            // one pipeline for all prompts: every generate() after the first relies on the state reset
            for (const auto& prompt : kPrompts) {
                ov::genai::ChatHistory h({{{"role", "user"}, {"content", prompt}}});
                const std::string templated = tok.apply_chat_template(h, true);
                auto in = tok.encode(templated, ov::genai::add_special_tokens(false));
                auto r = pipe.generate(ov::genai::EncodedInputs{in}, cfg);
                Gen g;
                g.tokens = r.tokens.at(0);
                g.text = tok.decode(g.tokens);
                g.tpot_ms = r.perf_metrics.get_tpot().mean;
                g.ttft_ms = r.perf_metrics.get_ttft().mean;
                std::printf("[%s] prompt=%zu tokens, generated=%zu, ttft=%.1f ms, tpot=%.2f ms/token\n  %s\n",
                            dev.c_str(), in.input_ids.get_size(), g.tokens.size(), g.ttft_ms, g.tpot_ms,
                            one_line(g.text).c_str());
                std::fflush(stdout);
                results[dev].push_back(g);
            }

            // multi-turn, deprecated start_chat/finish_chat API (GenAI keeps the KV cache between turns)
            try {
                pipe.start_chat();
                auto a = pipe.generate("What is 2 + 2? Answer with just the number.", cfg);
                auto b = pipe.generate("Now multiply that by 3. Answer with just the number.", cfg);
                pipe.finish_chat();
                std::printf("[%s] chat(start_chat) turn1: %s\n[%s] chat(start_chat) turn2: %s\n", dev.c_str(),
                            one_line(a.texts.at(0)).c_str(), dev.c_str(), one_line(b.texts.at(0)).c_str());
            } catch (const std::exception& e) {
                ++failures;
                std::printf("[%s] chat(start_chat) FAILED: %s\n", dev.c_str(), e.what());
                try { pipe.finish_chat(); } catch (...) {}
            }
            // multi-turn, ChatHistory API
            try {
                ov::genai::ChatHistory h({{{"role", "user"}, {"content", "What is 2 + 2? Answer with just the number."}}});
                auto a = pipe.generate(h, cfg);
                h.push_back({{"role", "assistant"}, {"content", a.texts.at(0)}});
                h.push_back({{"role", "user"}, {"content", "Now multiply that by 3. Answer with just the number."}});
                auto b = pipe.generate(h, cfg);
                std::printf("[%s] chat(history) turn1: %s\n[%s] chat(history) turn2: %s\n", dev.c_str(),
                            one_line(a.texts.at(0)).c_str(), dev.c_str(), one_line(b.texts.at(0)).c_str());
            } catch (const std::exception& e) {
                ++failures;
                std::printf("[%s] chat(history) FAILED: %s\n", dev.c_str(), e.what());
            }
            // Multi-turn chat with thinking off and turns that finish. Qwen3's template drops the empty
            // <think></think> of earlier assistant turns, so the re-templated history differs from the cached tokens
            // and GenAI trims the KV cache through IVariableState::get_state/set_state before each later turn.
            try {
                const char* turns[] = {"What is 2 + 2? Answer with just the number.",
                                       "Now multiply that by 3. Answer with just the number.",
                                       "And subtract 5 from that. Answer with just the number."};
                ov::genai::ChatHistory h;
                h.set_extra_context(ov::genai::JsonContainer({{"enable_thinking", false}}));
                for (size_t t = 0; t < 3; ++t) {
                    h.push_back({{"role", "user"}, {"content", turns[t]}});
                    auto r = pipe.generate(h, cfg);
                    h.push_back({{"role", "assistant"}, {"content", r.texts.at(0)}});
                    nothink[dev].push_back(r.texts.at(0));
                    std::printf("[%s] chat(no-think) turn%zu: %s\n", dev.c_str(), t + 1, one_line(r.texts.at(0)).c_str());
                }
            } catch (const std::exception& e) {
                ++failures;
                std::printf("[%s] chat(no-think) FAILED: %s\n", dev.c_str(), e.what());
            }
        } catch (const std::exception& e) {
            ++failures;
            std::printf("[%s] FAILED: %s\n", dev.c_str(), e.what());
        }
        std::fflush(stdout);
    }

    if (devices.size() >= 2 && results.count(devices[0]) && results.count(devices[1])) {
        const auto& a = results[devices[0]];
        const auto& b = results[devices[1]];
        std::printf("=== %s vs %s\n", devices[0].c_str(), devices[1].c_str());
        double tpot = 0;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            size_t k = 0;
            while (k < a[i].tokens.size() && k < b[i].tokens.size() && a[i].tokens[k] == b[i].tokens[k])
                ++k;
            const bool same = a[i].tokens == b[i].tokens;
            std::printf("prompt %zu: common prefix %zu tokens (%s %zu, %s %zu)%s\n", i + 1, k, devices[0].c_str(),
                        a[i].tokens.size(), devices[1].c_str(), b[i].tokens.size(), same ? " IDENTICAL" : "");
            tpot += b[i].tpot_ms;
        }
        std::printf("%s mean decode %.2f ms/token\n", devices[1].c_str(), tpot / double(std::min(a.size(), b.size())));
    }
    if (devices.size() >= 2 && nothink.count(devices[0]) && nothink.count(devices[1])) {
        const auto& a = nothink[devices[0]];
        const auto& b = nothink[devices[1]];
        for (size_t t = 0; t < std::max(a.size(), b.size()); ++t) {
            const bool same = t < a.size() && t < b.size() && a[t] == b[t];
            failures += !same;
            std::printf("chat(no-think) turn%zu: %s %s %s\n", t + 1, devices[1].c_str(), same ? "SAME as" : "DIFFERS from",
                        devices[0].c_str());
        }
    }
    std::printf("failures: %d\n", failures);
    return failures ? 1 : 0;
}
