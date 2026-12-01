// Graph lowering: matches the decoder-LLM structure of an OpenVINO IR (Qwen3 family; weights int8 symmetric per-row
// and/or int4 symmetric per-group, as exported by optimum-intel --weight-format int8|int4 --sym) and extracts what the
// fused Vulkan ops need.
// Anything else fails with a clear message; the plugin supports only this structure for now.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"

namespace ovvk {

struct HParams {
    int64_t hidden = 0, layers = 0, head_dim = 0, n_head = 0, n_kv = 0, ffn = 0, vocab = 0;
    double rms_eps = 0, rope_theta = 0;
};

// A quantized [rows, cols] weight used as stored (pointer into the model's constant):
//   group == 0: int8, one scale per row;  group > 0: int4 packed two per byte, one scale per `group` columns.
struct Linear {
    std::string module;
    const int8_t* w = nullptr;
    std::vector<float> scale;  // f16 in the IR, widened exactly to f32; int4: [rows][cols / group]
    uint32_t rows = 0, cols = 0;
    uint32_t group = 0;
    uint64_t bytes() const { return group ? uint64_t(rows) * cols / 2 : uint64_t(rows) * cols; }
};

struct Layer {
    Linear q, k, v, o, gate, up, down;
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
};

struct Lowered {
    HParams hp;
    Linear embed;
    Linear lm_head;  // rows/w equal to embed's when tied
    bool tied = true;
    std::vector<float> final_norm;
    std::vector<Layer> layers;
    std::vector<float> inv_freq;  // head_dim/2 values, as in the graph
    float attn_scale = 0;         // the SDPA scale input (1/sqrt(head_dim) when the op has none)
    bool last_only = false;       // the logits output holds one position per call (GenAI slices before lm_head)
    size_t n_graph_ops = 0, n_variables = 0;
    std::string summary;          // one-line description for the compile log
};

// Throws ov::Exception ("VULKAN: cannot lower this model: ...") when the structure is not recognised.
// The returned pointers are valid while `model` is alive.
Lowered lower(const ov::Model& model);

}  // namespace ovvk
