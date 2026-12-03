// Graph lowering: matches the decoder-LLM structure of an OpenVINO IR (weights int8 per-row and/or int4 per-group,
// symmetric or with zero points, as exported by optimum-intel --weight-format int8|int4 [--sym]) and extracts what the
// fused Vulkan ops need. Two structures are recognised:
//   dense   Qwen3: every layer is softmax attention (q/k RMSNorm, NeoX RoPE) + SwiGLU MLP;
//   hybrid  Qwen3.5 (Qwen3_5ForCausalLM, text-only export): Gated DeltaNet layers (causal depthwise conv + gated delta
//           rule recurrence + gated RMSNorm) interleaved with gated softmax attention layers (sigmoid output gate,
//           partial RoPE), each followed by a SwiGLU MLP.
// Anything else fails with a clear message; the plugin supports only these structures for now.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"

namespace ovvk {

struct HParams {
    int64_t hidden = 0, layers = 0, head_dim = 0, n_head = 0, n_kv = 0, ffn = 0, vocab = 0;
    double rms_eps = 0, rope_theta = 0;
    int64_t rot_dim = 0;  // dims of each head RoPE rotates (the first rot_dim; head_dim unless partial rotary)
    // hybrid models only: the Gated DeltaNet layers' sizes (0 for dense models)
    int64_t lin_nk = 0, lin_nv = 0;  // key (q/k) heads and value heads; value head h uses key head h / (nv / nk)
    int64_t lin_dk = 0, lin_dv = 0;  // key and value head dims; the recurrent state is [nv][dk][dv] per layer
    int64_t conv_k = 0;              // causal conv kernel size (the conv state holds the last conv_k inputs)
    double l2_eps = 0;               // epsilon of the q/k L2 normalisation (added to the sum of squares)
};

// A quantized [rows, cols] weight used as stored:
//   group == 0: int8, one scale per row;  group > 0: int4 packed two per byte, one scale per `group` columns.
// Symmetric (zp null): signed values (i8 / i4), w = q * scale. Asymmetric: unsigned values (u8 / u4) and one zero point
// per scale (u8, or u4 packed two per byte like the weight), w = (q - zero_point) * scale.
// Nothing is copied on the host: `w` and `scale` point into the model's constants (memory-mapped from the IR's .bin),
// and the engine streams them to the device (scales widened to f32 on the way). A weight made of some rows of a
// larger one (q_proj's query and gate halves) lists them as runs of consecutive source rows.
struct Linear {
    std::string module;
    const int8_t* w = nullptr;     // source rows of row_bytes() each
    const void* scale = nullptr;   // source rows of row_scales() values each, of type scale_type
    ov::element::Type_t scale_type = ov::element::Type_t::f16;  // f16, bf16 or f32
    const uint8_t* zp = nullptr;   // asymmetric: source zero points, one per scale value (u8, or u4 when group > 0)
    uint32_t rows = 0, cols = 0;
    uint32_t group = 0;
    struct Run {
        uint32_t src = 0, n = 0;  // source rows src .. src + n - 1
    };
    std::vector<Run> runs;  // this weight's rows in order; empty: source rows 0 .. rows - 1
    uint64_t row_bytes() const { return group ? cols / 2 : cols; }
    uint32_t row_scales() const { return group ? cols / group : 1; }
    uint64_t bytes() const { return uint64_t(rows) * row_bytes(); }
    uint64_t n_scales() const { return uint64_t(rows) * row_scales(); }
    // Calls fn(src_row, row, n) for each run of source rows behind this weight's rows [begin, begin + count):
    // source rows src_row .. src_row + n - 1 are this weight's rows row .. row + n - 1.
    void for_rows(uint32_t begin, uint32_t count, const std::function<void(uint32_t, uint32_t, uint32_t)>& fn) const;
    // Source scale values [first, first + count) (index = source row * row_scales() + group), widened exactly to f32.
    void read_scales(uint64_t first, uint64_t count, float* dst) const;
    // Source zero points [first, first + count) (indexed as the scales), as one byte each. Asymmetric weights only.
    void read_zero_points(uint64_t first, uint64_t count, uint8_t* dst) const;
};

// What a layer mixes tokens with (its MLP is SwiGLU in every case).
enum class Mixer {
    Attention,       // dense: q/k/v/o, q/k RMSNorm, RoPE
    GatedAttention,  // hybrid: Attention whose output is multiplied by sigmoid(q_gate(x)) before o; partial RoPE
    DeltaNet,        // hybrid: Gated DeltaNet (linear attention with a recurrent state)
};

struct Layer {
    Mixer mixer = Mixer::Attention;
    Linear q, k, v, o, gate, up, down;  // q, k, v, o: (Gated)Attention only
    Linear q_gate;                      // GatedAttention: q_proj's output-gate rows ([n_head * head_dim, hidden])
    Linear qkv, z, a, b, out;           // DeltaNet: in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    // DeltaNet constants (f32, as the graph computes them from its constants)
    std::vector<float> conv_w;   // [conv channels][conv_k] depthwise causal conv weight (no bias)
    std::vector<float> a_neg;    // [nv] -exp(A_log)
    std::vector<float> dt_bias;  // [nv]
    std::vector<float> gnorm;    // [dv] weight of the gated RMSNorm on the recurrence output
};

// A state variable of the IR and what it holds on the GPU.
struct StateVar {
    enum class Kind { Key, Value, Conv, Recurrent } kind = Kind::Key;
    std::string id;  // VariableInfo::variable_id
    int layer = -1;  // the decoder layer it belongs to
};

struct Lowered {
    HParams hp;
    Linear embed;
    Linear lm_head;  // rows/w equal to embed's when tied
    bool tied = true;
    std::vector<float> final_norm;
    std::vector<Layer> layers;
    std::vector<float> inv_freq;  // rot_dim/2 values, as in the graph
    float attn_scale = 0;         // the SDPA scale input (1/sqrt(head_dim) when the op has none)
    bool last_only = false;       // the logits output holds one position per call (GenAI slices before lm_head)
    bool hybrid = false;          // Gated DeltaNet + gated attention (Qwen3.5)
    // hybrid: RoPE positions are the position_ids input (else the graph computes them as the cached length + i)
    bool positions_from_ids = false;
    std::vector<StateVar> states; // hybrid: every state variable, mapped to its layer (empty for dense models)
    size_t n_graph_ops = 0, n_variables = 0;
    std::string summary;          // one-line description for the compile log
};

// Throws ov::Exception ("VULKAN: cannot lower this model: ...") when the structure is not recognised.
// The returned pointers are valid while `model` is alive.
Lowered lower(const ov::Model& model);

}  // namespace ovvk
