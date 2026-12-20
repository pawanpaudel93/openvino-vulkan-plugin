// Graph lowering: matches the decoder-LLM structure of an OpenVINO IR (weights int8 per-row and/or int4 per-group,
// symmetric or with zero points, as exported by optimum-intel --weight-format int8|int4 [--sym]) and extracts what the
// fused Vulkan ops need. Three structures are recognised (and Inkling-2, below):
//   dense   Qwen3: every layer is softmax attention (q/k RMSNorm, NeoX RoPE) + SwiGLU MLP;
//   hybrid  Qwen3.5 (Qwen3_5ForCausalLM, text-only export): Gated DeltaNet layers (causal depthwise conv + gated delta
//           rule recurrence + gated RMSNorm) interleaved with gated softmax attention layers (sigmoid output gate,
//           partial RoPE), each followed by a SwiGLU MLP.
//   gated   Muse Glimmer 1.5 (text): gated softmax attention in every layer, RoPE + a sliding window or neither, a
//           second RMSNorm on each branch's output, int4 with a fractional offset per group, a softcapped lm_head.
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
    double post_eps = 0, embed_eps = 0;  // Muse Glimmer: the post-norms' and the embedding norm's epsilon
    int64_t conv_k = 0;              // causal conv kernel size (the conv state holds the last conv_k inputs)
    double l2_eps = 0;               // epsilon of the q/k L2 normalisation (added to the sum of squares)
};

// A quantized [rows, cols] weight used as stored:
//   group == 0: int8, one scale per row;  group > 0: int4 packed two per byte, one scale per `group` columns.
// Symmetric (zp null): signed values (i8 / i4), w = q * scale. Asymmetric: unsigned values (u8 / u4) and one zero point
// per scale (u8, or u4 packed two per byte like the weight), w = (q - zero_point) * scale.
// Fractional offsets (off non-null, Muse Glimmer): signed i4 values and one f16 term t per group, which the graph
// applies as t * mean(x over the group), so w = q * scale + t * off_mul with off_mul = 1 / group. Its embedding: unsigned
// u4 values, w = (q + offset) * scale (off_mul = 1).
// Nothing is copied on the host: `w` and `scale` point into the model's constants (memory-mapped from the IR's .bin),
// and the engine streams them to the device (scales widened to f32 on the way). A weight made of some rows of a
// larger one (q_proj's query and gate halves) lists them as runs of consecutive source rows.
struct Linear {
    std::string module;
    const int8_t* w = nullptr;     // source rows of row_bytes() each
    const void* scale = nullptr;   // source rows of row_scales() values each, of type scale_type
    ov::element::Type_t scale_type = ov::element::Type_t::f16;  // f16, bf16 or f32
    const uint8_t* zp = nullptr;   // asymmetric: source zero points, one per scale value (u8, or u4 when group > 0)
    const void* off = nullptr;     // fractional offsets: one per scale value, of type off_type
    ov::element::Type_t off_type = ov::element::Type_t::f16;
    float off_mul = 1;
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
    // Fractional offsets [first, first + count) * off_mul (indexed as the scales). Weights with `off` only.
    void read_offsets(uint64_t first, uint64_t count, float* dst) const;
};

// What a layer mixes tokens with (its MLP is SwiGLU in every case).
enum class Mixer {
    Attention,       // dense: q/k/v/o, q/k RMSNorm, RoPE
    GatedAttention,  // hybrid, Muse Glimmer: Attention whose output is multiplied by sigmoid(q_gate(x)) before o; partial RoPE
    DeltaNet,        // hybrid: Gated DeltaNet (linear attention with a recurrent state)
};

struct Layer {
    Mixer mixer = Mixer::Attention;
    Linear q, k, v, o, gate, up, down;  // q, k, v, o: (Gated)Attention only
    Linear q_gate;                      // GatedAttention: the output gate ([n_head * head_dim, hidden]; Qwen3.5: q_proj rows)
    Linear qkv, z, a, b, out;           // DeltaNet: in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    // Muse Glimmer: RMSNorm (HParams::post_eps) of each branch's output before its residual add (empty: none)
    std::vector<float> post_attn_norm, post_ffn_norm;
    bool rope = true;     // false: q and k are not rotated
    uint32_t window = 0;  // keys limited to the last `window` positions (0: all); at least kMinWindow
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
    int layer = -1;  // the decoder layer it belongs to (Inkling: the KV / conv state slot)
    int sub = 0;     // Inkling conv states: 0 conv_k, 1 conv_v, 2 conv_attn, 3 conv_mlp (0 elsewhere)
};

// The smallest sliding window: decode steps below position kSplitFrom (engine.hpp) use an attention without a window.
constexpr uint32_t kMinWindow = 256;

struct InklingPlan;

struct Lowered {
    HParams hp;
    Linear embed;
    Linear lm_head;  // rows/w equal to embed's when tied
    bool tied = true;
    std::vector<float> final_norm;
    std::vector<float> embed_norm;  // Muse Glimmer: RMSNorm of the embedding (HParams::embed_eps; empty: none)
    float logit_cap = 0;            // logits = cap * tanh(x / cap) after the lm_head (0: none)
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
    // Inkling-2-Mini: the whole plan (the engine records it instead of `layers`); hp.hidden / hp.vocab, last_only,
    // hybrid (conv states: no rewind, positions from position_ids) and states are filled from it too
    std::shared_ptr<const InklingPlan> ink;
    int64_t embed_rows = 0;       // rows of the embedding table: valid input ids are 0 .. embed_rows - 1
};

// Throws ov::Exception ("VULKAN: cannot lower this model: ...") when the structure is not recognised.
// The returned pointers are valid while `model` is alive.
// A Muse Glimmer IR is lowered by lower_muse() (lower.cpp) into the same struct.
// An Inkling-2-Mini IR is lowered by lower_inkling() (below) and returned as `Lowered::ink`.
Lowered lower(const ov::Model& model);

// ---------------------------------------------------------------- Inkling-2-Mini (inkling2_loop_text)
// The text model of thinkingmachines/Inkling-2-Mini as exported by tools/inkling2_ov/export_ir.py --attention sdpa
// (one ScaledDotProductAttention per layer visit, sparse MoE with u4 experts, u8 per-row linears; weights named
// `w:<module>`). Layers loop_start..loop_end-1 run `passes` times, each pass with its own KV and conv state slot, so a
// decode step makes layers + (passes - 1) * loop_len layer visits (48). Every constant name, shape and scalar is checked
// against the HF modeling code (transformers/models/inkling2_loop/modeling_inkling2_loop.py); see lower_inkling().

// A plain float tensor of the IR (router, message gate projections, rel-bias proj, convs, norms, queries), as stored.
struct F32Tensor {
    std::string name;               // the IR constant ("w:..."; its "/copyN" duplicates are folded into this one)
    std::vector<size_t> shape;
    const float* data = nullptr;    // into the model's constant, or into `owned` when the IR stores it as f16/bf16
    std::shared_ptr<const std::vector<float>> owned;
    uint32_t copies = 0;            // "/copyN" constants proved value-identical to this one and dropped
    size_t size() const;
    bool empty() const { return data == nullptr; }
};

// Expert weights [E, rows, groups, group_size] u4 with a u4 zero point and a scale per group, kept whole (one binding
// per tensor; 162 MiB each on the real model, so through the wide binding). `w` is the Linear of all E * rows rows:
// row r of expert e is row e * rows + r; w.group = group_size, w.cols = groups * group_size.
struct ExpertTensor {
    Linear w;
    uint32_t experts = 0, rows = 0;
};

// Inkling2LoopMessageGate: d = down([rms(h), rms(m)]); out = (1 - tanh(forget(d))) * h + tanh(message(d)) * m
struct InkMessageGate {
    Linear down;                // u8 [gate_rank, 2 * hidden]
    F32Tensor forget, message;  // f32 [hidden, gate_rank]
};

struct InkLayer {
    int index = 0;
    bool full = false;      // full attention: q/k/v_input_layernorm, dynamic k/v conv, log scaling, 3 attention_input
                            // queries (q, k, v inputs), no window; else sliding (window, static k/v conv)
    bool loop = false;      // visited `passes` times, with message gates in the passes after the first
    bool boundary = false;  // index % block == 0 (see InkVisit::boundary)
    // RMSNorm weights [hidden] (eps InkConstants::norm_eps)
    F32Tensor input_norm;              // sliding (loop layers apply it to each of the 3 gated q/k/v inputs)
    F32Tensor q_norm, k_norm, v_norm;  // full
    F32Tensor post_attn_norm;
    // block attention residual queries (Inkling2LoopBlockAttentionResidual)
    F32Tensor attn_query;   // [hidden] sliding, [3, hidden] full (q, k, v inputs); empty on layer 0 (input used as is)
    F32Tensor mlp_query;    // [hidden]
    // attention
    Linear q, k, v;               // u8 [n_head * head_dim, H], [n_kv * head_dim, H] x 2
    F32Tensor q_scale;            // [n_head, head_dim] learned scale before the q L2 clip
    F32Tensor k_conv, v_conv;     // sliding: static depthwise conv [n_kv * head_dim, 1, conv_k]
    F32Tensor k_static, v_static; // full: dynamic conv static taps [conv_k, n_kv * head_dim] (tap 0 = current token)
    Linear k_dyn, v_dyn;          // full: sconv.weight_proj u8 [n_kv * conv_k, H] (per kv head, per tap)
    Linear rel;                   // relative_position_bias.linear u8 [n_head * d_rel, H]
    F32Tensor rel_scale;          // [n_head, d_rel] learned scale before the rel L2 clip
    F32Tensor rel_proj;           // [d_rel, extent]: extent = window on sliding layers, rel_extent on full layers
    Linear sink;                  // u8 [n_head, H]: one sink logit per head
    Linear o_gate, o;             // o_proj.gate_proj u8 [n_head * hd, H] (sigmoid), o_proj.linear u8 [H, n_head * hd]
    F32Tensor conv_attn, conv_mlp;  // post-attention / post-MLP depthwise conv [H, 1, conv_k]
    // MoE (sigmoid router in f32)
    F32Tensor router;             // mlp.gate.weight [experts, H]
    F32Tensor router_bias;        // e_score_correction_bias [experts], for the ranking only
    ExpertTensor gate, up, down;  // gate/up: rows moe_inter over H; down: rows H over moe_inter
    InkMessageGate msg[4];        // loop layers: q, k, v, mlp message gates (empty elsewhere)
};

// One layer visit of a decode step, in execution order (pass 0 of layers 0..loop_end-1, then passes 1.. of the loop
// layers, then the layers after the loop). "Block states" are the hidden states kept at block boundaries
// (Inkling2LoopTextModel.forward).
struct InkVisit {
    int layer = 0, pass = 0;
    int slot = 0;            // KV + conv state slot: pass 0 -> layer; pass p -> n_layers + (p-1) * loop_len + layer - loop_start
    bool full = false;
    int stored_before = 0;   // block states kept when the visit starts
    int attn_queries = 0;    // attention_input queries: 0 (layer 0: the input itself), 1 (sliding) or 3 (full: q, k, v)
    int attn_stack = 0;      // vectors attention_input mixes: the kept block states + the visit's input
    bool boundary = false;   // the visit's input becomes a block state, and the attention branch (after the
                             // post-attention conv) is NOT added to the input
    int mlp_stack = 0;       // vectors mlp_input mixes: kept states + (boundary: the input) + the attention branch
    int msg_query = -1;      // passes after the first: row of message_input.query (layer - loop_start); -1: no messages
    int msg_stack = 0;       // vectors the message input mixes: the previous pass's block states after its first one,
                             // then that pass's output (0 when msg_query < 0)
    bool save_pre_loop = false;     // before this visit: keep hidden + block states (the pre-loop state)
    bool restore_pre_loop = false;  // before this visit: restart from the pre-loop state (first visit of a later pass)
    bool msg_source = false;        // after this visit: its output + block states are the next pass's message source
    bool shares_attn_input = false; // attention_input is the same node as pass 0's (same inputs after the restart):
                                    // the engine may reuse that result
};

// A state variable of the IR: `past.<slot>.<kind>present.<slot>.<kind>`, 6 per slot, all f32.
enum class InkStateKind { Key, Value, ConvK, ConvV, ConvAttn, ConvMlp };
struct InkState {
    std::string id;
    int slot = 0;
    InkStateKind kind = InkStateKind::Key;
    std::vector<int64_t> shape;  // as declared (-1: dynamic): key/value [-1, n_kv, -1, head_dim]; conv [-1, C, conv_k-1]
};

// The scalars the graph uses, read from it (each checked against the HF value before the plan is returned).
struct InkConstants {
    double qk_clip = 0;           // q and k L2 clip threshold (22.627...)
    double rel_clip = 0;          // relative-state L2 clip threshold (8)
    double clip_eps = 0;          // added to the L2 norm in the clips (1e-6)
    double norm_eps = 0;          // every RMSNorm, weighted or not (1e-6)
    double attn_scale = 0;        // SDPA scale, 1/sqrt(head_dim)
    double static_conv_div = 0;   // sqrt(conv_k + 1)
    double dynamic_conv_div = 0;  // sqrt(2 * conv_k + 1)
    double route_scale = 0;       // 8
    double router_eps = 0;        // added to the sum of the top-k sigmoids (HF and the tiny IR: 1e-20; 0 is also accepted)
    double gate_softcap = 0, up_softcap = 0, logit_softcap = 0;  // 4, 25, 30
    double log_alpha = 0, log_floor = 0;  // full layers: tau = 1 + alpha * log(max((position_ids + 1) / floor, 1))
    int64_t window = 0;           // sliding layers: keys at distance 0 .. window - 1 (and their rel bias extent)
    int64_t rel_extent = 0;       // full layers: rel bias for distance 0 .. rel_extent - 1, 0 beyond
    int64_t top_k = 0;            // experts per token
};

struct InklingPlan {
    std::string size_name;  // the known configuration the graph matched
    int64_t hidden = 0, n_layers = 0, n_head = 0, n_kv = 0, head_dim = 0, d_rel = 0, conv_k = 0;
    int64_t experts = 0, moe_inter = 0, gate_rank = 0, vocab = 0, embed_rows = 0;
    int64_t loop_start = 0, loop_end = 0, passes = 0, block = 0, slots = 0;
    InkConstants c;
    Linear embed;            // u8 [embed_rows, H] (embed_rows >= vocab: padded)
    F32Tensor embed_norm;    // RMSNorm weight of the embedding output
    std::vector<InkLayer> layers;
    F32Tensor message_query; // [loop_len, 4, H]: per loop layer, the q/k/v/mlp message queries
    F32Tensor final_query;   // [H] final_input query
    F32Tensor final_norm;    // [H]
    Linear lm_head;          // u8 [vocab, H]; logits = tanh(x / logit_softcap) * logit_softcap
    std::vector<InkVisit> visits;  // execution order
    std::vector<InkState> states;  // every state variable, by slot then kind
    // Inputs and output, as GenAI passes them: input_ids i64 [B, T]; position_ids i64 [B, T], read only by the log
    // scaling (the engine must take positions from it, as the hybrid rule); attention_mask i64 [B, past + T], used only
    // for the masks and the conv padding (must be all ones); beam_idx i32 [B] gathers every state (must be zeros);
    // logits f32 [B, T or 1, vocab].
    bool last_only = false;      // GenAI's Slice before the lm_head: one logits row per call
    std::string distance_state;  // the relative distance (rel bias index, window, causality) counts from this state's
                                 // cached length, not from position_ids
    size_t n_graph_ops = 0, n_variables = 0;
    uint64_t f32_bytes = 0, f32_copy_bytes_dropped = 0;  // f32 weights kept / "/copyN" duplicates folded away
    std::string summary;
};

// True when the model's constants are named like the Inkling export ("w:tm.embed_tokens.weight").
bool is_inkling(const ov::Model& model);
// Recognises the --attention sdpa Inkling IR and returns its plan; throws ov::Exception ("VULKAN: cannot lower this
// model: ...") naming the first thing that differs (an unknown op type or weight, a shape, a scalar constant, a visit to
// slot mapping, the sparse or bucketed export forms). Pointers are valid while `model` is alive.
InklingPlan lower_inkling(const ov::Model& model);

}  // namespace ovvk
