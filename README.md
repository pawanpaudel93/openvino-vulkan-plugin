# openvino-vulkan-plugin

An OpenVINO device plugin, device name `VULKAN`, that runs decoder LLMs on any Vulkan 1.2 GPU with its own GLSL
compute kernels.

At `compile_model` the plugin lowers the OpenVINO graph to a small set of fused ops and records the whole decode step
(all layers, every dispatch and barrier) **once** into one command buffer. Each token then costs one `vkQueueSubmit`
and one fence wait, with the token id and position passed in a small host-visible uniform buffer. Host work per token
stays constant instead of growing with the number of ops, which matters most where the CPU is slow or emulated, for
example in a browser through a Vulkan-to-WebGPU layer. Long prompts run through a second recorded program in chunks of
up to 256 tokens, so each weight is read once per 64-token tile instead of once per prompt token.

It works with OpenVINO GenAI unchanged:

```cpp
ov::genai::LLMPipeline pipe(model_dir, "VULKAN");
```

## Contents

- [Supported models](#supported-models)
- [Requirements](#requirements)
- [Build](#build)
- [Install](#install)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Performance](#performance)
- [Limits](#limits)
- [Testing](#testing)
- [Provenance](#provenance)
- [License](#license)

## Supported models

- Dense **Qwen3-family** decoder graphs as exported by optimum-intel: stateful, `ScaledDotProductAttention` with
  `ReadValue`/`Assign` KV variables, SwiGLU MLP, per-head q/k RMSNorm, NeoX RoPE.
- Hybrid **Qwen3.5-family** text graphs (`Qwen3_5ForCausalLM`, optimum-intel export): Gated DeltaNet layers
  (`linear_attn`: causal conv1d + SiLU with a conv state, the gated delta rule with a recurrent state, gated RMSNorm)
  interleaved with gated full-attention layers (`self_attn`: q split into query and output gate, partial NeoX RoPE,
  `sigmoid(gate)` on the attention output). Limits: linear-attention key/value head dims 128, value heads a multiple
  of key heads, conv kernel 2..8. The conv and recurrent states are f32 on the GPU next to the KV cache.
- **Inkling-2-Mini** text graphs (`thinkingmachines/Inkling-2-Mini`, exported by `tools/inkling2_ov/export_ir.py
  --attention sdpa`; also its tiny test model): 24 layers with layers 6-17 run 3 times (48 layer visits, each with its
  own KV and conv state slot), block attention residuals and message gates, sliding-window (1024) and full attention
  with a relative-position bias and a per-head sink, static and dynamic short convs, a sigmoid top-8 router over 128
  u4 experts (one group per row) and a softcapped lm_head. u8 per-row linears, embedding and lm_head with zero points;
  router, gates and convs in f32. The 192 conv states are f32 on the GPU; the KV cache is f16 (the IR declares f32).
  Prompts are read in chunks of up to 512 tokens (see "Chunked prompt reading (Inkling-2)" below). Each layer's expert
  tensor (162 MiB on the real model) is bound whole, so the device must allow storage bindings that large
  (`maxStorageBufferRange`).
- **Muse Glimmer 1.5** text graphs (`communitylabs/Muse-Glimmer-1.5-30B-int4-ov`): gated softmax attention in every
  layer, weightless q/k RMSNorm, a second RMSNorm on each branch's output, an RMSNorm on the embedding and a softcapped
  lm_head. Layers rotate q and k and see a sliding window (2048 positions), except every fourth, which does neither.
  All linears, the embedding and the lm_head are int4 with a scale and a fractional offset per 256 columns: signed i4
  plus an f16 offset term applied to the group means of the input, and for the embedding packed u4 codes with an f32
  offset. No other model may use this weight format, and this one no other format.
- Weights of the other models, per linear layer, in any mix:
  - **int8** per output row: symmetric (i8, `--weight-format int8 --sym`) or asymmetric (u8 with a u8 zero point per
    row, `--weight-format int8` without `--sym`, and the `int8_asym` backup precision of int4 exports), and/or
  - **int4** per group: symmetric (i4, `--weight-format int4 --sym --group-size N`) or asymmetric (u4 with a u4 zero
    point per group, `--weight-format int4 --group-size N` without `--sym`), with a group size that is a multiple of
    32 (unit-tested with 32, 64 and 128). int4 weights stay packed two per byte on the GPU.

  Asymmetric weights are dequantized as `(q - zero_point) * scale`, as the graph's
  `Multiply(Subtract(Convert(q), Convert(zero_point)), scale)` does. Each module is decided on its own, so an IR may
  mix symmetric and asymmetric modules.
- Their embedding / lm_head (tied or separate) must be int8 per row (symmetric or asymmetric).
- Batch 1. Greedy or sampled decoding is done by the caller (GenAI); no beam search.

Tested models:

| Model (Hugging Face repo @ commit) | Weights |
|---|---|
| `mlboydaisuke/Qwen3-0.6B-int8-sym-ov@83396b8a46063df2284efcda7c1f80a6d6caa5ee` | all linears int8 per row |
| `pawanpaudel93/Qwen3-0.6B-int4-sym-g64-r08-ov@e2396a35175e330a5972688249e0f02a146970a6` | 139 linears int4 group 64, 58 int8 per row (backup precision), int8 embedding |
| `Qwen/Qwen3.5-0.8B`, local optimum-intel export (int8 sym) | all linears int8 per row |
| `Qwen/Qwen3.5-0.8B`, local optimum-intel export (int4 sym, group 64, ratio 0.8) | 142 linears int4 group 64, the rest int8 per row |
| `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, local optimum-intel export (int8 asym) | all 197 linears u8 per row with zero points, u8 embedding |
| `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, local optimum-intel export (int4 asym, group 64, ratio 0.8, `int8_asym` backup) | 139 linears u4 group 64, 58 u8 per row, all with zero points |
| `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`, local optimum-intel export (int4 asym, group 64, ratio 0.8) | 142 linears u4 group 64, 45 u8 per row, all with zero points |
| `communitylabs/Muse-Glimmer-1.5-30B-int4-ov@2c1ae1ca909910bd89e16a62a6b91848adf93f3b` | all 417 linears i4 group 256 with offsets, u4 embedding. **Lowering only**: the kernels and the engine were tested on an 8-layer random-weight copy of the graph, the real weights have not run on a GPU yet |

## Requirements

- OpenVINO **2026.5.0** (the plugin links `libopenvino.so.2650`).
- A Vulkan 1.2 device and loader (`libvulkan.so.1`) with at least 13,312 bytes of workgroup shared memory. Vulkan's
  required minimum and WebGPU's default are both 16,384, so every conforming device qualifies.
- Linux with glibc 2.38 or newer (e.g. Debian 13) and `libstdc++.so.6` from GCC 13 or newer. The arm64 build needs
  only `libopenvino.so.2650`, `libvulkan.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1` and `libc.so.6`.

## Build

Builds on an Ubuntu 24.04 x86_64 host: natively for x86_64, and cross-compiled for arm64. Tested toolchain: `g++`
13.3.0, `aarch64-linux-gnu-g++` 13.3.0, `glslc` from shaderc 2023.8 (glslang 14.0.0), cmake 3.28.3, ninja 1.11.1,
libvulkan-dev 1.3.275, ocl-icd-libopencl1 2.3.2. Run from a work directory `$W`:

```sh
# ocl-icd-libopencl1: libopenvino_genai.so needs libOpenCL.so.1 to link the tests
sudo apt-get install -y build-essential cmake ninja-build git curl glslc libvulkan-dev mesa-vulkan-drivers \
    vulkan-tools g++-aarch64-linux-gnu ocl-icd-libopencl1
W=$PWD

# 1. OpenVINO GenAI 2026.5.0 release archives (x86_64 to build and test, arm64 to cross-build), checksum-verified
U=https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.5/linux
for A in openvino_genai_ubuntu24_2026.5.0.0_x86_64.tar.gz openvino_genai_ubuntu22_2026.5.0.0_arm64.tar.gz; do
    curl -fsSL -o $A $U/$A && curl -fsSL -o $A.sha256 $U/$A.sha256 && sha256sum -c $A.sha256
done
#   expected: 1c2e87919b5206625ad9d34230743ffd67cea48f0f1e1c46d8838b3a15bc6185  ..._x86_64.tar.gz
#             b6c44334efa577c3b30a1c380c9b2b07f72b27feb628eaf36ef5d96587f16c13  ..._arm64.tar.gz
mkdir -p ov-x86 ov-arm64
tar -xzf openvino_genai_ubuntu24_2026.5.0.0_x86_64.tar.gz -C ov-x86 --strip-components=1
tar -xzf openvino_genai_ubuntu22_2026.5.0.0_arm64.tar.gz -C ov-arm64 --strip-components=1

# 2. Plugin developer-API headers from openvinotoolkit/openvino at tag 2026.5.0
#    (= commit f36b4c17f38cabca6d928606a1a0c996698fa5eb, the release's source)
git init -q ovsrc && git -C ovsrc remote add origin https://github.com/openvinotoolkit/openvino
git -C ovsrc fetch -q --depth 1 --filter=blob:none origin tag 2026.5.0
git -C ovsrc rev-parse "2026.5.0^{commit}"    # must print f36b4c17f38cabca6d928606a1a0c996698fa5eb
git -C ovsrc -c advice.detachedHead=false checkout -q 2026.5.0 -- src/inference/dev_api src/core/dev_api \
    src/common/util/include src/common/itt/include src/common/conditional_compilation/include \
    src/common/transformations/include

# 3. arm64 Vulkan loader to link the cross build against (Debian trixie libvulkan1 1.4.309.0-1, pinned snapshot)
curl -fsSL -o libvulkan1_arm64.deb https://snapshot.debian.org/archive/debian/20250318T204703Z/pool/main/v/vulkan-loader/libvulkan1_1.4.309.0-1_arm64.deb
echo "f5f576d8b9e5703702a9f3254c8c5d130bef17da9db4aecd46ba86cec7a08930  libvulkan1_arm64.deb" | sha256sum -c
dpkg-deb -x libvulkan1_arm64.deb vk-arm64

# 4. Source and build
git clone https://github.com/pawanpaudel93/openvino-vulkan-plugin && cd openvino-vulkan-plugin
OPENVINO_DIR=$W/ov-x86 OV_DEV_API_DIR=$W/ovsrc ./build-x86.sh build-x86
OPENVINO_DIR=$W/ov-arm64 OV_DEV_API_DIR=$W/ovsrc \
    VULKAN_ARM64_LIB=$W/vk-arm64/usr/lib/aarch64-linux-gnu/libvulkan.so.1 ./build-arm64.sh build-arm64
```

Outputs: `build-x86/libopenvino_vulkan_plugin.so` and `build-arm64/libopenvino_vulkan_plugin.stripped.so`.

The build is reproducible. It maps every absolute source, build and OpenVINO path to a relative name
(`-ffile-prefix-map`), so the `.so` holds no absolute paths and builds from different directories match. To check:

- `strings <plugin .so> | grep -E '^/[^/]+/'` prints nothing (a path with at least two parts; the plugin's own
  `/scale` and `/zero_point` strings are not paths);
- two builds in different directories give the same `sha256sum`.

## Install

OpenVINO reads `plugins.xml` from the directory of the `libopenvino.so` it loaded. Put the plugin there and add one
line inside `<plugins>`:

```xml
    <plugin name="VULKAN" location="libopenvino_vulkan_plugin.so"/>
```

`./stage.sh <openvino lib dir> <plugin .so>` does both, creating `plugins.xml` if it is missing.

If that directory must not be modified, give `location` an absolute path to the plugin in a `plugins.xml` next to a
copied or symlinked OpenVINO lib directory. A program can also call
`ov::Core::register_plugin("<path>/libopenvino_vulkan_plugin.so", "VULKAN")` directly, as `model_test` does.

Ship `LICENSE` and `NOTICE` with the plugin.

## Usage

```cpp
ov::genai::LLMPipeline pipe(model_dir, "VULKAN");  // or add {{"VULKAN_N_CTX", "2048"}} as properties
```

| Setting | Effect |
|---|---|
| Property `VULKAN_N_CTX` | KV-cache length in tokens (default 4096, range 16 to 65536). Unknown properties are accepted and ignored, with one stderr note per key. |
| Environment `OV_VULKAN_VERBOSE=1` | Per-`infer()` timing on stderr: the host-side split per token (step write, submit, fence wait, logits readback) and the submit count. A batched prefill adds its chunk count and the same split per chunk. |
| Environment `OV_VULKAN_DUMP_PROGRAM=1` | Profiling aid (every model): at `compile_model`, every dispatch of both decode programs (`decode_split`, `decode`) and of the prompt chunk program (`prefill_chunk`) on stderr as `[VULKAN] dump` JSON lines (kernel, grid, Params, binding buffer/offset/range, barrier), after `[VULKAN] dumphead` and one `[VULKAN] dumpbuf` line per buffer. Nothing else changes. |
| Environment `OV_VULKAN_CHUNK=0` | Debug: no batched prefill / chunk program is built (any model), so every prompt token runs as one decode step. For A/B comparisons. |
| Environment `OV_VULKAN_LOOKAHEAD=N` | The greedy look-ahead's batch size, `0` to `4` (default `1`; `0` turns it off; other values are refused). With it on, every decode step also takes the argmax of its logits on the GPU and, right after a one-token step at position p, submits N steps for positions p + 1 .. p + N, each embedding the previous step's argmax straight from the GPU, so they run while GenAI samples. When GenAI's next request is the argmax token at p + 1, the whole batch is waited for at once (one readback for N steps), the next batch is submitted, and the next N requests are served from the host copy while each one is the previous step's argmax; anything else waits out every guess and throws them all away. Batches, rather than one guess at a time, because kwvk answers a readback only after all work submitted so far. Two misses in a row pause it until the next prompt or state reset. Never past `VULKAN_N_CTX`. Not built for hybrid or Inkling models (recurrent states). The compiled model's read-only `VULKAN_LOOKAHEAD` property gives its state and hit/miss/drop counts; the plugin logs the counts once per prompt. |
| Environment `OV_VULKAN_MIN_CHUNK=<n>` | Debug (any model): a prompt chunk runs while at least `n` tokens (n >= 1) remain, from any position, instead of the rule below (`kMinBatchedInk` for Inkling-2; `kMinBatched` / `kMinBatchedPosInt4` / `kMinBatchedBig` otherwise). For tuning sweeps; `n = 1` reads every prompt in chunks. |

`compile_model` always logs one line: matched ops, hyperparameters, weight / KV / other buffer sizes, the number of
dispatches and barriers in each recorded program, and the compile time.

## How it works

**Decode step.** One command buffer per program, recorded at `compile_model`:

- embedding gather, RMSNorm, int8 matvec and int4 group matvec (both with a fused residual add);
- for asymmetric weights, the same kernels built with `-DZP` (`*_zp`: they subtract the zero point from each value
  before the scale), picked per linear at `compile_model`; symmetric models use exactly the kernels and dispatches they
  used before;
- for Muse Glimmer, the same kernels built with `-DOFF` (`*_off`: each group's offset, in weight units, is uploaded
  next to its scale), `-DADD` (a branch's output norm with the residual add fused) and `-DWINDOW` (`*_win`: keys
  limited to the window);
- fused gate/up/SwiGLU (int8, int4 or mixed);
- fused q/k-norm + RoPE + KV-cache store (f16 KV cache);
- decode attention with f32 accumulation, in two forms:
  - **single pass**, below position 256: one workgroup per query head walks every cached key;
  - **split**, from position 256 on: many workgroups each take tiles of cached keys for the query heads of one KV head
    (GQA heads share one read of K and V) and write a partial online-softmax result, then one workgroup per query
    head merges the partials. The split count is fixed when the step is recorded (about 256 workgroups for the
    model, at most one per 32-key tile of `n_ctx` for head_dim 128); splits with no keys yet exit at once.

The step is recorded in both attention forms, each with and without the final norm + lm_head (four programs; a prompt
token whose logits are not needed skips the lm_head).

**Batched prefill.** A separate program, also recorded once, runs a chunk of up to 256 prompt tokens in one submit:
embedding gather, RMSNorm, a tiled int8 / int4-group matmul (64 rows x 64 tokens per workgroup, fused residual add or
SwiGLU), q/k-norm + RoPE + KV-cache store, and causal chunk attention (one query head and a block of
`2048 / head_dim` tokens per workgroup, online softmax over the cache and the chunk's own earlier tokens). After a
chunk, the final norm + lm_head run for each row whose logits are returned, one submit per row.

**When each path runs.** An `infer()` uses chunks only where they beat one decode step per token:

| Constant | Value | Rule |
|---|---|---|
| `kChunk` (`src/engine.cpp`) | 256 | Most tokens per chunk. |
| `kMinBatched` (`src/engine.hpp`) | 240 | A chunk runs only while at least this many tokens remain. |
| `kMinBatchedPosInt4` (`src/engine.hpp`) | 1,024 | With int4 weights, chunks start only at this position. |
| `kBigModelWeightBytes` (`src/engine.hpp`) | 1 GiB | From this much weight data (Qwen3-4B int4 and larger), the two rows above do not apply: a decode step reads every weight, so chunks win early. |
| `kMinBatchedBig` (`src/engine.hpp`) | 64 | Models from `kBigModelWeightBytes`: a chunk runs from any position while at least this many tokens remain. |
| `kChunkInk` (`src/engine.hpp`) | 512 | Inkling-2: most tokens per chunk. |
| `kMinBatchedInk` (`src/engine.hpp`) | 64 | Inkling-2: a chunk runs only while at least this many tokens remain (any position; `OV_VULKAN_MIN_CHUNK` overrides it). |
| `kSplitFrom` (`src/engine.cpp`) | 256 | Decode steps from this position on use the split attention. |

Everything else (a short prompt, the remainder after the chunks, int4 positions below 1,024 on models under
`kBigModelWeightBytes`, every decode step) runs one decode step per token. `kChunk`, `kMinBatched` and
`kMinBatchedPosInt4` were chosen by browser measurement on Qwen3-0.6B (see [Performance](#performance));
`kBigModelWeightBytes` and `kMinBatchedBig` are starting points still to be measured on the larger models.

**Chunked prompt reading (Inkling-2).** The same 48 layer visits for a chunk of up to 512 prompt tokens, recorded once,
one submit per chunk (partial chunks run the same program with fewer tokens). The per-token kernels run their `-DPF`
variants (the same math per token as the decode step), the wide linears (q, k, v, o, output gate) `pf_mm_zpr` (128 rows
x 64 tokens, weights in registers), the small ones split-K (`pf_mmk` / `pf_mm_f32` + `pf_mmk_sum`: sink, dynamic-conv
weights, relative bias, message down-projections, router), attention `pf_attn_ink` over the full-length KV cache
(sliding layers too: no ring), and the experts as one routing plan per visit built on the GPU (`router_pf` -> `pf_route`
-> `pf_moe` gate / up / down -> `pf_moe_combine`). Messages are computed per visit from a snapshot of the previous
pass's block states. A chunk's cost follows the expert tiles its tokens make live more than its token count, so chunks
start from 64 remaining tokens. After a chunk, `final_input` for the returned row (`blockres_pf` in row mode) and the
decode step's final norm, lm_head and softcap run in one submit per row.

**WebGPU limits.** The kernels avoid subgroup operations and keep to WebGPU's default limits: at most 256 invocations
per workgroup, at most 13,312 bytes of shared memory (split attention; prefill attention uses 10,240 and the prefill
matmul 8,192), at most 7 storage buffers per kernel, weight slabs of at most 128 MiB (the embedding is split into
row parts; the weight scales, norm weights and one layer's K or V cache may use one binding up to the device's
`maxStorageBufferRange`, at most 2 GiB, which on a device with WebGPU's default limits is 128 MiB), and no NaN/Inf literals.

## Performance

Measured in a browser (Brave on an Apple Silicon Mac, through unkernel's kwvk Vulkan-to-WebGPU layer), Qwen3-0.6B,
`VULKAN_N_CTX=4096`. Prompt time is the plugin's own prefill time from `OV_VULKAN_VERBOSE`; each cell is the median of
3 runs per build. Answers were identical on both builds in every run.

| Prompt tokens | int8 v0.1.0 | int8 v0.2.0 | int4 v0.1.0 | int4 v0.2.0 |
|---:|---:|---:|---:|---:|
| 24 | 89 ms | 95 ms | 89 ms | 73 ms |
| 100 | 285 ms | 290 ms | 267 ms | 262 ms |
| 200 | 585 ms | 588 ms | 544 ms | 536 ms |
| 281 | 861 ms | 763 ms | 789 ms | 781 ms |
| 600 | 2.17 s | 1.72 s | | |
| 1,118 | 4.90 s | 3.35 s | 4.63 s | 4.02 s |
| 2,000 | 11.7 s | 6.2 s | 11.2 s | 7.0 s |
| 2,858 | 20.7 s | 9.3 s | 20.0 s | 10.0 s |

| Decode, 128-token answer | int8 v0.1.0 | int8 v0.2.0 | int4 v0.1.0 | int4 v0.2.0 |
|---|---:|---:|---:|---:|
| after a 31-token prompt | 7.8 ms/token | 7.5 ms/token | 7.8 ms/token | 7.8 ms/token |
| after a 600-token prompt | 10.4 ms/token | 8.6 ms/token | 9.3 ms/token | 8.4 ms/token |

Every measured size from 21 to 2,858 tokens is within v0.1.0's time + max(5%, 30 ms); the largest gap is +7 ms on a
21-token prompt.

What set the constants:

- **Chunk size.** Time for the 2,858-token prompt with chunks of 64 / 128 / 256 tokens: 14.6 / 9.5 / 8.6-8.9 s. Small
  chunks launch too few matmul and attention workgroups to fill the GPU.
- **When to chunk.** A chunk's matmuls cost about as much per 64-token tile as 64 decode steps (about 3.0 ms per token
  for int8 and 2.5 ms for int4 at short context). A chunk therefore wins only when it is nearly full (from about 225
  tokens for int8) or deep in the cache, where a decode step's attention costs more. int4 decode steps read half the
  weight bytes while int4 chunks are not cheaper, so int4 chunks wait until position 1,024.
- **When to split attention.** The split's second dispatch and barrier per layer cost more than they save while the
  cache is short, and much less than they save deep in it: at position ~2,860 decode takes about 16.2 ms/token
  single-pass and 11.1 ms/token split.

Host work per token is small (measured on an x86_64 VM): about 0.1 to 0.6 µs to write the step data, 6 to 12 µs to
submit and 30 to 60 µs to read the logits; the rest is the fence wait.

lavapipe (Mesa's software rasterizer on the CPU) is used for correctness testing only. Its timings don't predict GPU
speed: there the split attention is *slower* at long context (decode at position ~2,870: 354 → 581 ms/token), because
barriers are costly on a CPU.

## Limits

- **Graph structure.** Graphs that don't match [Supported models](#supported-models) fail at `compile_model` with
  `VULKAN: cannot lower this model: ...`. Besides the weights, the lowering checks the wiring the fused kernels assume.
  It rejects ops outside the supported set, a constant added to or multiplied into a linear output (biases, scalings),
  anything between the residual adds, scaled embeddings or logits, and RoPE that is not NeoX `rotate_half` over
  `cat(freqs, freqs)` of `positions x inv_freq` with unscaled cos/sin (YaRN attention factors, linear position
  scaling, interleaved rotation). `query_model` reports either all nodes or none.
- **Shapes.** `head_dim` must be even, at most 256, and `256 % (head_dim / 2) == 0` (e.g. 64, 128, 256). `n_head` must
  be a multiple of `n_kv`. `hidden` and `ffn` must be multiples of 16. int8 row lengths must be multiples of 16; int4
  group sizes multiples of 32.
- **Zero points.** Only in the two forms NNCF writes: u8 weights with a u8 zero point per row, and u4 weights with a
  u4 zero point per group, each zero point of the scale's shape and subtracted before the scale. Signed weights with
  a zero point, unsigned weights without one, zero points of another type or shape (e.g. one per tensor), and an int4
  embedding / lm_head are refused at `compile_model`.
- **Batched prefill** needs `head_dim % 8 == 0` (true for 64, 128 and 256); other models prefill one token per submit.
- **Memory.** The KV cache is f16 and allocated up front: `2 * layers * n_ctx * n_kv * head_dim * 2` bytes (448 MiB
  for Qwen3-0.6B at 4096). On top come the split attention's partial results (260 KiB for Qwen3-0.6B at 4096) and the
  batched prefill's chunk activation buffers,
  `4 * T * (2 * hidden + 2 * n_head * head_dim + 2 * n_kv * head_dim + ffn) + 4 * hidden` bytes (11.0 MiB for
  Qwen3-0.6B at T = 256; T halves until each buffer fits one 128 MiB binding). One layer's K or V cache and the weight scales must each fit
  one binding (the device's `maxStorageBufferRange`, at least 128 MiB and at most 2 GiB), and weights + KV cache + these buffers must fit the device's largest memory heap. Hybrid models allocate KV caches only for their
  attention layers, plus f32 recurrent states per DeltaNet layer: `4 * (conv_channels * conv_k + nv * 128 * 128)`
  bytes (19.7 MiB for Qwen3.5-0.8B), one buffer per DeltaNet layer. Both are checked
  at `compile_model` before any weight is uploaded.
- **Host memory at `compile_model`.** Nothing model-sized is copied on the host: weights and scales are streamed to
  the device from the IR's memory-mapped constants through one 32 MiB staging buffer (scales widened from f16 to f32
  on the way, split weights such as Qwen3.5's query/gate rows copied run by run), so the anonymous memory
  `compile_model` adds does not grow with the model (measured: +23 MiB for Qwen3-0.6B, +12 MiB for Qwen3.5-27B up to
  the size checks). Zero points are streamed the same way, unpacked to one byte per scale into their own device
  buffer (a quarter of the f32 scales' size; models without zero points have none).
- **Inputs.** `input_ids` [1, n]; `position_ids` must be consecutive; `attention_mask` must be all ones; `beam_idx`
  must be all zeros. Starting `position_ids` below the cached length rewinds the cache; starting above it is an error.
  Hybrid (Qwen3.5) graphs exported by optimum-intel don't read `position_ids` (their RoPE positions are the cached
  length + 0..n-1, computed in the graph), so neither does the plugin: every infer continues at the end of the cache,
  as on CPU. A hybrid graph whose RoPE positions do come from `position_ids` is accepted only with `position_ids` that
  continue the cache exactly (no rewind: the recurrent states can't be rewound); any other source of positions is
  refused at `compile_model`.
- **Logits.** `[1, 1, vocab]` when the model's logits are sliced to the last position (as GenAI does), else
  `[1, n, vocab]` with every row computed (one extra submit per prompt token).
- **KV-cache state.** `reset()` works. `get_state()` returns a **zero-filled** tensor of the variable's shape and cached
  length, not the cache contents (the cache lives on the GPU in f16). `set_state()` accepts only a shorter tensor of
  that shape, which trims the cache; every variable must be trimmed to the same length before the next `infer()`. This
  is how OpenVINO GenAI trims the cache in chat mode (`utils::trim_kv_cache`). Anything else fails with a clear error.
- **Recurrent state (hybrid models).** The conv and DeltaNet states are real: `get_state()` returns their contents,
  `set_state()` accepts any f32 tensor of the declared shape and uploads it at the next `infer()`, and `reset()` zeroes
  them. A KV trim on a hybrid model must come with `set_state()` on every recurrent state, since a recurrent state can't be
  shortened; otherwise the next `infer()` fails. What is enforced is only that, at the `infer()` after a trim, every
  recurrent state was given to `set_state()` since the previous `infer()` or `reset()`: the plugin can't tell whether those tensors are a snapshot taken at the trimmed
  length. Restoring states taken at another length gives wrong results without an error; that is the caller's
  responsibility, as with the CPU plugin. GenAI 2026.4 (where this was measured) doesn't trim
  hybrid models: between chat turns it resets every state and prefills the whole history again (measured: turns of
  26, 50 and 75 tokens each start at position 0).
- **Prefill on hybrid models.** In a batched prefill chunk the conv and the recurrence step through the chunk's tokens
  inside one dispatch each (the matmuls are batched as for dense models).
- **Requests.** One infer request per compiled model holds the KV cache. Another request may take it over only by
  starting at position 0.
- **Inkling-2-Mini.** Its conv states follow the hybrid rules above (real get/set, `reset()` zeroes them, a KV trim
  must set them all), and its log scaling reads `position_ids`, so they must continue the cache exactly. Every slot
  keeps a full `n_ctx` KV cache (48 slots: 768 MiB at 4096), including the 40 sliding-window slots that read only the
  last 1024 positions.
- **Muse Glimmer 1.5.** The sliding window must be at least 256 positions, and every layer keeps a full `n_ctx` KV
  cache. The real model needs about 14.0 GiB of device memory at `n_ctx` 4096 (weights 13.0 GiB, scales and offsets
  415 MiB each as f32, KV cache 208 MiB) and a 415 MiB storage buffer binding. GenAI 2026.5.0 does not recognise this export's lm_head (an `Add` follows its
  `MatMul`), so it does not slice the logits to the last position: each prompt token then costs one lm_head submit and
  0.8 MB of host memory. An IR with a `Slice` of the last position in front of the lm_head is accepted.
- **Not supported:** `import_model` / `export_model` and remote contexts.

## Testing

### Running the tests

On the x86 build (lavapipe is enough; `LD_LIBRARY_PATH` must reach OpenVINO's bundled TBB, and its lib directory,
where `libopenvino_genai.so` finds `libopenvino_gguf_frontend.so`):

```sh
export LD_LIBRARY_PATH=$W/ov-x86/runtime/lib/intel64:$W/ov-x86/runtime/3rdparty/tbb/lib
P=$PWD/build-x86/libopenvino_vulkan_plugin.so
build-x86/kernel_test                                       # KERNELS PASS
# model_test <model dir> <plugin .so> [n_steps=64] [prompt index, -1 = all, or long] [kvf32: CPU reference with f32 KV]
build-x86/model_test <model dir> $P 64                      # MODEL TEST PASS
build-x86/model_test <model dir> $P 64 -1 kvf32             # the same against a CPU with an f32 KV cache
# a ~2,870-token prompt (batched prefill, long-context attention), logits sliced to the last position as GenAI does;
# OV_VULKAN_VERBOSE=1 adds the plugin's timing lines
OV_VULKAN_VERBOSE=1 build-x86/model_test <model dir> $P 16 long kvf32
# prompts whose last token runs in a chunk (a chunk's logits; the larger models' rule, chunks from position 0):
# every built-in prompt as one chunk, and the long prompt ending in a 51-token chunk
OV_VULKAN_MIN_CHUNK=8 build-x86/model_test <model dir> $P 64 -1 kvf32
OV_VULKAN_MIN_CHUNK=32 build-x86/model_test <model dir> $P 16 long kvf32
build-x86/lower_test <model dir> $P                         # LOWER TEST PASS
# Inkling (random-weight tiny model: generate through EOS). Its router has near-ties (top-2 rank gaps down to 3e-5)
# that rounding flips, so greedy runs part where a tie flips; "forced" feeds VULKAN the CPU's tokens and reports
# each step's top-1, with both devices' margins where they differ. The plan alone needs no GPU.
build-x86/model_test <tiny inkling dir> $P 64 -1 kvf32 noeos
build-x86/model_test <tiny inkling dir> $P 64 -1 kvf32 noeos forced
build-x86/lower_test --plan <inkling dir>                   # PLAN TEST PASS
# Muse Glimmer (random-weight tiny model with a 300-position window; "long" passes it)
build-x86/model_test <tiny muse dir> $P 40 -1 kvf32 noeos
build-x86/model_test <tiny muse dir> $P 16 long kvf32 noeos
build-x86/lower_test --plan <muse dir>                      # PLAN TEST PASS
./stage.sh $W/ov-x86/runtime/lib/intel64 $P
build-x86/genai_test <model dir> CPU VULKAN                 # failures: 0
python3 test/chatcheck.py <model dir> $P out.json           # needs openvino and transformers
```

### What they check

1. **Kernel unit tests** (`kernel_test`): every kernel against a double-precision CPU reference on random tensors.
   This covers the 2D dispatch grid, row-part embedding, the f16 KV store, single-pass attention over 1 to 701
   positions, split attention over 1 to 4096 positions (tile and split edges, one split, uneven splits, 1 to 8 query
   heads per KV head, `n_ctx` not a multiple of the tile), int4 g32/g64/g128 plus mixed int8/int4 gate/up, and
   head_dim 64, 128 and 256. The prefill kernels are checked the same way with full, partial and single-token chunks,
   chunks starting at 0, mid-cache and near position 4096, and int8 / int4 / SwiGLU matmuls. Every zero-point kernel
   (decode matvec int8 / int4, the lm_head's row parts, gate/up in every mix of u8, u4, i8 and i4, embedding, prefill
   matmul and embedding) is checked against the same reference with odd row counts and zero points of 0, the maximum
   (255 / 15), the middle and random values. The Inkling-2 kernels (f32 matvec, query
   prep, static and dynamic short convs, key clip / value norm / KV store, router, logits softcap, block attention
   residual, message gates) are checked against references written from the Hugging Face `inkling2_loop` code, with
   the clip thresholds hit and not hit, positions around the log-scaling floor, a ring KV slot, and router exact ties
   (to the lower expert index) and near ties (any pick within 8 f32 ulps of the exact ranks is accepted, since the
   last bit of each implementation's sigmoid decides those). The Muse Glimmer variants run at the real model's shapes,
   with chunks and decode steps before, on and after the window's edge.
2. **OpenVINO runtime, CPU vs VULKAN** (`model_test`): four chat-templated prompts give the same token ids on CPU
   (`INFERENCE_PRECISION_HINT=f32`, `DYNAMIC_QUANTIZATION_GROUP_SIZE=0`) and VULKAN, then 64 greedy steps. The long
   mode runs a ~2,870-token prompt and compares 16 greedy steps.

   | Model | Step-1 top-5 ids | Step-1 max abs logit diff | Greedy common prefix (CPU default KV) | Same with CPU `KV_CACHE_PRECISION=f32` |
   |---|---|---|---|---|
   | int8 | identical on all 4 prompts | 0.019, 0.015, 0.018, 0.018 | 46, 19, 63, 37 of 64 | 64 of 64 on all 4 (identical) |
   | int4 | identical on all 4 prompts | 0.019, 0.020, 0.017, 0.018 | 1, 49, 38, 46 of 64 | 64 of 64 on all 4 (identical) |

   The split points in the fourth column are not plugin errors, and they vary with the CPU that runs the reference
   (these are from an AMD EPYC host; another x86_64 host gave 34 and 17 for the first two int8 prompts, with identical
   VULKAN output). With the f32 hint alone, the CPU plugin still uses a **u8-compressed KV cache** (`KV_CACHE_PRECISION`
   reports `u8`), and that compression alone changes its own near-tie choices. Example, int4 prompt 1, step 2 after
   prefill + `<think>`:

   | Device | Top-2 logits at step 2 |
   |---|---|
   | CPU, u8 KV | `\n\n` 28.81, `\n` 26.21 |
   | CPU, f32 KV | `\n` 33.10, `\n\n` 16.59 |
   | VULKAN | `\n` 33.10, `\n\n` 16.59 |

   With an f32 KV cache on the CPU, greedy output is identical for all 64 steps on both models, and for all 16 steps of
   the long prompt. `test/chatcheck.py` repeats this for one prompt across several CPU configs and prints the first
   divergence with its logit margins.
3. **OpenVINO GenAI** (`genai_test`): `LLMPipeline(model, "VULKAN")` on the same prompts, reusing one pipeline (the
   state reset works), plus multi-turn chat through both `start_chat()` and `ChatHistory`. A 3-turn `ChatHistory` chat
   with `enable_thinking=false` exercises GenAI's KV trim (Qwen3's template drops the empty think block of earlier
   turns), and each turn's text is compared with CPU. The CPU pipeline runs at full precision (f32 inference, no
   dynamic quantization, f32 KV cache) on the stateful SDPA graph (`ATTENTION_BACKEND=SDPA`, the graph VULKAN runs;
   GenAI's CPU default is paged attention): with CPU defaults, near-ties flip on the CPU side alone.
4. **Lowering checks** (`lower_test`): the unmodified models are fully supported. Edited copies (a q_proj bias, a RoPE
   attention factor, scaled positions, rotate_half without its negation, embedding / residual / logit scaling) are
   rejected with `cannot lower`; on asymmetric models also a zero point dropped from, or added instead of subtracted
   in, a weight's decompression. Muse Glimmer has its own edited copies (an offset term dropped, scaled or fed from
   another layer, the lm_head sliced without its offset term, norms, window, masks, softcap, caches exchanged).

## Provenance

All source files in this repository (C++ in `src/` and `test/`, GLSL in `shaders/`, Python in `test/`, CMake and
shell scripts) were written for this project. No code was copied or adapted from ggml/llama.cpp (including its Vulkan
shaders) or from OpenVINO's template plugin.

This was checked by comparing every non-trivial line (30 characters or more, whitespace-normalized) against:

- `ggml/src/ggml-vulkan/vulkan-shaders` (llama.cpp commit 5b1ba66b59ef0e53d614ef525e6c1541855d3ca2): 0 identical lines
  in the shaders. Against the ggml-vulkan C++, only two generic `} catch (const std::exception& e) {` lines.
- `src/plugins/template` of openvinotoolkit/openvino at tag 2026.4.1 (checked when the plugin was written): no shared implementation lines. The only
  identical lines are `#include` directives, `catch` clauses, and the override declarations that OpenVINO's public
  plugin developer API (`ov::IPlugin`, `ov::ICompiledModel`, `ov::ISyncInferRequest`, `ov::IVariableState`)
  prescribes.

The plugin is built against, and links to, OpenVINO (Apache-2.0, https://github.com/openvinotoolkit/openvino). It
includes OpenVINO's public and developer-API headers and uses its `OV_DEFINE_PLUGIN_CREATE_FUNCTION` macro. It loads
the system Vulkan loader (`libvulkan.so.1`). Neither is redistributed here.

## License

Apache-2.0, see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
