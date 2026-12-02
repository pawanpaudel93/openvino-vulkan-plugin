# openvino-vulkan-plugin

An OpenVINO device plugin, device name `VULKAN`, that runs decoder LLMs on any Vulkan 1.2 GPU with its own GLSL
compute kernels. At `compile_model` it lowers the OpenVINO graph to a small set of fused ops. It then records the whole
decode step (all layers, every dispatch and barrier) **once** into one command buffer. Each token costs one
`vkQueueSubmit` and one fence wait, with the token id and position passed in a small host-visible uniform buffer. Host
work per token stays constant instead of growing with the number of ops, which matters most where the CPU is slow or
emulated, for example in a browser through a Vulkan-to-WebGPU layer. A longer prompt is not fed through that step token
by token: a second program, also recorded once, runs it in chunks of up to 256 tokens (one submit per chunk), so each
weight is read once per 64-token tile of a chunk instead of once per prompt token.

It works with OpenVINO GenAI unchanged: `ov::genai::LLMPipeline(model_dir, "VULKAN")`.

## Scope

- Dense **Qwen3-family** decoder graphs as exported by optimum-intel (stateful, `ScaledDotProductAttention` +
  `ReadValue`/`Assign` KV variables, SwiGLU MLP, per-head q/k RMSNorm, NeoX RoPE).
- Weights, per linear layer:
  - **int8** symmetric per output row (`--weight-format int8 --sym`), and/or
  - **int4** symmetric per group (`--weight-format int4 --sym --group-size N`), with a group size that is a multiple
    of 32 (unit-tested with 32, 64 and 128). int4 weights stay packed two per byte on the GPU.
  The embedding / lm_head (tied or separate) must be int8 per-row.
- Batch 1, greedy or sampled decoding done by the caller (GenAI); no beam search.

Kernels: embedding gather, RMSNorm, int8 matvec, int4 group matvec (both with a fused residual add), fused
gate/up/SwiGLU (int8, int4 or mixed), fused q/k-norm + RoPE + KV-cache store, and decode attention (f32 accumulation, f16
KV cache) in two forms. Below position 256 (`kSplitFrom` in `src/engine.cpp`) one workgroup per query head walks
every cached key in a single pass. From position 256 on the attention is split over the keys, in two passes: many workgroups each take tiles of cached keys
for the query heads of one KV head (GQA heads share one read of K and V) and write a partial online-softmax result,
then one workgroup per query head merges the partials. The split count is fixed when the step is recorded (about 256
workgroups for the model, at most one per 32-key tile of `n_ctx` for head_dim 128); splits with no keys yet exit at
once. Batched prefill has its own kernels for a chunk of T ≤ 256 tokens: embedding gather, RMSNorm, a tiled int8 /
int4-group matmul (64 rows x 64 tokens per workgroup; fused residual add or SwiGLU), q/k-norm + RoPE + KV-cache store,
and causal chunk attention (one query head and a block of `2048 / head_dim` tokens per workgroup, online softmax over
the cache and the chunk's own earlier tokens). The kernels avoid subgroup operations and keep to WebGPU's default
limits: at most 256 invocations per workgroup, at most 13,312 bytes of shared memory (the split attention; prefill
attention uses 10,240 and the prefill matmul 8,192; the device check requires 13,312), at most 7 storage buffers per
kernel, storage bindings ≤ 128 MiB (the embedding is split into row parts), and no NaN/Inf literals.

## Limits (from the code)

- Graphs that don't match the structure above fail at `compile_model` with `VULKAN: cannot lower this model: ...`.
  Besides the weights, the lowering checks the wiring the fused kernels assume. It rejects ops outside the
  supported set, a constant added to or multiplied into a linear output (biases, scalings), anything between the
  residual adds, scaled embeddings or logits, and RoPE that is not NeoX `rotate_half` over `cat(freqs, freqs)` of
  `positions x inv_freq` with unscaled cos/sin (YaRN attention factors, linear position scaling, interleaved
  rotation). `query_model` reports either all nodes or none.
- `head_dim` must be even, ≤ 256, and `256 % (head_dim / 2) == 0` (e.g. 64, 128, 256). `n_head` must be a multiple of
  `n_kv`. `hidden` and `ffn` must be multiples of 16. int8 row lengths must be multiples of 16; int4 group sizes
  multiples of 32. No zero points (asymmetric weights).
- Batched prefill needs `head_dim % 8 == 0` (true for 64, 128 and 256); other models prefill one token per submit.
- Context: property `VULKAN_N_CTX` (default 4096, range 16 to 65536). The KV cache is f16, allocated up front:
  `2 * layers * n_ctx * n_kv * head_dim * 2` bytes (448 MiB for Qwen3-0.6B at 4096). On top come the split
  attention's partial results (260 KiB for Qwen3-0.6B at 4096) and the batched prefill's chunk activation buffers,
  `4 * T * (2 * hidden + 2 * n_head * head_dim + 2 * n_kv * head_dim + ffn) + 4 * hidden` bytes (11.0 MiB for
  Qwen3-0.6B at T = 256; T halves until each buffer fits one 128 MiB binding). One layer's K or V cache must fit one
  128 MiB binding, and weights + KV cache + these buffers must fit the device's largest memory heap. Both are checked
  at `compile_model` before any weight is uploaded.
- Inputs: `input_ids` [1, n]; `position_ids` must be consecutive; `attention_mask` must be all ones; `beam_idx` must
  be all zeros. Starting `position_ids` below the cached length rewinds the cache. Starting above it is an error.
- Prefill: an `infer()` runs its tokens in chunks of up to 256 tokens, one submit each, while at least 240 tokens
  remain (with int4 weights, only from position 1,024 on); each chunk is followed by the final norm + lm_head as one more submit per row whose logits are returned (only
  the last row when the logits are sliced to the last position, as GenAI does; every row otherwise, which costs one
  submit per prompt token). Everything else (a short prompt, the remainder after the chunks, int4 positions below
  1,024, every decode step) runs the decode step once per token, which is faster there. The numbers are fixed
  (`kChunk` and `kSplitFrom` in `src/engine.cpp`, `kMinBatched` and `kMinBatchedPosInt4` in `src/plugin.cpp`) and
  were chosen by measurement (see "Measured performance").
- Logits: `[1, 1, vocab]` when the model's logits are sliced to the last position (as GenAI does), else
  `[1, n, vocab]` with every row computed.
- KV-cache state: `reset()` works. `get_state()` returns a **zero-filled** tensor of the variable's shape and cached
  length, not the cache contents (the cache lives on the GPU in f16). `set_state()` accepts only a shorter tensor of
  that shape, which trims the cache. Every variable must be trimmed to the same length before the next `infer()`.
  This is how OpenVINO GenAI trims the cache in chat mode (`utils::trim_kv_cache`). Anything else fails with a clear
  error. `import_model` / `export_model` and remote contexts are not supported.
- One infer request per compiled model holds the KV cache. Another request may take it over only by starting at
  position 0.

## Tested models

| Model (Hugging Face repo @ commit) | Weights |
|---|---|
| `mlboydaisuke/Qwen3-0.6B-int8-sym-ov@83396b8a46063df2284efcda7c1f80a6d6caa5ee` | all linears int8 per-row |
| `pawanpaudel93/Qwen3-0.6B-int4-sym-g64-r08-ov@e2396a35175e330a5972688249e0f02a146970a6` | 139 linears int4 group 64, 58 int8 per-row (backup precision), int8 embedding |

## How it was verified

1. **Kernel unit tests** (`kernel_test`): every kernel against a double-precision CPU reference on random tensors.
   This includes the 2D dispatch grid, row-part embedding, the f16 KV store, single-pass attention over 1 to 701
   positions, split attention over 1 to 4096 positions
   (tile and split edges, one split, uneven splits, 1 to 8 query heads per KV head, `n_ctx` not a multiple of the
   tile), int4 g32/g64/g128 plus mixed int8/int4 gate/up, and head_dim 64, 128 and 256. The prefill kernels are
   checked the same way with full, partial and single-token chunks, chunks starting at 0, mid-cache and near position
   4096, and int8 / int4 / SwiGLU matmuls. Prints `KERNELS PASS`.
2. **OpenVINO runtime, CPU vs VULKAN** (`model_test`): four chat-templated prompts give the same token ids on CPU
   (`INFERENCE_PRECISION_HINT=f32`, `DYNAMIC_QUANTIZATION_GROUP_SIZE=0`) and VULKAN, then 64 greedy steps.

   | Model | Step-1 top-5 ids | Step-1 max abs logit diff | Greedy common prefix (CPU default KV) | Same with CPU `KV_CACHE_PRECISION=f32` |
   |---|---|---|---|---|
   | int8 | identical on all 4 prompts | 0.019, 0.015, 0.018, 0.018 | 46, 19, 63, 37 of 64 | 64 of 64 on all 4 (identical) |
   | int4 | identical on all 4 prompts | 0.019, 0.020, 0.017, 0.018 | 1, 49, 38, 46 of 64 | 64 of 64 on all 4 (identical) |

   The split points in the first column are not plugin errors. With the f32 hint alone, the CPU plugin still uses a
   **u8-compressed KV cache** (`KV_CACHE_PRECISION` reports `u8`), and that compression alone changes its own
   near-tie choices. Example, int4 prompt 1, step 2 after prefill + `<think>`:

   | Device | Top-2 logits at step 2 |
   |---|---|
   | CPU, u8 KV | `\n\n` 28.81, `\n` 26.21 |
   | CPU, f32 KV | `\n` 33.10, `\n\n` 16.59 |
   | VULKAN | `\n` 33.10, `\n\n` 16.59 |

   With an f32 KV cache on the CPU, greedy output is identical for all 64 steps on both models. `test/chatcheck.py`
   repeats this for one prompt across several CPU configs and prints the first divergence with its logit margins.
3. **OpenVINO GenAI** (`genai_test`): `LLMPipeline(model, "VULKAN")` on the same prompts, reusing one pipeline (the
   state reset works), plus multi-turn chat through both `start_chat()` and `ChatHistory`. A 3-turn `ChatHistory` chat
   with `enable_thinking=false` exercises GenAI's KV trim (Qwen3's template drops the empty think block of earlier
   turns), and each turn's text is compared with CPU. The CPU pipeline runs at full precision (f32 inference, no
   dynamic quantization, f32 KV cache): with CPU defaults, near-ties flip on the CPU side alone. Prints
   `failures: 0` on both models.
4. **Lowering checks** (`lower_test`): the unmodified models are fully supported. Edited copies (a q_proj bias, a RoPE
   attention factor, scaled positions, rotate_half without its negation, embedding / residual / logit scaling) are
   rejected with `cannot lower`. Prints `LOWER TEST PASS`.

## Measured performance

- **Browser, Apple Silicon Mac**, through unkernel's kwvk (a Vulkan-to-WebGPU layer):
  - Qwen3-0.6B int8: about **6.4 ms/token** decode (mean of 256 steps), 1 submit per token.
  - Qwen3-0.6B int4: about **118 tokens/s** over a whole answer (a single measurement).
  - Long context, int8, a 2,858-token prompt, `VULKAN_N_CTX=4096`, one run each with v0.1.0's single-pass attention
    vs the split attention: prompt 20.7 s → 14.3 s (7.25 → 5.00 ms/token, one token per submit), decode at positions
    2,858-2,861 about 16.2 → 11.1 ms/token, decode at position 3 about 10.0 → 8.7 ms/token; same answer.
  - Batched prefill (with the split attention), int8, same setup; prompt time for the 2,858-token prompt / time to
    first answer text for a 1,118-token prompt in the page's chat: one token per submit 14.3 s / 4.25 s; chunks of
    64 tokens 14.6 s / 5.45 s; 128 tokens 9.5 s / 3.43 s; **256 tokens 8.6-8.9 s / 3.24 s** (v0.1.0: 20.7 s / 5.05 s).
    Small chunks launch too few matmul and attention workgroups to fill the GPU, hence the chunk size of 256. Same
    answers in every run; decode is unchanged (about 10.5 ms/token near position 2,860).
  - A chunk's matmuls cost about as much per 64-token tile as 64 decode steps (about 3.0 ms/token int8, 2.5 int4 at
    short context), so a chunk only wins when it is nearly full (from about 225 tokens, int8) or deep in the cache,
    where a decode step's attention costs more. int4 decode steps are cheaper while int4 chunks are not, so int4
    chunks start at position 1,024. The split attention's second dispatch and barrier per layer cost more than they
    save while the cache is short, so decode steps below position 256 use the single-pass attention.
  - Sweep against v0.1.0 (3 runs per build, medians, Qwen3-0.6B, `VULKAN_N_CTX=4096`; prefill ms from
    `OV_VULKAN_VERBOSE`): every cell within v0.1.0 + max(5%, 30 ms), same answers. int8 prompts of 21-200 tokens
    0.95-1.10x v0.1.0's time (per-token path, as v0.1.0; the largest gap is +7 ms), 255 tokens 756 → 697 ms, 600
    2,168 → 1,717 ms, 1,118 4,901 → 3,353 ms, 2,000 11,685 → 6,203 ms, 2,858 20,685 → 9,299 ms. int4 24-281 tokens
    0.83-0.99x, 1,118 4,632 → 4,025 ms, 2,000 11,205 → 7,046 ms, 2,858 20,010 → 10,042 ms. Decode of a 128-token
    answer after a 600-token prompt: int8 10.4 → 8.6 ms/token, int4 9.3 → 8.4; after a 31-token prompt unchanged
    (7.5-7.8).
  - Split attention is *slower* on lavapipe (below) at long context (prompt 875 s → 1,165 s, decode at about position
    2,870 about 354 → 581 ms/token): its barriers are costly on a CPU, so lavapipe timings don't predict GPU speed.
- **lavapipe / llvmpipe** (Mesa's *software* rasterizer running on the CPU: not GPU speed, and it varies with host
  load), on 8 vCPUs of an x86_64 VM:
  - int8: 179 ms/token in one run; 317 ms/token in a later run on the same VM. int4: 299 ms/token in that later run.
  - Host work per token was about 0.1 to 0.6 µs to write the step data, 6 to 12 µs to submit and 30 to 60 µs to read
    the logits. All other time is the fence wait.

## Build (Ubuntu 24.04, x86_64 host)

Tested toolchain: Ubuntu 24.04, `g++` 13.3.0, `aarch64-linux-gnu-g++` 13.3.0, `glslc` from shaderc 2023.8
(glslang 14.0.0), cmake 3.28.3, ninja 1.11.1, libvulkan-dev 1.3.275, ocl-icd-libopencl1 2.3.2. Run from a work
directory `$W`:

```sh
sudo apt-get install -y build-essential cmake ninja-build git curl glslc libvulkan-dev mesa-vulkan-drivers \
    vulkan-tools g++-aarch64-linux-gnu ocl-icd-libopencl1   # libopenvino_genai.so needs libOpenCL.so.1 to link the tests
W=$PWD

# 1. OpenVINO GenAI 2026.4.1 release archives (x86_64 to build and test, arm64 to cross-build), checksum-verified
U=https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.4.1/linux
for A in openvino_genai_ubuntu24_2026.4.1.0_x86_64.tar.gz openvino_genai_ubuntu22_2026.4.1.0_arm64.tar.gz; do
    curl -fsSL -o $A $U/$A && curl -fsSL -o $A.sha256 $U/$A.sha256 && sha256sum -c $A.sha256
done
#   expected: b8ba7b6e5ae7899e63e5e3c7f9d022ad8a4207247521e46c507f6f3ef23ea2c5  ..._x86_64.tar.gz
#             78249e1fdd1706757150aa368e359f5f57a960b97445763b4e3235521059b8cd  ..._arm64.tar.gz
mkdir -p ov-x86 ov-arm64
tar -xzf openvino_genai_ubuntu24_2026.4.1.0_x86_64.tar.gz -C ov-x86 --strip-components=1
tar -xzf openvino_genai_ubuntu22_2026.4.1.0_arm64.tar.gz -C ov-arm64 --strip-components=1

# 2. Plugin developer-API headers from openvinotoolkit/openvino at tag 2026.4.1
#    (= commit e213a14725769a6a2bf86fc86650aa78a9c05d3e, the release's source)
git init -q ovsrc && git -C ovsrc remote add origin https://github.com/openvinotoolkit/openvino
git -C ovsrc fetch -q --depth 1 --filter=blob:none origin tag 2026.4.1
git -C ovsrc rev-parse "2026.4.1^{commit}"    # must print e213a14725769a6a2bf86fc86650aa78a9c05d3e
git -C ovsrc -c advice.detachedHead=false checkout -q 2026.4.1 -- src/inference/dev_api src/core/dev_api \
    src/common/util/include src/common/itt/include src/common/conditional_compilation/include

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

Outputs: `build-x86/libopenvino_vulkan_plugin.so` and `build-arm64/libopenvino_vulkan_plugin.stripped.so`. The build
maps every absolute source, build and OpenVINO path to a relative name (`-ffile-prefix-map`), so that the `.so` holds no
absolute paths and builds from different directories match. To check: `strings <plugin .so> | grep -E '^/[^/]+/'` should print
nothing (a path with at least two parts; the plugin's own `/scale` and `/zero_point` strings are not paths), and two builds in different directories should give the same `sha256sum`.

The arm64 plugin needs only `libopenvino.so.2641`, `libvulkan.so.1`, `libstdc++.so.6` (GCC 13 or newer),
`libm.so.6`, `libgcc_s.so.1` and `libc.so.6` (glibc 2.38 or newer, e.g. Debian 13).

## Install

OpenVINO reads `plugins.xml` from the directory of the `libopenvino.so` it loaded. Put the plugin there and add one
line inside `<plugins>`:

```xml
    <plugin name="VULKAN" location="libopenvino_vulkan_plugin.so"/>
```

`./stage.sh <openvino lib dir> <plugin .so>` does both, creating `plugins.xml` if it is missing. If that directory
must not be modified, give `location` an absolute path to the plugin in a `plugins.xml` next to a copied or symlinked
OpenVINO lib directory. A program can also call `ov::Core::register_plugin("<path>/libopenvino_vulkan_plugin.so",
"VULKAN")` directly, as `model_test` does.

## Use

```cpp
ov::genai::LLMPipeline pipe(model_dir, "VULKAN");            // or {{"VULKAN_N_CTX", "2048"}} as properties
```

- Property `VULKAN_N_CTX`: KV-cache length in tokens (default 4096). Unknown properties are accepted and ignored, with
  one stderr note per key.
- Environment `OV_VULKAN_VERBOSE=1`: per-`infer()` timing on stderr, with the host-side split per token (step write,
  submit, fence wait, logits readback) and the submit count; a batched prefill adds its chunk count and the same split
  per chunk.
- `compile_model` always logs one line: matched ops, hyperparameters, weight/KV/other buffer sizes, the number of
  dispatches and barriers in the recorded step, and the compile time.

## Tests

On the x86 build (lavapipe is enough; `LD_LIBRARY_PATH` must reach OpenVINO's bundled TBB):

```sh
export LD_LIBRARY_PATH=$W/ov-x86/runtime/3rdparty/tbb/lib
build-x86/kernel_test                                                  # KERNELS PASS
# model_test <model dir> <plugin .so> [n_steps=64] [prompt index, -1 = all, long] [kvf32 = CPU reference, f32 KV]
build-x86/model_test <model dir> $PWD/build-x86/libopenvino_vulkan_plugin.so 64          # MODEL TEST PASS
build-x86/model_test <model dir> $PWD/build-x86/libopenvino_vulkan_plugin.so 64 -1 kvf32 # CPU with f32 KV
# long prompt (~2,800 tokens: batched prefill and attention over long contexts), logits sliced to the last position as
# GenAI does; OV_VULKAN_VERBOSE=1 adds the plugin's timing lines (with the batched prefill's per-chunk split)
OV_VULKAN_VERBOSE=1 build-x86/model_test <model dir> $PWD/build-x86/libopenvino_vulkan_plugin.so 16 long kvf32
build-x86/lower_test <model dir> $PWD/build-x86/libopenvino_vulkan_plugin.so             # LOWER TEST PASS
./stage.sh $W/ov-x86/runtime/lib/intel64 build-x86/libopenvino_vulkan_plugin.so
build-x86/genai_test <model dir> CPU VULKAN                            # failures: 0
python3 test/chatcheck.py <model dir> build-x86/libopenvino_vulkan_plugin.so out.json  # needs openvino, transformers
```

## Provenance

All source files in this repository (C++ in `src/` and `test/`, GLSL in `shaders/`, Python in `test/`, CMake and
shell scripts) were written for this project. No code was copied or adapted from ggml/llama.cpp (including its Vulkan
shaders) or from OpenVINO's template plugin.

This was checked by comparing every non-trivial line (30 characters or more, whitespace-normalized) against:
- `ggml/src/ggml-vulkan/vulkan-shaders` (llama.cpp commit 5b1ba66b59ef0e53d614ef525e6c1541855d3ca2): 0 identical lines
  in the shaders. Against the ggml-vulkan C++, only two generic `} catch (const std::exception& e) {` lines.
- `src/plugins/template` of openvinotoolkit/openvino at tag 2026.4.1: no shared implementation lines. The only
  identical lines are `#include` directives, `catch` clauses, and the override declarations that OpenVINO's public
  plugin developer API (`ov::IPlugin`, `ov::ICompiledModel`, `ov::ISyncInferRequest`, `ov::IVariableState`)
  prescribes.

The plugin is built against, and links to, OpenVINO (Apache-2.0, https://github.com/openvinotoolkit/openvino). It
includes OpenVINO's public and developer-API headers and uses its `OV_DEFINE_PLUGIN_CREATE_FUNCTION` macro. It loads
the system Vulkan loader (`libvulkan.so.1`). Neither is redistributed here.

## License

Apache-2.0, see `LICENSE` and `NOTICE`.
