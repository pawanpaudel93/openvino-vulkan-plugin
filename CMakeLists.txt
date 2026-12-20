cmake_minimum_required(VERSION 3.16)
project(openvino_vulkan_plugin CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Inputs (cache variables; the environment variables of the same name are the defaults):
#   OPENVINO_DIR    the extracted OpenVINO GenAI release archive (holds runtime/cmake, runtime/include, runtime/lib)
#   OV_DEV_API_DIR  an openvinotoolkit/openvino checkout at the matching tag (holds src/inference/dev_api, ...)
set(OPENVINO_DIR "$ENV{OPENVINO_DIR}" CACHE PATH "extracted OpenVINO (GenAI) release archive")
set(OV_DEV_API_DIR "$ENV{OV_DEV_API_DIR}" CACHE PATH "OpenVINO source checkout at the release tag (dev_api headers)")
set(VULKAN_INCLUDE_DIR "" CACHE PATH "dir holding vulkan/vulkan.h (empty: the system's)")
option(VULKAN_PLUGIN_TESTS "build the model and GenAI tests (need OpenVINO GenAI)" ON)
foreach(v OPENVINO_DIR OV_DEV_API_DIR)
    if(NOT ${v} OR NOT IS_DIRECTORY "${${v}}")
        message(FATAL_ERROR "set ${v} (environment or -D${v}=...): see README.md")
    endif()
    get_filename_component(${v} "${${v}}" ABSOLUTE)
endforeach()
set(OV_ROOT ${OPENVINO_DIR}/runtime)

# Reproducible, path-free binaries: OpenVINO's exception macros embed __FILE__, so map every absolute prefix that can
# reach the compiler (sources, build dir, OpenVINO headers) to a fixed relative name.
add_compile_options(
    -ffile-prefix-map=${CMAKE_SOURCE_DIR}=.
    -ffile-prefix-map=${CMAKE_BINARY_DIR}=build
    -ffile-prefix-map=${OPENVINO_DIR}=openvino
    -ffile-prefix-map=${OV_DEV_API_DIR}=openvino-src)
# the same for the symlink-resolved spellings, in case a find_package() result uses them
foreach(v OPENVINO_DIR OV_DEV_API_DIR)
    get_filename_component(real "${${v}}" REALPATH)
    if(NOT real STREQUAL "${${v}}")
        string(REPLACE "OPENVINO_DIR" "openvino" to "${v}")
        string(REPLACE "OV_DEV_API_DIR" "openvino-src" to "${to}")
        add_compile_options(-ffile-prefix-map=${real}=${to})
    endif()
endforeach()
if(VULKAN_INCLUDE_DIR)
    add_compile_options(-ffile-prefix-map=${VULKAN_INCLUDE_DIR}=vulkan-headers)
endif()

find_program(GLSLC glslc REQUIRED)
# -DVULKAN_LIBRARY=<path> selects the loader to link (the cross build passes an arm64 libvulkan.so.1)
if(NOT VULKAN_LIBRARY)
    find_library(VULKAN_LIBRARY NAMES vulkan libvulkan.so.1 REQUIRED)
endif()

# ---- kernels: GLSL -> SPIR-V (Vulkan 1.2) -> C array text, #included by src/vkrt.cpp
# pf_*: the batched prefill kernels (a chunk of prompt tokens per run); conv, deltanet, gate_mul: hybrid models;
# moe_*: Inkling's routed experts (u4 asymmetric only: they define ZP themselves)
set(KERNELS embed rmsnorm matvec gateup qkrope attn attn_split attn_merge matvec_q4 gateup_mix pf_embed pf_rmsnorm pf_mm pf_qkrope
    pf_attn conv deltanet gate_mul relbias moe_gateup moe_down)
set(SPV_DIR ${CMAKE_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})
set(SPV_INCS)
foreach(k ${KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl ${CMAKE_SOURCE_DIR}/shaders/q4.glsl
        COMMENT "glslc ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
# <k>_zp: the same kernel for asymmetric weights (zero points), compiled from the same source with -DZP; the kernels
# above are built without it, so their SPIR-V does not change
set(ZP_KERNELS embed matvec matvec_q4 gateup_mix pf_embed pf_mm)
foreach(k ${ZP_KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}_zp.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DZP -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl ${CMAKE_SOURCE_DIR}/shaders/q4.glsl
        COMMENT "glslc -DZP ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
# matvec_zp_multi: matvec.comp with -DZP -DMULTI, several independent matvec_zp linears in one dispatch (Inkling's
# attention projections); as for -DZP, the kernels above do not change
set(out ${SPV_DIR}/matvec_zp_multi.spv.inc)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DZP -DMULTI -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out}
            ${CMAKE_SOURCE_DIR}/shaders/matvec.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/matvec.comp ${CMAKE_SOURCE_DIR}/shaders/common.glsl
    COMMENT "glslc -DZP -DMULTI matvec.comp")
list(APPEND SPV_INCS ${out})
# Inkling-2 kernels (new sources; they also include ink.glsl). Built for every model, created only when used.
set(INK_KERNELS matvec_f32 qprep sconv kvstore router softcap dynconv blockres msg_gate pf_sconv pf_copy)
foreach(k ${INK_KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl ${CMAKE_SOURCE_DIR}/shaders/ink.glsl
        COMMENT "glslc ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
# <k>_ink: Inkling attention (relative-position bias, sink, sliding window, KV ring), from the same sources with
# -DINK; as for -DZP, the kernels above do not change
set(INK_VARIANT_KERNELS attn attn_split attn_merge pf_attn)
foreach(k ${INK_VARIANT_KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}_ink.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DINK -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl
        COMMENT "glslc -DINK ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
# Inkling chunked prompt reading (new sources): the MoE pipeline pf_route -> pf_moe (gate, up, down) -> pf_moe_combine,
# the wide asymmetric linears pf_mm_zpr (u8 / u4, weights in registers), and the split-K small matmuls pf_mmk (u8 / u4
# asymmetric) + pf_mmk_sum; pf_mm_f32 is pf_mmk.comp with -DF32W
set(CHUNK_KERNELS pf_route pf_moe pf_moe_combine pf_mm_zpr pf_mmk pf_mmk_sum)
foreach(k ${CHUNK_KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl ${CMAKE_SOURCE_DIR}/shaders/q4.glsl
        COMMENT "glslc ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
set(out ${SPV_DIR}/pf_mm_f32.spv.inc)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DF32W -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out}
            ${CMAKE_SOURCE_DIR}/shaders/pf_mmk.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/pf_mmk.comp ${CMAKE_SOURCE_DIR}/shaders/common.glsl
            ${CMAKE_SOURCE_DIR}/shaders/q4.glsl
    COMMENT "glslc -DF32W pf_mmk.comp")
list(APPEND SPV_INCS ${out})
# <k>_pf: Inkling-2 per-token kernels over a prefill chunk (st.n tokens from st.pos), from the same sources with -DPF,
# the same per-token math (and bits) as the decode kernels; as for -DZP, the kernels above do not change.
# pf_dynconv: pf_sconv.comp with -DDYN (the dynamic conv).
set(PF_VARIANT_KERNELS qprep relbias kvstore router blockres msg_gate)
foreach(k ${PF_VARIANT_KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}_pf.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DPF -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl ${CMAKE_SOURCE_DIR}/shaders/ink.glsl
        COMMENT "glslc -DPF ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
set(out ${SPV_DIR}/pf_dynconv.spv.inc)
add_custom_command(OUTPUT ${out}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DDYN -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out}
            ${CMAKE_SOURCE_DIR}/shaders/pf_sconv.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/pf_sconv.comp ${CMAKE_SOURCE_DIR}/shaders/common.glsl
    COMMENT "glslc -DDYN pf_sconv.comp")
list(APPEND SPV_INCS ${out})
# <k>_multi: Inkling-2 decode kernels that run several independent calls (jobs) in one dispatch, from the same
# sources with -DMULTI, each job's workgroups doing exactly the single kernel's math (the same bits); as for -DZP, the
# kernels above do not change
set(MULTI_KERNELS msg_gate rmsnorm matvec_f32 sconv blockres dynconv)
foreach(k ${MULTI_KERNELS})
    set(src ${CMAKE_SOURCE_DIR}/shaders/${k}.comp)
    set(out ${SPV_DIR}/${k}_multi.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DMULTI -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out} ${src}
        DEPENDS ${src} ${CMAKE_SOURCE_DIR}/shaders/common.glsl ${CMAKE_SOURCE_DIR}/shaders/ink.glsl
        COMMENT "glslc -DMULTI ${k}.comp")
    list(APPEND SPV_INCS ${out})
endforeach()
# Decode variants with fewer serialized dispatches per token: matvec_qkv (a layer's q, k and v in one dispatch),
# gateup_norm (gateup.comp -DNORM: the FFN RMSNorm fused in), qkrope_packed (q, k, v in one buffer binding) and
# attn_rope (attn.comp -DROPE: qkrope fused into single-pass attention); as for -DZP, the kernels above do not change
# Greedy look-ahead (engine.hpp): argmax (two passes: argmax.comp, -DFINAL) and the embedding gather reading its token
# from a device buffer (embed.comp -DDEV_TOKEN, also with -DZP); as for -DZP, the kernels above do not change
# Muse Glimmer: -DOFF (int4 with a fractional offset per group), -DADD (RMSNorm adding into its output: the post-norms),
# -DWINDOW (sliding-window attention); as for -DZP, the kernels above do not change
foreach(spec "matvec_qkv;matvec_qkv;" "gateup_norm;gateup;-DNORM" "attn_rope;attn;-DROPE" "qkrope_packed;qkrope;-DPACKED"
        "argmax;argmax;" "argmax_final;argmax;-DFINAL" "embed_dev;embed;-DDEV_TOKEN" "embed_zp_dev;embed;-DZP -DDEV_TOKEN"
        "matvec_q4_off;matvec_q4;-DOFF" "gateup_off;gateup_mix;-DOFF" "pf_mm_off;pf_mm;-DOFF"
        "embed_off;embed;-DOFF" "embed_off_dev;embed;-DOFF -DDEV_TOKEN" "pf_embed_off;pf_embed;-DOFF"
        "rmsnorm_add;rmsnorm;-DADD" "pf_rmsnorm_add;pf_rmsnorm;-DADD" "attn_split_win;attn_split;-DWINDOW"
        "attn_merge_win;attn_merge;-DWINDOW" "pf_attn_win;pf_attn;-DWINDOW")
    list(GET spec 0 name)
    list(GET spec 1 k)
    list(GET spec 2 def)
    separate_arguments(defs UNIX_COMMAND "${def}")
    set(out ${SPV_DIR}/${name}.spv.inc)
    add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O ${defs} -I ${CMAKE_SOURCE_DIR}/shaders -mfmt=num -o ${out}
                ${CMAKE_SOURCE_DIR}/shaders/${k}.comp
        DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${k}.comp ${CMAKE_SOURCE_DIR}/shaders/common.glsl
                ${CMAKE_SOURCE_DIR}/shaders/q4.glsl
        COMMENT "glslc ${def} ${k}.comp -> ${name}")
    list(APPEND SPV_INCS ${out})
endforeach()
add_custom_target(kernels DEPENDS ${SPV_INCS})

add_library(vkrt STATIC src/vkrt.cpp)
add_dependencies(vkrt kernels)
target_include_directories(vkrt PUBLIC src PRIVATE ${SPV_DIR})
if(VULKAN_INCLUDE_DIR)
    target_include_directories(vkrt PUBLIC ${VULKAN_INCLUDE_DIR})
endif()
target_link_libraries(vkrt PUBLIC ${VULKAN_LIBRARY})
set_target_properties(vkrt PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# ---- kernel unit test (Vulkan kernels vs a CPU reference)
add_executable(kernel_test test/kernel_test.cpp)
target_link_libraries(kernel_test PRIVATE vkrt)

# ---- the plugin
find_package(OpenVINO REQUIRED COMPONENTS Runtime PATHS ${OV_ROOT}/cmake NO_DEFAULT_PATH)
add_library(openvino_vulkan_plugin SHARED src/plugin.cpp src/lower.cpp src/engine.cpp src/engine_ink.cpp)
target_compile_definitions(openvino_vulkan_plugin PRIVATE IMPLEMENT_OPENVINO_RUNTIME_PLUGIN)
target_include_directories(openvino_vulkan_plugin PRIVATE
    ${OV_DEV_API_DIR}/src/inference/dev_api ${OV_DEV_API_DIR}/src/core/dev_api
    ${OV_DEV_API_DIR}/src/common/util/include ${OV_DEV_API_DIR}/src/common/itt/include
    ${OV_DEV_API_DIR}/src/common/conditional_compilation/include
    ${OV_DEV_API_DIR}/src/common/transformations/include)  # ov::is_decompression (exported by libopenvino)
target_link_libraries(openvino_vulkan_plugin PRIVATE openvino::runtime vkrt)
# No RUNPATH: libopenvino is already loaded by the process that loads the plugin and libvulkan.so.1 comes from the
# system's Vulkan loader, so build-machine paths must not end up in the shipped .so.
set_target_properties(openvino_vulkan_plugin PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    SKIP_BUILD_RPATH ON)
target_link_options(openvino_vulkan_plugin PRIVATE -Wl,--no-undefined -Wl,--as-needed -Wl,--build-id=sha1)

# ---- model test (OpenVINO runtime, CPU vs VULKAN) and GenAI test (LLMPipeline)
if(VULKAN_PLUGIN_TESTS)
    find_package(OpenVINOGenAI REQUIRED PATHS ${OV_ROOT}/cmake NO_DEFAULT_PATH)
    foreach(t model_test genai_test)
        add_executable(${t} test/${t}.cpp)
        target_link_libraries(${t} PRIVATE openvino::runtime openvino::genai)
        target_link_options(${t} PRIVATE -Wl,-rpath-link,${OV_ROOT}/3rdparty/tbb/lib)
    endforeach()
    # lowering checks: supported model accepted, miscomputable variants rejected (OpenVINO runtime only)
    # --plan mode: the Inkling plan built in-process by src/lower.cpp (the same dev API headers as the plugin)
    add_executable(lower_test test/lower_test.cpp src/lower.cpp)
    target_include_directories(lower_test PRIVATE src
        ${OV_DEV_API_DIR}/src/inference/dev_api ${OV_DEV_API_DIR}/src/core/dev_api
        ${OV_DEV_API_DIR}/src/common/util/include ${OV_DEV_API_DIR}/src/common/itt/include
        ${OV_DEV_API_DIR}/src/common/conditional_compilation/include
        ${OV_DEV_API_DIR}/src/common/transformations/include)
    target_link_libraries(lower_test PRIVATE openvino::runtime)
    target_link_options(lower_test PRIVATE -Wl,-rpath-link,${OV_ROOT}/3rdparty/tbb/lib)
endif()
