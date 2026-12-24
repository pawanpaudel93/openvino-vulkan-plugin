# The plugin for WebAssembly, on WebGPU instead of Vulkan (wgrt.cpp): an extra module of a static OpenVINO build,
#   cmake -S openvino ... -DOPENVINO_EXTRA_MODULES=<this folder>
# openvino-wasm's build/build-ovserve-gpu.sh does that. It becomes the device VULKAN of ov::Core.
set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(INC ${CMAKE_CURRENT_BINARY_DIR}/wgsl)
file(GLOB SHADERS ${ROOT}/shaders/*)
add_custom_command(OUTPUT ${INC}/kernels.inc
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/gen_wgsl.py ${INC}
    DEPENDS ${SHADERS} ${CMAKE_CURRENT_SOURCE_DIR}/gen_wgsl.py ${CMAKE_CURRENT_SOURCE_DIR}/kernels.txt ${ROOT}/src/vkrt.cpp)
ov_add_plugin(NAME openvino_vulkan_plugin DEVICE_NAME VULKAN
    SOURCES ${ROOT}/src/plugin.cpp ${ROOT}/src/lower.cpp ${ROOT}/src/engine.cpp ${ROOT}/src/engine_ink.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/wgrt.cpp ${INC}/kernels.inc)
target_include_directories(openvino_vulkan_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${ROOT}/src ${INC})
