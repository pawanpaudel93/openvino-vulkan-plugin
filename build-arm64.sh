#!/bin/bash
# Cross build of the plugin for Linux arm64 on an x86_64 Ubuntu 24.04 host.
#   OPENVINO_DIR=<arm64 release dir> OV_DEV_API_DIR=<openvino checkout> VULKAN_ARM64_LIB=<arm64 libvulkan.so.1> \
#       ./build-arm64.sh [build dir, default build-arm64]
# Needs cmake, ninja, g++-aarch64-linux-gnu 13, glslc and the Vulkan headers (libvulkan-dev). The result is
# <build dir>/libopenvino_vulkan_plugin.stripped.so; see README.md for the inputs and for installing it.
set -euo pipefail
: "${OPENVINO_DIR:?set OPENVINO_DIR to the extracted OpenVINO GenAI arm64 release archive}"
: "${OV_DEV_API_DIR:?set OV_DEV_API_DIR to an openvinotoolkit/openvino checkout at the matching tag}"
: "${VULKAN_ARM64_LIB:?set VULKAN_ARM64_LIB to an arm64 libvulkan.so.1 to link against}"
SRC=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-build-arm64}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# only the Vulkan headers: the host's /usr/include must not leak x86 glibc headers into the cross build
VKH="$OUT/vulkan-headers"
mkdir -p "$VKH"
cp -r /usr/include/vulkan /usr/include/vk_video "$VKH"/
cmake -S "$SRC" -B "$OUT" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$SRC/cmake/aarch64-linux-gnu.cmake" \
    -DOPENVINO_DIR="$OPENVINO_DIR" -DOV_DEV_API_DIR="$OV_DEV_API_DIR" -DVULKAN_INCLUDE_DIR="$VKH" \
    -DVULKAN_LIBRARY="$VULKAN_ARM64_LIB" -DVULKAN_PLUGIN_TESTS=OFF
ninja -C "$OUT" openvino_vulkan_plugin kernel_test
aarch64-linux-gnu-strip --strip-unneeded -o "$OUT"/libopenvino_vulkan_plugin.stripped.so \
    "$OUT"/libopenvino_vulkan_plugin.so
sha256sum "$OUT"/libopenvino_vulkan_plugin.stripped.so
