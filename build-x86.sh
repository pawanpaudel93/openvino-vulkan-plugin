#!/bin/bash
# Native x86_64 build: the plugin, the kernel unit test and the model/GenAI tests.
#   OPENVINO_DIR=<x86_64 release dir> OV_DEV_API_DIR=<openvino checkout> ./build-x86.sh [build dir, default build-x86]
# See README.md for how to get both inputs. Needs cmake, ninja, g++ 13, glslc and libvulkan-dev.
set -euo pipefail
: "${OPENVINO_DIR:?set OPENVINO_DIR to the extracted OpenVINO GenAI x86_64 release archive}"
: "${OV_DEV_API_DIR:?set OV_DEV_API_DIR to an openvinotoolkit/openvino checkout at the matching tag}"
SRC=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-build-x86}
cmake -S "$SRC" -B "$OUT" -G Ninja -DOPENVINO_DIR="$OPENVINO_DIR" -DOV_DEV_API_DIR="$OV_DEV_API_DIR"
ninja -C "$OUT"
ls -l "$OUT"/libopenvino_vulkan_plugin.so "$OUT"/kernel_test "$OUT"/model_test "$OUT"/genai_test
