#!/bin/sh
# Adds VULKAN to an OpenVINO runtime lib dir: copies the plugin and registers it in plugins.xml there.
#   stage.sh <openvino lib dir> [plugin .so]
#   e.g. stage.sh "$OPENVINO_DIR/runtime/lib/intel64" build-x86/libopenvino_vulkan_plugin.so
# OpenVINO reads plugins.xml from the directory of the libopenvino.so it loaded.
set -eu
[ $# -ge 1 ] || { sed -n 2,5p "$0" >&2; exit 2; }
LIB=$1
SO=${2:-$(dirname "$0")/build-x86/libopenvino_vulkan_plugin.so}
cp "$SO" "$LIB"/libopenvino_vulkan_plugin.so
X="$LIB/plugins.xml"
[ -f "$X" ] || printf '<ie>\n    <plugins>\n    </plugins>\n</ie>\n' > "$X"
grep -q 'name="VULKAN"' "$X" ||
    sed -i 's#</plugins>#    <plugin name="VULKAN" location="libopenvino_vulkan_plugin.so"/>\n    </plugins>#' "$X"
cat "$X"
