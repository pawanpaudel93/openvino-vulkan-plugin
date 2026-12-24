#!/usr/bin/env python3
"""Compiles the kernels to WGSL for the WebGPU build: GLSL -> SPIR-V (glslc, as the Vulkan build) -> WGSL (naga).

usage: gen_wgsl.py OUT_DIR     writes OUT_DIR/kernels.inc: {"name", storage buffers, R"(WGSL)"}, ...
needs glslc and naga (cargo install naga-cli --version 30.0.0 --locked) on the PATH, or GLSLC and NAGA in the environment.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
glslc, naga = os.environ.get("GLSLC", "glslc"), os.environ.get("NAGA", "naga")

# the storage buffers of every kernel, from the table of the Vulkan runtime
table = {n: int(c) for n, c in re.findall(r'\{"(\w+)", kSpv\w+, sizeof kSpv\w+, (\d+)\}', (root / "src/vkrt.cpp").read_text())}
kernels = [l.split() for l in (root / "webgpu/kernels.txt").read_text().splitlines() if l and not l.startswith("#")]
if {k[0] for k in kernels} != set(table):
    sys.exit(f"webgpu/kernels.txt and src/vkrt.cpp differ: {sorted({k[0] for k in kernels} ^ set(table))}")



def builtins_as_parameters(code):
    """naga copies gl_WorkGroupID and the others into module variables, where a browser no longer knows that every
    invocation of a workgroup sees the same value, and it refuses a barrier that depends on one. Pass them as
    parameters instead: main(param) { global = param; function_(); } becomes main(param) { function_(param); }."""
    copies = re.findall(r"^    (global\w*) = (param\w*);\n", code, re.M)
    if len(re.findall(r"^fn ", code, re.M)) != 2 or code.count("function_()") != 2:
        sys.exit("naga's output has changed: expected main() and one function")
    names = []
    for var, param in copies:
        code, n = re.subn(rf"^var<private> {var}: ([^;]+);\n", "", code, flags=re.M)
        if n != 1 or re.search(rf"\b{var}\b[^;=]*[^=!<>]=[^=]", code.split("@compute")[0]):
            sys.exit(f"naga's output has changed: {var} is not a read-only copy")
        names.append((var, param, re.search(rf"\b{param}: ([^,)]+)", code)[1]))
    code = re.sub(r"^    global\w* = param\w*;\n", "", code, flags=re.M)
    code = code.replace("fn function_()", "fn function_(" + ", ".join(f"{v}: {t}" for v, _, t in names) + ")")
    return code.replace("    function_();", "    function_(" + ", ".join(p for _, p, _ in names) + ");")


inc = []
for name, shader, *defines in kernels:
    spv, wgsl = out / f"{name}.spv", out / f"{name}.wgsl"
    subprocess.run([glslc, "--target-env=vulkan1.2", "-O", *defines, "-I", root / "shaders", "-o", spv, root / f"shaders/{shader}.comp"], check=True)
    subprocess.run([naga, spv, wgsl], check=True, stdout=subprocess.DEVNULL)
    wgsl.write_text(builtins_as_parameters(wgsl.read_text()))
    subprocess.run([naga, wgsl], check=True, stdout=subprocess.DEVNULL)
    inc.append(f'{{"{name}", {table[name]}, R"wgsl({wgsl.read_text()})wgsl"}},\n')
(out / "kernels.inc").write_text("".join(inc))
print(f"{len(inc)} kernels, {sum(map(len, inc))} bytes of WGSL")
