// Shared by every kernel. Binding layout (fixed, so the executor can build every descriptor set the same way):
//   binding 0: Step   - uniform, host-visible, rewritten before each submit (the only per-token data)
//   binding 1: Params - uniform, written once at compile time, one 256-byte slot per dispatch (dims, offsets)
//   binding 2..: storage buffers (at most 7 per kernel: WebGPU allows 8 per stage)
// WebGPU limits (the kernels also run through kwvk, unkernel's Vulkan-to-WebGPU layer) respected by all kernels: no subgroup ops, <= 256 invocations, shared memory <= 13312 bytes (attn_split; WebGPU: 16 KiB),
// no NaN/Inf literals (-1e30 stands for minus infinity), read-only buffers declared readonly.
#extension GL_GOOGLE_include_directive : enable

layout(std140, set = 0, binding = 0) uniform Step {
    uint token;  // token id fed to the embedding gather
    uint pos;    // position of this token = its KV slot; attention covers slots [0, pos]
    uint n;      // prefill programs: tokens in this chunk (the chunk's positions are pos .. pos + n - 1); decode: 0
    uint row;    // prefill logits program: the chunk row whose logits are computed
} st;

layout(std140, set = 0, binding = 1) uniform Params {
    uvec4 u0;
    uvec4 u1;
    uvec4 u2;
    vec4 f0;
} p;

// Large row counts may need a 2D grid (maxComputeWorkGroupCount[0] is 65535 under WebGPU).
uint wg_index() {
    return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

// 4 signed int8 packed little-endian in a uint -> vec4
vec4 unpack_i8x4(uint u) {
    int i = int(u);
    return vec4(bitfieldExtract(i, 0, 8), bitfieldExtract(i, 8, 8), bitfieldExtract(i, 16, 8), bitfieldExtract(i, 24, 8));
}

#ifdef ZP
// Asymmetric weights (the *_zp kernels, compiled from the same sources with -DZP): unsigned values, dequantized as
// (q - zero_point) * scale. The zero points are one u8 per scale slot, at the scale's index, packed 4 per uint in a
// buffer the kernel declares as `zpb`.
vec4 unpack_u8x4(uint u) {
    return vec4(bitfieldExtract(u, 0, 8), bitfieldExtract(u, 8, 8), bitfieldExtract(u, 16, 8), bitfieldExtract(u, 24, 8));
}
#define ZP_AT(i) float(bitfieldExtract(zpb[(i) >> 2u], int(((i) & 3u) * 8u), 8))
#endif
