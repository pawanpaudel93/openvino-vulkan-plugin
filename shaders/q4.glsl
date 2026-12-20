// int4 helpers. OpenVINO packs i4 two per byte, element 2b in the low nibble of byte b, so in a little-endian uint
// nibble k (bits 4k..4k+3) is element k. Values are signed [-8, 7]: bitfieldExtract on an int sign-extends.
// (Checked end to end: model_test matches the CPU plugin on the int4 IR; kernel_test packs the same way.)
vec4 unpack_i4_lo(int i) {
    return vec4(bitfieldExtract(i, 0, 4), bitfieldExtract(i, 4, 4), bitfieldExtract(i, 8, 4), bitfieldExtract(i, 12, 4));
}
vec4 unpack_i4_hi(int i) {
    return vec4(bitfieldExtract(i, 16, 4), bitfieldExtract(i, 20, 4), bitfieldExtract(i, 24, 4), bitfieldExtract(i, 28, 4));
}
#if defined(ZP) || defined(OFF)
// u4 (asymmetric exports): the same packing, values unsigned [0, 15] (bitfieldExtract on a uint zero-extends)
vec4 unpack_u4_lo(uint u) {
    return vec4(bitfieldExtract(u, 0, 4), bitfieldExtract(u, 4, 4), bitfieldExtract(u, 8, 4), bitfieldExtract(u, 12, 4));
}
vec4 unpack_u4_hi(uint u) {
    return vec4(bitfieldExtract(u, 16, 4), bitfieldExtract(u, 20, 4), bitfieldExtract(u, 24, 4), bitfieldExtract(u, 28, 4));
}
#endif
