// Helpers for the Inkling-2 kernels (kept out of common.glsl so the existing kernels' SPIR-V does not change).

// tanh without overflow: tanh(x) = sign(x) (1 - e) / (1 + e), e = exp(-2|x|) in (0, 1]. GLSL's tanh may be lowered
// to (exp(2x) - 1) / (exp(2x) + 1), which is Inf/Inf = NaN for large |x| on some backends (Metal through WebGPU).
float ink_tanh(float x) {
    float e = exp(-2.0 * abs(x));
    return sign(x) * ((1.0 - e) / (1.0 + e));
}

// sigmoid with exp() kept finite, as gate_mul.comp
float ink_sigmoid(float x) {
    return 1.0 / (1.0 + exp(clamp(-x, -80.0, 80.0)));
}
