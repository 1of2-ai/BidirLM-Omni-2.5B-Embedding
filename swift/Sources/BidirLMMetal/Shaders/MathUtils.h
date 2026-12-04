#ifndef BIDIRLM_MATH_UTILS_H
#define BIDIRLM_MATH_UTILS_H

#include <metal_stdlib>
using namespace metal;

inline float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    float inner = clamp(kSqrt2OverPi * (x + kCoeff * x * x * x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float fast_erff(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return sign * (1.0f - poly * exp(-ax * ax));
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + fast_erff(x * 0.7071067811865475f));
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

#endif // BIDIRLM_MATH_UTILS_H
