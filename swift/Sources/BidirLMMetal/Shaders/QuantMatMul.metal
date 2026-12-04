#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "MathUtils.h"

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint epilogueMode; // 0=fp32+bias, 1=fp16+bias+gelu_tanh, 2=resid+fp32+bias, 3=fp16+bias+gelu_exact, 4=fp16+bias, 5=fp32_nobias, 6=fp16_nobias
};

struct QmmParams {
    uint M;
    uint N;
    uint K;
    uint addResidual;
};

inline void write_tower_epilogue(
    float v,
    uint mode,
    int m,
    int n,
    int N,
    const device float* bias,
    const device float* resid,
    device float* out_fp32,
    device half* out_fp16)
{
    if (mode <= 4u) v += bias[n];
    if (mode == 1u) {
        out_fp16[m * N + n] = half(gelu_tanh(v));
    } else if (mode == 2u) {
        out_fp32[m * N + n] = resid[m * N + n] + v;
    } else if (mode == 3u) {
        out_fp16[m * N + n] = half(gelu_exact(v));
    } else if (mode == 4u || mode == 6u) {
        out_fp16[m * N + n] = half(v);
    } else {
        out_fp32[m * N + n] = v;
    }
}

// ============================================================================
// 1. Dense FP16 -> FP32 MPP MatMul (`BM in {64, 128}, BN=64`, dynamic K)
//    Used by Vision PatchEmbed, Audio Conv2/3, and legacy FP16-tower archives.
// ============================================================================
template<int BM>
kernel void gemm_fp16_mpp_impl(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    const device float* resid [[buffer(3)]],
    device float* out_fp32 [[buffer(4)]],
    device half* out_fp16 [[buffer(5)]],
    constant GemmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, cT);

    const uint mode = p.epilogueMode;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            write_tower_epilogue(cT[i], mode, m, n, N, bias, resid, out_fp32, out_fp16);
        }
    }
}

template [[host_name("gemm_fp16_mpp")]]      kernel void gemm_fp16_mpp_impl<64>(device half*, device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);
template [[host_name("gemm_fp16_mpp_m128")]] kernel void gemm_fp16_mpp_impl<128>(device half*, device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);

// ============================================================================
// 1b. Quantized Tower Int8 (group_size=32) MPP MatMul (`BM in {128, 64, 32, 16}`)
//     Used by int8_g32 Vision Tower, DeepStack Mergers, Audio conv_out/Tower/proj!
// ============================================================================
template<int BM>
kernel void qmm_tower_int8_g32_impl(
    device half* A [[buffer(0)]],
    const device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device float* bias [[buffer(3)]],
    const device float* resid [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    device half* out_fp16 [[buffer(6)]],
    constant GemmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    threadgroup half bTile[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB(bTile, extents<int32_t, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        const int k = g << 5;
        const bool gValid = (g + gSub) < nGroups;
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(bTile + rowL * 64 + colL);
            if (rowG < N && gValid) {
                half sc = Scales[rowG * nGroups + g + gSub];
                const device char4* src = reinterpret_cast<const device char4*>(Wq + rowG * K + k + colL);
                dst[0] = half4(src[0]) * sc;
                dst[1] = half4(src[1]) * sc;
                dst[2] = half4(src[2]) * sc;
                dst[3] = half4(src[3]) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        op.run(sA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint mode = p.epilogueMode;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            write_tower_epilogue(cT[i], mode, m, n, N, bias, resid, out_fp32, out_fp16);
        }
    }
}

template [[host_name("qmm_tower_int8_g32_m128")]] kernel void qmm_tower_int8_g32_impl<128>(device half*, const device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2, uint);
template [[host_name("qmm_tower_int8_g32")]]      kernel void qmm_tower_int8_g32_impl<64>(device half*, const device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2, uint);
template [[host_name("qmm_tower_int8_g32_m32")]]  kernel void qmm_tower_int8_g32_impl<32>(device half*, const device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2, uint);
template [[host_name("qmm_tower_int8_g32_m16")]]  kernel void qmm_tower_int8_g32_impl<16>(device half*, const device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2, uint);

template<int BM>
kernel void qmm_tower_int8_g32_nax_impl(
    device half* A [[buffer(0)]],
    device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device float* bias [[buffer(3)]],
    const device float* resid [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    device half* out_fp16 [[buffer(6)]],
    constant GemmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(Wq, dextents<int32_t, 2>(K, N));
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    for (int g = 0; g < nGroups; ++g) {
        auto sA = tA.slice(g << 5, m0);
        auto sW = tW.slice(g << 5, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(sA, sW, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (!cAcc.is_valid_element(i)) continue;
            auto idx = cAcc.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            if (n < N) {
                cAcc[i] = fma(cTmp[i], float(Scales[n * nGroups + g]), cAcc[i]);
            }
        }
    }

    const uint mode = p.epilogueMode;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (!cAcc.is_valid_element(i)) continue;
        auto idx = cAcc.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            write_tower_epilogue(cAcc[i], mode, m, n, N, bias, resid, out_fp32, out_fp16);
        }
    }
}

template [[host_name("qmm_tower_int8_g32_nax_m128")]] kernel void qmm_tower_int8_g32_nax_impl<128>(device half*, device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);
template [[host_name("qmm_tower_int8_g32_nax")]]      kernel void qmm_tower_int8_g32_nax_impl<64>(device half*, device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);
template [[host_name("qmm_tower_int8_g32_nax_m32")]]  kernel void qmm_tower_int8_g32_nax_impl<32>(device half*, device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);
template [[host_name("qmm_tower_int8_g32_nax_m16")]]  kernel void qmm_tower_int8_g32_nax_impl<16>(device half*, device int8_t*, const device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);

// ============================================================================
// 2. Adaptive Quantized Int8 (group_size=32) MPP MatMul (`BM in {128, 64, 32, 16}`)
// ============================================================================
template<int BM>
kernel void qmm_int8_g32_impl(
    device half* A [[buffer(0)]],
    const device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    threadgroup half bTile[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB(bTile, extents<int32_t, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        const int k = g << 5;
        const bool gValid = (g + gSub) < nGroups;
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(bTile + rowL * 64 + colL);
            if (rowG < N && gValid) {
                half sc = Scales[rowG * nGroups + g + gSub];
                const device char4* src = reinterpret_cast<const device char4*>(Wq + rowG * K + k + colL);
                dst[0] = half4(src[0]) * sc;
                dst[1] = half4(src[1]) * sc;
                dst[2] = half4(src[2]) * sc;
                dst[3] = half4(src[3]) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        op.run(sA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool addRes = (p.addResidual != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            float v = cT[i];
            if (addRes) v += float(Resid[m * N + n]);
            Out[m * N + n] = half(v);
        }
    }
}

template [[host_name("qmm_int8_g32_m128")]] kernel void qmm_int8_g32_impl<128>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_int8_g32")]]      kernel void qmm_int8_g32_impl<64>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_int8_g32_m32")]]  kernel void qmm_int8_g32_impl<32>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_int8_g32_m16")]]  kernel void qmm_int8_g32_impl<16>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);

// ============================================================================
// 3. Adaptive Quantized UInt4 (group_size=32) MPP MatMul (`BM in {128, 64, 32, 16}`)
// ============================================================================
template<int BM>
kernel void qmm_uint4_g32_impl(
    device half* A [[buffer(0)]],
    const device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int K2 = K >> 1;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    threadgroup half bTile[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB(bTile, extents<int32_t, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        const int k = g << 5;
        const bool gValid = (g + gSub) < nGroups;
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(bTile + rowL * 64 + colL);
            if (rowG < N && gValid) {
                half2 sm = ScaleMin[rowG * nGroups + g + gSub];
                half sc = sm.x, mn = sm.y;
                uint2 pk = *reinterpret_cast<const device uint2*>(Wq + rowG * K2 + ((k + colL) >> 1));
                uint32_t p0 = pk.x, p1 = pk.y;
                dst[0] = fma(half4(half(p0 & 0xFu), half((p0 >> 4) & 0xFu), half((p0 >> 8) & 0xFu), half((p0 >> 12) & 0xFu)), sc, mn);
                dst[1] = fma(half4(half((p0 >> 16) & 0xFu), half((p0 >> 20) & 0xFu), half((p0 >> 24) & 0xFu), half((p0 >> 28) & 0xFu)), sc, mn);
                dst[2] = fma(half4(half(p1 & 0xFu), half((p1 >> 4) & 0xFu), half((p1 >> 8) & 0xFu), half((p1 >> 12) & 0xFu)), sc, mn);
                dst[3] = fma(half4(half((p1 >> 16) & 0xFu), half((p1 >> 20) & 0xFu), half((p1 >> 24) & 0xFu), half((p1 >> 28) & 0xFu)), sc, mn);
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        op.run(sA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool addRes = (p.addResidual != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            float v = cT[i];
            if (addRes) v += float(Resid[m * N + n]);
            Out[m * N + n] = half(v);
        }
    }
}

template [[host_name("qmm_uint4_g32_m128")]] kernel void qmm_uint4_g32_impl<128>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_uint4_g32")]]      kernel void qmm_uint4_g32_impl<64>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_uint4_g32_m32")]]  kernel void qmm_uint4_g32_impl<32>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_uint4_g32_m16")]]  kernel void qmm_uint4_g32_impl<16>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);

// ============================================================================
// 4. Adaptive Fused SwiGLU MLP (`BM in {128, 64, 32, 16}, BN=64, BK=64`)
// ============================================================================
template<int BM>
kernel void qmm_swiglu_int8_g32_impl(
    device half* A [[buffer(0)]],
    const device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    const device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    threadgroup half bGate[64 * 64];
    threadgroup half bUp[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBg(bGate, extents<int32_t, 64, 64>());
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBu(bUp, extents<int32_t, 64, 64>());
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        const int k = g << 5;
        const bool gValid = (g + gSub) < nGroups;
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            threadgroup half4* dg = reinterpret_cast<threadgroup half4*>(bGate + rowL * 64 + colL);
            threadgroup half4* du = reinterpret_cast<threadgroup half4*>(bUp   + rowL * 64 + colL);
            if (rowG < N && gValid) {
                half scg = Sg[rowG * nGroups + g + gSub];
                half scu = Su[rowG * nGroups + g + gSub];
                const device char4* sg = reinterpret_cast<const device char4*>(Wg + rowG * K + k + colL);
                const device char4* su = reinterpret_cast<const device char4*>(Wu + rowG * K + k + colL);
                dg[0] = half4(sg[0]) * scg; dg[1] = half4(sg[1]) * scg;
                dg[2] = half4(sg[2]) * scg; dg[3] = half4(sg[3]) * scg;
                du[0] = half4(su[0]) * scu; du[1] = half4(su[1]) * scu;
                du[2] = half4(su[2]) * scu; du[3] = half4(su[3]) * scu;
            } else {
                dg[0] = half4(0.0h); dg[1] = half4(0.0h); dg[2] = half4(0.0h); dg[3] = half4(0.0h);
                du[0] = half4(0.0h); du[1] = half4(0.0h); du[2] = half4(0.0h); du[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        op.run(sA, tBg, cGate);
        op.run(sA, tBu, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (!cGate.is_valid_element(i)) continue;
        auto idx = cGate.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            Out[m * N + n] = half(silu_f(cGate[i]) * cUp[i]);
        }
    }
}

template [[host_name("qmm_swiglu_int8_g32_m128")]] kernel void qmm_swiglu_int8_g32_impl<128>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_int8_g32")]]      kernel void qmm_swiglu_int8_g32_impl<64>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_int8_g32_m32")]]  kernel void qmm_swiglu_int8_g32_impl<32>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_int8_g32_m16")]]  kernel void qmm_swiglu_int8_g32_impl<16>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);

template<int BM>
kernel void qmm_swiglu_uint4_g32_impl(
    device half* A [[buffer(0)]],
    const device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    const device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int K2 = K >> 1;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    threadgroup half bGate[64 * 64];
    threadgroup half bUp[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBg(bGate, extents<int32_t, 64, 64>());
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBu(bUp, extents<int32_t, 64, 64>());
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        const int k = g << 5;
        const bool gValid = (g + gSub) < nGroups;
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            threadgroup half4* dg = reinterpret_cast<threadgroup half4*>(bGate + rowL * 64 + colL);
            threadgroup half4* du = reinterpret_cast<threadgroup half4*>(bUp   + rowL * 64 + colL);
            if (rowG < N && gValid) {
                half2 smg = Sg[rowG * nGroups + g + gSub];
                half2 smu = Su[rowG * nGroups + g + gSub];
                uint2 pkg = *reinterpret_cast<const device uint2*>(Wg + rowG * K2 + ((k + colL) >> 1));
                uint2 pku = *reinterpret_cast<const device uint2*>(Wu + rowG * K2 + ((k + colL) >> 1));
                uint32_t g0 = pkg.x, g1 = pkg.y;
                uint32_t u0 = pku.x, u1 = pku.y;
                dg[0] = fma(half4(half(g0 & 0xFu), half((g0 >> 4) & 0xFu), half((g0 >> 8) & 0xFu), half((g0 >> 12) & 0xFu)), smg.x, smg.y);
                dg[1] = fma(half4(half((g0 >> 16) & 0xFu), half((g0 >> 20) & 0xFu), half((g0 >> 24) & 0xFu), half((g0 >> 28) & 0xFu)), smg.x, smg.y);
                dg[2] = fma(half4(half(g1 & 0xFu), half((g1 >> 4) & 0xFu), half((g1 >> 8) & 0xFu), half((g1 >> 12) & 0xFu)), smg.x, smg.y);
                dg[3] = fma(half4(half((g1 >> 16) & 0xFu), half((g1 >> 20) & 0xFu), half((g1 >> 24) & 0xFu), half((g1 >> 28) & 0xFu)), smg.x, smg.y);
                du[0] = fma(half4(half(u0 & 0xFu), half((u0 >> 4) & 0xFu), half((u0 >> 8) & 0xFu), half((u0 >> 12) & 0xFu)), smu.x, smu.y);
                du[1] = fma(half4(half((u0 >> 16) & 0xFu), half((u0 >> 20) & 0xFu), half((u0 >> 24) & 0xFu), half((u0 >> 28) & 0xFu)), smu.x, smu.y);
                du[2] = fma(half4(half(u1 & 0xFu), half((u1 >> 4) & 0xFu), half((u1 >> 8) & 0xFu), half((u1 >> 12) & 0xFu)), smu.x, smu.y);
                du[3] = fma(half4(half((u1 >> 16) & 0xFu), half((u1 >> 20) & 0xFu), half((u1 >> 24) & 0xFu), half((u1 >> 28) & 0xFu)), smu.x, smu.y);
            } else {
                dg[0] = half4(0.0h); dg[1] = half4(0.0h); dg[2] = half4(0.0h); dg[3] = half4(0.0h);
                du[0] = half4(0.0h); du[1] = half4(0.0h); du[2] = half4(0.0h); du[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        op.run(sA, tBg, cGate);
        op.run(sA, tBu, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (!cGate.is_valid_element(i)) continue;
        auto idx = cGate.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            Out[m * N + n] = half(silu_f(cGate[i]) * cUp[i]);
        }
    }
}

template [[host_name("qmm_swiglu_uint4_g32_m128")]] kernel void qmm_swiglu_uint4_g32_impl<128>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_uint4_g32")]]      kernel void qmm_swiglu_uint4_g32_impl<64>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_uint4_g32_m32")]]  kernel void qmm_swiglu_uint4_g32_impl<32>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_uint4_g32_m16")]]  kernel void qmm_swiglu_uint4_g32_impl<16>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);

// ============================================================================
// 4b. M5 (Apple10) & M6 (Apple11) NAX Native Quantized MPP Kernels
//     (`BK=32`, full `BM in {16, 32, 64, 128}` coverage for zero tile waste!)
// ============================================================================
template<int BM>
kernel void qmm_int8_g32_nax_impl(
    device half* A [[buffer(0)]],
    device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(Wq, dextents<int32_t, 2>(K, N));
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    for (int g = 0; g < nGroups; ++g) {
        auto sA = tA.slice(g << 5, m0);
        auto sW = tW.slice(g << 5, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(sA, sW, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (!cAcc.is_valid_element(i)) continue;
            auto idx = cAcc.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            if (n < N) {
                cAcc[i] = fma(cTmp[i], float(Scales[n * nGroups + g]), cAcc[i]);
            }
        }
    }

    const bool addRes = (p.addResidual != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (!cAcc.is_valid_element(i)) continue;
        auto idx = cAcc.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            float v = cAcc[i];
            if (addRes) v += float(Resid[m * N + n]);
            Out[m * N + n] = half(v);
        }
    }
}

template [[host_name("qmm_int8_g32_nax_m128")]] kernel void qmm_int8_g32_nax_impl<128>(device half*, device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_int8_g32_nax")]]      kernel void qmm_int8_g32_nax_impl<64>(device half*, device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_int8_g32_nax_m32")]]  kernel void qmm_int8_g32_nax_impl<32>(device half*, device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_int8_g32_nax_m16")]]  kernel void qmm_int8_g32_nax_impl<16>(device half*, device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2);

template<int BM>
kernel void qmm_uint4_g32_nax_impl(
    device half* A [[buffer(0)]],
    device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tW(Wq, dextents<int32_t, 2>(K, N));
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    threadgroup float rowSumA[BM];
    constexpr int rowsPerSg = BM / 4;
    for (int g = 0; g < nGroups; ++g) {
        const int k = g << 5;
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < rowsPerSg; ++rr) {
            int ml = (int)simd_id * rowsPerSg + rr;
            int mg = m0 + ml;
            float av = (mg < M) ? float(A[mg * K + k + (int)lane]) : 0.0f;
            float rs = simd_sum(av);
            if (lane == 0u) rowSumA[ml] = rs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        auto sW = tW.slice(k, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(sA, sW, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (!cAcc.is_valid_element(i)) continue;
            auto idx = cAcc.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            int ml = (int)idx[1];
            if (n < N) {
                half2 sm = ScaleMin[n * nGroups + g];
                cAcc[i] = fma(cTmp[i], float(sm.x), fma(rowSumA[ml], float(sm.y), cAcc[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool addRes = (p.addResidual != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (!cAcc.is_valid_element(i)) continue;
        auto idx = cAcc.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            float v = cAcc[i];
            if (addRes) v += float(Resid[m * N + n]);
            Out[m * N + n] = half(v);
        }
    }
}

template [[host_name("qmm_uint4_g32_nax_m128")]] kernel void qmm_uint4_g32_nax_impl<128>(device half*, device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_uint4_g32_nax")]]      kernel void qmm_uint4_g32_nax_impl<64>(device half*, device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_uint4_g32_nax_m32")]]  kernel void qmm_uint4_g32_nax_impl<32>(device half*, device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_uint4_g32_nax_m16")]]  kernel void qmm_uint4_g32_nax_impl<16>(device half*, device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);

template<int BM>
kernel void qmm_swiglu_int8_g32_nax_impl(
    device half* A [[buffer(0)]],
    device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWg(Wg, dextents<int32_t, 2>(K, N));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWu(Wu, dextents<int32_t, 2>(K, N));
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    for (int g = 0; g < nGroups; ++g) {
        auto sA = tA.slice(g << 5, m0);
        auto sWg = tWg.slice(g << 5, n0);
        auto sWu = tWu.slice(g << 5, n0);
        auto tG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
        auto tU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWu), float>();
        op.run(sA, sWg, tG);
        op.run(sA, sWu, tU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (!cGate.is_valid_element(i)) continue;
            auto idx = cGate.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            if (n < N) {
                cGate[i] = fma(tG[i], float(Sg[n * nGroups + g]), cGate[i]);
                cUp[i]   = fma(tU[i], float(Su[n * nGroups + g]), cUp[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (!cGate.is_valid_element(i)) continue;
        auto idx = cGate.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            Out[m * N + n] = half(silu_f(cGate[i]) * cUp[i]);
        }
    }
}

template [[host_name("qmm_swiglu_int8_g32_nax_m128")]] kernel void qmm_swiglu_int8_g32_nax_impl<128>(device half*, device int8_t*, const device half*, device int8_t*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_swiglu_int8_g32_nax")]]      kernel void qmm_swiglu_int8_g32_nax_impl<64>(device half*, device int8_t*, const device half*, device int8_t*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_swiglu_int8_g32_nax_m32")]]  kernel void qmm_swiglu_int8_g32_nax_impl<32>(device half*, device int8_t*, const device half*, device int8_t*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_swiglu_int8_g32_nax_m16")]]  kernel void qmm_swiglu_int8_g32_nax_impl<16>(device half*, device int8_t*, const device half*, device int8_t*, const device half*, device half*, constant QmmParams&, uint2);

template<int BM>
kernel void qmm_swiglu_uint4_g32_nax_impl(
    device half* A [[buffer(0)]],
    device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tWg(Wg, dextents<int32_t, 2>(K, N));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tWu(Wu, dextents<int32_t, 2>(K, N));
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    threadgroup float rowSumA[BM];
    constexpr int rowsPerSg = BM / 4;
    for (int g = 0; g < nGroups; ++g) {
        const int k = g << 5;
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < rowsPerSg; ++rr) {
            int ml = (int)simd_id * rowsPerSg + rr;
            int mg = m0 + ml;
            float av = (mg < M) ? float(A[mg * K + k + (int)lane]) : 0.0f;
            float rs = simd_sum(av);
            if (lane == 0u) rowSumA[ml] = rs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k, m0);
        auto sWg = tWg.slice(k, n0);
        auto sWu = tWu.slice(k, n0);
        auto tG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
        auto tU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWu), float>();
        op.run(sA, sWg, tG);
        op.run(sA, sWu, tU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (!cGate.is_valid_element(i)) continue;
            auto idx = cGate.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            int ml = (int)idx[1];
            if (n < N) {
                half2 smg = Sg[n * nGroups + g];
                half2 smu = Su[n * nGroups + g];
                float rs = rowSumA[ml];
                cGate[i] = fma(tG[i], float(smg.x), fma(rs, float(smg.y), cGate[i]));
                cUp[i]   = fma(tU[i], float(smu.x), fma(rs, float(smu.y), cUp[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (!cGate.is_valid_element(i)) continue;
        auto idx = cGate.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            Out[m * N + n] = half(silu_f(cGate[i]) * cUp[i]);
        }
    }
}

template [[host_name("qmm_swiglu_uint4_g32_nax_m128")]] kernel void qmm_swiglu_uint4_g32_nax_impl<128>(device half*, device uint8_t*, const device half2*, device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_uint4_g32_nax")]]      kernel void qmm_swiglu_uint4_g32_nax_impl<64>(device half*, device uint8_t*, const device half2*, device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_uint4_g32_nax_m32")]]  kernel void qmm_swiglu_uint4_g32_nax_impl<32>(device half*, device uint8_t*, const device half2*, device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_uint4_g32_nax_m16")]]  kernel void qmm_swiglu_uint4_g32_nax_impl<16>(device half*, device uint8_t*, const device half2*, device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);

// ============================================================================
// 5. Bandwidth-Saturated Vectorized GEMV (`M <= 2..4`) & Multi-Row Batched QMV (`M <= 16..24`)
//    Batched QMV loads each weight group ONCE across up to `BM` tokens while launching
//    `ceil(N/4)` threadgroups (512 TGs on N=2048 -> full 40-core GPU saturation on short text!).
// ============================================================================
kernel void qmv_int8_g32(
    const device half* A [[buffer(0)]],
    const device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid.x * 8u + simd_id * 2u;
    const uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;
    const bool hasRow1 = (row0 + 1u < p.N);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device half* xRow = A + m * K;
    const device int8_t* w0 = Wq + row0 * K;
    const device half* s0 = Scales + row0 * nGroups;
    const device int8_t* w1 = hasRow1 ? (Wq + (row0 + 1u) * K) : w0;
    const device half* s1 = hasRow1 ? (Scales + (row0 + 1u) * nGroups) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]);
        float4 x1 = float4(xp[1]);

        float sc0 = float(s0[g]);
        const device char4* q0p = reinterpret_cast<const device char4*>(w0 + k);
        acc0 += (dot(x0, float4(q0p[0])) + dot(x1, float4(q0p[1]))) * sc0;

        if (hasRow1) {
            float sc1 = float(s1[g]);
            const device char4* q1p = reinterpret_cast<const device char4*>(w1 + k);
            acc1 += (dot(x0, float4(q1p[0])) + dot(x1, float4(q1p[1]))) * sc1;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (p.addResidual != 0u) acc0 += float(Resid[m * p.N + row0]);
        Out[m * p.N + row0] = half(acc0);
        if (hasRow1) {
            if (p.addResidual != 0u) acc1 += float(Resid[m * p.N + row0 + 1u]);
            Out[m * p.N + row0 + 1u] = half(acc1);
        }
    }
}

kernel void qmv_uint4_g32(
    const device half* A [[buffer(0)]],
    const device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid.x * 8u + simd_id * 2u;
    const uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;
    const bool hasRow1 = (row0 + 1u < p.N);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint K2 = K >> 1;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device half* xRow = A + m * K;
    const device uint8_t* w0 = Wq + row0 * K2;
    const device half2* s0 = ScaleMin + row0 * nGroups;
    const device uint8_t* w1 = hasRow1 ? (Wq + (row0 + 1u) * K2) : w0;
    const device half2* s1 = hasRow1 ? (ScaleMin + (row0 + 1u) * nGroups) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]);
        float4 x1 = float4(xp[1]);
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        half2 sm0 = s0[g];
        uint32_t pk0 = *reinterpret_cast<const device uint32_t*>(w0 + (k >> 1));
        float4 q0a = float4(float(pk0 & 0xFu), float((pk0 >> 4) & 0xFu), float((pk0 >> 8) & 0xFu), float((pk0 >> 12) & 0xFu));
        float4 q0b = float4(float((pk0 >> 16) & 0xFu), float((pk0 >> 20) & 0xFu), float((pk0 >> 24) & 0xFu), float((pk0 >> 28) & 0xFu));
        acc0 += fma(dot(x0, q0a) + dot(x1, q0b), float(sm0.x), xsum * float(sm0.y));

        if (hasRow1) {
            half2 sm1 = s1[g];
            uint32_t pk1 = *reinterpret_cast<const device uint32_t*>(w1 + (k >> 1));
            float4 q1a = float4(float(pk1 & 0xFu), float((pk1 >> 4) & 0xFu), float((pk1 >> 8) & 0xFu), float((pk1 >> 12) & 0xFu));
            float4 q1b = float4(float((pk1 >> 16) & 0xFu), float((pk1 >> 20) & 0xFu), float((pk1 >> 24) & 0xFu), float((pk1 >> 28) & 0xFu));
            acc1 += fma(dot(x0, q1a) + dot(x1, q1b), float(sm1.x), xsum * float(sm1.y));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (p.addResidual != 0u) acc0 += float(Resid[m * p.N + row0]);
        Out[m * p.N + row0] = half(acc0);
        if (hasRow1) {
            if (p.addResidual != 0u) acc1 += float(Resid[m * p.N + row0 + 1u]);
            Out[m * p.N + row0 + 1u] = half(acc1);
        }
    }
}

kernel void qmv_swiglu_int8_g32(
    const device half* A [[buffer(0)]],
    const device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    const device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;
    const device half* xRow = A + m * K;
    const device int8_t* wgRow = Wg + row * K;
    const device half* sgRow = Sg + row * nGroups;
    const device int8_t* wuRow = Wu + row * K;
    const device half* suRow = Su + row * nGroups;

    float accG = 0.0f, accU = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
        const device char4* qpG = reinterpret_cast<const device char4*>(wgRow + k);
        const device char4* qpU = reinterpret_cast<const device char4*>(wuRow + k);
        accG += (dot(x0, float4(qpG[0])) + dot(x1, float4(qpG[1]))) * float(sgRow[g]);
        accU += (dot(x0, float4(qpU[0])) + dot(x1, float4(qpU[1]))) * float(suRow[g]);
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        Out[m * p.N + row] = half(silu_f(accG) * accU);
    }
}

kernel void qmv_swiglu_uint4_g32(
    const device half* A [[buffer(0)]],
    const device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    const device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint K2 = K >> 1;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;
    const device half* xRow = A + m * K;
    const device uint8_t* wgRow = Wg + row * K2;
    const device half2* sgRow = Sg + row * nGroups;
    const device uint8_t* wuRow = Wu + row * K2;
    const device half2* suRow = Su + row * nGroups;

    float accG = 0.0f, accU = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        half2 smG = sgRow[g];
        uint32_t pkG = *reinterpret_cast<const device uint32_t*>(wgRow + (k >> 1));
        float4 gA = float4(float(pkG & 0xFu), float((pkG >> 4) & 0xFu), float((pkG >> 8) & 0xFu), float((pkG >> 12) & 0xFu));
        float4 gB = float4(float((pkG >> 16) & 0xFu), float((pkG >> 20) & 0xFu), float((pkG >> 24) & 0xFu), float((pkG >> 28) & 0xFu));
        accG += fma(dot(x0, gA) + dot(x1, gB), float(smG.x), xsum * float(smG.y));

        half2 smU = suRow[g];
        uint32_t pkU = *reinterpret_cast<const device uint32_t*>(wuRow + (k >> 1));
        float4 uA = float4(float(pkU & 0xFu), float((pkU >> 4) & 0xFu), float((pkU >> 8) & 0xFu), float((pkU >> 12) & 0xFu));
        float4 uB = float4(float((pkU >> 16) & 0xFu), float((pkU >> 20) & 0xFu), float((pkU >> 24) & 0xFu), float((pkU >> 28) & 0xFu));
        accU += fma(dot(x0, uA) + dot(x1, uB), float(smU.x), xsum * float(smU.y));
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        Out[m * p.N + row] = half(silu_f(accG) * accU);
    }
}

// ============================================================================
// 5b. Multi-Row Batched QMV (`BM=16` for QMM, `BM=8` for SwiGLU)
//     Grid: (ceil(N/4), ceil(M/BM), 1), threadgroup: (128, 1, 1) (4 SIMD-groups, 1 row/SIMD)
//     Reads each weight row ONCE across up to BM tokens with 512+ TGs on N=2048!
// ============================================================================
template<int BM>
kernel void qmv_batch_int8_g32_impl(
    const device half* A [[buffer(0)]],
    const device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * (uint)BM;
    if (row >= p.N || m0 >= p.M) return;
    const uint cntM = min((uint)BM, p.M - m0);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device int8_t* wRow = Wq + row * K;
    const device half* sRow = Scales + row * nGroups;

    float acc[BM];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < (uint)BM; ++r) acc[r] = 0.0f;

    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        float sc = float(sRow[g]);
        const device char4* qp = reinterpret_cast<const device char4*>(wRow + k);
        float4 w0 = float4(qp[0]) * sc;
        float4 w1 = float4(qp[1]) * sc;
        for (uint r = 0; r < cntM; ++r) {
            const device half4* xp = reinterpret_cast<const device half4*>(A + (m0 + r) * K + k);
            acc[r] += dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1);
        }
    }

    const bool addRes = (p.addResidual != 0u);
    for (uint r = 0; r < cntM; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            uint outIdx = (m0 + r) * p.N + row;
            if (addRes) sum += float(Resid[outIdx]);
            Out[outIdx] = half(sum);
        }
    }
}

template [[host_name("qmv_batch_int8_g32")]] kernel void qmv_batch_int8_g32_impl<16>(const device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);

template<int BM>
kernel void qmv_batch_uint4_g32_impl(
    const device half* A [[buffer(0)]],
    const device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * (uint)BM;
    if (row >= p.N || m0 >= p.M) return;
    const uint cntM = min((uint)BM, p.M - m0);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint K2 = K >> 1;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device uint8_t* wRow = Wq + row * K2;
    const device half2* sRow = ScaleMin + row * nGroups;

    float acc[BM];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < (uint)BM; ++r) acc[r] = 0.0f;

    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        half2 sm = sRow[g];
        float sc = float(sm.x), mn = float(sm.y);
        uint32_t pk = *reinterpret_cast<const device uint32_t*>(wRow + (k >> 1));
        float4 w0 = fma(float4(float(pk & 0xFu), float((pk >> 4) & 0xFu), float((pk >> 8) & 0xFu), float((pk >> 12) & 0xFu)), sc, mn);
        float4 w1 = fma(float4(float((pk >> 16) & 0xFu), float((pk >> 20) & 0xFu), float((pk >> 24) & 0xFu), float((pk >> 28) & 0xFu)), sc, mn);
        for (uint r = 0; r < cntM; ++r) {
            const device half4* xp = reinterpret_cast<const device half4*>(A + (m0 + r) * K + k);
            acc[r] += dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1);
        }
    }

    const bool addRes = (p.addResidual != 0u);
    for (uint r = 0; r < cntM; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            uint outIdx = (m0 + r) * p.N + row;
            if (addRes) sum += float(Resid[outIdx]);
            Out[outIdx] = half(sum);
        }
    }
}

template [[host_name("qmv_batch_uint4_g32")]] kernel void qmv_batch_uint4_g32_impl<16>(const device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);

template<int BM>
kernel void qmv_batch_swiglu_int8_g32_impl(
    const device half* A [[buffer(0)]],
    const device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    const device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * (uint)BM;
    if (row >= p.N || m0 >= p.M) return;
    const uint cntM = min((uint)BM, p.M - m0);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device int8_t* wgRow = Wg + row * K;
    const device half* sgRow = Sg + row * nGroups;
    const device int8_t* wuRow = Wu + row * K;
    const device half* suRow = Su + row * nGroups;

    float accG[BM], accU[BM];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < (uint)BM; ++r) { accG[r] = 0.0f; accU[r] = 0.0f; }

    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        float scG = float(sgRow[g]), scU = float(suRow[g]);
        const device char4* qpG = reinterpret_cast<const device char4*>(wgRow + k);
        const device char4* qpU = reinterpret_cast<const device char4*>(wuRow + k);
        float4 g0 = float4(qpG[0]) * scG, g1 = float4(qpG[1]) * scG;
        float4 u0 = float4(qpU[0]) * scU, u1 = float4(qpU[1]) * scU;
        for (uint r = 0; r < cntM; ++r) {
            const device half4* xp = reinterpret_cast<const device half4*>(A + (m0 + r) * K + k);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            accG[r] += dot(x0, g0) + dot(x1, g1);
            accU[r] += dot(x0, u0) + dot(x1, u1);
        }
    }

    for (uint r = 0; r < cntM; ++r) {
        float sG = simd_sum(accG[r]);
        float sU = simd_sum(accU[r]);
        if (lane == 0u) {
            Out[(m0 + r) * p.N + row] = half(silu_f(sG) * sU);
        }
    }
}

template [[host_name("qmv_batch_swiglu_int8_g32")]] kernel void qmv_batch_swiglu_int8_g32_impl<8>(const device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);

template<int BM>
kernel void qmv_batch_swiglu_uint4_g32_impl(
    const device half* A [[buffer(0)]],
    const device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    const device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * (uint)BM;
    if (row >= p.N || m0 >= p.M) return;
    const uint cntM = min((uint)BM, p.M - m0);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint K2 = K >> 1;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device uint8_t* wgRow = Wg + row * K2;
    const device half2* sgRow = Sg + row * nGroups;
    const device uint8_t* wuRow = Wu + row * K2;
    const device half2* suRow = Su + row * nGroups;

    float accG[BM], accU[BM];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < (uint)BM; ++r) { accG[r] = 0.0f; accU[r] = 0.0f; }

    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        half2 smG = sgRow[g], smU = suRow[g];
        uint32_t pkG = *reinterpret_cast<const device uint32_t*>(wgRow + (k >> 1));
        uint32_t pkU = *reinterpret_cast<const device uint32_t*>(wuRow + (k >> 1));
        float4 g0 = fma(float4(float(pkG & 0xFu), float((pkG >> 4) & 0xFu), float((pkG >> 8) & 0xFu), float((pkG >> 12) & 0xFu)), float(smG.x), float(smG.y));
        float4 g1 = fma(float4(float((pkG >> 16) & 0xFu), float((pkG >> 20) & 0xFu), float((pkG >> 24) & 0xFu), float((pkG >> 28) & 0xFu)), float(smG.x), float(smG.y));
        float4 u0 = fma(float4(float(pkU & 0xFu), float((pkU >> 4) & 0xFu), float((pkU >> 8) & 0xFu), float((pkU >> 12) & 0xFu)), float(smU.x), float(smU.y));
        float4 u1 = fma(float4(float((pkU >> 16) & 0xFu), float((pkU >> 20) & 0xFu), float((pkU >> 24) & 0xFu), float((pkU >> 28) & 0xFu)), float(smU.x), float(smU.y));
        for (uint r = 0; r < cntM; ++r) {
            const device half4* xp = reinterpret_cast<const device half4*>(A + (m0 + r) * K + k);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            accG[r] += dot(x0, g0) + dot(x1, g1);
            accU[r] += dot(x0, u0) + dot(x1, u1);
        }
    }

    for (uint r = 0; r < cntM; ++r) {
        float sG = simd_sum(accG[r]);
        float sU = simd_sum(accU[r]);
        if (lane == 0u) {
            Out[(m0 + r) * p.N + row] = half(silu_f(sG) * sU);
        }
    }
}

template [[host_name("qmv_batch_swiglu_uint4_g32")]] kernel void qmv_batch_swiglu_uint4_g32_impl<8>(const device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);
