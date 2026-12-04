#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

/// Per-query-tile descriptor for zero-padding packed variable-length bidirectional attention!
/// Each Br=32 query tile belongs exclusively to one sequence/window `[segStart, segEnd)`.
struct VarlenTileDesc {
    uint segStart;
    uint segEnd;
    uint q0;       // absolute query start row (segStart <= q0 < segEnd)
    uint reserved;
};

struct BackboneAttnParams {
    uint S;        // total packed tokens
    uint numTiles; // number of VarlenTileDesc entries
    float rmsEps;  // 1e-6
    uint reserved;
};

struct TowerAttnParams {
    uint N;        // total tokens across image/audio windows
    uint numTiles; // number of VarlenTileDesc entries
    uint applyRope;// 1 = Vision (2D RoPE), 0 = Audio (no RoPE)
    uint reserved;
};

// ============================================================================
// 1. Backbone Q/K Standard RMSNorm + Full 128-dim Interleaved M-RoPE + Head-Major Scatter
//    Input: qkv [S, 4096] half (0..2047: 16xQ[128], 2048..3071: 8xK[128], 3072..4095: 8xV[128])
//    Outputs (head-major for zero-stride Metal 4 MPP FlashAttention-2):
//      Q_out [16, S, 128] half
//      K_out [8,  S, 128] half
//      V_out [8,  S, 128] half
//    Grid: (24, S, 1), threadgroup: (128, 1, 1) -> 1 thread per head_dim element!
// ============================================================================
kernel void attn_qknorm_mrope_scatter(
    const device half* qkv [[buffer(0)]],
    const device float* q_norm [[buffer(1)]],
    const device float* k_norm [[buffer(2)]],
    const device half* rope_cos [[buffer(3)]], // [S, 128] half
    const device half* rope_sin [[buffer(4)]], // [S, 128] half
    device half* Q_out [[buffer(5)]],          // [16, S, 128] half
    device half* K_out [[buffer(6)]],          // [8, S, 128] half
    device half* V_out [[buffer(7)]],          // [8, S, 128] half
    constant BackboneAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])
{
    const uint t = tgid.y;
    if (t >= p.S || d >= 128u) return;

    threadgroup float smem[4];
    threadgroup float xsh[128];

    if (tgid.x < 16u) {
        const uint h = tgid.x;
        const uint base = t * 4096u + h * 128u;
        float v = float(qkv[base + d]);
        float s32 = simd_sum(v * v);
        if ((d & 31u) == 0u) smem[d >> 5] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f) + p.rmsEps);

        float nv = v * inv * q_norm[d];
        xsh[d] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c = float(rope_cos[t * 128u + d]);
        float s = float(rope_sin[t * 128u + d]);
        float partner = (d < 64u) ? -xsh[d + 64u] : xsh[d - 64u];
        Q_out[(h * p.S + t) * 128u + d] = half(nv * c + partner * s);
    } else {
        const uint kvh = tgid.x - 16u;
        const uint kBase = t * 4096u + 2048u + kvh * 128u;
        const uint vBase = t * 4096u + 3072u + kvh * 128u;
        const uint kvDst = (kvh * p.S + t) * 128u + d;

        V_out[kvDst] = qkv[vBase + d];

        float v = float(qkv[kBase + d]);
        float s32 = simd_sum(v * v);
        if ((d & 31u) == 0u) smem[d >> 5] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f) + p.rmsEps);

        float nv = v * inv * k_norm[d];
        xsh[d] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c = float(rope_cos[t * 128u + d]);
        float s = float(rope_sin[t * 128u + d]);
        float partner = (d < 64u) ? -xsh[d + 64u] : xsh[d - 64u];
        K_out[kvDst] = half(nv * c + partner * s);
    }
}

// ============================================================================
// 2. Backbone Bidirectional Packed-Varlen Metal 4 MPP FlashAttention-2
//    (head_dim=128, 16 Q heads, 8 KV heads (GQA 2:1), Br=32, Bc=128, 8 KB smem!)
//    Zero padding across packed batches via `tileDesc[tgid.x] = (segStart, segEnd, q0)`!
//    Grid: (numTiles, 16, 1), threadgroup: (128, 1, 1) (4 SIMD-groups)
// ============================================================================
kernel void flash_attn2_bidir_backbone(
    device half* Q [[buffer(0)]],      // [16, S, 128] head-major
    device half* K [[buffer(1)]],      // [8, S, 128] head-major
    device half* V [[buffer(2)]],      // [8, S, 128] head-major
    const device VarlenTileDesc* tiles [[buffer(3)]],
    device half* Out [[buffer(4)]],    // [S, 2048] token-major
    constant BackboneAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.y;
    if (qh >= 16u || tgid.x >= p.numTiles) return;

    const VarlenTileDesc td = tiles[tgid.x];
    const int segStart = (int)td.segStart;
    const int segEnd = (int)td.segEnd;
    const int q0 = (int)td.q0;
    const int qLim = min(segEnd, q0 + 32);
    const int S = (int)p.S;
    const uint kvh = qh >> 1; // GQA 2:1 (16 Q / 8 KV)

    device half* Qh = Q + qh * p.S * 128u;
    device half* Kh = K + kvh * p.S * 128u;
    device half* Vh = V + kvh * p.S * 128u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(Qh, dextents<int32_t, 2>(128, S));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(Kh, dextents<int32_t, 2>(128, S));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(Vh, dextents<int32_t, 2>(128, S));

    constexpr auto descQK = matmul2d_descriptor(32, 128, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 64, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    // 8 KB in-place S -> P tile (each simdgroup owns 8 disjoint rows -> zero aliasing hazard, 3 barriers/iter)
    threadgroup half SP_sh[32 * 128];
    tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline> tSP(SP_sh, extents<int32_t, 128, 32>());

    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];
    if (tid < 32u) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; alpha_row[tid] = 1.0f; }

    // head_dim = 128 -> only TWO 32x64 cooperative accumulators (half the register pressure of D=256!)
    auto o0 = opPV.get_destination_cooperative_tensor<decltype(tSP), decltype(tV), float>();
    auto o1 = opPV.get_destination_cooperative_tensor<decltype(tSP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; }
    }

    auto sQ = tQ.slice(0, q0);
    // 1/sqrt(128) * log2(e) = 0.08838834764831845 * 1.4426950408889634
    constexpr float kScaleLog2 = 0.12751743154266143f;

    for (int kb = segStart; kb < segEnd; kb += 128) {
        const uint tileLen = (uint)min(128, segEnd - kb);
        auto sK = tK.slice(0, kb);
        auto sT = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), half>();
        opQK.run(sQ, sK, sT);
        sT.store(tSP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            uint rowOff = r * 128u;
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            float v0 = (c0 < tileLen) ? (float(SP_sh[rowOff + c0]) * kScaleLog2) : -1e30f;
            float v1 = (c1 < tileLen) ? (float(SP_sh[rowOff + c1]) * kScaleLog2) : -1e30f;
            float v2 = (c2 < tileLen) ? (float(SP_sh[rowOff + c2]) * kScaleLog2) : -1e30f;
            float v3 = (c3 < tileLen) ? (float(SP_sh[rowOff + c3]) * kScaleLog2) : -1e30f;
            float mt = simd_max(max(max(v0, v1), max(v2, v3)));
            float mo = m_row[r];
            float mn = max(mo, mt);
            float a = (kb > segStart) ? exp2(mo - mn) : 0.0f;
            float e0 = (c0 < tileLen) ? exp2(v0 - mn) : 0.0f;
            float e1 = (c1 < tileLen) ? exp2(v1 - mn) : 0.0f;
            float e2 = (c2 < tileLen) ? exp2(v2 - mn) : 0.0f;
            float e3 = (c3 < tileLen) ? exp2(v3 - mn) : 0.0f;
            float lt = simd_sum((e0 + e1) + (e2 + e3));
            SP_sh[rowOff + c0] = half(e0);
            SP_sh[rowOff + c1] = half(e1);
            SP_sh[rowOff + c2] = half(e2);
            SP_sh[rowOff + c3] = half(e3);
            if (lane == 0u) {
                m_row[r] = mn;
                l_row[r] = l_row[r] * a + lt;
                alpha_row[r] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > segStart) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    float a = alpha_row[(uint)idx[1]];
                    o0[i] *= a;
                    o1[i] *= a;
                }
            }
        }

        auto sV0 = tV.slice(0,  kb); opPV.run(tSP, sV0, o0);
        auto sV1 = tV.slice(64, kb); opPV.run(tSP, sV1, o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (!o0.is_valid_element(i)) continue;
        auto idx = o0.get_multidimensional_index(i);
        uint c = (uint)idx[0];
        uint r = (uint)idx[1];
        int gr = q0 + (int)r;
        if (gr < qLim) {
            float invL = 1.0f / l_row[r];
            uint outBase = (uint)gr * 2048u + qh * 128u + c;
            Out[outBase]       = half(o0[i] * invL);
            Out[outBase + 64u] = half(o1[i] * invL);
        }
    }
}

// ============================================================================
// 3. Tower QKV Unpack (+ Optional 2D RoPE) -> Head-Major Q, K, V [16, N, 64]
//    Shared by BOTH Vision Tower (`applyRope=1`) and Audio Tower (`applyRope=0`)!
//    Grid: (16, N, 1), threadgroup: (64, 1, 1)
// ============================================================================
kernel void tower_qkv_split(
    const device half* qkv [[buffer(0)]],      // [N, 3072] half ([Q(1024), K(1024), V(1024)])
    const device float* rot_cos [[buffer(1)]], // [N, 64] float (unused when applyRope==0)
    const device float* rot_sin [[buffer(2)]], // [N, 64] float (unused when applyRope==0)
    device half* Q_out [[buffer(3)]],          // [16, N, 64] half
    device half* K_out [[buffer(4)]],          // [16, N, 64] half
    device half* V_out [[buffer(5)]],          // [16, N, 64] half
    constant TowerAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint n = tgid.y;
    if (h >= 16u || n >= p.N || d >= 64u) return;

    const uint base = n * 3072u + h * 64u;
    const uint outOff = (h * p.N + n) * 64u + d;

    if (p.applyRope == 0u) {
        Q_out[outOff] = qkv[base + d];
        K_out[outOff] = qkv[base + 1024u + d];
        V_out[outOff] = qkv[base + 2048u + d];
        return;
    }

    threadgroup float qsh[64];
    threadgroup float ksh[64];
    float qv = float(qkv[base + d]);
    float kv = float(qkv[base + 1024u + d]);
    float vv = float(qkv[base + 2048u + d]);
    qsh[d] = qv;
    ksh[d] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c = rot_cos[n * 64u + d];
    float s = rot_sin[n * 64u + d];
    float qp = (d < 32u) ? -qsh[d + 32u] : qsh[d - 32u];
    float kp = (d < 32u) ? -ksh[d + 32u] : ksh[d - 32u];

    Q_out[outOff] = half(qv * c + qp * s);
    K_out[outOff] = half(kv * c + kp * s);
    V_out[outOff] = half(vv);
}

// ============================================================================
// 4. Unified Vision & Windowed-Audio Bidirectional MPP FlashAttention-2
//    (16 heads, head_dim=64, Br=32, Bc=128, 8 KB smem, arbitrary `VarlenTileDesc` windows!)
//    Grid: (numTiles, 16, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void flash_attn2_tower_windowed(
    device half* Q [[buffer(0)]],      // [16, N, 64] half
    device half* K [[buffer(1)]],      // [16, N, 64] half
    device half* V [[buffer(2)]],      // [16, N, 64] half
    const device VarlenTileDesc* tiles [[buffer(3)]],
    device half* Out [[buffer(4)]],    // [N, 1024] half
    constant TowerAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.y;
    if (h >= 16u || tgid.x >= p.numTiles) return;

    const VarlenTileDesc td = tiles[tgid.x];
    const int segStart = (int)td.segStart;
    const int segEnd = (int)td.segEnd;
    const int q0 = (int)td.q0;
    const int qLim = min(segEnd, q0 + 32);
    const int N = (int)p.N;

    device half* Qh = Q + h * p.N * 64u;
    device half* Kh = K + h * p.N * 64u;
    device half* Vh = V + h * p.N * 64u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(Qh, dextents<int32_t, 2>(64, N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(Kh, dextents<int32_t, 2>(64, N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(Vh, dextents<int32_t, 2>(64, N));

    constexpr auto descQK = matmul2d_descriptor(32, 128, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 64, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    // 8 KB in-place S -> P tile (each simdgroup owns 8 disjoint rows -> zero aliasing hazard, 3 barriers/iter)
    threadgroup half SP_sh[32 * 128];
    tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline> tSP(SP_sh, extents<int32_t, 128, 32>());

    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];
    if (tid < 32u) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; alpha_row[tid] = 1.0f; }

    auto oT = opPV.get_destination_cooperative_tensor<decltype(tSP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) if (oT.is_valid_element(i)) oT[i] = 0.0f;

    auto sQ = tQ.slice(0, q0);
    // 1/sqrt(64) * log2(e) = 0.125 * 1.4426950408889634
    constexpr float kScaleLog2 = 0.18033688011112042f;

    for (int kb = segStart; kb < segEnd; kb += 128) {
        const uint tileLen = (uint)min(128, segEnd - kb);
        auto sK = tK.slice(0, kb);
        auto sT = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), half>();
        opQK.run(sQ, sK, sT);
        sT.store(tSP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            uint rowOff = r * 128u;
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            float v0 = (c0 < tileLen) ? (float(SP_sh[rowOff + c0]) * kScaleLog2) : -1e30f;
            float v1 = (c1 < tileLen) ? (float(SP_sh[rowOff + c1]) * kScaleLog2) : -1e30f;
            float v2 = (c2 < tileLen) ? (float(SP_sh[rowOff + c2]) * kScaleLog2) : -1e30f;
            float v3 = (c3 < tileLen) ? (float(SP_sh[rowOff + c3]) * kScaleLog2) : -1e30f;
            float mt = simd_max(max(max(v0, v1), max(v2, v3)));
            float mo = m_row[r];
            float mn = max(mo, mt);
            float a = (kb > segStart) ? exp2(mo - mn) : 0.0f;
            float e0 = (c0 < tileLen) ? exp2(v0 - mn) : 0.0f;
            float e1 = (c1 < tileLen) ? exp2(v1 - mn) : 0.0f;
            float e2 = (c2 < tileLen) ? exp2(v2 - mn) : 0.0f;
            float e3 = (c3 < tileLen) ? exp2(v3 - mn) : 0.0f;
            float lt = simd_sum((e0 + e1) + (e2 + e3));
            SP_sh[rowOff + c0] = half(e0);
            SP_sh[rowOff + c1] = half(e1);
            SP_sh[rowOff + c2] = half(e2);
            SP_sh[rowOff + c3] = half(e3);
            if (lane == 0u) {
                m_row[r] = mn;
                l_row[r] = l_row[r] * a + lt;
                alpha_row[r] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > segStart) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto idx = oT.get_multidimensional_index(i);
                    oT[i] *= alpha_row[(uint)idx[1]];
                }
            }
        }

        auto sV = tV.slice(0, kb);
        opPV.run(tSP, sV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        auto idx = oT.get_multidimensional_index(i);
        uint c = (uint)idx[0];
        uint r = (uint)idx[1];
        int gr = q0 + (int)r;
        if (gr < qLim) {
            Out[(uint)gr * 1024u + h * 64u + c] = half(oT[i] / l_row[r]);
        }
    }
}
