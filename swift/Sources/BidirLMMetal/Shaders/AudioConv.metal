#include <metal_stdlib>

using namespace metal;

inline float audio_fast_erff(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return sign * (1.0f - poly * exp(-ax * ax));
}

inline float audio_gelu_exact(float x) {
    return 0.5f * x * (1.0f + audio_fast_erff(x * 0.7071067811865475f));
}

struct AudioConv1Params {
    uint numChunks;
    uint inH;  // 128
    uint inW;  // maxChunkFrames (<= 200)
    uint outH; // 64
    uint outW; // (inW - 1) / 2 + 1
};

// ============================================================================
// 1. Direct Conv2d #1 (inC=1, outC=480, k=3, s=2, p=1) + Bias + Exact GELU -> NHWC!
//    Reads the 3x3 mel window ONCE per threadgroup into shared memory, then computes all 480 channels!
//    Grid: (outW, outH, numChunks), threadgroup: (128, 1, 1) (each thread computes up to 4 channels)
// ============================================================================
kernel void audio_conv2d_s2_c1(
    const device half* input [[buffer(0)]],  // [numChunks, 128, inW]
    const device half* weight [[buffer(1)]], // [480, 9]
    const device float* bias [[buffer(2)]],  // [480]
    device half* output [[buffer(3)]],       // [numChunks, outH, outW, 480] (NHWC)
    constant AudioConv1Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint ox = tgid.x;
    const uint oy = tgid.y;
    const uint b = tgid.z;
    if (ox >= p.outW || oy >= p.outH || b >= p.numChunks) return;

    threadgroup float patch[9];
    if (tid < 9u) {
        int kh = (int)(tid / 3u);
        int kw = (int)(tid % 3u);
        int iy = (int)(oy * 2u) + kh - 1;
        int ix = (int)(ox * 2u) + kw - 1;
        if (iy >= 0 && iy < (int)p.inH && ix >= 0 && ix < (int)p.inW) {
            patch[tid] = float(input[(b * p.inH + (uint)iy) * p.inW + (uint)ix]);
        } else {
            patch[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint outBase = ((b * p.outH + oy) * p.outW + ox) * 480u;
    for (uint c = tid; c < 480u; c += 128u) {
        const device half* w = weight + c * 9u;
        float acc = bias[c];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 9u; ++k) {
            acc = fma(patch[k], float(w[k]), acc);
        }
        output[outBase + c] = half(audio_gelu_exact(acc));
    }
}

struct AudioIm2ColParams {
    uint numChunks;
    uint inH;
    uint inW;
    uint outH;
    uint outW;
    uint channels; // 480
};

// ============================================================================
// 2. Coalesced NHWC 3x3 Stride-2 Padding-1 im2col for Conv2d #2 & #3
//    Input:  [numChunks, inH, inW, 480] half
//    Output: [numChunks * outH * outW, 4320] half (9 x 480 contiguous half4 vectors!)
//    Grid: (120, outH * outW, numChunks), threadgroup: (120, 1, 1) -> 1 thread per half4!
// ============================================================================
kernel void audio_im2col_s2_nhwc(
    const device half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant AudioIm2ColParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint c4 = tid; // 0..119 -> 480 channels
    const uint spatial = tgid.y;
    const uint b = tgid.z;
    const uint spatialCount = p.outH * p.outW;
    if (c4 >= 120u || spatial >= spatialCount || b >= p.numChunks) return;

    const uint oy = spatial / p.outW;
    const uint ox = spatial % p.outW;
    const uint rowIdx = b * spatialCount + spatial;
    device half4* dstRow = reinterpret_cast<device half4*>(dst + rowIdx * 4320u);

    for (int kh = 0; kh < 3; ++kh) {
        int iy = (int)(oy * 2u) + kh - 1;
        for (int kw = 0; kw < 3; ++kw) {
            int ix = (int)(ox * 2u) + kw - 1;
            uint kIdx = (uint)(kh * 3 + kw);
            if (iy >= 0 && iy < (int)p.inH && ix >= 0 && ix < (int)p.inW) {
                uint srcOff = ((b * p.inH + (uint)iy) * p.inW + (uint)ix) * 480u + c4 * 4u;
                dstRow[kIdx * 120u + c4] = *reinterpret_cast<const device half4*>(src + srcOff);
            } else {
                dstRow[kIdx * 120u + c4] = half4(0.0h);
            }
        }
    }
}

struct AudioPackValidParams {
    uint totalTokens;
    uint outH; // 16
    uint outW; // maxAfterCnn (<= 25)
};

// ============================================================================
// 3. Gather valid (unmasked) frames from Conv3 NHWC [numChunks, 16, outW, 480]
//    into [totalTokens, 7680] half in `(f=0..15, c=0..479)` order matching packed `A.conv_out.w`!
//    `tokenChunk[tok]` = chunk index, `tokenPosInChunk[tok]` = t index inside chunk
//    Grid: (16, totalTokens, 1), threadgroup: (120, 1, 1) -> 1 thread per half4!
// ============================================================================
kernel void audio_conv3_pack_valid(
    const device half* conv3 [[buffer(0)]],
    const device int32_t* tokenChunk [[buffer(1)]],
    const device int32_t* tokenPosInChunk [[buffer(2)]],
    device half* dst [[buffer(3)]], // [totalTokens, 7680] half
    constant AudioPackValidParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint f = tgid.x;
    const uint tok = tgid.y;
    const uint c4 = tid; // 0..119
    if (f >= p.outH || tok >= p.totalTokens || c4 >= 120u) return;

    const uint b = (uint)tokenChunk[tok];
    const uint t = (uint)tokenPosInChunk[tok];
    const uint srcOff = ((b * p.outH + f) * p.outW + t) * 480u + c4 * 4u;
    const uint dstOff = (tok * p.outH + f) * 480u + c4 * 4u;
    *reinterpret_cast<device half4*>(dst + dstOff) = *reinterpret_cast<const device half4*>(conv3 + srcOff);
}

struct AudioPosParams {
    uint totalTokens;
    uint dim; // 1024
};

// ============================================================================
// 4. Add Exact FP32 Whisper Sinusoidal Positional Embedding (per-chunk position!)
//    Matches `SinusoidsPositionEmbedding._recompute`:
//      log_inc = log(10000.0) / (dim/2 - 1)
//      inv[i]  = exp(-log_inc * i)
//      pe[pos, i] = sin(pos * inv[i]), pe[pos, dim/2 + i] = cos(pos * inv[i])
//    Grid: (512/128 = 4, totalTokens, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void audio_add_sinusoid_pos(
    device float* x [[buffer(0)]], // [totalTokens, 1024] float (in/out)
    const device int32_t* tokenPosInChunk [[buffer(1)]],
    constant AudioPosParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x; // 0..511
    const uint tok = gid.y;
    const uint halfDim = p.dim >> 1;
    if (i >= halfDim || tok >= p.totalTokens) return;

    // log(10000.0) / 511.0 = 9.210340371976184 / 511.0
    const float logInc = 0.018024149455922082f;
    float pos = float(tokenPosInChunk[tok]);
    float angle = pos * exp(-logInc * float(i));
    uint base = tok * p.dim;
    x[base + i]           += sin(angle);
    x[base + halfDim + i] += cos(angle);
}
