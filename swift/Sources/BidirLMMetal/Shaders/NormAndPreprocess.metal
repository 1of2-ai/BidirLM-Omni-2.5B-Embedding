#include <metal_stdlib>

using namespace metal;

// ============================================================================
// 1. Fused Int8 Token Embedding Lookup + Multimodal Vision & Audio Scatter (H = 2048)
//    Grid: (2048/128 = 16, S, 1), threadgroup: (128, 1, 1)
// ============================================================================
struct EmbedParams {
    uint S;
    uint H;         // 2048
    uint vocabSize; // 151936
    uint reserved;
};

kernel void embed_int8_multimodal_scatter(
    const device int32_t* input_ids [[buffer(0)]],
    const device int8_t* emb_q [[buffer(1)]],
    const device half* emb_scale [[buffer(2)]],
    const device int32_t* img_map [[buffer(3)]],     // [S]: -1 or row in img_embeds
    const device half* img_embeds [[buffer(4)]],     // [totalImgTokens, 2048] half
    const device int32_t* aud_map [[buffer(5)]],     // [S]: -1 or row in aud_embeds
    const device half* aud_embeds [[buffer(6)]],     // [totalAudTokens, 2048] half
    device half* out_embeds [[buffer(7)]],           // [S, 2048] half
    constant EmbedParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.H || t >= p.S) return;

    int32_t imRow = img_map[t];
    if (imRow >= 0) {
        out_embeds[t * p.H + d] = img_embeds[(uint)imRow * p.H + d];
        return;
    }
    int32_t auRow = aud_map[t];
    if (auRow >= 0) {
        out_embeds[t * p.H + d] = aud_embeds[(uint)auRow * p.H + d];
        return;
    }
    int32_t rawId = input_ids[t];
    if (rawId < 0 || (uint)rawId >= p.vocabSize) {
        out_embeds[t * p.H + d] = half(0.0h);
        return;
    }
    uint tid = (uint)rawId;
    half sc = emb_scale[tid];
    out_embeds[t * p.H + d] = half(emb_q[tid * p.H + d]) * sc;
}

// ============================================================================
// 2. DeepStack Visual Residual Scatter-Add (injected after text layers 0 & 1!)
//    Grid: (2048/128 = 16, S, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void deepstack_visual_add(
    device half* resid [[buffer(0)]],            // [S, 2048] half (in/out)
    const device int32_t* img_map [[buffer(1)]], // [S]: -1 or row in ds_embeds
    const device half* ds_embeds [[buffer(2)]],  // [totalImgTokens, 2048] half
    constant EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.H || t >= p.S) return;

    int32_t imRow = img_map[t];
    if (imRow >= 0) {
        uint off = t * p.H + d;
        resid[off] = half(float(resid[off]) + float(ds_embeds[(uint)imRow * p.H + d]));
    }
}

// ============================================================================
// 3. Fused Residual-Add + Standard RMSNorm (H = 2048, exact weight `w`, NOT `1+w`!)
//    Grid: (S, 1, 1), threadgroup: (256, 1, 1) -> 8 dims per thread!
// ============================================================================
struct RmsNormParams {
    uint S;
    uint H;        // 2048
    uint addDelta; // 1 = resid += delta before norm, 0 = read resid directly
    float eps;     // 1e-6
};

kernel void fused_add_rmsnorm(
    device half* resid [[buffer(0)]],          // [S, 2048] half (in/out)
    const device half* delta [[buffer(1)]],    // [S, 2048] half (read iff addDelta==1)
    const device float* norm_w [[buffer(2)]],  // [2048] float
    device half* normed_out [[buffer(3)]],     // [S, 2048] half
    constant RmsNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.S) return;
    const uint base = row * 2048u;

    float vals[8];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 8u; ++k) {
        uint d = tid + k * 256u;
        float v = float(resid[base + d]);
        if (p.addDelta != 0u) {
            v += float(delta[base + d]);
            resid[base + d] = half(v);
        }
        vals[k] = v;
        sq += v * v;
    }

    threadgroup float smem[8];
    float s32 = simd_sum(sq);
    if (lane == 0u) smem[simd_id] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float inv = rsqrt(total * (1.0f / 2048.0f) + p.eps);

    #pragma clang loop unroll(full)
    for (uint k = 0; k < 8u; ++k) {
        uint d = tid + k * 256u;
        normed_out[base + d] = half(vals[k] * inv * norm_w[d]);
    }
}

// ============================================================================
// 4. Mean Pooling Across Packed Variable-Length Segments (FP16 -> FP32 [B, 2048])
//    Runs AFTER final RMSNorm (`fused_add_rmsnorm`), summing tokens `[segStarts[b], segEnds[b])`.
//    Grid: (2048/128 = 16, B, 1), threadgroup: (128, 1, 1)
// ============================================================================
struct PoolParams {
    uint batchSize;
    uint H; // 2048
};

kernel void mean_pool_varlen(
    const device half* hidden [[buffer(0)]],       // [S, 2048] half (post-final-norm)
    const device uint32_t* segStarts [[buffer(1)]],// [B]
    const device uint32_t* segEnds [[buffer(2)]],  // [B]
    device float* out_emb [[buffer(3)]],           // [B, 2048] float
    constant PoolParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint b = gid.y;
    if (d >= p.H || b >= p.batchSize) return;

    const uint s0 = segStarts[b];
    const uint s1 = segEnds[b];
    float sum = 0.0f;
    for (uint t = s0; t < s1; ++t) {
        sum += float(hidden[t * p.H + d]);
    }
    float count = float(max(1u, s1 - s0));
    out_emb[b * p.H + d] = sum / count;
}

// ============================================================================
// 5. ViT Bilinear Position Embedding Add (`patch_out += sum_4 bi_w * pos_raw[bi_idx]`)
//    Grid: (1024/128 = 8, N, 1), threadgroup: (128, 1, 1)
// ============================================================================
struct VitPosParams {
    uint N;
    uint dim; // 1024
};

kernel void vit_add_bilinear_pos_embed(
    device float* x [[buffer(0)]],
    const device float* pos_raw [[buffer(1)]],
    const device int32_t* bi_idx [[buffer(2)]],
    const device float* bi_w [[buffer(3)]],
    constant VitPosParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint n = gid.y;
    if (d >= p.dim || n >= p.N) return;

    int4 idx = *reinterpret_cast<const device int4*>(bi_idx + n * 4u);
    float4 w = *reinterpret_cast<const device float4*>(bi_w + n * 4u);
    float pe = w.x * pos_raw[(uint)idx.x * p.dim + d]
             + w.y * pos_raw[(uint)idx.y * p.dim + d]
             + w.z * pos_raw[(uint)idx.z * p.dim + d]
             + w.w * pos_raw[(uint)idx.w * p.dim + d];
    x[n * p.dim + d] += pe;
}

// ============================================================================
// 6. Exact FP32 LayerNorm -> FP16 (supports BOTH dim=1024 AND dim=4096 DeepStack!)
//    Grid: (N, 1, 1), threadgroup: (256, 1, 1)
// ============================================================================
struct LayerNormParams {
    uint N;
    uint dim; // 1024 or 4096
    float eps;
};

kernel void layernorm_fp32_to_fp16(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* b [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N) return;
    const uint dim = p.dim;
    const uint base = row * dim;

    float s = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        s += x[base + d];
    }

    threadgroup float smem_m[8];
    threadgroup float smem_v[8];
    float s32 = simd_sum(s);
    if (lane == 0u) smem_m[simd_id] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (smem_m[0] + smem_m[1] + smem_m[2] + smem_m[3] + smem_m[4] + smem_m[5] + smem_m[6] + smem_m[7]) / float(dim);

    float sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float diff = x[base + d] - mean;
        sq += diff * diff;
    }
    float sq32 = simd_sum(sq);
    if (lane == 0u) smem_v[simd_id] = sq32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = (smem_v[0] + smem_v[1] + smem_v[2] + smem_v[3] + smem_v[4] + smem_v[5] + smem_v[6] + smem_v[7]) / float(dim);
    float inv = rsqrt(var + p.eps);

    for (uint d = tid; d < dim; d += 256u) {
        float nv = (x[base + d] - mean) * inv * w[d] + b[d];
        out[base + d] = half(nv);
    }
}

// ============================================================================
// 7. GPU Bit-Exact Pillow 22-bit Fixed-Point Separable BICUBIC + Merge-Block Pack
// ============================================================================
struct BicubicPassParams {
    uint inSize;
    uint outSize;
    uint otherDim;
    uint ksize;
    uint patchW;
    uint patchH;
    uint patchOffset;   // Starting patch index inside `patches` (for batched images & video temporal slices)
    uint temporalSlot;  // 0 = frame t=0 only, 1 = frame t=1 only, 2 = duplicate into both t=0 and t=1
};

inline uint8_t pillow_clip8(int32_t v) {
    int32_t shifted = v >> 22;
    return (uint8_t)clamp(shifted, 0, 255);
}

kernel void bicubic_horiz_pillow(
    const device uint8_t* src [[buffer(0)]],
    const device int32_t* xmins [[buffer(1)]],
    const device int32_t* counts [[buffer(2)]],
    const device int32_t* coeffs [[buffer(3)]],
    device uint8_t* dst [[buffer(4)]],
    constant BicubicPassParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = gid.y;
    if (x >= p.outSize || y >= p.otherDim) return;

    const int32_t xmin = xmins[x];
    const int32_t cnt = counts[x];
    const device int32_t* kptr = coeffs + x * p.ksize;
    const uint rowOff = y * p.inSize * 3u;

    int32_t acc0 = 1 << 21;
    int32_t acc1 = 1 << 21;
    int32_t acc2 = 1 << 21;
    for (int32_t j = 0; j < cnt; ++j) {
        int32_t c = kptr[j];
        uint sOff = rowOff + (uint)(xmin + j) * 3u;
        acc0 += (int32_t)src[sOff + 0u] * c;
        acc1 += (int32_t)src[sOff + 1u] * c;
        acc2 += (int32_t)src[sOff + 2u] * c;
    }
    uint dOff = (y * p.outSize + x) * 3u;
    dst[dOff + 0u] = pillow_clip8(acc0);
    dst[dOff + 1u] = pillow_clip8(acc1);
    dst[dOff + 2u] = pillow_clip8(acc2);
}

kernel void bicubic_vert_pack_pillow(
    const device uint8_t* horiz [[buffer(0)]],
    const device int32_t* xmins [[buffer(1)]],
    const device int32_t* counts [[buffer(2)]],
    const device int32_t* coeffs [[buffer(3)]],
    device half* patches [[buffer(4)]],
    constant BicubicPassParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = gid.y;
    if (x >= p.otherDim || y >= p.outSize) return;

    const int32_t ymin = xmins[y];
    const int32_t cnt = counts[y];
    const device int32_t* kptr = coeffs + y * p.ksize;

    int32_t acc0 = 1 << 21;
    int32_t acc1 = 1 << 21;
    int32_t acc2 = 1 << 21;
    for (int32_t j = 0; j < cnt; ++j) {
        int32_t c = kptr[j];
        uint sOff = ((uint)(ymin + j) * p.otherDim + x) * 3u;
        acc0 += (int32_t)horiz[sOff + 0u] * c;
        acc1 += (int32_t)horiz[sOff + 1u] * c;
        acc2 += (int32_t)horiz[sOff + 2u] * c;
    }

    float r = (float(pillow_clip8(acc0)) * (1.0f / 255.0f) - 0.5f) * 2.0f;
    float g = (float(pillow_clip8(acc1)) * (1.0f / 255.0f) - 0.5f) * 2.0f;
    float b = (float(pillow_clip8(acc2)) * (1.0f / 255.0f) - 0.5f) * 2.0f;

    const uint gh = y >> 5;
    const uint gw = x >> 5;
    const uint mh = (y >> 4) & 1u;
    const uint mw = (x >> 4) & 1u;
    const uint py = y & 15u;
    const uint px = x & 15u;
    const uint gridW = p.patchW >> 1;
    const uint patchIdx = ((gh * gridW + gw) * 4u) + (mh * 2u + mw);
    const uint pBase = (p.patchOffset + patchIdx) * 1536u;
    const uint pixOff = py * 16u + px;

    half hr = half(r), hg = half(g), hb = half(b);
    if (p.temporalSlot != 1u) {
        patches[pBase + 0u    + pixOff] = hr;
        patches[pBase + 512u  + pixOff] = hg;
        patches[pBase + 1024u + pixOff] = hb;
    }
    if (p.temporalSlot != 0u) {
        patches[pBase + 256u  + pixOff] = hr;
        patches[pBase + 768u  + pixOff] = hg;
        patches[pBase + 1280u + pixOff] = hb;
    }
}
