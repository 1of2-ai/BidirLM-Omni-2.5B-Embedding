import Foundation
import Metal

/// Precompiled Metal 4.0 + MPP compute pipeline table loaded from `BidirLMShaders.metallib` (<10 ms).
public final class MetalPipelineLibrary: @unchecked Sendable {
    public enum PipelineError: Error, LocalizedError {
        case metallibNotFound
        case missingFunction(String)

        public var errorDescription: String? {
            switch self {
            case .metallibNotFound: return "BidirLMShaders.metallib not found in BidirLMMetal bundle"
            case .missingFunction(let n): return "Missing Metal kernel function '\(n)'"
            }
        }
    }

    public let device: MTLDevice
    public let library: MTLLibrary

    // QuantMatMul.metal
    public let gemmFP16MPP: MTLComputePipelineState
    public let gemmFP16MPPM128: MTLComputePipelineState
    public let qmmInt8G32: MTLComputePipelineState
    public let qmmInt8G32M128: MTLComputePipelineState
    public let qmmInt8G32M32: MTLComputePipelineState
    public let qmmInt8G32M16: MTLComputePipelineState
    public let qmmUInt4G32: MTLComputePipelineState
    public let qmmUInt4G32M128: MTLComputePipelineState
    public let qmmUInt4G32M32: MTLComputePipelineState
    public let qmmUInt4G32M16: MTLComputePipelineState
    public let qmmSwiGLUInt8G32: MTLComputePipelineState
    public let qmmSwiGLUInt8G32M128: MTLComputePipelineState
    public let qmmSwiGLUInt8G32M32: MTLComputePipelineState
    public let qmmSwiGLUInt8G32M16: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32M128: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32M32: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32M16: MTLComputePipelineState
    public let qmmInt8G32NAX: MTLComputePipelineState
    public let qmmInt8G32NAXM128: MTLComputePipelineState
    public let qmmUInt4G32NAX: MTLComputePipelineState
    public let qmmUInt4G32NAXM128: MTLComputePipelineState
    public let qmmSwiGLUInt8G32NAX: MTLComputePipelineState
    public let qmmSwiGLUInt8G32NAXM128: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32NAX: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32NAXM128: MTLComputePipelineState
    public let qmvInt8G32: MTLComputePipelineState
    public let qmvUInt4G32: MTLComputePipelineState
    public let qmvSwiGLUInt8G32: MTLComputePipelineState
    public let qmvSwiGLUUInt4G32: MTLComputePipelineState

    // FlashAttention.metal
    public let attnQKNormMRoPEScatter: MTLComputePipelineState
    public let flashAttn2BidirBackbone: MTLComputePipelineState
    public let towerQKVSplit: MTLComputePipelineState
    public let flashAttn2TowerWindowed: MTLComputePipelineState

    // AudioConv.metal
    public let audioConv2DS2C1: MTLComputePipelineState
    public let audioIm2ColS2NHWC: MTLComputePipelineState
    public let audioConv3PackValid: MTLComputePipelineState
    public let audioAddSinusoidPos: MTLComputePipelineState

    // NormAndPreprocess.metal
    public let embedInt8MultimodalScatter: MTLComputePipelineState
    public let deepstackVisualAdd: MTLComputePipelineState
    public let fusedAddRMSNorm: MTLComputePipelineState
    public let meanPoolVarlen: MTLComputePipelineState
    public let vitAddBilinearPosEmbed: MTLComputePipelineState
    public let layerNormFP32ToFP16: MTLComputePipelineState
    public let bicubicHorizPillow: MTLComputePipelineState
    public let bicubicVertPackPillow: MTLComputePipelineState

    public init(device: MTLDevice) throws {
        guard device.supportsFamily(.metal4) else {
            throw MetalDeviceProfile.ProfileError.metal4Unsupported(device.name)
        }
        self.device = device
        guard let url = Bundle.module.url(forResource: "BidirLMShaders", withExtension: "metallib") else {
            throw PipelineError.metallibNotFound
        }
        let lib = try device.makeLibrary(URL: url)
        self.library = lib

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw PipelineError.missingFunction(name)
            }
            return try device.makeComputePipelineState(function: fn)
        }

        self.gemmFP16MPP = try makePSO("gemm_fp16_mpp")
        self.gemmFP16MPPM128 = try makePSO("gemm_fp16_mpp_m128")
        self.qmmInt8G32 = try makePSO("qmm_int8_g32")
        self.qmmInt8G32M128 = try makePSO("qmm_int8_g32_m128")
        self.qmmInt8G32M32 = try makePSO("qmm_int8_g32_m32")
        self.qmmInt8G32M16 = try makePSO("qmm_int8_g32_m16")
        self.qmmUInt4G32 = try makePSO("qmm_uint4_g32")
        self.qmmUInt4G32M128 = try makePSO("qmm_uint4_g32_m128")
        self.qmmUInt4G32M32 = try makePSO("qmm_uint4_g32_m32")
        self.qmmUInt4G32M16 = try makePSO("qmm_uint4_g32_m16")
        self.qmmSwiGLUInt8G32 = try makePSO("qmm_swiglu_int8_g32")
        self.qmmSwiGLUInt8G32M128 = try makePSO("qmm_swiglu_int8_g32_m128")
        self.qmmSwiGLUInt8G32M32 = try makePSO("qmm_swiglu_int8_g32_m32")
        self.qmmSwiGLUInt8G32M16 = try makePSO("qmm_swiglu_int8_g32_m16")
        self.qmmSwiGLUUInt4G32 = try makePSO("qmm_swiglu_uint4_g32")
        self.qmmSwiGLUUInt4G32M128 = try makePSO("qmm_swiglu_uint4_g32_m128")
        self.qmmSwiGLUUInt4G32M32 = try makePSO("qmm_swiglu_uint4_g32_m32")
        self.qmmSwiGLUUInt4G32M16 = try makePSO("qmm_swiglu_uint4_g32_m16")
        self.qmmInt8G32NAX = try makePSO("qmm_int8_g32_nax")
        self.qmmInt8G32NAXM128 = try makePSO("qmm_int8_g32_nax_m128")
        self.qmmUInt4G32NAX = try makePSO("qmm_uint4_g32_nax")
        self.qmmUInt4G32NAXM128 = try makePSO("qmm_uint4_g32_nax_m128")
        self.qmmSwiGLUInt8G32NAX = try makePSO("qmm_swiglu_int8_g32_nax")
        self.qmmSwiGLUInt8G32NAXM128 = try makePSO("qmm_swiglu_int8_g32_nax_m128")
        self.qmmSwiGLUUInt4G32NAX = try makePSO("qmm_swiglu_uint4_g32_nax")
        self.qmmSwiGLUUInt4G32NAXM128 = try makePSO("qmm_swiglu_uint4_g32_nax_m128")
        self.qmvInt8G32 = try makePSO("qmv_int8_g32")
        self.qmvUInt4G32 = try makePSO("qmv_uint4_g32")
        self.qmvSwiGLUInt8G32 = try makePSO("qmv_swiglu_int8_g32")
        self.qmvSwiGLUUInt4G32 = try makePSO("qmv_swiglu_uint4_g32")

        self.attnQKNormMRoPEScatter = try makePSO("attn_qknorm_mrope_scatter")
        self.flashAttn2BidirBackbone = try makePSO("flash_attn2_bidir_backbone")
        self.towerQKVSplit = try makePSO("tower_qkv_split")
        self.flashAttn2TowerWindowed = try makePSO("flash_attn2_tower_windowed")

        self.audioConv2DS2C1 = try makePSO("audio_conv2d_s2_c1")
        self.audioIm2ColS2NHWC = try makePSO("audio_im2col_s2_nhwc")
        self.audioConv3PackValid = try makePSO("audio_conv3_pack_valid")
        self.audioAddSinusoidPos = try makePSO("audio_add_sinusoid_pos")

        self.embedInt8MultimodalScatter = try makePSO("embed_int8_multimodal_scatter")
        self.deepstackVisualAdd = try makePSO("deepstack_visual_add")
        self.fusedAddRMSNorm = try makePSO("fused_add_rmsnorm")
        self.meanPoolVarlen = try makePSO("mean_pool_varlen")
        self.vitAddBilinearPosEmbed = try makePSO("vit_add_bilinear_pos_embed")
        self.layerNormFP32ToFP16 = try makePSO("layernorm_fp32_to_fp16")
        self.bicubicHorizPillow = try makePSO("bicubic_horiz_pillow")
        self.bicubicVertPackPillow = try makePSO("bicubic_vert_pack_pillow")
    }
}

// Byte-exact C-ABI shader parameter structs matching MSL headers

public struct GemmParams {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var epilogueMode: UInt32
    public init(M: UInt32, N: UInt32, K: UInt32, epilogueMode: UInt32) {
        self.M = M; self.N = N; self.K = K; self.epilogueMode = epilogueMode
    }
}

public struct QmmParams {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var addResidual: UInt32
    public init(M: UInt32, N: UInt32, K: UInt32, addResidual: UInt32 = 0) {
        self.M = M; self.N = N; self.K = K; self.addResidual = addResidual
    }
}

public struct VarlenTileDesc {
    public var segStart: UInt32
    public var segEnd: UInt32
    public var q0: UInt32
    public var reserved: UInt32
    public init(segStart: UInt32, segEnd: UInt32, q0: UInt32) {
        self.segStart = segStart; self.segEnd = segEnd; self.q0 = q0; self.reserved = 0
    }

    /// Build exact Br=32 tile descriptors from segment boundaries `[(start, end)]`.
    public static func build(segments: [(Int, Int)], blockRows: Int = 32) -> [VarlenTileDesc] {
        var out = [VarlenTileDesc]()
        for (s0, s1) in segments where s1 > s0 {
            var q = s0
            while q < s1 {
                out.append(VarlenTileDesc(segStart: UInt32(s0), segEnd: UInt32(s1), q0: UInt32(q)))
                q += blockRows
            }
        }
        return out
    }
}

public struct BackboneAttnParams {
    public var S: UInt32
    public var numTiles: UInt32
    public var rmsEps: Float
    public var reserved: UInt32
    public init(S: UInt32, numTiles: UInt32 = 0, rmsEps: Float = 1e-6) {
        self.S = S; self.numTiles = numTiles; self.rmsEps = rmsEps; self.reserved = 0
    }
}

public struct TowerAttnParams {
    public var N: UInt32
    public var numTiles: UInt32
    public var applyRope: UInt32
    public var reserved: UInt32
    public init(N: UInt32, numTiles: UInt32 = 0, applyRope: UInt32 = 1) {
        self.N = N; self.numTiles = numTiles; self.applyRope = applyRope; self.reserved = 0
    }
}

public struct AudioConv1Params {
    public var numChunks: UInt32
    public var inH: UInt32
    public var inW: UInt32
    public var outH: UInt32
    public var outW: UInt32
    public init(numChunks: UInt32, inH: UInt32, inW: UInt32, outH: UInt32, outW: UInt32) {
        self.numChunks = numChunks; self.inH = inH; self.inW = inW; self.outH = outH; self.outW = outW
    }
}

public struct AudioIm2ColParams {
    public var numChunks: UInt32
    public var inH: UInt32
    public var inW: UInt32
    public var outH: UInt32
    public var outW: UInt32
    public var channels: UInt32
    public init(numChunks: UInt32, inH: UInt32, inW: UInt32, outH: UInt32, outW: UInt32, channels: UInt32 = 480) {
        self.numChunks = numChunks; self.inH = inH; self.inW = inW; self.outH = outH; self.outW = outW; self.channels = channels
    }
}

public struct AudioPackValidParams {
    public var totalTokens: UInt32
    public var outH: UInt32
    public var outW: UInt32
    public init(totalTokens: UInt32, outH: UInt32 = 16, outW: UInt32) {
        self.totalTokens = totalTokens; self.outH = outH; self.outW = outW
    }
}

public struct AudioPosParams {
    public var totalTokens: UInt32
    public var dim: UInt32
    public init(totalTokens: UInt32, dim: UInt32 = 1024) {
        self.totalTokens = totalTokens; self.dim = dim
    }
}

public struct EmbedParams {
    public var S: UInt32
    public var H: UInt32
    public init(S: UInt32, H: UInt32 = 2048) {
        self.S = S; self.H = H
    }
}

public struct RmsNormParams {
    public var S: UInt32
    public var H: UInt32
    public var addDelta: UInt32
    public var eps: Float
    public init(S: UInt32, H: UInt32 = 2048, addDelta: UInt32 = 0, eps: Float = 1e-6) {
        self.S = S; self.H = H; self.addDelta = addDelta; self.eps = eps
    }
}

public struct PoolParams {
    public var batchSize: UInt32
    public var H: UInt32
    public init(batchSize: UInt32, H: UInt32 = 2048) {
        self.batchSize = batchSize; self.H = H
    }
}

public struct VitPosParams {
    public var N: UInt32
    public var dim: UInt32
    public init(N: UInt32, dim: UInt32 = 1024) {
        self.N = N; self.dim = dim
    }
}

public struct LayerNormParams {
    public var N: UInt32
    public var dim: UInt32
    public var eps: Float
    public init(N: UInt32, dim: UInt32 = 1024, eps: Float = 1e-6) {
        self.N = N; self.dim = dim; self.eps = eps
    }
}

public struct BicubicPassParams {
    public var inSize: UInt32
    public var outSize: UInt32
    public var otherDim: UInt32
    public var ksize: UInt32
    public var patchW: UInt32
    public var patchH: UInt32
    public init(inSize: UInt32, outSize: UInt32, otherDim: UInt32, ksize: UInt32, patchW: UInt32, patchH: UInt32) {
        self.inSize = inSize; self.outSize = outSize; self.otherDim = otherDim
        self.ksize = ksize; self.patchW = patchW; self.patchH = patchH
    }
}
