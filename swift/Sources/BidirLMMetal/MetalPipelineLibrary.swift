import Foundation
import Metal

/// Shared runtime error type for Metal buffer allocation and GPU command execution failures.
public enum MetalEngineError: Error, LocalizedError {
    case allocationFailed(bytes: Int, label: String)
    case commandBufferFailed(stage: String)
    case gpuExecutionFailed(stage: String, status: MTLCommandBufferStatus, underlying: String?)

    public var errorDescription: String? {
        switch self {
        case .allocationFailed(let bytes, let label):
            return "Metal buffer allocation failed for '\(label)' (\(bytes) bytes)"
        case .commandBufferFailed(let stage):
            return "Failed to create Metal command buffer or encoder during \(stage)"
        case .gpuExecutionFailed(let stage, let status, let err):
            return "Metal GPU execution failed during \(stage) (status=\(status.rawValue)): \(err ?? "unknown error")"
        }
    }
}

/// Precompiled Metal 4.0 + MPP compute pipeline library loaded from `BidirLMShaders.metallib`.
///
/// Compiles only the pipelines needed for the active hardware tier and archive dtypes on startup,
/// compiling Vision/Audio/NAX/uint4 kernels lazily on first demand while exposing
/// `compileAllForVerification()` for exhaustive test & occupancy verification.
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

    /// Complete type-safe catalog of all MSL compute kernels in `BidirLMShaders.metallib`.
    public enum Kernel: String, CaseIterable, Sendable {
        // Dense FP16 Tower MPP
        case gemmFP16MPP = "gemm_fp16_mpp"
        case gemmFP16MPPM128 = "gemm_fp16_mpp_m128"

        // Quantized Tower Int8_g32 MPP (tiled + NAX)
        case qmmTowerInt8G32 = "qmm_tower_int8_g32"
        case qmmTowerInt8G32M128 = "qmm_tower_int8_g32_m128"
        case qmmTowerInt8G32M32 = "qmm_tower_int8_g32_m32"
        case qmmTowerInt8G32M16 = "qmm_tower_int8_g32_m16"
        case qmmTowerInt8G32NAX = "qmm_tower_int8_g32_nax"
        case qmmTowerInt8G32NAXM128 = "qmm_tower_int8_g32_nax_m128"
        case qmmTowerInt8G32NAXM32 = "qmm_tower_int8_g32_nax_m32"
        case qmmTowerInt8G32NAXM16 = "qmm_tower_int8_g32_nax_m16"

        // Backbone Quantized MPP (tiled)
        case qmmInt8G32 = "qmm_int8_g32"
        case qmmInt8G32M128 = "qmm_int8_g32_m128"
        case qmmInt8G32M32 = "qmm_int8_g32_m32"
        case qmmInt8G32M16 = "qmm_int8_g32_m16"
        case qmmUInt4G32 = "qmm_uint4_g32"
        case qmmUInt4G32M128 = "qmm_uint4_g32_m128"
        case qmmUInt4G32M32 = "qmm_uint4_g32_m32"
        case qmmUInt4G32M16 = "qmm_uint4_g32_m16"
        case qmmSwiGLUInt8G32 = "qmm_swiglu_int8_g32"
        case qmmSwiGLUInt8G32M128 = "qmm_swiglu_int8_g32_m128"
        case qmmSwiGLUInt8G32M32 = "qmm_swiglu_int8_g32_m32"
        case qmmSwiGLUInt8G32M16 = "qmm_swiglu_int8_g32_m16"
        case qmmSwiGLUUInt4G32 = "qmm_swiglu_uint4_g32"
        case qmmSwiGLUUInt4G32M128 = "qmm_swiglu_uint4_g32_m128"
        case qmmSwiGLUUInt4G32M32 = "qmm_swiglu_uint4_g32_m32"
        case qmmSwiGLUUInt4G32M16 = "qmm_swiglu_uint4_g32_m16"

        // Backbone Quantized NAX (M5/M6+ native int8/uint4 MPP, BM in {16, 32, 64, 128})
        case qmmInt8G32NAX = "qmm_int8_g32_nax"
        case qmmInt8G32NAXM128 = "qmm_int8_g32_nax_m128"
        case qmmInt8G32NAXM32 = "qmm_int8_g32_nax_m32"
        case qmmInt8G32NAXM16 = "qmm_int8_g32_nax_m16"
        case qmmUInt4G32NAX = "qmm_uint4_g32_nax"
        case qmmUInt4G32NAXM128 = "qmm_uint4_g32_nax_m128"
        case qmmUInt4G32NAXM32 = "qmm_uint4_g32_nax_m32"
        case qmmUInt4G32NAXM16 = "qmm_uint4_g32_nax_m16"
        case qmmSwiGLUInt8G32NAX = "qmm_swiglu_int8_g32_nax"
        case qmmSwiGLUInt8G32NAXM128 = "qmm_swiglu_int8_g32_nax_m128"
        case qmmSwiGLUInt8G32NAXM32 = "qmm_swiglu_int8_g32_nax_m32"
        case qmmSwiGLUInt8G32NAXM16 = "qmm_swiglu_int8_g32_nax_m16"
        case qmmSwiGLUUInt4G32NAX = "qmm_swiglu_uint4_g32_nax"
        case qmmSwiGLUUInt4G32NAXM128 = "qmm_swiglu_uint4_g32_nax_m128"
        case qmmSwiGLUUInt4G32NAXM32 = "qmm_swiglu_uint4_g32_nax_m32"
        case qmmSwiGLUUInt4G32NAXM16 = "qmm_swiglu_uint4_g32_nax_m16"

        // Vectorized GEMV & Multi-Row Batched QMV
        case qmvInt8G32 = "qmv_int8_g32"
        case qmvUInt4G32 = "qmv_uint4_g32"
        case qmvSwiGLUInt8G32 = "qmv_swiglu_int8_g32"
        case qmvSwiGLUUInt4G32 = "qmv_swiglu_uint4_g32"
        case qmvBatchInt8G32 = "qmv_batch_int8_g32"
        case qmvBatchUInt4G32 = "qmv_batch_uint4_g32"
        case qmvBatchSwiGLUInt8G32 = "qmv_batch_swiglu_int8_g32"
        case qmvBatchSwiGLUUInt4G32 = "qmv_batch_swiglu_uint4_g32"

        // FlashAttention.metal
        case attnQKNormMRoPEScatter = "attn_qknorm_mrope_scatter"
        case flashAttn2BidirBackbone = "flash_attn2_bidir_backbone"
        case towerQKVSplit = "tower_qkv_split"
        case flashAttn2TowerWindowed = "flash_attn2_tower_windowed"

        // AudioConv.metal
        case audioConv2DS2C1 = "audio_conv2d_s2_c1"
        case audioIm2ColS2NHWC = "audio_im2col_s2_nhwc"
        case audioConv3PackValid = "audio_conv3_pack_valid"
        case audioAddSinusoidPos = "audio_add_sinusoid_pos"

        // NormAndPreprocess.metal
        case embedInt8MultimodalScatter = "embed_int8_multimodal_scatter"
        case deepstackVisualAdd = "deepstack_visual_add"
        case fusedAddRMSNorm = "fused_add_rmsnorm"
        case meanPoolVarlen = "mean_pool_varlen"
        case vitAddBilinearPosEmbed = "vit_add_bilinear_pos_embed"
        case layerNormFP32ToFP16 = "layernorm_fp32_to_fp16"
        case bicubicHorizPillow = "bicubic_horiz_pillow"
        case bicubicVertPackPillow = "bicubic_vert_pack_pillow"
    }

    public let device: MTLDevice
    public let library: MTLLibrary
    public let loadSeconds: Double

    private let lock = NSLock()
    private var cache: [Kernel: MTLComputePipelineState] = [:]

    public init(
        device: MTLDevice,
        profile: MetalDeviceProfile? = nil,
        warmUpBackbone: Bool = true,
        includeUInt4: Bool = false
    ) throws {
        let t0 = ContinuousClock.now
        guard device.supportsFamily(.metal4) else {
            throw MetalDeviceProfile.ProfileError.metal4Unsupported(device.name)
        }
        self.device = device
        guard let url = Bundle.module.url(forResource: "BidirLMShaders", withExtension: "metallib") else {
            throw PipelineError.metallibNotFound
        }
        let lib = try device.makeLibrary(URL: url)
        self.library = lib

        var initialCache = [Kernel: MTLComputePipelineState]()
        if warmUpBackbone {
            let isNAX = profile?.useNAXKernels ?? device.supportsFamily(.apple10)
            let nativeNAX = profile?.useNativeQuantMPP ?? isNAX
            var warmList: [Kernel] = [
                .embedInt8MultimodalScatter,
                .fusedAddRMSNorm,
                .attnQKNormMRoPEScatter,
                .flashAttn2BidirBackbone,
                .meanPoolVarlen,
                .qmvInt8G32,
                .qmvSwiGLUInt8G32,
            ]
            if isNAX && nativeNAX {
                warmList.append(contentsOf: [
                    .qmmInt8G32NAXM16, .qmmInt8G32NAXM32, .qmmInt8G32NAX,
                    .qmmSwiGLUInt8G32NAXM16, .qmmSwiGLUInt8G32NAXM32, .qmmSwiGLUInt8G32NAX,
                ])
                if includeUInt4 {
                    warmList.append(contentsOf: [
                        .qmvUInt4G32, .qmvSwiGLUUInt4G32,
                        .qmmUInt4G32NAXM16, .qmmUInt4G32NAXM32, .qmmUInt4G32NAX,
                        .qmmSwiGLUUInt4G32NAXM16, .qmmSwiGLUUInt4G32NAXM32, .qmmSwiGLUUInt4G32NAX,
                    ])
                }
            } else {
                warmList.append(contentsOf: [
                    .qmvBatchInt8G32, .qmvBatchSwiGLUInt8G32,
                    .qmmInt8G32M16, .qmmInt8G32M32, .qmmInt8G32,
                    .qmmSwiGLUInt8G32M16, .qmmSwiGLUInt8G32M32, .qmmSwiGLUInt8G32,
                ])
                if includeUInt4 {
                    warmList.append(contentsOf: [
                        .qmvUInt4G32, .qmvSwiGLUUInt4G32,
                        .qmvBatchUInt4G32, .qmvBatchSwiGLUUInt4G32,
                        .qmmUInt4G32M16, .qmmUInt4G32M32, .qmmUInt4G32,
                        .qmmSwiGLUUInt4G32M16, .qmmSwiGLUUInt4G32M32, .qmmSwiGLUUInt4G32,
                    ])
                }
            }
            for k in warmList {
                guard let fn = lib.makeFunction(name: k.rawValue) else {
                    throw PipelineError.missingFunction(k.rawValue)
                }
                initialCache[k] = try device.makeComputePipelineState(function: fn)
            }
        }
        self.cache = initialCache

        let d = ContinuousClock.now - t0
        self.loadSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    public func pso(_ kernel: Kernel) throws -> MTLComputePipelineState {
        lock.lock()
        if let existing = cache[kernel] {
            lock.unlock()
            return existing
        }
        lock.unlock()

        guard let fn = library.makeFunction(name: kernel.rawValue) else {
            throw PipelineError.missingFunction(kernel.rawValue)
        }
        let created = try device.makeComputePipelineState(function: fn)

        lock.lock()
        cache[kernel] = created
        lock.unlock()
        return created
    }

    public var compiledPipelineCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return cache.count
    }

    /// Compile every kernel in `BidirLMShaders.metallib` (used by test/occupancy verification).
    public func compileAllForVerification() throws -> [Kernel: MTLComputePipelineState] {
        var out = [Kernel: MTLComputePipelineState](minimumCapacity: Kernel.allCases.count)
        for k in Kernel.allCases {
            out[k] = try pso(k)
        }
        return out
    }

    // MARK: - Shared Checked Buffer & Command Buffer Helpers

    @inline(__always)
    public static func makeBufferChecked(
        device: MTLDevice,
        length: Int,
        options: MTLResourceOptions,
        label: String
    ) throws -> MTLBuffer {
        let clamped = max(length, 256)
        guard let buf = device.makeBuffer(length: clamped, options: options) else {
            throw MetalEngineError.allocationFailed(bytes: clamped, label: label)
        }
        return buf
    }

    @inline(__always)
    public static func verifyCompleted(_ cmd: MTLCommandBuffer, stage: String) throws -> Double {
        guard cmd.status == .completed else {
            throw MetalEngineError.gpuExecutionFailed(
                stage: stage,
                status: cmd.status,
                underlying: cmd.error?.localizedDescription
            )
        }
        let dt = cmd.gpuEndTime - cmd.gpuStartTime
        return dt > 0 ? dt * 1000.0 : 0.0
    }

    @inline(__always)
    public static func commitAndWait(_ cmd: MTLCommandBuffer, stage: String) throws -> Double {
        cmd.commit()
        cmd.waitUntilCompleted()
        return try verifyCompleted(cmd, stage: stage)
    }
}

// MARK: - Byte-Exact C-ABI Shader Parameter Structs Matching MSL Headers

public struct GemmParams: Sendable {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var epilogueMode: UInt32
    public init(M: UInt32, N: UInt32, K: UInt32, epilogueMode: UInt32) {
        self.M = M; self.N = N; self.K = K; self.epilogueMode = epilogueMode
    }
}

public struct QmmParams: Sendable {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var addResidual: UInt32
    public init(M: UInt32, N: UInt32, K: UInt32, addResidual: UInt32 = 0) {
        self.M = M; self.N = N; self.K = K; self.addResidual = addResidual
    }
}

public struct VarlenTileDesc: Sendable {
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
    public var batchTokens: UInt32
    public var outH: UInt32
    public var outW: UInt32
    public var chunkBase: UInt32
    public var tokenOffset: UInt32
    public init(batchTokens: UInt32, outH: UInt32 = 16, outW: UInt32, chunkBase: UInt32 = 0, tokenOffset: UInt32 = 0) {
        self.batchTokens = batchTokens; self.outH = outH; self.outW = outW
        self.chunkBase = chunkBase; self.tokenOffset = tokenOffset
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
    public var vocabSize: UInt32
    public var reserved: UInt32
    public init(S: UInt32, H: UInt32 = 2048, vocabSize: UInt32 = 151_936) {
        self.S = S; self.H = H; self.vocabSize = vocabSize; self.reserved = 0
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

public struct BicubicPassParams: Sendable {
    public var inSize: UInt32
    public var outSize: UInt32
    public var otherDim: UInt32
    public var ksize: UInt32
    public var patchW: UInt32
    public var patchH: UInt32
    public var patchOffset: UInt32
    public var temporalSlot: UInt32
    public init(
        inSize: UInt32,
        outSize: UInt32,
        otherDim: UInt32,
        ksize: UInt32,
        patchW: UInt32,
        patchH: UInt32,
        patchOffset: UInt32 = 0,
        temporalSlot: UInt32 = 2
    ) {
        self.inSize = inSize; self.outSize = outSize; self.otherDim = otherDim
        self.ksize = ksize; self.patchW = patchW; self.patchH = patchH
        self.patchOffset = patchOffset; self.temporalSlot = temporalSlot
    }
}
