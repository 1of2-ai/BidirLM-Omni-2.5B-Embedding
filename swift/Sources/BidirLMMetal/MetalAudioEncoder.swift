import Foundation
import BidirLMHost
import Metal

/// GPU-resident encoded audio embeddings `[numTokens, 2048]` FP16, reusable across queries with zero CPU readback.
public struct EncodedAudioBuffer: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let numTokens: Int
    public let melFrames: Int
    public let gpuMs: Double
}

/// Bare-metal BidirLM-Omni Audio Encoder (3x stride-2 Conv2d + conv_out + FP32 sinusoid pos +
/// 24 bidirectional Transformer layers + ln_post + proj1/proj2) running inside a single `MTLCommandBuffer`.
///
/// Key properties:
///   - Lazy scratch allocation (`0 MiB` until first audio encode) + `releaseScratch()`
///   - Constant-memory CNN micro-batching (`<= 1..2` chunks in flight at once, ~21–41 MiB max CNN scratch
///     even for multi-minute audio clips)
///   - Dual-dtype support: transparently executes both `int8_g32` and `fp16` tower weight archives
public final class MetalAudioEncoder: @unchecked Sendable {
    public struct LayerWeights {
        public let norm1W: Int
        public let norm1B: Int
        public let qkvW: MetalWeightStore.TowerWeight
        public let qkvB: Int
        public let outW: MetalWeightStore.TowerWeight
        public let outB: Int
        public let norm2W: Int
        public let norm2B: Int
        public let fc1W: MetalWeightStore.TowerWeight
        public let fc1B: Int
        public let fc2W: MetalWeightStore.TowerWeight
        public let fc2B: Int
    }

    internal struct PreparedCPU: Sendable {
        let chunksFP16: [Float16]
        let numChunks: Int
        let maxChunkFrames: Int
        let afterCnnPerChunk: [Int]
        let totalTokens: Int
        let numFrames: Int
        let tokChunk: [Int32]
        let tokPos: [Int32]
        let tiles: [VarlenTileDesc]
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let store: MetalWeightStore
    private let pso: MetalPipelineLibrary
    public let profile: MetalDeviceProfile

    private let conv1W: Int, conv1B: Int
    private let conv2W: Int, conv2B: Int
    private let conv3W: Int, conv3B: Int
    private let convOutW: MetalWeightStore.TowerWeight
    private let layers: [LayerWeights]
    private let lnPostW: Int, lnPostB: Int
    private let proj1W: MetalWeightStore.TowerWeight, proj1B: Int
    private let proj2W: MetalWeightStore.TowerWeight, proj2B: Int

    // Lazily allocated scratch buffers (0 B until first audio encode)
    private var allocTokens: Int = 0
    private var melChunksBuf: MTLBuffer?
    private var conv1Buf: MTLBuffer?    // [batchChunks, 64, 100, 480] half (aliases conv3Buf)
    private var conv2Buf: MTLBuffer?    // [batchChunks, 32, 50, 480] half
    private var im2colBuf: MTLBuffer?   // [batchChunks * 32 * 50, 4320] half
    private var validConvBuf: MTLBuffer?// [T, 7680] half
    private var tokChunkBuf: MTLBuffer? // [T] int32
    private var tokPosBuf: MTLBuffer?   // [T] int32
    private var tileDescBuf: MTLBuffer? // [tiles] VarlenTileDesc

    private var xFP32: MTLBuffer?       // [T, 1024] float
    private var normedFP16: MTLBuffer?  // [T, 1024] half
    private var qHead: MTLBuffer?       // [16, T, 64] half
    private var kHead: MTLBuffer?       // [16, T, 64] half
    private var vHead: MTLBuffer?       // [16, T, 64] half
    private var attnOutFP16: MTLBuffer? // [T, 1024] half
    private var mlpFP16: MTLBuffer?     // [T, 4096] half (aliases QKV [T, 3072] & proj1 [T, 1024])
    private let dummyFloat: MTLBuffer

    public var allocatedScratchBytes: Int {
        let bufs: [MTLBuffer?] = [
            melChunksBuf, conv1Buf, conv2Buf, im2colBuf, validConvBuf,
            tokChunkBuf, tokPosBuf, tileDescBuf, xFP32, normedFP16,
            qHead, kHead, vHead, attnOutFP16, mlpFP16
        ]
        return bufs.compactMap { $0?.length }.reduce(0, +)
    }

    public init(
        device: MTLDevice,
        queue: MTLCommandQueue,
        store: MetalWeightStore,
        pipelines: MetalPipelineLibrary,
        profile: MetalDeviceProfile? = nil
    ) throws {
        self.device = device
        self.queue = queue
        self.store = store
        self.pso = pipelines
        self.profile = try profile ?? MetalDeviceProfile.detect(device: device)
        self.dummyFloat = try MetalPipelineLibrary.makeBufferChecked(
            device: device, length: 256, options: .storageModePrivate, label: "audio.dummyFloat"
        )

        self.conv1W = try store.tensor("A.conv1.w").offset
        self.conv1B = try store.tensor("A.conv1.b").offset
        self.conv2W = try store.tensor("A.conv2.w").offset
        self.conv2B = try store.tensor("A.conv2.b").offset
        self.conv3W = try store.tensor("A.conv3.w").offset
        self.conv3B = try store.tensor("A.conv3.b").offset
        self.convOutW = try store.towerWeight("A.conv_out.w")

        var lArr = [LayerWeights]()
        for j in 0..<store.manifest.audioConfig.encoderLayers {
            lArr.append(LayerWeights(
                norm1W: try store.tensor("A.L\(j).norm1.w").offset,
                norm1B: try store.tensor("A.L\(j).norm1.b").offset,
                qkvW: try store.towerWeight("A.L\(j).qkv.w"),
                qkvB: try store.tensor("A.L\(j).qkv.b").offset,
                outW: try store.towerWeight("A.L\(j).out.w"),
                outB: try store.tensor("A.L\(j).out.b").offset,
                norm2W: try store.tensor("A.L\(j).norm2.w").offset,
                norm2B: try store.tensor("A.L\(j).norm2.b").offset,
                fc1W: try store.towerWeight("A.L\(j).fc1.w"),
                fc1B: try store.tensor("A.L\(j).fc1.b").offset,
                fc2W: try store.towerWeight("A.L\(j).fc2.w"),
                fc2B: try store.tensor("A.L\(j).fc2.b").offset
            ))
        }
        self.layers = lArr

        self.lnPostW = try store.tensor("A.ln_post.w").offset
        self.lnPostB = try store.tensor("A.ln_post.b").offset
        self.proj1W = try store.towerWeight("A.proj1.w")
        self.proj1B = try store.tensor("A.proj1.b").offset
        self.proj2W = try store.towerWeight("A.proj2.w")
        self.proj2B = try store.tensor("A.proj2.b").offset
    }

    /// Free all lazily allocated audio scratch and staging buffers (reclaims memory to 0 B).
    public func releaseScratch() {
        allocTokens = 0
        melChunksBuf = nil
        conv1Buf = nil
        conv2Buf = nil
        im2colBuf = nil
        validConvBuf = nil
        tokChunkBuf = nil
        tokPosBuf = nil
        tileDescBuf = nil
        xFP32 = nil
        normedFP16 = nil
        qHead = nil
        kHead = nil
        vHead = nil
        attnOutFP16 = nil
        mlpFP16 = nil
    }

    internal static func prepareCPU(samples16k: [Float]) throws -> PreparedCPU {
        let (mel, numFrames) = try WhisperMel.extractLogMel(samples16k: samples16k)
        return try prepareLogMelCPU(mel: mel, numFrames: numFrames)
    }

    internal static func prepareLogMelCPU(mel: [Float], numFrames: Int) throws -> PreparedCPU {
        let packed = try WhisperMel.packChunksFP16(mel: mel, numFrames: numFrames)
        let nChunks = packed.numChunks
        let maxChunkFrames = packed.chunkFrames.max() ?? 1
        let T = packed.totalTokens

        var tokChunk = [Int32]()
        var tokPos = [Int32]()
        tokChunk.reserveCapacity(T)
        tokPos.reserveCapacity(T)
        for (c, len) in packed.afterCnnPerChunk.enumerated() {
            for t in 0..<len {
                tokChunk.append(Int32(c))
                tokPos.append(Int32(t))
            }
        }
        // Upstream `BidirLMOmniModel.__init__` forces `audio_config._attn_implementation = "eager"` and
        // `BidirLMOmniAudioEncoder.forward` passes no attention_mask, so self-attention is full bidirectional `[0, T)`.
        let tiles = VarlenTileDesc.build(segments: [(0, T)], blockRows: 32)
        return PreparedCPU(
            chunksFP16: packed.chunksFP16,
            numChunks: nChunks,
            maxChunkFrames: maxChunkFrames,
            afterCnnPerChunk: packed.afterCnnPerChunk,
            totalTokens: T,
            numFrames: numFrames,
            tokChunk: tokChunk,
            tokPos: tokPos,
            tiles: tiles
        )
    }

    private func ensureScratch(chunks: Int, maxChunkFrames: Int, totalTokens: Int, needSharedStaging: Bool) throws {
        let batchChunks = min(chunks, profile.maxAudioConvBatchChunks)
        let h1 = 64
        let w1 = (maxChunkFrames - 1) / 2 + 1
        let h2 = 32
        let w2 = (w1 - 1) / 2 + 1
        let neededMel = chunks * 128 * maxChunkFrames * 2
        let neededC1 = batchChunks * h1 * w1 * 480 * 2
        let neededC2 = batchChunks * h2 * w2 * 480 * 2
        let neededIm2Col = batchChunks * h2 * w2 * 4320 * 2

        if needSharedStaging && (melChunksBuf == nil || melChunksBuf!.length < neededMel) {
            melChunksBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: neededMel, options: .storageModeShared, label: "audio.melChunks")
        }
        if conv1Buf == nil || conv1Buf!.length < neededC1 {
            conv1Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: neededC1, options: .storageModePrivate, label: "audio.conv1")
        }
        if conv2Buf == nil || conv2Buf!.length < neededC2 {
            conv2Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: neededC2, options: .storageModePrivate, label: "audio.conv2")
        }
        if im2colBuf == nil || im2colBuf!.length < neededIm2Col {
            im2colBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: neededIm2Col, options: .storageModePrivate, label: "audio.im2col")
        }

        if totalTokens > allocTokens {
            let T = max(totalTokens, max(64, allocTokens * 2))
            func priv(_ bytes: Int, _ label: String) throws -> MTLBuffer {
                try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModePrivate, label: label)
            }
            func shared(_ bytes: Int, _ label: String) throws -> MTLBuffer {
                try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModeShared, label: label)
            }
            let newValid = try priv(T * 7680 * 2, "audio.validConv")
            let newTokChunk = try shared(T * 4, "audio.tokChunk")
            let newTokPos = try shared(T * 4, "audio.tokPos")
            let newTileDesc = try shared((T + 32) * MemoryLayout<VarlenTileDesc>.stride, "audio.tileDesc")
            let newX32 = try priv(T * 1024 * 4, "audio.xFP32")
            let newNorm16 = try priv(T * 1024 * 2, "audio.normedFP16")
            let newQ = try priv(16 * T * 64 * 2, "audio.qHead")
            let newK = try priv(16 * T * 64 * 2, "audio.kHead")
            let newV = try priv(16 * T * 64 * 2, "audio.vHead")
            let newAttn = try priv(T * 1024 * 2, "audio.attnOutFP16")
            let newMlp = try priv(T * 4096 * 2, "audio.mlpFP16")

            allocTokens = T
            validConvBuf = newValid
            tokChunkBuf = newTokChunk
            tokPosBuf = newTokPos
            tileDescBuf = newTileDesc
            xFP32 = newX32
            normedFP16 = newNorm16
            qHead = newQ
            kHead = newK
            vHead = newV
            attnOutFP16 = newAttn
            mlpFP16 = newMlp
        }
    }

    private func makeDedicatedShared<T>(_ array: [T], label: String) throws -> MTLBuffer {
        let bytes = array.count * MemoryLayout<T>.stride
        let buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModeShared, label: label)
        if bytes > 0 {
            array.withUnsafeBytes { _ = memcpy(buf.contents(), $0.baseAddress!, $0.count) }
        }
        return buf
    }

    @inline(__always)
    private func selectTowerInt8Kernel(M: Int) -> (MetalPipelineLibrary.Kernel, Int) {
        if profile.useNAXKernels && profile.useNativeQuantMPP {
            if M >= 256 { return (.qmmTowerInt8G32NAXM128, 128) }
            if M <= 24 { return (.qmmTowerInt8G32NAXM16, 16) }
            if M <= 48 { return (.qmmTowerInt8G32NAXM32, 32) }
            return (.qmmTowerInt8G32NAX, 64)
        }
        if profile.useNAXKernels && M >= 256 {
            return (.qmmTowerInt8G32M128, 128)
        }
        if M <= 24 { return (.qmmTowerInt8G32M16, 16) }
        if M <= 48 { return (.qmmTowerInt8G32M32, 32) }
        return (.qmmTowerInt8G32, 64)
    }

    @inline(__always)
    private func dispatchGemmFP16(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer,
        bOff: Int,
        bias: MTLBuffer, biasOff: Int,
        resid: MTLBuffer,
        outFP32: MTLBuffer,
        outFP16: MTLBuffer,
        M: Int, N: Int, K: Int, mode: UInt32
    ) throws {
        let useM128 = profile.useNAXKernels && M >= 256
        let bm = useM128 ? 128 : 64
        var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
        enc.setComputePipelineState(try pso.pso(useM128 ? .gemmFP16MPPM128 : .gemmFP16MPP))
        enc.setBuffer(A, offset: 0, index: 0)
        enc.setBuffer(store.buffer, offset: bOff, index: 1)
        enc.setBuffer(bias, offset: biasOff, index: 2)
        enc.setBuffer(resid, offset: 0, index: 3)
        enc.setBuffer(outFP32, offset: 0, index: 4)
        enc.setBuffer(outFP16, offset: 0, index: 5)
        enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    @inline(__always)
    private func dispatchLinear(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer,
        weight: MetalWeightStore.TowerWeight,
        bias: MTLBuffer, biasOff: Int,
        resid: MTLBuffer,
        outFP32: MTLBuffer,
        outFP16: MTLBuffer,
        M: Int, N: Int, K: Int, mode: UInt32
    ) throws {
        switch weight {
        case .fp16(let bOff):
            try dispatchGemmFP16(
                enc: enc, A: A, bOff: bOff, bias: bias, biasOff: biasOff,
                resid: resid, outFP32: outFP32, outFP16: outFP16, M: M, N: N, K: K, mode: mode
            )
        case .int8G32(let qOff, let sOff):
            let (kern, bm) = selectTowerInt8Kernel(M: M)
            var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
            enc.setComputePipelineState(try pso.pso(kern))
            enc.setBuffer(A, offset: 0, index: 0)
            enc.setBuffer(store.buffer, offset: qOff, index: 1)
            enc.setBuffer(store.buffer, offset: sOff, index: 2)
            enc.setBuffer(bias, offset: biasOff, index: 3)
            enc.setBuffer(resid, offset: 0, index: 4)
            enc.setBuffer(outFP32, offset: 0, index: 5)
            enc.setBuffer(outFP16, offset: 0, index: 6)
            enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 7)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    /// Result of enqueuing one or more raw audio clips as memory-bounded batched Audio Transformer passes.
    internal struct BatchSubmission {
        internal struct Slice {
            let outBuf: MTLBuffer
            let tokenOffset: Int
            let numTokens: Int
        }
        internal struct ChunkCommand {
            let commandBuffer: MTLCommandBuffer
            let itemTokens: [(itemIndex: Int, tokens: Int)]
        }
        let slices: [Slice]
        let commands: [ChunkCommand]
    }

    private func encodeClipCNN(
        enc: MTLComputeCommandEncoder,
        prep: PreparedCPU,
        melB: MTLBuffer,
        tokChunkB: MTLBuffer,
        tokPosB: MTLBuffer,
        baseTokenOffset: Int
    ) throws {
        let nChunks = prep.numChunks
        let maxChunkFrames = prep.maxChunkFrames
        let maxBatchChunks = profile.maxAudioConvBatchChunks

        let h1 = 64
        let w1 = (maxChunkFrames - 1) / 2 + 1
        let h2 = 32
        let w2 = (w1 - 1) / 2 + 1
        let h3 = 16
        let w3 = (w2 - 1) / 2 + 1

        let W = store.buffer
        let c1Out = conv1Buf!
        let c2Out = conv2Buf!
        let c3Out = conv1Buf! // conv1Out is dead once conv2 completes inside each micro-batch
        let im2col = im2colBuf!
        let validC = validConvBuf!
        let x32 = xFP32!

        let psoConv1 = try pso.pso(.audioConv2DS2C1)
        let psoIm2Col = try pso.pso(.audioIm2ColS2NHWC)
        let psoPackValid = try pso.pso(.audioConv3PackValid)

        let chunkMelBytes = 128 * maxChunkFrames * 2
        var chunkStart = 0
        var localTokOffset = 0
        while chunkStart < nChunks {
            let batchChunks = min(maxBatchChunks, nChunks - chunkStart)
            var batchTokens = 0
            for c in chunkStart..<(chunkStart + batchChunks) {
                batchTokens += prep.afterCnnPerChunk[c]
            }

            var c1p = AudioConv1Params(numChunks: UInt32(batchChunks), inH: 128, inW: UInt32(maxChunkFrames), outH: UInt32(h1), outW: UInt32(w1))
            enc.setComputePipelineState(psoConv1)
            enc.setBuffer(melB, offset: chunkStart * chunkMelBytes, index: 0)
            enc.setBuffer(W, offset: conv1W, index: 1)
            enc.setBuffer(W, offset: conv1B, index: 2)
            enc.setBuffer(c1Out, offset: 0, index: 3)
            enc.setBytes(&c1p, length: MemoryLayout<AudioConv1Params>.size, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: w1, height: h1, depth: batchChunks),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            var im2p = AudioIm2ColParams(numChunks: UInt32(batchChunks), inH: UInt32(h1), inW: UInt32(w1), outH: UInt32(h2), outW: UInt32(w2))
            enc.setComputePipelineState(psoIm2Col)
            enc.setBuffer(c1Out, offset: 0, index: 0)
            enc.setBuffer(im2col, offset: 0, index: 1)
            enc.setBytes(&im2p, length: MemoryLayout<AudioIm2ColParams>.size, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: h2 * w2, depth: batchChunks),
                threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1)
            )
            try dispatchGemmFP16(
                enc: enc, A: im2col, bOff: conv2W, bias: W, biasOff: conv2B,
                resid: x32, outFP32: x32, outFP16: c2Out, M: batchChunks * h2 * w2, N: 480, K: 4320, mode: 3
            )

            var im3p = AudioIm2ColParams(numChunks: UInt32(batchChunks), inH: UInt32(h2), inW: UInt32(w2), outH: UInt32(h3), outW: UInt32(w3))
            enc.setComputePipelineState(psoIm2Col)
            enc.setBuffer(c2Out, offset: 0, index: 0)
            enc.setBuffer(im2col, offset: 0, index: 1)
            enc.setBytes(&im3p, length: MemoryLayout<AudioIm2ColParams>.size, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: h3 * w3, depth: batchChunks),
                threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1)
            )
            try dispatchGemmFP16(
                enc: enc, A: im2col, bOff: conv3W, bias: W, biasOff: conv3B,
                resid: x32, outFP32: x32, outFP16: c3Out, M: batchChunks * h3 * w3, N: 480, K: 4320, mode: 3
            )

            var pkP = AudioPackValidParams(
                batchTokens: UInt32(batchTokens), outH: 16, outW: UInt32(w3),
                chunkBase: UInt32(chunkStart), tokenOffset: UInt32(baseTokenOffset + localTokOffset)
            )
            enc.setComputePipelineState(psoPackValid)
            enc.setBuffer(c3Out, offset: 0, index: 0)
            enc.setBuffer(tokChunkB, offset: 0, index: 1)
            enc.setBuffer(tokPosB, offset: 0, index: 2)
            enc.setBuffer(validC, offset: 0, index: 3)
            enc.setBytes(&pkP, length: MemoryLayout<AudioPackValidParams>.size, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: 16, height: batchTokens, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1)
            )

            chunkStart += batchChunks
            localTokOffset += batchTokens
        }
    }

    private func encodeAudioTransformer(
        enc: MTLComputeCommandEncoder,
        totalTokens T: Int,
        tokPosB: MTLBuffer,
        tDescB: MTLBuffer,
        numTiles: Int,
        outBuf: MTLBuffer
    ) throws {
        let W = store.buffer
        let validC = validConvBuf!
        let x32 = xFP32!
        let norm16 = normedFP16!
        let qH = qHead!
        let kH = kHead!
        let vH = vHead!
        let attn16 = attnOutFP16!
        let mlp16 = mlpFP16!

        let psoSinusoid = try pso.pso(.audioAddSinusoidPos)
        let psoLN = try pso.pso(.layerNormFP32ToFP16)
        let psoQkvSplit = try pso.pso(.towerQKVSplit)
        let psoAttn = try pso.pso(.flashAttn2TowerWindowed)

        // 4. conv_out [T, 7680] -> [T, 1024] FP32 + per-chunk FP32 sinusoid pos
        try dispatchLinear(
            enc: enc, A: validC, weight: convOutW, bias: dummyFloat, biasOff: 0,
            resid: x32, outFP32: x32, outFP16: norm16, M: T, N: 1024, K: 7680, mode: 5
        )

        var posP = AudioPosParams(totalTokens: UInt32(T), dim: 1024)
        enc.setComputePipelineState(psoSinusoid)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(tokPosB, offset: 0, index: 1)
        enc.setBytes(&posP, length: MemoryLayout<AudioPosParams>.size, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: 4, height: T, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // 5. 24 Bidirectional Audio Transformer Layers (LayerNorm eps=1e-5, exact GELU, no RoPE)
        var lnP = LayerNormParams(N: UInt32(T), dim: 1024, eps: 1e-5)
        var attnP = TowerAttnParams(N: UInt32(T), numTiles: UInt32(numTiles), applyRope: 0)

        for L in layers {
            enc.setComputePipelineState(psoLN)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm1W, index: 1)
            enc.setBuffer(W, offset: L.norm1B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try dispatchLinear(
                enc: enc, A: norm16, weight: L.qkvW, bias: W, biasOff: L.qkvB,
                resid: x32, outFP32: x32, outFP16: mlp16, M: T, N: 3072, K: 1024, mode: 4
            )

            enc.setComputePipelineState(psoQkvSplit)
            enc.setBuffer(mlp16, offset: 0, index: 0)
            enc.setBuffer(dummyFloat, offset: 0, index: 1)
            enc.setBuffer(dummyFloat, offset: 0, index: 2)
            enc.setBuffer(qH, offset: 0, index: 3)
            enc.setBuffer(kH, offset: 0, index: 4)
            enc.setBuffer(vH, offset: 0, index: 5)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(psoAttn)
            enc.setBuffer(qH, offset: 0, index: 0)
            enc.setBuffer(kH, offset: 0, index: 1)
            enc.setBuffer(vH, offset: 0, index: 2)
            enc.setBuffer(tDescB, offset: 0, index: 3)
            enc.setBuffer(attn16, offset: 0, index: 4)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: numTiles, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            try dispatchLinear(
                enc: enc, A: attn16, weight: L.outW, bias: W, biasOff: L.outB,
                resid: x32, outFP32: x32, outFP16: norm16, M: T, N: 1024, K: 1024, mode: 2
            )

            enc.setComputePipelineState(psoLN)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm2W, index: 1)
            enc.setBuffer(W, offset: L.norm2B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try dispatchLinear(
                enc: enc, A: norm16, weight: L.fc1W, bias: W, biasOff: L.fc1B,
                resid: x32, outFP32: x32, outFP16: mlp16, M: T, N: 4096, K: 1024, mode: 3
            )

            try dispatchLinear(
                enc: enc, A: mlp16, weight: L.fc2W, bias: W, biasOff: L.fc2B,
                resid: x32, outFP32: x32, outFP16: norm16, M: T, N: 1024, K: 4096, mode: 2
            )
        }

        // 6. ln_post (eps=1e-5) -> proj1 (exact GELU) -> proj2 -> [T, 2048] FP16
        enc.setComputePipelineState(psoLN)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(W, offset: lnPostW, index: 1)
        enc.setBuffer(W, offset: lnPostB, index: 2)
        enc.setBuffer(norm16, offset: 0, index: 3)
        enc.setBytes(&lnP, length: MemoryLayout<LayerNormParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        try dispatchLinear(
            enc: enc, A: norm16, weight: proj1W, bias: W, biasOff: proj1B,
            resid: x32, outFP32: x32, outFP16: mlp16, M: T, N: 1024, K: 1024, mode: 3
        )
        try dispatchLinear(
            enc: enc, A: mlp16, weight: proj2W, bias: W, biasOff: proj2B,
            resid: x32, outFP32: x32, outFP16: outBuf, M: T, N: 2048, K: 1024, mode: 4
        )
    }

    /// Encode prepared audio into a newly submitted (non-blocking) `MTLCommandBuffer` on `queue`.
    internal func enqueueEncode(
        prepared prep: PreparedCPU,
        useDedicatedStaging: Bool = false
    ) throws -> (commandBuffer: MTLCommandBuffer, outBuf: MTLBuffer) {
        let nChunks = prep.numChunks
        let maxChunkFrames = prep.maxChunkFrames
        let T = prep.totalTokens

        try ensureScratch(chunks: nChunks, maxChunkFrames: maxChunkFrames, totalTokens: T, needSharedStaging: !useDedicatedStaging)

        let melB, tokChunkB, tokPosB, tDescB: MTLBuffer
        if useDedicatedStaging {
            melB = try makeDedicatedShared(prep.chunksFP16, label: "audio.staging.mel")
            tokChunkB = try makeDedicatedShared(prep.tokChunk, label: "audio.staging.tokChunk")
            tokPosB = try makeDedicatedShared(prep.tokPos, label: "audio.staging.tokPos")
            tDescB = try makeDedicatedShared(prep.tiles, label: "audio.staging.tileDescs")
        } else {
            prep.chunksFP16.withUnsafeBytes { _ = memcpy(melChunksBuf!.contents(), $0.baseAddress!, $0.count) }
            memcpy(tokChunkBuf!.contents(), prep.tokChunk, T * 4)
            memcpy(tokPosBuf!.contents(), prep.tokPos, T * 4)
            let tileBytes = prep.tiles.count * MemoryLayout<VarlenTileDesc>.stride
            if tileDescBuf!.length < tileBytes {
                tileDescBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: tileBytes, options: .storageModeShared, label: "audio.tileDesc")
            }
            prep.tiles.withUnsafeBytes { _ = memcpy(tileDescBuf!.contents(), $0.baseAddress!, $0.count) }
            melB = melChunksBuf!
            tokChunkB = tokChunkBuf!
            tokPosB = tokPosBuf!
            tDescB = tileDescBuf!
        }

        let outBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: T * 2048 * 2, options: .storageModeShared, label: "audio.out")

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder()
        else {
            throw MetalEngineError.commandBufferFailed(stage: "MetalAudioEncoder.encode")
        }

        try encodeClipCNN(enc: enc, prep: prep, melB: melB, tokChunkB: tokChunkB, tokPosB: tokPosB, baseTokenOffset: 0)
        try encodeAudioTransformer(enc: enc, totalTokens: T, tokPosB: tokPosB, tDescB: tDescB, numTiles: prep.tiles.count, outBuf: outBuf)

        enc.endEncoding()
        cmd.commit()
        return (cmd, outBuf)
    }

    /// Encode multiple audio clips in memory-bounded batched Audio Transformer passes: each clip runs its
    /// own exact-width CNN micro-batch directly into `validConvBuf[tokOffset...]`, then all clips share
    /// ONE 24-layer Transformer + projection pass with per-clip `VarlenTileDesc` attention isolation.
    internal func enqueueEncodeBatch(prepared items: [PreparedCPU]) throws -> BatchSubmission {
        guard !items.isEmpty else { return BatchSubmission(slices: [], commands: []) }
        if items.count == 1 {
            let item = items[0]
            let (cmd, outBuf) = try enqueueEncode(prepared: item, useDedicatedStaging: false)
            return BatchSubmission(
                slices: [BatchSubmission.Slice(outBuf: outBuf, tokenOffset: 0, numTokens: item.totalTokens)],
                commands: [BatchSubmission.ChunkCommand(commandBuffer: cmd, itemTokens: [(0, item.totalTokens)])]
            )
        }

        let maxBatchTokens = profile.workingSetGiB <= 16.0 ? 1024 : 2048
        var slices = [BatchSubmission.Slice]()
        slices.reserveCapacity(items.count)
        var commands = [BatchSubmission.ChunkCommand]()

        var idx = 0
        while idx < items.count {
            var chunkIndices = [Int]()
            var chunkTokens = 0
            var maxClipChunks = 1
            var maxClipFrames = 1
            while idx < items.count {
                let t = items[idx].totalTokens
                if !chunkIndices.isEmpty && (chunkTokens + t) > maxBatchTokens {
                    break
                }
                chunkIndices.append(idx)
                chunkTokens += t
                maxClipChunks = max(maxClipChunks, items[idx].numChunks)
                maxClipFrames = max(maxClipFrames, items[idx].maxChunkFrames)
                idx += 1
            }

            if chunkIndices.count == 1 {
                let itemIdx = chunkIndices[0]
                let item = items[itemIdx]
                let (cmd, outBuf) = try enqueueEncode(prepared: item, useDedicatedStaging: true)
                slices.append(BatchSubmission.Slice(outBuf: outBuf, tokenOffset: 0, numTokens: item.totalTokens))
                commands.append(BatchSubmission.ChunkCommand(commandBuffer: cmd, itemTokens: [(itemIdx, item.totalTokens)]))
                continue
            }

            try ensureScratch(chunks: maxClipChunks, maxChunkFrames: maxClipFrames, totalTokens: chunkTokens, needSharedStaging: false)

            var allTokChunk = [Int32](); allTokChunk.reserveCapacity(chunkTokens)
            var allTokPos = [Int32](); allTokPos.reserveCapacity(chunkTokens)
            var allTiles = [VarlenTileDesc]()
            var itemTokens = [(itemIndex: Int, tokens: Int)]()
            itemTokens.reserveCapacity(chunkIndices.count)

            var runningTokOff = 0
            for itemIdx in chunkIndices {
                let item = items[itemIdx]
                allTokChunk.append(contentsOf: item.tokChunk)
                allTokPos.append(contentsOf: item.tokPos)
                let off32 = UInt32(runningTokOff)
                for t in item.tiles {
                    allTiles.append(VarlenTileDesc(
                        segStart: t.segStart + off32,
                        segEnd: t.segEnd + off32,
                        q0: t.q0 + off32
                    ))
                }
                itemTokens.append((itemIdx, item.totalTokens))
                runningTokOff += item.totalTokens
            }

            let tokChunkB = try makeDedicatedShared(allTokChunk, label: "audio.batch.tokChunk")
            let tokPosB = try makeDedicatedShared(allTokPos, label: "audio.batch.tokPos")
            let tDescB = try makeDedicatedShared(allTiles, label: "audio.batch.tileDesc")
            let outBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: chunkTokens * 2048 * 2, options: .storageModeShared, label: "audio.batch.out")

            guard let cmd = queue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder()
            else {
                throw MetalEngineError.commandBufferFailed(stage: "MetalAudioEncoder.encodeBatch")
            }

            var tokOff = 0
            for itemIdx in chunkIndices {
                let prep = items[itemIdx]
                let melB = try makeDedicatedShared(prep.chunksFP16, label: "audio.batch.mel")
                try encodeClipCNN(enc: enc, prep: prep, melB: melB, tokChunkB: tokChunkB, tokPosB: tokPosB, baseTokenOffset: tokOff)
                slices.append(BatchSubmission.Slice(outBuf: outBuf, tokenOffset: tokOff, numTokens: prep.totalTokens))
                tokOff += prep.totalTokens
            }

            try encodeAudioTransformer(
                enc: enc, totalTokens: chunkTokens,
                tokPosB: tokPosB, tDescB: tDescB, numTiles: allTiles.count, outBuf: outBuf
            )

            enc.endEncoding()
            cmd.commit()
            commands.append(BatchSubmission.ChunkCommand(commandBuffer: cmd, itemTokens: itemTokens))
        }

        return BatchSubmission(slices: slices, commands: commands)
    }

    /// Encode mono 16 kHz Float32 audio samples into GPU-resident `[numTokens, 2048]` FP16 embeddings.
    public func encode(samples16k: [Float]) throws -> EncodedAudioBuffer {
        let prep = try Self.prepareCPU(samples16k: samples16k)
        let (cmd, outBuf) = try enqueueEncode(prepared: prep, useDedicatedStaging: false)
        cmd.waitUntilCompleted()
        let gpuMs = try MetalPipelineLibrary.verifyCompleted(cmd, stage: "MetalAudioEncoder.encode")
        return EncodedAudioBuffer(buffer: outBuf, numTokens: prep.totalTokens, melFrames: prep.numFrames, gpuMs: gpuMs)
    }

    /// Encode pre-extracted Whisper 128-bin log-mel `[128, numFrames]` Float32 into GPU-resident `[numTokens, 2048]` FP16.
    public func encodeLogMel(mel: [Float], numFrames: Int) throws -> EncodedAudioBuffer {
        let prep = try Self.prepareLogMelCPU(mel: mel, numFrames: numFrames)
        let (cmd, outBuf) = try enqueueEncode(prepared: prep, useDedicatedStaging: false)
        cmd.waitUntilCompleted()
        let gpuMs = try MetalPipelineLibrary.verifyCompleted(cmd, stage: "MetalAudioEncoder.encodeLogMel")
        return EncodedAudioBuffer(buffer: outBuf, numTokens: prep.totalTokens, melFrames: prep.numFrames, gpuMs: gpuMs)
    }
}
