import Foundation
import BidirLMHost
import Metal

/// GPU-resident encoded audio embeddings `[numTokens, 2048]` FP16, reusable across queries with zero CPU readback!
public struct EncodedAudioBuffer: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let numTokens: Int
    public let melFrames: Int
    public let gpuMs: Double
}

/// Bare-metal BidirLM-Omni Audio Encoder (3x stride-2 Conv2d + conv_out + FP32 sinusoid pos +
/// 24 windowed bidirectional Transformer layers + ln_post + proj1/proj2) running inside a single `MTLCommandBuffer`.
///
/// Lazily allocates GPU scratch buffers (`0 MiB` until first audio encode!).
public final class MetalAudioEncoder: @unchecked Sendable {
    public struct LayerWeights {
        public let norm1W: Int
        public let norm1B: Int
        public let qkvW: Int
        public let qkvB: Int
        public let outW: Int
        public let outB: Int
        public let norm2W: Int
        public let norm2B: Int
        public let fc1W: Int
        public let fc1B: Int
        public let fc2W: Int
        public let fc2B: Int
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let store: MetalWeightStore
    private let pso: MetalPipelineLibrary
    public let profile: MetalDeviceProfile

    private let conv1W: Int, conv1B: Int
    private let conv2W: Int, conv2B: Int
    private let conv3W: Int, conv3B: Int
    private let convOutW: Int
    private let layers: [LayerWeights]
    private let lnPostW: Int, lnPostB: Int
    private let proj1W: Int, proj1B: Int
    private let proj2W: Int, proj2B: Int

    // Lazily allocated scratch buffers (0 B until first audio encode!)
    private var allocChunks: Int = 0
    private var allocTokens: Int = 0
    private var melChunksBuf: MTLBuffer?
    private var conv1Buf: MTLBuffer?    // [C, 64, 100, 480] half (also aliases conv3Buf!)
    private var conv2Buf: MTLBuffer?    // [C, 32, 50, 480] half
    private var im2colBuf: MTLBuffer?   // [C * 32 * 50, 4320] half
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
    private var mlpFP16: MTLBuffer?     // [T, 4096] half (aliases QKV [T, 3072] & proj1 [T, 1024]!)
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
        self.dummyFloat = device.makeBuffer(length: 256, options: .storageModePrivate)!

        self.conv1W = try store.tensor("A.conv1.w").offset
        self.conv1B = try store.tensor("A.conv1.b").offset
        self.conv2W = try store.tensor("A.conv2.w").offset
        self.conv2B = try store.tensor("A.conv2.b").offset
        self.conv3W = try store.tensor("A.conv3.w").offset
        self.conv3B = try store.tensor("A.conv3.b").offset
        self.convOutW = try store.tensor("A.conv_out.w").offset

        var lArr = [LayerWeights]()
        for j in 0..<store.manifest.audioConfig.encoderLayers {
            lArr.append(LayerWeights(
                norm1W: try store.tensor("A.L\(j).norm1.w").offset,
                norm1B: try store.tensor("A.L\(j).norm1.b").offset,
                qkvW: try store.tensor("A.L\(j).qkv.w").offset,
                qkvB: try store.tensor("A.L\(j).qkv.b").offset,
                outW: try store.tensor("A.L\(j).out.w").offset,
                outB: try store.tensor("A.L\(j).out.b").offset,
                norm2W: try store.tensor("A.L\(j).norm2.w").offset,
                norm2B: try store.tensor("A.L\(j).norm2.b").offset,
                fc1W: try store.tensor("A.L\(j).fc1.w").offset,
                fc1B: try store.tensor("A.L\(j).fc1.b").offset,
                fc2W: try store.tensor("A.L\(j).fc2.w").offset,
                fc2B: try store.tensor("A.L\(j).fc2.b").offset
            ))
        }
        self.layers = lArr

        self.lnPostW = try store.tensor("A.ln_post.w").offset
        self.lnPostB = try store.tensor("A.ln_post.b").offset
        self.proj1W = try store.tensor("A.proj1.w").offset
        self.proj1B = try store.tensor("A.proj1.b").offset
        self.proj2W = try store.tensor("A.proj2.w").offset
        self.proj2B = try store.tensor("A.proj2.b").offset
    }

    private func ensureScratch(chunks: Int, maxChunkFrames: Int, totalTokens: Int) {
        let h1 = 64
        let w1 = (maxChunkFrames - 1) / 2 + 1
        let h2 = 32
        let w2 = (w1 - 1) / 2 + 1
        let neededMel = chunks * 128 * maxChunkFrames * 2
        let neededC1 = chunks * h1 * w1 * 480 * 2
        let neededC2 = chunks * h2 * w2 * 480 * 2
        let neededIm2Col = chunks * h2 * w2 * 4320 * 2

        if melChunksBuf == nil || melChunksBuf!.length < neededMel {
            melChunksBuf = device.makeBuffer(length: max(neededMel, 256), options: .storageModeShared)!
        }
        if conv1Buf == nil || conv1Buf!.length < neededC1 {
            conv1Buf = device.makeBuffer(length: max(neededC1, 256), options: .storageModePrivate)!
        }
        if conv2Buf == nil || conv2Buf!.length < neededC2 {
            conv2Buf = device.makeBuffer(length: max(neededC2, 256), options: .storageModePrivate)!
        }
        if im2colBuf == nil || im2colBuf!.length < neededIm2Col {
            im2colBuf = device.makeBuffer(length: max(neededIm2Col, 256), options: .storageModePrivate)!
        }
        allocChunks = max(allocChunks, chunks)

        if totalTokens > allocTokens {
            let T = max(totalTokens, max(64, allocTokens * 2))
            allocTokens = T
            func priv(_ bytes: Int) -> MTLBuffer {
                device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
            }
            func shared(_ bytes: Int) -> MTLBuffer {
                device.makeBuffer(length: max(bytes, 256), options: .storageModeShared)!
            }
            validConvBuf = priv(T * 7680 * 2)
            tokChunkBuf = shared(T * 4)
            tokPosBuf = shared(T * 4)
            tileDescBuf = shared((T + 32) * MemoryLayout<VarlenTileDesc>.stride)
            xFP32 = priv(T * 1024 * 4)
            normedFP16 = priv(T * 1024 * 2)
            qHead = priv(16 * T * 64 * 2)
            kHead = priv(16 * T * 64 * 2)
            vHead = priv(16 * T * 64 * 2)
            attnOutFP16 = priv(T * 1024 * 2)
            mlpFP16 = priv(T * 4096 * 2)
        }
    }

    @inline(__always)
    private func dispatchGemm(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer,
        B: MTLBuffer, bOff: Int,
        bias: MTLBuffer, biasOff: Int,
        resid: MTLBuffer,
        outFP32: MTLBuffer,
        outFP16: MTLBuffer,
        M: Int, N: Int, K: Int, mode: UInt32
    ) {
        let useM128 = profile.useNAXKernels && M >= 256
        let bm = useM128 ? 128 : 64
        var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
        enc.setComputePipelineState(useM128 ? pso.gemmFP16MPPM128 : pso.gemmFP16MPP)
        enc.setBuffer(A, offset: 0, index: 0)
        enc.setBuffer(B, offset: bOff, index: 1)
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

    /// Encode mono 16 kHz Float32 audio samples into GPU-resident `[numTokens, 2048]` FP16 embeddings.
    public func encode(samples16k: [Float]) throws -> EncodedAudioBuffer {
        let (mel, numFrames) = try WhisperMel.extractLogMel(samples16k: samples16k)
        return try encodeLogMel(mel: mel, numFrames: numFrames)
    }

    /// Encode pre-extracted Whisper 128-bin log-mel `[128, numFrames]` Float32 into GPU-resident `[numTokens, 2048]` FP16.
    public func encodeLogMel(mel: [Float], numFrames: Int) throws -> EncodedAudioBuffer {
        let packed = try WhisperMel.packChunksFP16(mel: mel, numFrames: numFrames)
        let nChunks = packed.numChunks
        let maxChunkFrames = packed.chunkFrames.max() ?? 1
        let T = packed.totalTokens

        ensureScratch(chunks: nChunks, maxChunkFrames: maxChunkFrames, totalTokens: T)

        // Upload chunked mel FP16
        packed.chunksFP16.withUnsafeBytes { raw in
            _ = memcpy(melChunksBuf!.contents(), raw.baseAddress!, raw.count)
        }

        // Build per-token (chunkIdx, posInChunk) tables matching `padded_embed[padded_mask_after_cnn]`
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
        memcpy(tokChunkBuf!.contents(), tokChunk, T * 4)
        memcpy(tokPosBuf!.contents(), tokPos, T * 4)

        // Upstream `BidirLMOmniModel.__init__` forces `audio_config._attn_implementation = "eager"` and
        // `BidirLMOmniAudioEncoder.forward` calls `encoder_layer(hidden_states, cu_seqlens)` without an
        // attention_mask, so upstream audio self-attention is full bidirectional across `[0, T)`.
        let tiles = VarlenTileDesc.build(segments: [(0, T)], blockRows: 32)
        if tileDescBuf!.length < tiles.count * MemoryLayout<VarlenTileDesc>.stride {
            tileDescBuf = device.makeBuffer(length: tiles.count * MemoryLayout<VarlenTileDesc>.stride, options: .storageModeShared)!
        }
        tiles.withUnsafeBytes { raw in
            _ = memcpy(tileDescBuf!.contents(), raw.baseAddress!, raw.count)
        }

        let outBuf = device.makeBuffer(length: max(T * 2048 * 2, 256), options: .storageModeShared)!

        let h1 = 64
        let w1 = (maxChunkFrames - 1) / 2 + 1
        let h2 = 32
        let w2 = (w1 - 1) / 2 + 1
        let h3 = 16
        let w3 = (w2 - 1) / 2 + 1

        let W = store.buffer
        let c1Out = conv1Buf!
        let c2Out = conv2Buf!
        let c3Out = conv1Buf! // conv1Out is dead once conv2 completes!
        let im2col = im2colBuf!
        let validC = validConvBuf!
        let x32 = xFP32!
        let norm16 = normedFP16!
        let qH = qHead!
        let kH = kHead!
        let vH = vHead!
        let attn16 = attnOutFP16!
        let mlp16 = mlpFP16!

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder()
        else {
            throw NSError(domain: "BidirLMMetal", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create Metal command buffer"])
        }

        // 1. Conv2d #1 (1 -> 480, k=3, s=2, p=1) + bias + exact GELU -> NHWC [C, 64, w1, 480]
        var c1p = AudioConv1Params(numChunks: UInt32(nChunks), inH: 128, inW: UInt32(maxChunkFrames), outH: UInt32(h1), outW: UInt32(w1))
        enc.setComputePipelineState(pso.audioConv2DS2C1)
        enc.setBuffer(melChunksBuf!, offset: 0, index: 0)
        enc.setBuffer(W, offset: conv1W, index: 1)
        enc.setBuffer(W, offset: conv1B, index: 2)
        enc.setBuffer(c1Out, offset: 0, index: 3)
        enc.setBytes(&c1p, length: MemoryLayout<AudioConv1Params>.size, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: w1, height: h1, depth: nChunks),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // 2. Conv2d #2 (480 -> 480, k=3, s=2, p=1) via NHWC im2col + gemm_fp16_mpp (mode 3: fp16 + bias + gelu_exact)
        var im2p = AudioIm2ColParams(numChunks: UInt32(nChunks), inH: UInt32(h1), inW: UInt32(w1), outH: UInt32(h2), outW: UInt32(w2))
        enc.setComputePipelineState(pso.audioIm2ColS2NHWC)
        enc.setBuffer(c1Out, offset: 0, index: 0)
        enc.setBuffer(im2col, offset: 0, index: 1)
        enc.setBytes(&im2p, length: MemoryLayout<AudioIm2ColParams>.size, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: h2 * w2, depth: nChunks),
            threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1)
        )
        dispatchGemm(
            enc: enc, A: im2col, B: W, bOff: conv2W, bias: W, biasOff: conv2B,
            resid: x32, outFP32: x32, outFP16: c2Out, M: nChunks * h2 * w2, N: 480, K: 4320, mode: 3
        )

        // 3. Conv2d #3 (480 -> 480, k=3, s=2, p=1) via NHWC im2col + gemm_fp16_mpp -> c3Out (aliases c1Out!)
        var im3p = AudioIm2ColParams(numChunks: UInt32(nChunks), inH: UInt32(h2), inW: UInt32(w2), outH: UInt32(h3), outW: UInt32(w3))
        enc.setComputePipelineState(pso.audioIm2ColS2NHWC)
        enc.setBuffer(c2Out, offset: 0, index: 0)
        enc.setBuffer(im2col, offset: 0, index: 1)
        enc.setBytes(&im3p, length: MemoryLayout<AudioIm2ColParams>.size, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: h3 * w3, depth: nChunks),
            threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1)
        )
        dispatchGemm(
            enc: enc, A: im2col, B: W, bOff: conv3W, bias: W, biasOff: conv3B,
            resid: x32, outFP32: x32, outFP16: c3Out, M: nChunks * h3 * w3, N: 480, K: 4320, mode: 3
        )

        // 4. Pack valid frames [totalTokens, 7680] FP16 -> conv_out [T, 1024] FP32 + per-chunk FP32 sinusoid pos!
        var pkP = AudioPackValidParams(totalTokens: UInt32(T), outH: 16, outW: UInt32(w3))
        enc.setComputePipelineState(pso.audioConv3PackValid)
        enc.setBuffer(c3Out, offset: 0, index: 0)
        enc.setBuffer(tokChunkBuf!, offset: 0, index: 1)
        enc.setBuffer(tokPosBuf!, offset: 0, index: 2)
        enc.setBuffer(validC, offset: 0, index: 3)
        enc.setBytes(&pkP, length: MemoryLayout<AudioPackValidParams>.size, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 16, height: T, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1)
        )

        dispatchGemm(
            enc: enc, A: validC, B: W, bOff: convOutW, bias: dummyFloat, biasOff: 0,
            resid: x32, outFP32: x32, outFP16: norm16, M: T, N: 1024, K: 7680, mode: 5
        )

        var posP = AudioPosParams(totalTokens: UInt32(T), dim: 1024)
        enc.setComputePipelineState(pso.audioAddSinusoidPos)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(tokPosBuf!, offset: 0, index: 1)
        enc.setBytes(&posP, length: MemoryLayout<AudioPosParams>.size, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: 4, height: T, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // 5. 24 Windowed Bidirectional Audio Transformer Layers (LayerNorm eps=1e-5, exact GELU, no RoPE)
        var lnP = LayerNormParams(N: UInt32(T), dim: 1024, eps: 1e-5)
        var attnP = TowerAttnParams(N: UInt32(T), numTiles: UInt32(tiles.count), applyRope: 0)

        for L in layers {
            // self_attn_layer_norm (FP32 -> FP16)
            enc.setComputePipelineState(pso.layerNormFP32ToFP16)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm1W, index: 1)
            enc.setBuffer(W, offset: L.norm1B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // Fused QKV [T, 3072] FP16 (aliased into mlp16)
            dispatchGemm(
                enc: enc, A: norm16, B: W, bOff: L.qkvW, bias: W, biasOff: L.qkvB,
                resid: x32, outFP32: x32, outFP16: mlp16, M: T, N: 3072, K: 1024, mode: 4
            )

            // QKV split (no RoPE) -> head-major [16, T, 64]
            enc.setComputePipelineState(pso.towerQKVSplit)
            enc.setBuffer(mlp16, offset: 0, index: 0)
            enc.setBuffer(dummyFloat, offset: 0, index: 1)
            enc.setBuffer(dummyFloat, offset: 0, index: 2)
            enc.setBuffer(qH, offset: 0, index: 3)
            enc.setBuffer(kH, offset: 0, index: 4)
            enc.setBuffer(vH, offset: 0, index: 5)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            // Windowed bidirectional MPP FlashAttention-2
            enc.setComputePipelineState(pso.flashAttn2TowerWindowed)
            enc.setBuffer(qH, offset: 0, index: 0)
            enc.setBuffer(kH, offset: 0, index: 1)
            enc.setBuffer(vH, offset: 0, index: 2)
            enc.setBuffer(tileDescBuf!, offset: 0, index: 3)
            enc.setBuffer(attn16, offset: 0, index: 4)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: tiles.count, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            // out_proj + residual add -> x32 FP32
            dispatchGemm(
                enc: enc, A: attn16, B: W, bOff: L.outW, bias: W, biasOff: L.outB,
                resid: x32, outFP32: x32, outFP16: norm16, M: T, N: 1024, K: 1024, mode: 2
            )

            // final_layer_norm (FP32 -> FP16)
            enc.setComputePipelineState(pso.layerNormFP32ToFP16)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm2W, index: 1)
            enc.setBuffer(W, offset: L.norm2B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // fc1 + exact GELU -> mlp16 [T, 4096] FP16
            dispatchGemm(
                enc: enc, A: norm16, B: W, bOff: L.fc1W, bias: W, biasOff: L.fc1B,
                resid: x32, outFP32: x32, outFP16: mlp16, M: T, N: 4096, K: 1024, mode: 3
            )

            // fc2 + residual add -> x32 FP32
            dispatchGemm(
                enc: enc, A: mlp16, B: W, bOff: L.fc2W, bias: W, biasOff: L.fc2B,
                resid: x32, outFP32: x32, outFP16: norm16, M: T, N: 1024, K: 4096, mode: 2
            )
        }

        // 6. ln_post (eps=1e-5) -> proj1 (exact GELU) -> proj2 -> [T, 2048] FP16
        enc.setComputePipelineState(pso.layerNormFP32ToFP16)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(W, offset: lnPostW, index: 1)
        enc.setBuffer(W, offset: lnPostB, index: 2)
        enc.setBuffer(norm16, offset: 0, index: 3)
        enc.setBytes(&lnP, length: MemoryLayout<LayerNormParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        dispatchGemm(
            enc: enc, A: norm16, B: W, bOff: proj1W, bias: W, biasOff: proj1B,
            resid: x32, outFP32: x32, outFP16: mlp16, M: T, N: 1024, K: 1024, mode: 3
        )
        dispatchGemm(
            enc: enc, A: mlp16, B: W, bOff: proj2W, bias: W, biasOff: proj2B,
            resid: x32, outFP32: x32, outFP16: outBuf, M: T, N: 2048, K: 1024, mode: 4
        )

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0

        return EncodedAudioBuffer(buffer: outBuf, numTokens: T, melFrames: numFrames, gpuMs: gpuMs)
    }
}
