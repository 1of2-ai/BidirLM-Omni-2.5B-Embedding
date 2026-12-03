import Foundation
import BidirLMHost
import Metal

/// GPU-resident encoded image embeddings `[numTokens, 2048]` FP16 + 2 DeepStack feature buffers
/// (tapped after ViT blocks 8 and 16), reusable across multiple queries with zero CPU readback!
public struct EncodedImageBuffer: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let deepstack0: MTLBuffer
    public let deepstack1: MTLBuffer
    public let geometry: VisionGeometry
    public let gpuMs: Double
    public var numTokens: Int { geometry.numTokens }
    public var gridTHW: (Int, Int, Int) { geometry.gridTHW }
}

/// Bare-metal 24-block Qwen3-VL Vision Encoder running inside a single `MTLCommandBuffer`:
///   - Lazy scratch allocation (`0 MiB` for text/audio-only workloads)
///   - Dynamic arbitrary `(H, W)` via `VisionGeometry.smartResize` (multiples of 32)
///   - GPU bit-exact Pillow 22-bit BICUBIC resize + merge-block packing
///   - FP16 -> FP32 `mpp::tensor_ops::matmul2d` GEMMs + FP32 residuals & LayerNorm
///   - Unified Metal 4 MPP FlashAttention-2 (8 KB shared memory)
///   - DeepStack taps after ViT blocks 8 and 16 (with post-shuffle `dim=4096` LayerNorm)
public final class MetalVisionEncoder: @unchecked Sendable {
    public struct LayerWeights {
        public let norm1W: Int
        public let norm1B: Int
        public let qkvW: Int
        public let qkvB: Int
        public let projW: Int
        public let projB: Int
        public let norm2W: Int
        public let norm2B: Int
        public let fc1W: Int
        public let fc1B: Int
        public let fc2W: Int
        public let fc2B: Int
    }

    public struct MergerWeights {
        public let normW: Int
        public let normB: Int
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

    private let patchW: Int
    private let patchB: Int
    private let posRaw: Int
    private let layers: [LayerWeights]
    private let merger: MergerWeights
    private let deepstackMergers: [MergerWeights]
    private let deepstackIndexes: [Int]

    // Lazily allocated scratch buffers (0 B until first image encode!)
    private var allocN: Int = 0
    private var rgbBuf: MTLBuffer?
    private var horizBuf: MTLBuffer?
    private var patchesBuf: MTLBuffer?
    private var xFP32: MTLBuffer?
    private var normedFP16: MTLBuffer? // [N, 1024] half == [N/4, 4096] half
    private var qHead: MTLBuffer?
    private var kHead: MTLBuffer?
    private var vHead: MTLBuffer?
    private var attnOutFP16: MTLBuffer?
    private var mlpFP16: MTLBuffer?    // [N, 4096] half (aliases QKV [N, 3072] & merger hidden [N/4, 4096]!)

    // Dynamic host-shared geometry tables (cached by last geometry)
    private var cachedGeom: VisionGeometry?
    private var biIdxBuf: MTLBuffer?
    private var biWBuf: MTLBuffer?
    private var rotCosBuf: MTLBuffer?
    private var rotSinBuf: MTLBuffer?
    private var tileDescBuf: MTLBuffer?
    private var cachedNumTiles: Int = 0

    // Reusable BICUBIC coeff staging buffers (lazy)
    private var hXminBuf: MTLBuffer?
    private var hCntBuf: MTLBuffer?
    private var hCoeffBuf: MTLBuffer?
    private var vXminBuf: MTLBuffer?
    private var vCntBuf: MTLBuffer?
    private var vCoeffBuf: MTLBuffer?
    private var cachedHKey: (Int, Int) = (-1, -1)
    private var cachedVKey: (Int, Int) = (-1, -1)
    private var cachedHKsize: Int = 0
    private var cachedVKsize: Int = 0

    public var allocatedScratchBytes: Int {
        let bufs: [MTLBuffer?] = [
            rgbBuf, horizBuf, patchesBuf, xFP32, normedFP16,
            qHead, kHead, vHead, attnOutFP16, mlpFP16,
            biIdxBuf, biWBuf, rotCosBuf, rotSinBuf, tileDescBuf,
            hXminBuf, hCntBuf, hCoeffBuf, vXminBuf, vCntBuf, vCoeffBuf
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

        self.patchW = try store.tensor("V.patch_embed.w").offset
        self.patchB = try store.tensor("V.patch_embed.b").offset
        self.posRaw = try store.tensor("V.pos_embed.raw").offset

        var lArr = [LayerWeights]()
        for j in 0..<store.manifest.visionConfig.depth {
            lArr.append(LayerWeights(
                norm1W: try store.tensor("V.B\(j).norm1.w").offset,
                norm1B: try store.tensor("V.B\(j).norm1.b").offset,
                qkvW: try store.tensor("V.B\(j).qkv.w").offset,
                qkvB: try store.tensor("V.B\(j).qkv.b").offset,
                projW: try store.tensor("V.B\(j).proj.w").offset,
                projB: try store.tensor("V.B\(j).proj.b").offset,
                norm2W: try store.tensor("V.B\(j).norm2.w").offset,
                norm2B: try store.tensor("V.B\(j).norm2.b").offset,
                fc1W: try store.tensor("V.B\(j).fc1.w").offset,
                fc1B: try store.tensor("V.B\(j).fc1.b").offset,
                fc2W: try store.tensor("V.B\(j).fc2.w").offset,
                fc2B: try store.tensor("V.B\(j).fc2.b").offset
            ))
        }
        self.layers = lArr

        self.merger = MergerWeights(
            normW: try store.tensor("V.merger.norm.w").offset,
            normB: try store.tensor("V.merger.norm.b").offset,
            fc1W: try store.tensor("V.merger.fc1.w").offset,
            fc1B: try store.tensor("V.merger.fc1.b").offset,
            fc2W: try store.tensor("V.merger.fc2.w").offset,
            fc2B: try store.tensor("V.merger.fc2.b").offset
        )

        self.deepstackIndexes = store.manifest.visionConfig.deepstackActiveIndexes
        var dsArr = [MergerWeights]()
        for d in 0..<deepstackIndexes.count {
            dsArr.append(MergerWeights(
                normW: try store.tensor("V.ds\(d).norm.w").offset,
                normB: try store.tensor("V.ds\(d).norm.b").offset,
                fc1W: try store.tensor("V.ds\(d).fc1.w").offset,
                fc1B: try store.tensor("V.ds\(d).fc1.b").offset,
                fc2W: try store.tensor("V.ds\(d).fc2.w").offset,
                fc2B: try store.tensor("V.ds\(d).fc2.b").offset
            ))
        }
        self.deepstackMergers = dsArr
    }

    private func ensurePatchScratch(_ N: Int) {
        guard N > allocN else { return }
        self.allocN = N
        func priv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
        }
        self.patchesBuf = priv(N * 1536 * 2)
        self.xFP32 = priv(N * 1024 * 4)
        self.normedFP16 = priv(N * 1024 * 2)
        self.qHead = priv(16 * N * 64 * 2)
        self.kHead = priv(16 * N * 64 * 2)
        self.vHead = priv(16 * N * 64 * 2)
        self.attnOutFP16 = priv(N * 1024 * 2)
        self.mlpFP16 = priv(N * 4096 * 2)
    }

    private func ensureGeometryTables(_ geom: VisionGeometry) {
        if cachedGeom == geom { return }
        cachedGeom = geom
        let N = geom.numPatches
        let (biIdx, biW) = ImagePreprocess.bilinearPosEmbedTables(geometry: geom)
        let (rotCos, rotSin) = ImagePreprocess.visionRotaryCosSin(geometry: geom)
        let tiles = VarlenTileDesc.build(segments: [(0, N)], blockRows: 32)
        cachedNumTiles = tiles.count

        func ensureShared(_ buf: inout MTLBuffer?, bytes: Int) -> MTLBuffer {
            if let existing = buf, existing.length >= bytes { return existing }
            let created = device.makeBuffer(length: max(bytes, 256), options: .storageModeShared)!
            buf = created
            return created
        }

        let bIdx = ensureShared(&biIdxBuf, bytes: biIdx.count * 4)
        let bW = ensureShared(&biWBuf, bytes: biW.count * 4)
        let rC = ensureShared(&rotCosBuf, bytes: rotCos.count * 4)
        let rS = ensureShared(&rotSinBuf, bytes: rotSin.count * 4)
        let tB = ensureShared(&tileDescBuf, bytes: tiles.count * MemoryLayout<VarlenTileDesc>.stride)

        memcpy(bIdx.contents(), biIdx, biIdx.count * 4)
        memcpy(bW.contents(), biW, biW.count * 4)
        memcpy(rC.contents(), rotCos, rotCos.count * 4)
        memcpy(rS.contents(), rotSin, rotSin.count * 4)
        tiles.withUnsafeBytes { raw in
            _ = memcpy(tB.contents(), raw.baseAddress!, raw.count)
        }
    }

    private func ensureCoeffTables(inW: Int, inH: Int, outW: Int, outH: Int) {
        if cachedHKey != (inW, outW) {
            let tab = ImagePreprocess.precomputeCoeffs(inSize: inW, outSize: outW)
            let xmins = tab.xmins.map { Int32($0) }
            let cnts = tab.counts.map { Int32($0) }
            if hCoeffBuf == nil || hCoeffBuf!.length < tab.coeffs.count * 4 {
                hCoeffBuf = device.makeBuffer(length: max(tab.coeffs.count * 4, 256), options: .storageModeShared)!
            }
            if hXminBuf == nil || hXminBuf!.length < outW * 4 {
                hXminBuf = device.makeBuffer(length: max(outW * 4, 256), options: .storageModeShared)!
                hCntBuf = device.makeBuffer(length: max(outW * 4, 256), options: .storageModeShared)!
            }
            memcpy(hXminBuf!.contents(), xmins, outW * 4)
            memcpy(hCntBuf!.contents(), cnts, outW * 4)
            memcpy(hCoeffBuf!.contents(), tab.coeffs, tab.coeffs.count * 4)
            cachedHKsize = tab.ksize
            cachedHKey = (inW, outW)
        }
        if cachedVKey != (inH, outH) {
            let tab = ImagePreprocess.precomputeCoeffs(inSize: inH, outSize: outH)
            let xmins = tab.xmins.map { Int32($0) }
            let cnts = tab.counts.map { Int32($0) }
            if vCoeffBuf == nil || vCoeffBuf!.length < tab.coeffs.count * 4 {
                vCoeffBuf = device.makeBuffer(length: max(tab.coeffs.count * 4, 256), options: .storageModeShared)!
            }
            if vXminBuf == nil || vXminBuf!.length < outH * 4 {
                vXminBuf = device.makeBuffer(length: max(outH * 4, 256), options: .storageModeShared)!
                vCntBuf = device.makeBuffer(length: max(outH * 4, 256), options: .storageModeShared)!
            }
            memcpy(vXminBuf!.contents(), xmins, outH * 4)
            memcpy(vCntBuf!.contents(), cnts, outH * 4)
            memcpy(vCoeffBuf!.contents(), tab.coeffs, tab.coeffs.count * 4)
            cachedVKsize = tab.ksize
            cachedVKey = (inH, outH)
        }
    }

    @inline(__always)
    private func dispatchGemm(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        B: MTLBuffer, bOff: Int,
        bias: MTLBuffer, biasOff: Int,
        resid: MTLBuffer, residOff: Int = 0,
        outFP32: MTLBuffer,
        outFP16: MTLBuffer,
        M: Int, N: Int, K: Int, mode: UInt32
    ) {
        let useM128 = profile.useNAXKernels && M >= 256
        let bm = useM128 ? 128 : 64
        var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
        enc.setComputePipelineState(useM128 ? pso.gemmFP16MPPM128 : pso.gemmFP16MPP)
        enc.setBuffer(A, offset: aOff, index: 0)
        enc.setBuffer(B, offset: bOff, index: 1)
        enc.setBuffer(bias, offset: biasOff, index: 2)
        enc.setBuffer(resid, offset: residOff, index: 3)
        enc.setBuffer(outFP32, offset: 0, index: 4)
        enc.setBuffer(outFP16, offset: 0, index: 5)
        enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// Encode raw interleaved RGB `[height * width * 3]` into GPU-resident `[numTokens, 2048]` FP16
    /// plus its 2 DeepStack feature buffers (blocks 8 & 16).
    public func encode(
        rgb: [UInt8],
        width: Int,
        height: Int,
        geometry explicitGeometry: VisionGeometry? = nil
    ) throws -> EncodedImageBuffer {
        let geom = explicitGeometry ?? VisionGeometry.smartResize(width: width, height: height)
        let N = geom.numPatches
        let numTokens = geom.numTokens
        let outW = geom.width
        let outH = geom.height

        ensurePatchScratch(N)
        ensureGeometryTables(geom)
        ensureCoeffTables(inW: width, inH: height, outW: outW, outH: outH)

        let rgbBytes = rgb.count
        if rgbBuf == nil || rgbBuf!.length < rgbBytes {
            rgbBuf = device.makeBuffer(length: max(rgbBytes, 256), options: .storageModeShared)!
        }
        let horizBytes = height * outW * 3
        if horizBuf == nil || horizBuf!.length < horizBytes {
            horizBuf = device.makeBuffer(length: max(horizBytes, 256), options: .storageModePrivate)!
        }
        memcpy(rgbBuf!.contents(), rgb, rgbBytes)

        let outBuf = device.makeBuffer(length: max(numTokens * 2048 * 2, 256), options: .storageModeShared)!
        let ds0Buf = device.makeBuffer(length: max(numTokens * 2048 * 2, 256), options: .storageModeShared)!
        let ds1Buf = device.makeBuffer(length: max(numTokens * 2048 * 2, 256), options: .storageModeShared)!
        let dsOuts = [ds0Buf, ds1Buf]

        let W = store.buffer
        let patches = patchesBuf!
        let x32 = xFP32!
        let norm16 = normedFP16!
        let qH = qHead!
        let kH = kHead!
        let vH = vHead!
        let attn16 = attnOutFP16!
        let mlp16 = mlpFP16!
        let tDesc = tileDescBuf!

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder()
        else {
            throw NSError(domain: "BidirLMMetal", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create Metal command buffer"])
        }

        // 1. GPU bit-exact Pillow 22-bit BICUBIC resize + merge-block-major patch packing
        var hp = BicubicPassParams(
            inSize: UInt32(width), outSize: UInt32(outW), otherDim: UInt32(height),
            ksize: UInt32(cachedHKsize), patchW: UInt32(geom.patchW), patchH: UInt32(geom.patchH)
        )
        enc.setComputePipelineState(pso.bicubicHorizPillow)
        enc.setBuffer(rgbBuf!, offset: 0, index: 0)
        enc.setBuffer(hXminBuf!, offset: 0, index: 1)
        enc.setBuffer(hCntBuf!, offset: 0, index: 2)
        enc.setBuffer(hCoeffBuf!, offset: 0, index: 3)
        enc.setBuffer(horizBuf!, offset: 0, index: 4)
        enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
        enc.dispatchThreads(
            MTLSize(width: outW, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )

        var vp = BicubicPassParams(
            inSize: UInt32(height), outSize: UInt32(outH), otherDim: UInt32(outW),
            ksize: UInt32(cachedVKsize), patchW: UInt32(geom.patchW), patchH: UInt32(geom.patchH)
        )
        enc.setComputePipelineState(pso.bicubicVertPackPillow)
        enc.setBuffer(horizBuf!, offset: 0, index: 0)
        enc.setBuffer(vXminBuf!, offset: 0, index: 1)
        enc.setBuffer(vCntBuf!, offset: 0, index: 2)
        enc.setBuffer(vCoeffBuf!, offset: 0, index: 3)
        enc.setBuffer(patches, offset: 0, index: 4)
        enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
        enc.dispatchThreads(
            MTLSize(width: outW, height: outH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )

        // 2. Patch Embed [N, 1536] x [1024, 1536]^T + bias -> x32 [N, 1024] FP32
        dispatchGemm(
            enc: enc, A: patches, B: W, bOff: patchW, bias: W, biasOff: patchB,
            resid: x32, outFP32: x32, outFP16: norm16, M: N, N: 1024, K: 1536, mode: 0
        )

        // 3. Dynamic bilinear pos-embed add
        var posP = VitPosParams(N: UInt32(N), dim: 1024)
        enc.setComputePipelineState(pso.vitAddBilinearPosEmbed)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(W, offset: posRaw, index: 1)
        enc.setBuffer(biIdxBuf!, offset: 0, index: 2)
        enc.setBuffer(biWBuf!, offset: 0, index: 3)
        enc.setBytes(&posP, length: MemoryLayout<VitPosParams>.size, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 8, height: N, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        var lnP1024 = LayerNormParams(N: UInt32(N), dim: 1024, eps: 1e-6)
        var lnP4096 = LayerNormParams(N: UInt32(numTokens), dim: 4096, eps: 1e-6)
        var attnP = TowerAttnParams(N: UInt32(N), numTiles: UInt32(cachedNumTiles), applyRope: 1)

        // 4. 24 Vision Transformer blocks + DeepStack taps after blocks 8 & 16
        for (layerNum, L) in layers.enumerated() {
            // norm1 (FP32 -> FP16)
            enc.setComputePipelineState(pso.layerNormFP32ToFP16)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm1W, index: 1)
            enc.setBuffer(W, offset: L.norm1B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP1024, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // QKV [N, 1024] -> [N, 3072] FP16 (aliased into mlp16)
            dispatchGemm(
                enc: enc, A: norm16, B: W, bOff: L.qkvW, bias: W, biasOff: L.qkvB,
                resid: x32, outFP32: x32, outFP16: mlp16, M: N, N: 3072, K: 1024, mode: 4
            )

            // QKV split + 2D RoPE -> head-major Q/K/V [16, N, 64]
            enc.setComputePipelineState(pso.towerQKVSplit)
            enc.setBuffer(mlp16, offset: 0, index: 0)
            enc.setBuffer(rotCosBuf!, offset: 0, index: 1)
            enc.setBuffer(rotSinBuf!, offset: 0, index: 2)
            enc.setBuffer(qH, offset: 0, index: 3)
            enc.setBuffer(kH, offset: 0, index: 4)
            enc.setBuffer(vH, offset: 0, index: 5)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: N, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            // Bidirectional MPP FlashAttention-2
            enc.setComputePipelineState(pso.flashAttn2TowerWindowed)
            enc.setBuffer(qH, offset: 0, index: 0)
            enc.setBuffer(kH, offset: 0, index: 1)
            enc.setBuffer(vH, offset: 0, index: 2)
            enc.setBuffer(tDesc, offset: 0, index: 3)
            enc.setBuffer(attn16, offset: 0, index: 4)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: cachedNumTiles, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            // Attn proj + residual add -> x32 FP32
            dispatchGemm(
                enc: enc, A: attn16, B: W, bOff: L.projW, bias: W, biasOff: L.projB,
                resid: x32, outFP32: x32, outFP16: norm16, M: N, N: 1024, K: 1024, mode: 2
            )

            // norm2 (FP32 -> FP16)
            enc.setComputePipelineState(pso.layerNormFP32ToFP16)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm2W, index: 1)
            enc.setBuffer(W, offset: L.norm2B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP1024, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // MLP fc1 + gelu_tanh -> mlp16 [N, 4096] FP16
            dispatchGemm(
                enc: enc, A: norm16, B: W, bOff: L.fc1W, bias: W, biasOff: L.fc1B,
                resid: x32, outFP32: x32, outFP16: mlp16, M: N, N: 4096, K: 1024, mode: 1
            )

            // MLP fc2 + residual add -> x32 FP32
            dispatchGemm(
                enc: enc, A: mlp16, B: W, bOff: L.fc2W, bias: W, biasOff: L.fc2B,
                resid: x32, outFP32: x32, outFP16: norm16, M: N, N: 1024, K: 4096, mode: 2
            )

            // DeepStack tap (`use_postshuffle_norm = True` -> LayerNorm(4096) on [numTokens, 4096]!)
            if let dsIdx = deepstackIndexes.firstIndex(of: layerNum), dsIdx < dsOuts.count {
                let dsM = deepstackMergers[dsIdx]
                enc.setComputePipelineState(pso.layerNormFP32ToFP16)
                enc.setBuffer(x32, offset: 0, index: 0)
                enc.setBuffer(W, offset: dsM.normW, index: 1)
                enc.setBuffer(W, offset: dsM.normB, index: 2)
                enc.setBuffer(norm16, offset: 0, index: 3) // [numTokens, 4096] FP16
                enc.setBytes(&lnP4096, length: MemoryLayout<LayerNormParams>.size, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: numTokens, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                dispatchGemm(
                    enc: enc, A: norm16, B: W, bOff: dsM.fc1W, bias: W, biasOff: dsM.fc1B,
                    resid: x32, outFP32: x32, outFP16: mlp16, M: numTokens, N: 4096, K: 4096, mode: 3
                )
                dispatchGemm(
                    enc: enc, A: mlp16, B: W, bOff: dsM.fc2W, bias: W, biasOff: dsM.fc2B,
                    resid: x32, outFP32: x32, outFP16: dsOuts[dsIdx], M: numTokens, N: 2048, K: 4096, mode: 4
                )
            }
        }

        // 5. Final Vision Merger (`use_postshuffle_norm = False` -> LayerNorm(1024) on [N, 1024], view as [numTokens, 4096])
        enc.setComputePipelineState(pso.layerNormFP32ToFP16)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(W, offset: merger.normW, index: 1)
        enc.setBuffer(W, offset: merger.normB, index: 2)
        enc.setBuffer(norm16, offset: 0, index: 3)
        enc.setBytes(&lnP1024, length: MemoryLayout<LayerNormParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        dispatchGemm(
            enc: enc, A: norm16, B: W, bOff: merger.fc1W, bias: W, biasOff: merger.fc1B,
            resid: x32, outFP32: x32, outFP16: mlp16, M: numTokens, N: 4096, K: 4096, mode: 3
        )
        dispatchGemm(
            enc: enc, A: mlp16, B: W, bOff: merger.fc2W, bias: W, biasOff: merger.fc2B,
            resid: x32, outFP32: x32, outFP16: outBuf, M: numTokens, N: 2048, K: 4096, mode: 4
        )

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0

        return EncodedImageBuffer(
            buffer: outBuf,
            deepstack0: ds0Buf,
            deepstack1: ds1Buf,
            geometry: geom,
            gpuMs: gpuMs
        )
    }
}
