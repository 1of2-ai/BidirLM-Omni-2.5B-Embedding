import Foundation
import BidirLMHost
import Metal

/// GPU-resident encoded image embeddings `[numTokens, 2048]` FP16 + 2 DeepStack feature buffers
/// (tapped after ViT blocks 8 and 16), reusable across multiple queries with zero CPU readback.
public struct EncodedImageBuffer: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let deepstack0: MTLBuffer
    public let deepstack1: MTLBuffer
    public let geometry: VisionGeometry
    public let gpuMs: Double
    public var numTokens: Int { geometry.numTokens }
    public var gridTHW: (Int, Int, Int) { geometry.gridTHW }
}

/// GPU-resident encoded video embeddings `[numTokens, 2048]` FP16 + 2 DeepStack feature buffers
/// (tapped after ViT blocks 8 and 16), reusable across multiple queries with zero CPU readback.
public struct EncodedVideoBuffer: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let deepstack0: MTLBuffer
    public let deepstack1: MTLBuffer
    public let geometry: VideoGeometry
    public let sliceTimestamps: [Double]
    public let gpuMs: Double
    public var numTokens: Int { geometry.numTokens }
    public var gridTHW: (Int, Int, Int) { geometry.gridTHW }
}

/// Bare-metal 24-block Qwen3-VL Vision Encoder running inside a single `MTLCommandBuffer`
/// (supporting both single images and multi-frame videos with temporal patch size 2):
///   - Lazy scratch allocation (`0 MiB` for text/audio-only workloads) + `releaseScratch()`
///   - Dual-dtype support: transparently runs both `int8_g32` and `fp16` tower weight archives
///   - Dynamic arbitrary `(H, W)` via `VisionGeometry.smartResize` (multiples of 32)
///   - GPU bit-exact Pillow 22-bit BICUBIC resize + merge-block packing
///   - Unified Metal 4 MPP FlashAttention-2 (8 KB shared memory)
///   - DeepStack taps after ViT blocks 8 and 16 (with post-shuffle `dim=4096` LayerNorm)
public final class MetalVisionEncoder: @unchecked Sendable {
    public struct LayerWeights {
        public let norm1W: Int
        public let norm1B: Int
        public let qkvW: MetalWeightStore.TowerWeight
        public let qkvB: Int
        public let projW: MetalWeightStore.TowerWeight
        public let projB: Int
        public let norm2W: Int
        public let norm2B: Int
        public let fc1W: MetalWeightStore.TowerWeight
        public let fc1B: Int
        public let fc2W: MetalWeightStore.TowerWeight
        public let fc2B: Int
    }

    public struct MergerWeights {
        public let normW: Int
        public let normB: Int
        public let fc1W: MetalWeightStore.TowerWeight
        public let fc1B: Int
        public let fc2W: MetalWeightStore.TowerWeight
        public let fc2B: Int
    }

    /// Pure CPU-prepared image or multi-frame video preprocessing data (computed outside the GPU lock).
    internal struct PreparedCPU: Sendable {
        let frames: [[UInt8]]
        let width: Int
        let height: Int
        let geometry: VisionGeometry
        let videoGeometry: VideoGeometry?
        let temporalSlices: Int
        let sliceTimestamps: [Double]
        let hTab: ImagePreprocess.CoeffTable
        let vTab: ImagePreprocess.CoeffTable
        let biIdx: [Int32]
        let biW: [Float]
        let rotCos: [Float]
        let rotSin: [Float]
        let tiles: [VarlenTileDesc]

        var isVideo: Bool { videoGeometry != nil }
        var numPatches: Int { temporalSlices * geometry.numPatches }
        var numTokens: Int { temporalSlices * geometry.numTokens }
        var gridTHW: (Int, Int, Int) { (temporalSlices, geometry.patchH, geometry.patchW) }
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let store: MetalWeightStore
    private let pso: MetalPipelineLibrary
    public let profile: MetalDeviceProfile

    private let patchW: MetalWeightStore.TowerWeight
    private let patchB: Int
    private let posRaw: Int
    private let layers: [LayerWeights]
    private let merger: MergerWeights
    private let deepstackMergers: [MergerWeights]
    private let deepstackIndexes: [Int]

    // Lazily allocated scratch buffers (0 B until first image encode)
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
    private var mlpFP16: MTLBuffer?    // [N, 4096] half (aliases QKV [N, 3072] & merger hidden [N/4, 4096])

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

        self.patchW = try store.towerWeight("V.patch_embed.w")
        self.patchB = try store.tensor("V.patch_embed.b").offset
        self.posRaw = try store.tensor("V.pos_embed.raw").offset

        var lArr = [LayerWeights]()
        for j in 0..<store.manifest.visionConfig.depth {
            lArr.append(LayerWeights(
                norm1W: try store.tensor("V.B\(j).norm1.w").offset,
                norm1B: try store.tensor("V.B\(j).norm1.b").offset,
                qkvW: try store.towerWeight("V.B\(j).qkv.w"),
                qkvB: try store.tensor("V.B\(j).qkv.b").offset,
                projW: try store.towerWeight("V.B\(j).proj.w"),
                projB: try store.tensor("V.B\(j).proj.b").offset,
                norm2W: try store.tensor("V.B\(j).norm2.w").offset,
                norm2B: try store.tensor("V.B\(j).norm2.b").offset,
                fc1W: try store.towerWeight("V.B\(j).fc1.w"),
                fc1B: try store.tensor("V.B\(j).fc1.b").offset,
                fc2W: try store.towerWeight("V.B\(j).fc2.w"),
                fc2B: try store.tensor("V.B\(j).fc2.b").offset
            ))
        }
        self.layers = lArr

        self.merger = MergerWeights(
            normW: try store.tensor("V.merger.norm.w").offset,
            normB: try store.tensor("V.merger.norm.b").offset,
            fc1W: try store.towerWeight("V.merger.fc1.w"),
            fc1B: try store.tensor("V.merger.fc1.b").offset,
            fc2W: try store.towerWeight("V.merger.fc2.w"),
            fc2B: try store.tensor("V.merger.fc2.b").offset
        )

        self.deepstackIndexes = store.manifest.visionConfig.deepstackActiveIndexes
        var dsArr = [MergerWeights]()
        for d in 0..<deepstackIndexes.count {
            dsArr.append(MergerWeights(
                normW: try store.tensor("V.ds\(d).norm.w").offset,
                normB: try store.tensor("V.ds\(d).norm.b").offset,
                fc1W: try store.towerWeight("V.ds\(d).fc1.w"),
                fc1B: try store.tensor("V.ds\(d).fc1.b").offset,
                fc2W: try store.towerWeight("V.ds\(d).fc2.w"),
                fc2B: try store.tensor("V.ds\(d).fc2.b").offset
            ))
        }
        self.deepstackMergers = dsArr
    }

    /// Free all lazily allocated vision scratch and staging buffers (reclaims memory to 0 B).
    public func releaseScratch() {
        allocN = 0
        rgbBuf = nil
        horizBuf = nil
        patchesBuf = nil
        xFP32 = nil
        normedFP16 = nil
        qHead = nil
        kHead = nil
        vHead = nil
        attnOutFP16 = nil
        mlpFP16 = nil
        cachedGeom = nil
        biIdxBuf = nil
        biWBuf = nil
        rotCosBuf = nil
        rotSinBuf = nil
        tileDescBuf = nil
        cachedNumTiles = 0
        hXminBuf = nil
        hCntBuf = nil
        hCoeffBuf = nil
        vXminBuf = nil
        vCntBuf = nil
        vCoeffBuf = nil
        cachedHKey = (-1, -1)
        cachedVKey = (-1, -1)
        cachedHKsize = 0
        cachedVKsize = 0
    }

    /// Pure CPU preparation for a single image (safe to run outside the embedder GPU lock).
    internal static func prepareCPU(
        rgb: [UInt8],
        width: Int,
        height: Int,
        geometry explicitGeometry: VisionGeometry? = nil
    ) throws -> PreparedCPU {
        guard width > 0, height > 0, rgb.count == width * height * 3 else {
            throw ImagePreprocess.ImageError.invalidDimensions(width: width, height: height, byteCount: rgb.count)
        }
        let geom = explicitGeometry ?? VisionGeometry.smartResize(width: width, height: height)
        let (biIdx, biW) = ImagePreprocess.bilinearPosEmbedTables(geometry: geom)
        let (rotCos, rotSin) = ImagePreprocess.visionRotaryCosSin(geometry: geom)
        let tiles = VarlenTileDesc.build(segments: [(0, geom.numPatches)], blockRows: 32)
        let hTab = ImagePreprocess.precomputeCoeffs(inSize: width, outSize: geom.width)
        let vTab = ImagePreprocess.precomputeCoeffs(inSize: height, outSize: geom.height)
        return PreparedCPU(
            frames: [rgb], width: width, height: height, geometry: geom,
            videoGeometry: nil, temporalSlices: 1, sliceTimestamps: [],
            hTab: hTab, vTab: vTab, biIdx: biIdx, biW: biW,
            rotCos: rotCos, rotSin: rotSin, tiles: tiles
        )
    }

    /// Pure CPU preparation for a multi-frame video (`temporal_patch_size = 2`, per-slice Varlen attention).
    internal static func prepareVideoCPU(
        framesRGB: [[UInt8]],
        width: Int,
        height: Int,
        sliceTimestamps: [Double],
        geometry explicitGeometry: VideoGeometry? = nil,
        maxPixels: Int? = nil
    ) throws -> PreparedCPU {
        guard framesRGB.count >= VideoGeometry.temporalPatchSize else {
            throw VideoPreprocess.VideoError.invalidFrameCount(framesRGB.count)
        }
        let expectedBytes = width * height * 3
        guard width > 0, height > 0 else {
            throw ImagePreprocess.ImageError.invalidDimensions(width: width, height: height, byteCount: expectedBytes)
        }
        for (i, f) in framesRGB.enumerated() where f.count != expectedBytes {
            throw VideoPreprocess.VideoError.inconsistentFrameDimensions(
                expectedWidth: width, expectedHeight: height, frameIndex: i, gotBytes: f.count
            )
        }
        let vGeom: VideoGeometry
        if let g = explicitGeometry {
            guard g.numFrames == framesRGB.count else {
                throw VideoPreprocess.VideoError.invalidFrameCount(framesRGB.count)
            }
            vGeom = g
        } else {
            vGeom = try VideoGeometry.smartResize(
                numFrames: framesRGB.count,
                width: width,
                height: height,
                maxPixels: maxPixels ?? VideoGeometry.defaultMaxPixels
            )
        }
        guard sliceTimestamps.count == vGeom.temporalSlices else {
            throw VideoPreprocess.VideoError.invalidTimestamps(expected: vGeom.temporalSlices, got: sliceTimestamps.count)
        }
        let fGeom = vGeom.frameGeometry
        let (biIdx, biW) = VideoPreprocess.bilinearPosEmbedTables(geometry: vGeom)
        let (rotCos, rotSin) = VideoPreprocess.visionRotaryCosSin(geometry: vGeom)
        let slicePatches = vGeom.patchesPerSlice
        let segments = (0..<vGeom.temporalSlices).map { t in (t * slicePatches, (t + 1) * slicePatches) }
        let tiles = VarlenTileDesc.build(segments: segments, blockRows: 32)
        let hTab = ImagePreprocess.precomputeCoeffs(inSize: width, outSize: fGeom.width)
        let vTab = ImagePreprocess.precomputeCoeffs(inSize: height, outSize: fGeom.height)
        return PreparedCPU(
            frames: framesRGB, width: width, height: height, geometry: fGeom,
            videoGeometry: vGeom, temporalSlices: vGeom.temporalSlices, sliceTimestamps: sliceTimestamps,
            hTab: hTab, vTab: vTab, biIdx: biIdx, biW: biW,
            rotCos: rotCos, rotSin: rotSin, tiles: tiles
        )
    }

    private func ensurePatchScratch(_ N: Int) throws {
        guard N > allocN else { return }
        func priv(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModePrivate, label: label)
        }
        let newPatches = try priv(N * 1536 * 2, "vision.patches")
        let newX32 = try priv(N * 1024 * 4, "vision.xFP32")
        let newNorm16 = try priv(N * 1024 * 2, "vision.normedFP16")
        let newQ = try priv(16 * N * 64 * 2, "vision.qHead")
        let newK = try priv(16 * N * 64 * 2, "vision.kHead")
        let newV = try priv(16 * N * 64 * 2, "vision.vHead")
        let newAttn = try priv(N * 1024 * 2, "vision.attnOutFP16")
        let newMlp = try priv(N * 4096 * 2, "vision.mlpFP16")

        self.allocN = N
        self.patchesBuf = newPatches
        self.xFP32 = newX32
        self.normedFP16 = newNorm16
        self.qHead = newQ
        self.kHead = newK
        self.vHead = newV
        self.attnOutFP16 = newAttn
        self.mlpFP16 = newMlp
    }

    private func ensureShared(_ buf: inout MTLBuffer?, bytes: Int, label: String) throws -> MTLBuffer {
        if let existing = buf, existing.length >= bytes { return existing }
        let created = try MetalPipelineLibrary.makeBufferChecked(
            device: device, length: bytes, options: .storageModeShared, label: label
        )
        buf = created
        return created
    }

    private func makeDedicatedShared<T>(_ array: [T], label: String) throws -> MTLBuffer {
        let bytes = array.count * MemoryLayout<T>.stride
        let buf = try MetalPipelineLibrary.makeBufferChecked(
            device: device, length: bytes, options: .storageModeShared, label: label
        )
        if bytes > 0 {
            array.withUnsafeBytes { raw in
                _ = memcpy(buf.contents(), raw.baseAddress!, raw.count)
            }
        }
        return buf
    }

    private func ensureCachedStaging(prep: PreparedCPU) throws -> (
        rgb: MTLBuffer, hXmin: MTLBuffer, hCnt: MTLBuffer, hCoeff: MTLBuffer,
        vXmin: MTLBuffer, vCnt: MTLBuffer, vCoeff: MTLBuffer,
        biIdx: MTLBuffer, biW: MTLBuffer, rotCos: MTLBuffer, rotSin: MTLBuffer, tDesc: MTLBuffer
    ) {
        let geom = prep.geometry
        if cachedGeom != geom {
            let bIdx = try ensureShared(&biIdxBuf, bytes: prep.biIdx.count * 4, label: "vision.biIdx")
            let bW = try ensureShared(&biWBuf, bytes: prep.biW.count * 4, label: "vision.biW")
            let rC = try ensureShared(&rotCosBuf, bytes: prep.rotCos.count * 4, label: "vision.rotCos")
            let rS = try ensureShared(&rotSinBuf, bytes: prep.rotSin.count * 4, label: "vision.rotSin")
            let tB = try ensureShared(&tileDescBuf, bytes: prep.tiles.count * MemoryLayout<VarlenTileDesc>.stride, label: "vision.tileDescs")
            memcpy(bIdx.contents(), prep.biIdx, prep.biIdx.count * 4)
            memcpy(bW.contents(), prep.biW, prep.biW.count * 4)
            memcpy(rC.contents(), prep.rotCos, prep.rotCos.count * 4)
            memcpy(rS.contents(), prep.rotSin, prep.rotSin.count * 4)
            prep.tiles.withUnsafeBytes { _ = memcpy(tB.contents(), $0.baseAddress!, $0.count) }
            cachedNumTiles = prep.tiles.count
            cachedGeom = geom
        }
        if cachedHKey != (prep.width, geom.width) {
            let xmins = prep.hTab.xmins.map { Int32($0) }
            let cnts = prep.hTab.counts.map { Int32($0) }
            let hx = try ensureShared(&hXminBuf, bytes: geom.width * 4, label: "vision.hXmin")
            let hc = try ensureShared(&hCntBuf, bytes: geom.width * 4, label: "vision.hCnt")
            let hf = try ensureShared(&hCoeffBuf, bytes: prep.hTab.coeffs.count * 4, label: "vision.hCoeff")
            memcpy(hx.contents(), xmins, geom.width * 4)
            memcpy(hc.contents(), cnts, geom.width * 4)
            memcpy(hf.contents(), prep.hTab.coeffs, prep.hTab.coeffs.count * 4)
            cachedHKsize = prep.hTab.ksize
            cachedHKey = (prep.width, geom.width)
        }
        if cachedVKey != (prep.height, geom.height) {
            let xmins = prep.vTab.xmins.map { Int32($0) }
            let cnts = prep.vTab.counts.map { Int32($0) }
            let vx = try ensureShared(&vXminBuf, bytes: geom.height * 4, label: "vision.vXmin")
            let vc = try ensureShared(&vCntBuf, bytes: geom.height * 4, label: "vision.vCnt")
            let vf = try ensureShared(&vCoeffBuf, bytes: prep.vTab.coeffs.count * 4, label: "vision.vCoeff")
            memcpy(vx.contents(), xmins, geom.height * 4)
            memcpy(vc.contents(), cnts, geom.height * 4)
            memcpy(vf.contents(), prep.vTab.coeffs, prep.vTab.coeffs.count * 4)
            cachedVKsize = prep.vTab.ksize
            cachedVKey = (prep.height, geom.height)
        }
        let rgbB = try ensureShared(&rgbBuf, bytes: prep.frames[0].count, label: "vision.rgb")
        memcpy(rgbB.contents(), prep.frames[0], prep.frames[0].count)
        return (rgbB, hXminBuf!, hCntBuf!, hCoeffBuf!, vXminBuf!, vCntBuf!, vCoeffBuf!, biIdxBuf!, biWBuf!, rotCosBuf!, rotSinBuf!, tileDescBuf!)
    }

    private func makePackedFramesShared(_ frames: [[UInt8]], label: String) throws -> (buffer: MTLBuffer, frameStride: Int) {
        let frameBytes = frames.first?.count ?? 0
        let totalBytes = max(1, frames.count * frameBytes)
        let buf = try MetalPipelineLibrary.makeBufferChecked(
            device: device, length: totalBytes, options: .storageModeShared, label: label
        )
        let dst = buf.contents()
        for (i, frame) in frames.enumerated() where frameBytes > 0 {
            _ = memcpy(dst.advanced(by: i * frameBytes), frame, frameBytes)
        }
        return (buf, frameBytes)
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
    private func dispatchLinear(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        weight: MetalWeightStore.TowerWeight,
        biasOff: Int,
        resid: MTLBuffer, residOff: Int = 0,
        outFP32: MTLBuffer,
        outFP16: MTLBuffer, outFP16Off: Int = 0,
        M: Int, N: Int, K: Int, mode: UInt32
    ) throws {
        let W = store.buffer
        var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
        switch weight {
        case .fp16(let bOff):
            let useM128 = profile.useNAXKernels && M >= 256
            let bm = useM128 ? 128 : 64
            enc.setComputePipelineState(try pso.pso(useM128 ? .gemmFP16MPPM128 : .gemmFP16MPP))
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(W, offset: bOff, index: 1)
            enc.setBuffer(W, offset: biasOff, index: 2)
            enc.setBuffer(resid, offset: residOff, index: 3)
            enc.setBuffer(outFP32, offset: 0, index: 4)
            enc.setBuffer(outFP16, offset: outFP16Off, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        case .int8G32(let qOff, let sOff):
            let (kern, bm) = selectTowerInt8Kernel(M: M)
            enc.setComputePipelineState(try pso.pso(kern))
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(W, offset: qOff, index: 1)
            enc.setBuffer(W, offset: sOff, index: 2)
            enc.setBuffer(W, offset: biasOff, index: 3)
            enc.setBuffer(resid, offset: residOff, index: 4)
            enc.setBuffer(outFP32, offset: 0, index: 5)
            enc.setBuffer(outFP16, offset: outFP16Off, index: 6)
            enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 7)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    /// Result of enqueuing one or more raw visual items as memory-bounded batched ViT passes.
    internal struct BatchSubmission {
        internal struct Slice {
            let outBuf: MTLBuffer
            let ds0Buf: MTLBuffer
            let ds1Buf: MTLBuffer
            let tokenOffset: Int
            let numTokens: Int
        }
        internal struct ChunkCommand {
            let commandBuffer: MTLCommandBuffer
            /// `(itemIndexInInputArray, patchCount)` pairs covered by this command buffer.
            let itemPatches: [(itemIndex: Int, patches: Int)]
        }
        let slices: [Slice]
        let commands: [ChunkCommand]
    }

    private func encodeViTAndMergers(
        enc: MTLComputeCommandEncoder,
        totalPatches N: Int,
        totalTokens numTokens: Int,
        biIdxB: MTLBuffer,
        biWB: MTLBuffer,
        rotCosB: MTLBuffer,
        rotSinB: MTLBuffer,
        tDescB: MTLBuffer,
        numTiles: Int,
        outBuf: MTLBuffer,
        ds0Buf: MTLBuffer,
        ds1Buf: MTLBuffer,
        outByteOffset: Int = 0
    ) throws {
        let W = store.buffer
        let patches = patchesBuf!
        let x32 = xFP32!
        let norm16 = normedFP16!
        let qH = qHead!
        let kH = kHead!
        let vH = vHead!
        let attn16 = attnOutFP16!
        let mlp16 = mlpFP16!
        let dsOuts = [ds0Buf, ds1Buf]

        let psoVitPos = try pso.pso(.vitAddBilinearPosEmbed)
        let psoLN = try pso.pso(.layerNormFP32ToFP16)
        let psoQkvSplit = try pso.pso(.towerQKVSplit)
        let psoAttn = try pso.pso(.flashAttn2TowerWindowed)

        // 2. Patch Embed [N, 1536] x [1024, 1536]^T + bias -> x32 [N, 1024] FP32
        try dispatchLinear(
            enc: enc, A: patches, weight: patchW, biasOff: patchB,
            resid: x32, outFP32: x32, outFP16: norm16, M: N, N: 1024, K: 1536, mode: 0
        )

        // 3. Dynamic bilinear pos-embed add
        var posP = VitPosParams(N: UInt32(N), dim: 1024)
        enc.setComputePipelineState(psoVitPos)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(W, offset: posRaw, index: 1)
        enc.setBuffer(biIdxB, offset: 0, index: 2)
        enc.setBuffer(biWB, offset: 0, index: 3)
        enc.setBytes(&posP, length: MemoryLayout<VitPosParams>.size, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 8, height: N, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        var lnP1024 = LayerNormParams(N: UInt32(N), dim: 1024, eps: 1e-6)
        var lnP4096 = LayerNormParams(N: UInt32(numTokens), dim: 4096, eps: 1e-6)
        var attnP = TowerAttnParams(N: UInt32(N), numTiles: UInt32(numTiles), applyRope: 1)

        // 4. 24 Vision Transformer blocks + DeepStack taps after blocks 8 & 16
        for (layerNum, L) in layers.enumerated() {
            enc.setComputePipelineState(psoLN)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm1W, index: 1)
            enc.setBuffer(W, offset: L.norm1B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP1024, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try dispatchLinear(
                enc: enc, A: norm16, weight: L.qkvW, biasOff: L.qkvB,
                resid: x32, outFP32: x32, outFP16: mlp16, M: N, N: 3072, K: 1024, mode: 4
            )

            enc.setComputePipelineState(psoQkvSplit)
            enc.setBuffer(mlp16, offset: 0, index: 0)
            enc.setBuffer(rotCosB, offset: 0, index: 1)
            enc.setBuffer(rotSinB, offset: 0, index: 2)
            enc.setBuffer(qH, offset: 0, index: 3)
            enc.setBuffer(kH, offset: 0, index: 4)
            enc.setBuffer(vH, offset: 0, index: 5)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: N, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(psoAttn)
            enc.setBuffer(qH, offset: 0, index: 0)
            enc.setBuffer(kH, offset: 0, index: 1)
            enc.setBuffer(vH, offset: 0, index: 2)
            enc.setBuffer(tDescB, offset: 0, index: 3)
            enc.setBuffer(attn16, offset: 0, index: 4)
            enc.setBytes(&attnP, length: MemoryLayout<TowerAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: numTiles, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            try dispatchLinear(
                enc: enc, A: attn16, weight: L.projW, biasOff: L.projB,
                resid: x32, outFP32: x32, outFP16: norm16, M: N, N: 1024, K: 1024, mode: 2
            )

            enc.setComputePipelineState(psoLN)
            enc.setBuffer(x32, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.norm2W, index: 1)
            enc.setBuffer(W, offset: L.norm2B, index: 2)
            enc.setBuffer(norm16, offset: 0, index: 3)
            enc.setBytes(&lnP1024, length: MemoryLayout<LayerNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try dispatchLinear(
                enc: enc, A: norm16, weight: L.fc1W, biasOff: L.fc1B,
                resid: x32, outFP32: x32, outFP16: mlp16, M: N, N: 4096, K: 1024, mode: 1
            )

            try dispatchLinear(
                enc: enc, A: mlp16, weight: L.fc2W, biasOff: L.fc2B,
                resid: x32, outFP32: x32, outFP16: norm16, M: N, N: 1024, K: 4096, mode: 2
            )

            // DeepStack tap (`use_postshuffle_norm = True` -> LayerNorm(4096) on [numTokens, 4096])
            if let dsIdx = deepstackIndexes.firstIndex(of: layerNum), dsIdx < dsOuts.count {
                let dsM = deepstackMergers[dsIdx]
                enc.setComputePipelineState(psoLN)
                enc.setBuffer(x32, offset: 0, index: 0)
                enc.setBuffer(W, offset: dsM.normW, index: 1)
                enc.setBuffer(W, offset: dsM.normB, index: 2)
                enc.setBuffer(norm16, offset: 0, index: 3)
                enc.setBytes(&lnP4096, length: MemoryLayout<LayerNormParams>.size, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: numTokens, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                try dispatchLinear(
                    enc: enc, A: norm16, weight: dsM.fc1W, biasOff: dsM.fc1B,
                    resid: x32, outFP32: x32, outFP16: mlp16, M: numTokens, N: 4096, K: 4096, mode: 3
                )
                try dispatchLinear(
                    enc: enc, A: mlp16, weight: dsM.fc2W, biasOff: dsM.fc2B,
                    resid: x32, outFP32: x32, outFP16: dsOuts[dsIdx], outFP16Off: outByteOffset,
                    M: numTokens, N: 2048, K: 4096, mode: 4
                )
            }
        }

        // 5. Final Vision Merger (`use_postshuffle_norm = False` -> LayerNorm(1024) on [N, 1024], view as [numTokens, 4096])
        enc.setComputePipelineState(psoLN)
        enc.setBuffer(x32, offset: 0, index: 0)
        enc.setBuffer(W, offset: merger.normW, index: 1)
        enc.setBuffer(W, offset: merger.normB, index: 2)
        enc.setBuffer(norm16, offset: 0, index: 3)
        enc.setBytes(&lnP1024, length: MemoryLayout<LayerNormParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        try dispatchLinear(
            enc: enc, A: norm16, weight: merger.fc1W, biasOff: merger.fc1B,
            resid: x32, outFP32: x32, outFP16: mlp16, M: numTokens, N: 4096, K: 4096, mode: 3
        )
        try dispatchLinear(
            enc: enc, A: mlp16, weight: merger.fc2W, biasOff: merger.fc2B,
            resid: x32, outFP32: x32, outFP16: outBuf, outFP16Off: outByteOffset,
            M: numTokens, N: 2048, K: 4096, mode: 4
        )
    }

    private func encodeBicubicItemSlices(
        enc: MTLComputeCommandEncoder,
        prep: PreparedCPU,
        sliceRange: Range<Int>,
        basePatchOffset: Int,
        rgbBuf: MTLBuffer,
        frameStride: Int,
        hXminB: MTLBuffer, hCntB: MTLBuffer, hCoeffB: MTLBuffer,
        vXminB: MTLBuffer, vCntB: MTLBuffer, vCoeffB: MTLBuffer,
        psoBicubicH: MTLComputePipelineState,
        psoBicubicV: MTLComputePipelineState
    ) {
        let geom = prep.geometry
        let outW = geom.width
        let outH = geom.height
        let slicePatches = geom.numPatches

        func dispatchSingleFrame(frameIdx: Int, patchOffset: Int, temporalSlot: UInt32) {
            var hp = BicubicPassParams(
                inSize: UInt32(prep.width), outSize: UInt32(outW), otherDim: UInt32(prep.height),
                ksize: UInt32(prep.hTab.ksize), patchW: UInt32(geom.patchW), patchH: UInt32(geom.patchH)
            )
            enc.setComputePipelineState(psoBicubicH)
            enc.setBuffer(rgbBuf, offset: frameIdx * frameStride, index: 0)
            enc.setBuffer(hXminB, offset: 0, index: 1)
            enc.setBuffer(hCntB, offset: 0, index: 2)
            enc.setBuffer(hCoeffB, offset: 0, index: 3)
            enc.setBuffer(horizBuf!, offset: 0, index: 4)
            enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
            enc.dispatchThreads(
                MTLSize(width: outW, height: prep.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )

            var vp = BicubicPassParams(
                inSize: UInt32(prep.height), outSize: UInt32(outH), otherDim: UInt32(outW),
                ksize: UInt32(prep.vTab.ksize), patchW: UInt32(geom.patchW), patchH: UInt32(geom.patchH),
                patchOffset: UInt32(patchOffset), temporalSlot: temporalSlot
            )
            enc.setComputePipelineState(psoBicubicV)
            enc.setBuffer(horizBuf!, offset: 0, index: 0)
            enc.setBuffer(vXminB, offset: 0, index: 1)
            enc.setBuffer(vCntB, offset: 0, index: 2)
            enc.setBuffer(vCoeffB, offset: 0, index: 3)
            enc.setBuffer(patchesBuf!, offset: 0, index: 4)
            enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
            enc.dispatchThreads(
                MTLSize(width: outW, height: outH, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
        }

        if !prep.isVideo {
            dispatchSingleFrame(frameIdx: 0, patchOffset: basePatchOffset, temporalSlot: 2)
            return
        }

        for (localSliceIdx, t) in sliceRange.enumerated() {
            let patchOff = basePatchOffset + localSliceIdx * slicePatches
            let f0 = min(t * 2, prep.frames.count - 1)
            let f1 = min(t * 2 + 1, prep.frames.count - 1)
            if f0 == f1 {
                dispatchSingleFrame(frameIdx: f0, patchOffset: patchOff, temporalSlot: 2)
            } else {
                dispatchSingleFrame(frameIdx: f0, patchOffset: patchOff, temporalSlot: 0)
                dispatchSingleFrame(frameIdx: f1, patchOffset: patchOff, temporalSlot: 1)
            }
        }
    }

    private var maxBatchPatches: Int {
        profile.workingSetGiB <= 16.0 ? 4096 : 8192
    }

    /// Encode prepared image into a newly submitted (non-blocking) `MTLCommandBuffer` on `queue`.
    /// Callers may submit follow-up work on the same FIFO queue without stalling the CPU.
    internal func enqueueEncode(
        prepared prep: PreparedCPU,
        useDedicatedStaging: Bool = false
    ) throws -> (commandBuffer: MTLCommandBuffer, outBuf: MTLBuffer, ds0Buf: MTLBuffer, ds1Buf: MTLBuffer) {
        precondition(!prep.isVideo, "Use enqueueEncodeChunkedVideo for multi-frame videos")
        let geom = prep.geometry
        let N = geom.numPatches
        let numTokens = geom.numTokens
        let outW = geom.width

        try ensurePatchScratch(N)
        let horizBytes = prep.height * outW * 3
        if horizBuf == nil || horizBuf!.length < horizBytes {
            horizBuf = try MetalPipelineLibrary.makeBufferChecked(
                device: device, length: horizBytes, options: .storageModePrivate, label: "vision.horiz"
            )
        }

        let rgbB, hXminB, hCntB, hCoeffB, vXminB, vCntB, vCoeffB, biIdxB, biWB, rotCosB, rotSinB, tDescB: MTLBuffer
        if useDedicatedStaging {
            rgbB = try makeDedicatedShared(prep.frames[0], label: "vision.staging.rgb")
            hXminB = try makeDedicatedShared(prep.hTab.xmins.map { Int32($0) }, label: "vision.staging.hXmin")
            hCntB = try makeDedicatedShared(prep.hTab.counts.map { Int32($0) }, label: "vision.staging.hCnt")
            hCoeffB = try makeDedicatedShared(prep.hTab.coeffs, label: "vision.staging.hCoeff")
            vXminB = try makeDedicatedShared(prep.vTab.xmins.map { Int32($0) }, label: "vision.staging.vXmin")
            vCntB = try makeDedicatedShared(prep.vTab.counts.map { Int32($0) }, label: "vision.staging.vCnt")
            vCoeffB = try makeDedicatedShared(prep.vTab.coeffs, label: "vision.staging.vCoeff")
            biIdxB = try makeDedicatedShared(prep.biIdx, label: "vision.staging.biIdx")
            biWB = try makeDedicatedShared(prep.biW, label: "vision.staging.biW")
            rotCosB = try makeDedicatedShared(prep.rotCos, label: "vision.staging.rotCos")
            rotSinB = try makeDedicatedShared(prep.rotSin, label: "vision.staging.rotSin")
            tDescB = try makeDedicatedShared(prep.tiles, label: "vision.staging.tileDescs")
        } else {
            let s = try ensureCachedStaging(prep: prep)
            (rgbB, hXminB, hCntB, hCoeffB, vXminB, vCntB, vCoeffB, biIdxB, biWB, rotCosB, rotSinB, tDescB) = s
        }

        let outBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: numTokens * 2048 * 2, options: .storageModeShared, label: "vision.out")
        let ds0Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: numTokens * 2048 * 2, options: .storageModeShared, label: "vision.ds0")
        let ds1Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: numTokens * 2048 * 2, options: .storageModeShared, label: "vision.ds1")

        let psoBicubicH = try pso.pso(.bicubicHorizPillow)
        let psoBicubicV = try pso.pso(.bicubicVertPackPillow)

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder()
        else {
            throw MetalEngineError.commandBufferFailed(stage: "MetalVisionEncoder.encode")
        }

        encodeBicubicItemSlices(
            enc: enc, prep: prep, sliceRange: 0..<1, basePatchOffset: 0,
            rgbBuf: rgbB, frameStride: prep.frames[0].count,
            hXminB: hXminB, hCntB: hCntB, hCoeffB: hCoeffB,
            vXminB: vXminB, vCntB: vCntB, vCoeffB: vCoeffB,
            psoBicubicH: psoBicubicH, psoBicubicV: psoBicubicV
        )

        try encodeViTAndMergers(
            enc: enc, totalPatches: N, totalTokens: numTokens,
            biIdxB: biIdxB, biWB: biWB, rotCosB: rotCosB, rotSinB: rotSinB,
            tDescB: tDescB, numTiles: prep.tiles.count,
            outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf
        )

        enc.endEncoding()
        cmd.commit()
        return (cmd, outBuf, ds0Buf, ds1Buf)
    }

    /// Encode a multi-frame video into contiguous `[numTokens, 2048]` outputs, automatically chunking
    /// temporal slices so peak GPU scratch stays bounded even for long videos.
    internal func enqueueEncodeChunkedVideo(
        prepared prep: PreparedCPU
    ) throws -> (commands: [(commandBuffer: MTLCommandBuffer, patches: Int)], outBuf: MTLBuffer, ds0Buf: MTLBuffer, ds1Buf: MTLBuffer) {
        let geom = prep.geometry
        let slicePatches = geom.numPatches
        let sliceTokens = geom.numTokens
        let totalSlices = prep.temporalSlices
        let totalTokens = prep.numTokens

        let maxSlicesPerChunk = max(1, maxBatchPatches / max(1, slicePatches))
        let maxChunkPatches = min(totalSlices, maxSlicesPerChunk) * slicePatches
        try ensurePatchScratch(maxChunkPatches)
        let horizBytes = prep.height * geom.width * 3
        if horizBuf == nil || horizBuf!.length < horizBytes {
            horizBuf = try MetalPipelineLibrary.makeBufferChecked(
                device: device, length: horizBytes, options: .storageModePrivate, label: "vision.horiz"
            )
        }

        let (rgbB, frameStride) = try makePackedFramesShared(prep.frames, label: "vision.video.rgb")
        let hXminB = try makeDedicatedShared(prep.hTab.xmins.map { Int32($0) }, label: "vision.video.hXmin")
        let hCntB = try makeDedicatedShared(prep.hTab.counts.map { Int32($0) }, label: "vision.video.hCnt")
        let hCoeffB = try makeDedicatedShared(prep.hTab.coeffs, label: "vision.video.hCoeff")
        let vXminB = try makeDedicatedShared(prep.vTab.xmins.map { Int32($0) }, label: "vision.video.vXmin")
        let vCntB = try makeDedicatedShared(prep.vTab.counts.map { Int32($0) }, label: "vision.video.vCnt")
        let vCoeffB = try makeDedicatedShared(prep.vTab.coeffs, label: "vision.video.vCoeff")

        let outBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalTokens * 2048 * 2, options: .storageModeShared, label: "vision.video.out")
        let ds0Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalTokens * 2048 * 2, options: .storageModeShared, label: "vision.video.ds0")
        let ds1Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalTokens * 2048 * 2, options: .storageModeShared, label: "vision.video.ds1")

        let psoBicubicH = try pso.pso(.bicubicHorizPillow)
        let psoBicubicV = try pso.pso(.bicubicVertPackPillow)

        var commands = [(commandBuffer: MTLCommandBuffer, patches: Int)]()
        var sliceStart = 0
        while sliceStart < totalSlices {
            let sliceEnd = min(totalSlices, sliceStart + maxSlicesPerChunk)
            let chunkSlices = sliceEnd - sliceStart
            let chunkPatches = chunkSlices * slicePatches
            let chunkTokens = chunkSlices * sliceTokens

            // All temporal slices share identical repeated spatial pos/rotary tables; slice the prefix.
            let biIdxB = try makeDedicatedShared(Array(prep.biIdx[0..<(chunkPatches * 4)]), label: "vision.video.biIdx")
            let biWB = try makeDedicatedShared(Array(prep.biW[0..<(chunkPatches * 4)]), label: "vision.video.biW")
            let rotCosB = try makeDedicatedShared(Array(prep.rotCos[0..<(chunkPatches * 64)]), label: "vision.video.rotCos")
            let rotSinB = try makeDedicatedShared(Array(prep.rotSin[0..<(chunkPatches * 64)]), label: "vision.video.rotSin")
            let segs = (0..<chunkSlices).map { s in (s * slicePatches, (s + 1) * slicePatches) }
            let chunkTiles = VarlenTileDesc.build(segments: segs, blockRows: 32)
            let tDescB = try makeDedicatedShared(chunkTiles, label: "vision.video.tileDescs")

            guard let cmd = queue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder()
            else {
                throw MetalEngineError.commandBufferFailed(stage: "MetalVisionEncoder.encodeVideo")
            }

            encodeBicubicItemSlices(
                enc: enc, prep: prep, sliceRange: sliceStart..<sliceEnd, basePatchOffset: 0,
                rgbBuf: rgbB, frameStride: frameStride,
                hXminB: hXminB, hCntB: hCntB, hCoeffB: hCoeffB,
                vXminB: vXminB, vCntB: vCntB, vCoeffB: vCoeffB,
                psoBicubicH: psoBicubicH, psoBicubicV: psoBicubicV
            )

            try encodeViTAndMergers(
                enc: enc, totalPatches: chunkPatches, totalTokens: chunkTokens,
                biIdxB: biIdxB, biWB: biWB, rotCosB: rotCosB, rotSinB: rotSinB,
                tDescB: tDescB, numTiles: chunkTiles.count,
                outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf,
                outByteOffset: sliceStart * sliceTokens * 2048 * 2
            )

            enc.endEncoding()
            cmd.commit()
            commands.append((cmd, chunkPatches))
            sliceStart = sliceEnd
        }

        return (commands, outBuf, ds0Buf, ds1Buf)
    }

    /// Encode multiple prepared images and/or videos in memory-bounded batched ViT passes, reading all 24
    /// ViT weight layers ONCE per chunk and isolating each image/video slice via `VarlenTileDesc` segments.
    internal func enqueueEncodeBatch(prepared items: [PreparedCPU]) throws -> BatchSubmission {
        guard !items.isEmpty else { return BatchSubmission(slices: [], commands: []) }
        if items.count == 1 {
            let item = items[0]
            if item.isVideo {
                let (cmds, outBuf, ds0Buf, ds1Buf) = try enqueueEncodeChunkedVideo(prepared: item)
                return BatchSubmission(
                    slices: [BatchSubmission.Slice(outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf, tokenOffset: 0, numTokens: item.numTokens)],
                    commands: cmds.map { BatchSubmission.ChunkCommand(commandBuffer: $0.commandBuffer, itemPatches: [(0, $0.patches)]) }
                )
            }
            let (cmd, outBuf, ds0Buf, ds1Buf) = try enqueueEncode(prepared: item, useDedicatedStaging: false)
            return BatchSubmission(
                slices: [BatchSubmission.Slice(outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf, tokenOffset: 0, numTokens: item.numTokens)],
                commands: [BatchSubmission.ChunkCommand(commandBuffer: cmd, itemPatches: [(0, item.numPatches)])]
            )
        }

        let limit = maxBatchPatches
        var slices = [BatchSubmission.Slice]()
        slices.reserveCapacity(items.count)
        var commands = [BatchSubmission.ChunkCommand]()

        let psoBicubicH = try pso.pso(.bicubicHorizPillow)
        let psoBicubicV = try pso.pso(.bicubicVertPackPillow)

        var idx = 0
        while idx < items.count {
            var chunkIndices = [Int]()
            var chunkPatches = 0
            var chunkTokens = 0
            var maxHorizBytes = 1
            while idx < items.count {
                let p = items[idx].numPatches
                if !chunkIndices.isEmpty && (chunkPatches + p) > limit {
                    break
                }
                chunkIndices.append(idx)
                chunkPatches += p
                chunkTokens += items[idx].numTokens
                maxHorizBytes = max(maxHorizBytes, items[idx].height * items[idx].geometry.width * 3)
                idx += 1
                if p > limit { break }
            }

            if chunkIndices.count == 1 {
                let itemIdx = chunkIndices[0]
                let item = items[itemIdx]
                if item.isVideo {
                    let (cmds, outBuf, ds0Buf, ds1Buf) = try enqueueEncodeChunkedVideo(prepared: item)
                    slices.append(BatchSubmission.Slice(outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf, tokenOffset: 0, numTokens: item.numTokens))
                    for c in cmds {
                        commands.append(BatchSubmission.ChunkCommand(commandBuffer: c.commandBuffer, itemPatches: [(itemIdx, c.patches)]))
                    }
                } else {
                    let (cmd, outBuf, ds0Buf, ds1Buf) = try enqueueEncode(prepared: item, useDedicatedStaging: true)
                    slices.append(BatchSubmission.Slice(outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf, tokenOffset: 0, numTokens: item.numTokens))
                    commands.append(BatchSubmission.ChunkCommand(commandBuffer: cmd, itemPatches: [(itemIdx, item.numPatches)]))
                }
                continue
            }

            try ensurePatchScratch(chunkPatches)
            if horizBuf == nil || horizBuf!.length < maxHorizBytes {
                horizBuf = try MetalPipelineLibrary.makeBufferChecked(
                    device: device, length: maxHorizBytes, options: .storageModePrivate, label: "vision.horiz"
                )
            }

            // Concatenate per-patch positional & rotary tables and shift attention segments
            var biIdxAll = [Int32](); biIdxAll.reserveCapacity(chunkPatches * 4)
            var biWAll = [Float](); biWAll.reserveCapacity(chunkPatches * 4)
            var rotCosAll = [Float](); rotCosAll.reserveCapacity(chunkPatches * 64)
            var rotSinAll = [Float](); rotSinAll.reserveCapacity(chunkPatches * 64)
            var tilesAll = [VarlenTileDesc]()
            var itemPatches = [(itemIndex: Int, patches: Int)]()
            itemPatches.reserveCapacity(chunkIndices.count)

            var runningPatchOff = 0
            for itemIdx in chunkIndices {
                let item = items[itemIdx]
                biIdxAll.append(contentsOf: item.biIdx)
                biWAll.append(contentsOf: item.biW)
                rotCosAll.append(contentsOf: item.rotCos)
                rotSinAll.append(contentsOf: item.rotSin)
                let off32 = UInt32(runningPatchOff)
                for t in item.tiles {
                    tilesAll.append(VarlenTileDesc(
                        segStart: t.segStart + off32,
                        segEnd: t.segEnd + off32,
                        q0: t.q0 + off32
                    ))
                }
                itemPatches.append((itemIdx, item.numPatches))
                runningPatchOff += item.numPatches
            }

            let biIdxB = try makeDedicatedShared(biIdxAll, label: "vision.batch.biIdx")
            let biWB = try makeDedicatedShared(biWAll, label: "vision.batch.biW")
            let rotCosB = try makeDedicatedShared(rotCosAll, label: "vision.batch.rotCos")
            let rotSinB = try makeDedicatedShared(rotSinAll, label: "vision.batch.rotSin")
            let tDescB = try makeDedicatedShared(tilesAll, label: "vision.batch.tileDescs")

            let outBuf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: chunkTokens * 2048 * 2, options: .storageModeShared, label: "vision.batch.out")
            let ds0Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: chunkTokens * 2048 * 2, options: .storageModeShared, label: "vision.batch.ds0")
            let ds1Buf = try MetalPipelineLibrary.makeBufferChecked(device: device, length: chunkTokens * 2048 * 2, options: .storageModeShared, label: "vision.batch.ds1")

            guard let cmd = queue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder()
            else {
                throw MetalEngineError.commandBufferFailed(stage: "MetalVisionEncoder.encodeBatch")
            }

            // 1. Bicubic resize + pack each image or video directly into patchesBuf[patchOffset...]
            var patchOff = 0
            var tokOff = 0
            for itemIdx in chunkIndices {
                let prep = items[itemIdx]
                let (rgbB, frameStride) = try makePackedFramesShared(prep.frames, label: "vision.batch.rgb")
                let hXminB = try makeDedicatedShared(prep.hTab.xmins.map { Int32($0) }, label: "vision.batch.hXmin")
                let hCntB = try makeDedicatedShared(prep.hTab.counts.map { Int32($0) }, label: "vision.batch.hCnt")
                let hCoeffB = try makeDedicatedShared(prep.hTab.coeffs, label: "vision.batch.hCoeff")
                let vXminB = try makeDedicatedShared(prep.vTab.xmins.map { Int32($0) }, label: "vision.batch.vXmin")
                let vCntB = try makeDedicatedShared(prep.vTab.counts.map { Int32($0) }, label: "vision.batch.vCnt")
                let vCoeffB = try makeDedicatedShared(prep.vTab.coeffs, label: "vision.batch.vCoeff")

                encodeBicubicItemSlices(
                    enc: enc, prep: prep, sliceRange: 0..<prep.temporalSlices, basePatchOffset: patchOff,
                    rgbBuf: rgbB, frameStride: frameStride,
                    hXminB: hXminB, hCntB: hCntB, hCoeffB: hCoeffB,
                    vXminB: vXminB, vCntB: vCntB, vCoeffB: vCoeffB,
                    psoBicubicH: psoBicubicH, psoBicubicV: psoBicubicV
                )

                slices.append(BatchSubmission.Slice(
                    outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf,
                    tokenOffset: tokOff, numTokens: prep.numTokens
                ))
                patchOff += prep.numPatches
                tokOff += prep.numTokens
            }

            // 2-5. Single batched ViT + DeepStack + Merger pass over all `chunkPatches` patches
            try encodeViTAndMergers(
                enc: enc, totalPatches: chunkPatches, totalTokens: chunkTokens,
                biIdxB: biIdxB, biWB: biWB, rotCosB: rotCosB, rotSinB: rotSinB,
                tDescB: tDescB, numTiles: tilesAll.count,
                outBuf: outBuf, ds0Buf: ds0Buf, ds1Buf: ds1Buf
            )

            enc.endEncoding()
            cmd.commit()
            commands.append(BatchSubmission.ChunkCommand(commandBuffer: cmd, itemPatches: itemPatches))
        }

        return BatchSubmission(slices: slices, commands: commands)
    }

    /// Encode raw interleaved RGB `[height * width * 3]` into GPU-resident `[numTokens, 2048]` FP16
    /// plus its 2 DeepStack feature buffers (blocks 8 & 16).
    public func encode(
        rgb: [UInt8],
        width: Int,
        height: Int,
        geometry explicitGeometry: VisionGeometry? = nil
    ) throws -> EncodedImageBuffer {
        let prep = try Self.prepareCPU(rgb: rgb, width: width, height: height, geometry: explicitGeometry)
        let (cmd, outBuf, ds0Buf, ds1Buf) = try enqueueEncode(prepared: prep, useDedicatedStaging: false)
        cmd.waitUntilCompleted()
        let gpuMs = try MetalPipelineLibrary.verifyCompleted(cmd, stage: "MetalVisionEncoder.encode")

        return EncodedImageBuffer(
            buffer: outBuf,
            deepstack0: ds0Buf,
            deepstack1: ds1Buf,
            geometry: prep.geometry,
            gpuMs: gpuMs
        )
    }

    /// Encode a multi-frame RGB video (`>= 2` frames) into GPU-resident `[numTokens, 2048]` FP16
    /// plus its 2 DeepStack feature buffers (blocks 8 & 16).
    public func encodeVideo(
        framesRGB: [[UInt8]],
        width: Int,
        height: Int,
        sliceTimestamps: [Double],
        geometry explicitGeometry: VideoGeometry? = nil,
        maxPixels: Int? = nil
    ) throws -> EncodedVideoBuffer {
        let prep = try Self.prepareVideoCPU(
            framesRGB: framesRGB, width: width, height: height,
            sliceTimestamps: sliceTimestamps, geometry: explicitGeometry, maxPixels: maxPixels
        )
        let (cmds, outBuf, ds0Buf, ds1Buf) = try enqueueEncodeChunkedVideo(prepared: prep)
        var totalMs = 0.0
        for c in cmds {
            c.commandBuffer.waitUntilCompleted()
            totalMs += try MetalPipelineLibrary.verifyCompleted(c.commandBuffer, stage: "MetalVisionEncoder.encodeVideo")
        }
        return EncodedVideoBuffer(
            buffer: outBuf,
            deepstack0: ds0Buf,
            deepstack1: ds1Buf,
            geometry: prep.videoGeometry!,
            sliceTimestamps: prep.sliceTimestamps,
            gpuMs: totalMs
        )
    }
}
