import CoreGraphics
import Foundation
@_exported import BidirLMHost
import Metal

/// Bare-metal Swift 6.4 + Metal 4 / MPP omnimodal embedding engine for `BidirLM-Omni-2.5B-Embedding` (macOS 26.2+).
///
/// Zero runtime shader compilation (precompiled `.metallib`), zero-copy `mmap` `.bidirmetal` weights (<5 ms),
/// zero sequence-length padding, lazy Vision & Audio towers (`0 MiB` until used), DeepStack injection at
/// backbone layers 0 & 1, and packed variable-length GPU batching (`embedBatch`) across text, image, audio,
/// and interleaved multimodal inputs.
public final class BidirLMMetalEmbedder: @unchecked Sendable {
    public struct ImageInput: Sendable {
        public let rgb: [UInt8]
        public let width: Int
        public let height: Int
        public let geometry: VisionGeometry?

        public init(rgb: [UInt8], width: Int, height: Int, geometry: VisionGeometry? = nil) {
            self.rgb = rgb
            self.width = width
            self.height = height
            self.geometry = geometry
        }

        public init(url: URL, geometry: VisionGeometry? = nil) throws {
            let decoded = try ImagePreprocess.loadRGB(from: url)
            self.rgb = decoded.rgb
            self.width = decoded.width
            self.height = decoded.height
            self.geometry = geometry
        }

        public init(cgImage: CGImage, geometry: VisionGeometry? = nil) throws {
            let decoded = try ImagePreprocess.extractRGB(from: cgImage)
            self.rgb = decoded.rgb
            self.width = decoded.width
            self.height = decoded.height
            self.geometry = geometry
        }
    }

    public struct AudioInput: Sendable {
        public let samples16k: [Float]

        public init(samples16k: [Float]) {
            self.samples16k = samples16k
        }

        public init(samples: [Float], sampleRate: Int) throws {
            self.samples16k = try WhisperMel.resampleTo16k(samples: samples, sampleRate: sampleRate)
        }

        public init(url: URL) throws {
            self.samples16k = try WhisperMel.loadAudio16k(from: url)
        }
    }

    public enum MultimodalPart: @unchecked Sendable {
        case text(String)
        case image(ImageInput)
        case encodedImage(EncodedImageBuffer)
        case audio(AudioInput)
        case encodedAudio(EncodedAudioBuffer)
    }

    public struct EmbedRequest: @unchecked Sendable {
        public let parts: [MultimodalPart]
        public let prompt: String?

        public init(parts: [MultimodalPart], prompt: String? = nil) {
            self.parts = parts
            self.prompt = prompt
        }

        public static func text(_ text: String, prompt: String? = nil) -> EmbedRequest {
            EmbedRequest(parts: [.text(text)], prompt: prompt)
        }

        public static func image(_ image: ImageInput, prompt: String? = nil) -> EmbedRequest {
            EmbedRequest(parts: [.image(image)], prompt: prompt)
        }

        public static func encodedImage(_ image: EncodedImageBuffer, prompt: String? = nil) -> EmbedRequest {
            EmbedRequest(parts: [.encodedImage(image)], prompt: prompt)
        }

        public static func audio(_ audio: AudioInput, prompt: String? = nil) -> EmbedRequest {
            EmbedRequest(parts: [.audio(audio)], prompt: prompt)
        }

        public static func encodedAudio(_ audio: EncodedAudioBuffer, prompt: String? = nil) -> EmbedRequest {
            EmbedRequest(parts: [.encodedAudio(audio)], prompt: prompt)
        }
    }

    public struct EmbeddingResult: Sendable, Codable {
        public let embedding: [Float]
        public let norm: Float
        public let seqLen: Int
        public let visionMs: Double
        public let audioMs: Double
        public let backboneMs: Double
        public var totalMs: Double { visionMs + audioMs + backboneMs }
    }

    public enum EmbedderError: Error, LocalizedError {
        case noMetalDevice
        case missingWeights(String)
        case missingTokenizer(String)
        case commandBufferFailed

        public var errorDescription: String? {
            switch self {
            case .noMetalDevice: return "MTLCreateSystemDefaultDevice() returned nil"
            case .missingWeights(let d): return "No .bidirmetal weight archive found in \(d)"
            case .missingTokenizer(let d): return "No tokenizer.json found in \(d)"
            case .commandBufferFailed: return "Failed to create Metal command buffer"
            }
        }
    }

    private struct QuantWeight {
        let qOff: Int
        let sOff: Int
        let isUInt4: Bool
    }

    private struct LayerOffsets {
        let index: Int
        let inputNorm: Int
        let postAttnNorm: Int
        let qNorm: Int
        let kNorm: Int
        let attnQkv: QuantWeight
        let attnO: QuantWeight
        let mlpGate: QuantWeight
        let mlpUp: QuantWeight
        let mlpDown: QuantWeight
    }

    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let profile: MetalDeviceProfile
    public let store: MetalWeightStore
    public let pipelines: MetalPipelineLibrary
    public let arena: MetalScratchArena
    public let visionEncoder: MetalVisionEncoder
    public let audioEncoder: MetalAudioEncoder
    public let tokenizer: Qwen3Tokenizer
    public let initSeconds: Double

    private let embedQOff: Int
    private let embedSOff: Int
    private let finalNormOff: Int
    private let rmsEps: Float
    private let layers: [LayerOffsets]
    private let lock = NSLock()

    /// Initialize from a release bundle directory (containing `*.bidirmetal` + `tokenizer/tokenizer.json` or `tokenizer.json`),
    /// or explicit `weightsURL` + `tokenizerURL`.
    public init(
        bundleDir: URL,
        weightsURL explicitWeights: URL? = nil,
        tokenizerURL explicitTokenizer: URL? = nil,
        profileOverride: MetalDeviceProfile? = nil,
        naxMode: MetalDeviceProfile.NAXKernelMode = .auto
    ) throws {
        let t0 = ContinuousClock.now
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue()
        else {
            throw EmbedderError.noMetalDevice
        }
        self.device = dev
        self.queue = q
        self.profile = try profileOverride ?? MetalDeviceProfile.detect(device: dev, naxMode: naxMode)

        let wURL: URL
        if let ew = explicitWeights {
            wURL = ew
        } else {
            let candidates = [
                "bidirlm_omni_2.5b_q8.bidirmetal",
                "bidirlm_omni_2.5b_q4_compact.bidirmetal",
            ].map { bundleDir.appendingPathComponent($0) }
            if let found = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) {
                wURL = found
            } else if let any = try? FileManager.default.contentsOfDirectory(at: bundleDir, includingPropertiesForKeys: nil)
                .first(where: { $0.pathExtension == "bidirmetal" }) {
                wURL = any
            } else {
                throw EmbedderError.missingWeights(bundleDir.path)
            }
        }

        let tURL: URL
        if let et = explicitTokenizer {
            tURL = et
        } else {
            let tokCandidates = [
                bundleDir.appendingPathComponent("tokenizer/tokenizer.json"),
                bundleDir.appendingPathComponent("tokenizer.json"),
            ]
            guard let found = tokCandidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
                throw EmbedderError.missingTokenizer(bundleDir.path)
            }
            tURL = found
        }

        let wStore = try MetalWeightStore(url: wURL, device: dev)
        self.store = wStore
        self.pipelines = try MetalPipelineLibrary(device: dev)
        self.arena = MetalScratchArena(device: dev, initialMaxSeq: self.profile.defaultInitialMaxSeq)
        self.visionEncoder = try MetalVisionEncoder(device: dev, queue: q, store: wStore, pipelines: pipelines, profile: self.profile)
        self.audioEncoder = try MetalAudioEncoder(device: dev, queue: q, store: wStore, pipelines: pipelines, profile: self.profile)
        self.tokenizer = try Qwen3Tokenizer(tokenizerJSONURL: tURL)

        let embE = try wStore.tensor("E.embed")
        self.embedQOff = embE.offset
        self.embedSOff = embE.scalesOffset!
        self.finalNormOff = try wStore.tensor("F.norm").offset
        self.rmsEps = wStore.manifest.textConfig.rmsNormEps

        func loadQ(_ name: String) throws -> QuantWeight {
            let e = try wStore.tensor(name)
            return QuantWeight(qOff: e.offset, sOff: e.scalesOffset!, isUInt4: e.dtype == "uint4_g32")
        }

        var lArr = [LayerOffsets]()
        for i in 0..<wStore.manifest.textConfig.numHiddenLayers {
            lArr.append(LayerOffsets(
                index: i,
                inputNorm: try wStore.tensor("L\(i).input_norm").offset,
                postAttnNorm: try wStore.tensor("L\(i).post_attn_norm").offset,
                qNorm: try wStore.tensor("L\(i).attn.q_norm").offset,
                kNorm: try wStore.tensor("L\(i).attn.k_norm").offset,
                attnQkv: try loadQ("L\(i).attn.qkv"),
                attnO: try loadQ("L\(i).attn.o"),
                mlpGate: try loadQ("L\(i).mlp.gate"),
                mlpUp: try loadQ("L\(i).mlp.up"),
                mlpDown: try loadQ("L\(i).mlp.down")
            ))
        }
        self.layers = lArr

        let d = ContinuousClock.now - t0
        self.initSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    // MARK: - Adaptive M1–M6 / NAX Quantized GEMM & SwiGLU Dispatch

    @inline(__always)
    private func selectQMM(M: Int, N: Int, isUInt4: Bool) -> (MTLComputePipelineState, Int) {
        if profile.useNAXKernels && profile.useNativeQuantMPP && M > profile.qmvMaxM {
            let use128 = M >= 256
            if isUInt4 {
                return (use128 ? pipelines.qmmUInt4G32NAXM128 : pipelines.qmmUInt4G32NAX, use128 ? 128 : 64)
            } else {
                return (use128 ? pipelines.qmmInt8G32NAXM128 : pipelines.qmmInt8G32NAX, use128 ? 128 : 64)
            }
        }
        if profile.useNAXKernels && M >= 256 {
            return (isUInt4 ? pipelines.qmmUInt4G32M128 : pipelines.qmmInt8G32M128, 128)
        }
        let bm: Int
        if M <= 24 {
            bm = 16
        } else if M <= 48 || (!profile.preferBM64OnNarrowN && N <= 2048 && M <= 160) {
            bm = 32
        } else {
            bm = 64
        }
        if isUInt4 {
            switch bm {
            case 16: return (pipelines.qmmUInt4G32M16, 16)
            case 32: return (pipelines.qmmUInt4G32M32, 32)
            default: return (pipelines.qmmUInt4G32, 64)
            }
        } else {
            switch bm {
            case 16: return (pipelines.qmmInt8G32M16, 16)
            case 32: return (pipelines.qmmInt8G32M32, 32)
            default: return (pipelines.qmmInt8G32, 64)
            }
        }
    }

    @inline(__always)
    private func selectSwiGLU(M: Int, isUInt4: Bool) -> (MTLComputePipelineState, Int) {
        if profile.useNAXKernels && profile.useNativeQuantMPP && M > profile.qmvMaxM {
            let use128 = M >= 256
            if isUInt4 {
                return (use128 ? pipelines.qmmSwiGLUUInt4G32NAXM128 : pipelines.qmmSwiGLUUInt4G32NAX, use128 ? 128 : 64)
            } else {
                return (use128 ? pipelines.qmmSwiGLUInt8G32NAXM128 : pipelines.qmmSwiGLUInt8G32NAX, use128 ? 128 : 64)
            }
        }
        if profile.useNAXKernels && M >= 256 {
            return (isUInt4 ? pipelines.qmmSwiGLUUInt4G32M128 : pipelines.qmmSwiGLUInt8G32M128, 128)
        }
        let bm: Int
        if M <= 24 {
            bm = 16
        } else if M <= 48 || profile.useLowRegFallback {
            bm = 32
        } else {
            bm = 64
        }
        if isUInt4 {
            switch bm {
            case 16: return (pipelines.qmmSwiGLUUInt4G32M16, 16)
            case 32: return (pipelines.qmmSwiGLUUInt4G32M32, 32)
            default: return (pipelines.qmmSwiGLUUInt4G32, 64)
            }
        } else {
            switch bm {
            case 16: return (pipelines.qmmSwiGLUInt8G32M16, 16)
            case 32: return (pipelines.qmmSwiGLUInt8G32M32, 32)
            default: return (pipelines.qmmSwiGLUInt8G32, 64)
            }
        }
    }

    @inline(__always)
    private func dispatchQMM(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        W w: QuantWeight,
        resid: MTLBuffer, residOff: Int = 0,
        out: MTLBuffer, outOff: Int = 0,
        M: Int, N: Int, K: Int, addResidual: Bool = false
    ) {
        var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: addResidual ? 1 : 0)
        if M <= profile.qmvMaxM {
            enc.setComputePipelineState(w.isUInt4 ? pipelines.qmvUInt4G32 : pipelines.qmvInt8G32)
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(store.buffer, offset: w.qOff, index: 1)
            enc.setBuffer(store.buffer, offset: w.sOff, index: 2)
            enc.setBuffer(resid, offset: residOff, index: 3)
            enc.setBuffer(out, offset: outOff, index: 4)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 7) / 8, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        let (pso, bm) = selectQMM(M: M, N: N, isUInt4: w.isUInt4)
        enc.setComputePipelineState(pso)
        enc.setBuffer(A, offset: aOff, index: 0)
        enc.setBuffer(store.buffer, offset: w.qOff, index: 1)
        enc.setBuffer(store.buffer, offset: w.sOff, index: 2)
        enc.setBuffer(resid, offset: residOff, index: 3)
        enc.setBuffer(out, offset: outOff, index: 4)
        enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    @inline(__always)
    private func dispatchSwiGLU(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        gate: QuantWeight, up: QuantWeight,
        out: MTLBuffer, outOff: Int = 0,
        M: Int, N: Int, K: Int
    ) {
        precondition(gate.isUInt4 == up.isUInt4)
        var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        if M <= profile.qmvMaxM {
            enc.setComputePipelineState(gate.isUInt4 ? pipelines.qmvSwiGLUUInt4G32 : pipelines.qmvSwiGLUInt8G32)
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(store.buffer, offset: gate.qOff, index: 1)
            enc.setBuffer(store.buffer, offset: gate.sOff, index: 2)
            enc.setBuffer(store.buffer, offset: up.qOff, index: 3)
            enc.setBuffer(store.buffer, offset: up.sOff, index: 4)
            enc.setBuffer(out, offset: outOff, index: 5)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 3) / 4, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        let (pso, bm) = selectSwiGLU(M: M, isUInt4: gate.isUInt4)
        enc.setComputePipelineState(pso)
        enc.setBuffer(A, offset: aOff, index: 0)
        enc.setBuffer(store.buffer, offset: gate.qOff, index: 1)
        enc.setBuffer(store.buffer, offset: gate.sOff, index: 2)
        enc.setBuffer(store.buffer, offset: up.qOff, index: 3)
        enc.setBuffer(store.buffer, offset: up.sOff, index: 4)
        enc.setBuffer(out, offset: outOff, index: 5)
        enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    // MARK: - Tower Pre-Encoding Helpers

    public func encodeImage(_ input: ImageInput) throws -> EncodedImageBuffer {
        lock.lock()
        defer { lock.unlock() }
        return try visionEncoder.encode(rgb: input.rgb, width: input.width, height: input.height, geometry: input.geometry)
    }

    public func encodeAudio(_ input: AudioInput) throws -> EncodedAudioBuffer {
        lock.lock()
        defer { lock.unlock() }
        return try audioEncoder.encode(samples16k: input.samples16k)
    }

    // MARK: - High-Level Embedding API

    public func embedText(_ text: String, prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.text(text, prompt: prompt)], normalize: normalize)[0]
    }

    public func embedImage(_ input: ImageInput, prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.image(input, prompt: prompt)], normalize: normalize)[0]
    }

    public func embedImage(encoded: EncodedImageBuffer, prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.encodedImage(encoded, prompt: prompt)], normalize: normalize)[0]
    }

    public func embedAudio(_ input: AudioInput, prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.audio(input, prompt: prompt)], normalize: normalize)[0]
    }

    public func embedAudio(encoded: EncodedAudioBuffer, prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.encodedAudio(encoded, prompt: prompt)], normalize: normalize)[0]
    }

    public func embedMultimodal(_ parts: [MultimodalPart], prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([EmbedRequest(parts: parts, prompt: prompt)], normalize: normalize)[0]
    }

    /// True packed variable-length GPU batch embedding across arbitrary text, image, audio, and mixed requests!
    /// Packs all items end-to-end with zero padding tokens, executes the entire 28-layer bidirectional
    /// backbone in ONE single `MTLCommandBuffer`, and mean-pools per sequence on GPU.
    public func embedBatch(_ requests: [EmbedRequest], normalize: Bool = false) throws -> [EmbeddingResult] {
        guard !requests.isEmpty else { return [] }
        lock.lock()
        defer { lock.unlock() }

        let B = requests.count
        var allIds = [Int32]()
        var allImgMap = [Int32]()
        var allAudMap = [Int32]()
        var allPosT = [Int]()
        var allPosH = [Int]()
        var allPosW = [Int]()
        var segStarts = [UInt32]()
        var segEnds = [UInt32]()
        var segments = [(Int, Int)]()

        var allEncodedImages = [EncodedImageBuffer]()
        var allEncodedAudios = [EncodedAudioBuffer]()
        var perItemVisionMs = [Double](repeating: 0, count: B)
        var perItemAudioMs = [Double](repeating: 0, count: B)

        var globalImgTokOffset: Int32 = 0
        var globalAudTokOffset: Int32 = 0

        for (bIdx, req) in requests.enumerated() {
            var promptParts = [BidirLMChatTemplate.PromptPart]()
            for part in req.parts {
                switch part {
                case .text(let s):
                    promptParts.append(.text(s))
                case .image(let imgIn):
                    let enc = try visionEncoder.encode(rgb: imgIn.rgb, width: imgIn.width, height: imgIn.height, geometry: imgIn.geometry)
                    perItemVisionMs[bIdx] += enc.gpuMs
                    allEncodedImages.append(enc)
                    promptParts.append(.image(numTokens: enc.numTokens, gridTHW: enc.gridTHW))
                case .encodedImage(let enc):
                    allEncodedImages.append(enc)
                    promptParts.append(.image(numTokens: enc.numTokens, gridTHW: enc.gridTHW))
                case .audio(let audIn):
                    let enc = try audioEncoder.encode(samples16k: audIn.samples16k)
                    perItemAudioMs[bIdx] += enc.gpuMs
                    allEncodedAudios.append(enc)
                    promptParts.append(.audio(numTokens: enc.numTokens))
                case .encodedAudio(let enc):
                    allEncodedAudios.append(enc)
                    promptParts.append(.audio(numTokens: enc.numTokens))
                }
            }

            let prep = BidirLMChatTemplate.prepare(parts: promptParts, prompt: req.prompt, tokenizer: tokenizer)
            let (pt, ph, pw) = MRoPE.computePositions(inputIds: prep.inputIds, imageGridsTHW: prep.imageGridsTHW)

            let start = allIds.count
            let end = start + prep.seqLen
            segStarts.append(UInt32(start))
            segEnds.append(UInt32(end))
            segments.append((start, end))

            allIds.append(contentsOf: prep.inputIds)
            for m in prep.imgMap {
                allImgMap.append(m >= 0 ? (m + globalImgTokOffset) : -1)
            }
            for m in prep.audMap {
                allAudMap.append(m >= 0 ? (m + globalAudTokOffset) : -1)
            }
            allPosT.append(contentsOf: pt)
            allPosH.append(contentsOf: ph)
            allPosW.append(contentsOf: pw)

            globalImgTokOffset += Int32(prep.totalImageTokens)
            globalAudTokOffset += Int32(prep.totalAudioTokens)
        }

        let S = allIds.count
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: allPosT, posH: allPosH, posW: allPosW)
        let tiles = VarlenTileDesc.build(segments: segments, blockRows: 32)

        arena.ensureSeqCapacity(S)
        arena.ensureBatchAndTileCapacity(batch: B, tiles: tiles.count)

        memcpy(arena.inputIds.contents(), allIds, S * 4)
        memcpy(arena.imgMap.contents(), allImgMap, S * 4)
        memcpy(arena.audMap.contents(), allAudMap, S * 4)
        cos16.withUnsafeBytes { _ = memcpy(arena.ropeCos.contents(), $0.baseAddress!, $0.count) }
        sin16.withUnsafeBytes { _ = memcpy(arena.ropeSin.contents(), $0.baseAddress!, $0.count) }
        tiles.withUnsafeBytes { _ = memcpy(arena.tileDescs.contents(), $0.baseAddress!, $0.count) }
        memcpy(arena.segStarts.contents(), segStarts, B * 4)
        memcpy(arena.segEnds.contents(), segEnds, B * 4)

        guard let cmd = queue.makeCommandBuffer() else {
            throw EmbedderError.commandBufferFailed
        }

        // Resolve multimodal GPU buffers (zero-copy when <= 1 image / <= 1 audio, GPU blit concat when > 1!)
        let hasImages = !allEncodedImages.isEmpty
        let imgBuf: MTLBuffer
        let ds0Buf: MTLBuffer
        let ds1Buf: MTLBuffer
        if allEncodedImages.isEmpty {
            imgBuf = arena.dummyHalf
            ds0Buf = arena.dummyHalf
            ds1Buf = arena.dummyHalf
        } else if allEncodedImages.count == 1 {
            imgBuf = allEncodedImages[0].buffer
            ds0Buf = allEncodedImages[0].deepstack0
            ds1Buf = allEncodedImages[0].deepstack1
        } else {
            let totalBytes = Int(globalImgTokOffset) * 2048 * 2
            if arena.multiImgConcat.length < totalBytes {
                arena.multiImgConcat = device.makeBuffer(length: totalBytes, options: .storageModePrivate)!
                arena.multiDS0Concat = device.makeBuffer(length: totalBytes, options: .storageModePrivate)!
                arena.multiDS1Concat = device.makeBuffer(length: totalBytes, options: .storageModePrivate)!
            }
            if let blit = cmd.makeBlitCommandEncoder() {
                var dstOff = 0
                for im in allEncodedImages {
                    let bytes = im.numTokens * 2048 * 2
                    blit.copy(from: im.buffer, sourceOffset: 0, to: arena.multiImgConcat, destinationOffset: dstOff, size: bytes)
                    blit.copy(from: im.deepstack0, sourceOffset: 0, to: arena.multiDS0Concat, destinationOffset: dstOff, size: bytes)
                    blit.copy(from: im.deepstack1, sourceOffset: 0, to: arena.multiDS1Concat, destinationOffset: dstOff, size: bytes)
                    dstOff += bytes
                }
                blit.endEncoding()
            }
            imgBuf = arena.multiImgConcat
            ds0Buf = arena.multiDS0Concat
            ds1Buf = arena.multiDS1Concat
        }

        let audBuf: MTLBuffer
        if allEncodedAudios.isEmpty {
            audBuf = arena.dummyHalf
        } else if allEncodedAudios.count == 1 {
            audBuf = allEncodedAudios[0].buffer
        } else {
            let totalBytes = Int(globalAudTokOffset) * 2048 * 2
            if arena.multiAudConcat.length < totalBytes {
                arena.multiAudConcat = device.makeBuffer(length: totalBytes, options: .storageModePrivate)!
            }
            if let blit = cmd.makeBlitCommandEncoder() {
                var dstOff = 0
                for au in allEncodedAudios {
                    let bytes = au.numTokens * 2048 * 2
                    blit.copy(from: au.buffer, sourceOffset: 0, to: arena.multiAudConcat, destinationOffset: dstOff, size: bytes)
                    dstOff += bytes
                }
                blit.endEncoding()
            }
            audBuf = arena.multiAudConcat
        }

        guard let enc = cmd.makeComputeCommandEncoder() else {
            throw EmbedderError.commandBufferFailed
        }

        // 1. Token embedding lookup + GPU vision & audio feature scatter -> arena.resid [S, 2048]
        var embP = EmbedParams(S: UInt32(S), H: 2048)
        enc.setComputePipelineState(pipelines.embedInt8MultimodalScatter)
        enc.setBuffer(arena.inputIds, offset: 0, index: 0)
        enc.setBuffer(store.buffer, offset: embedQOff, index: 1)
        enc.setBuffer(store.buffer, offset: embedSOff, index: 2)
        enc.setBuffer(arena.imgMap, offset: 0, index: 3)
        enc.setBuffer(imgBuf, offset: 0, index: 4)
        enc.setBuffer(arena.audMap, offset: 0, index: 5)
        enc.setBuffer(audBuf, offset: 0, index: 6)
        enc.setBuffer(arena.resid, offset: 0, index: 7)
        enc.setBytes(&embP, length: MemoryLayout<EmbedParams>.size, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: 16, height: S, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        var attnP = BackboneAttnParams(S: UInt32(S), numTiles: UInt32(tiles.count), rmsEps: rmsEps)
        let H = 2048
        let inter = 6144

        // 2. 28 Bidirectional Qwen3 Transformer Layers + DeepStack injection after layers 0 & 1
        for L in layers {
            // input_layernorm (addDelta = 0 on layer 0 & right after DeepStack; otherwise fused with previous layer's MLP delta!)
            let addPrevMlp = (L.index > 0) && !(hasImages && (L.index == 1 || L.index == 2))
            var rnIn = RmsNormParams(S: UInt32(S), H: 2048, addDelta: addPrevMlp ? 1 : 0, eps: rmsEps)
            enc.setComputePipelineState(pipelines.fusedAddRMSNorm)
            enc.setBuffer(arena.resid, offset: 0, index: 0)
            enc.setBuffer(arena.blockDelta, offset: 0, index: 1)
            enc.setBuffer(store.buffer, offset: L.inputNorm, index: 2)
            enc.setBuffer(arena.normed, offset: 0, index: 3)
            enc.setBytes(&rnIn, length: MemoryLayout<RmsNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // Fused QKV projection [S, 2048] -> [S, 4096]
            dispatchQMM(
                enc: enc, A: arena.normed, W: L.attnQkv,
                resid: arena.resid, out: arena.attnQkv.buffer, outOff: arena.attnQkv.offset,
                M: S, N: 4096, K: H
            )

            // Q/K RMSNorm + 128-dim Interleaved M-RoPE + Head-Major Scatter
            enc.setComputePipelineState(pipelines.attnQKNormMRoPEScatter)
            enc.setBuffer(arena.attnQkv.buffer, offset: arena.attnQkv.offset, index: 0)
            enc.setBuffer(store.buffer, offset: L.qNorm, index: 1)
            enc.setBuffer(store.buffer, offset: L.kNorm, index: 2)
            enc.setBuffer(arena.ropeCos, offset: 0, index: 3)
            enc.setBuffer(arena.ropeSin, offset: 0, index: 4)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 5)
            enc.setBuffer(arena.attnK.buffer, offset: arena.attnK.offset, index: 6)
            enc.setBuffer(arena.attnV.buffer, offset: arena.attnV.offset, index: 7)
            enc.setBytes(&attnP, length: MemoryLayout<BackboneAttnParams>.size, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: 24, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            // Packed Variable-Length Bidirectional MPP FlashAttention-2
            enc.setComputePipelineState(pipelines.flashAttn2BidirBackbone)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 0)
            enc.setBuffer(arena.attnK.buffer, offset: arena.attnK.offset, index: 1)
            enc.setBuffer(arena.attnV.buffer, offset: arena.attnV.offset, index: 2)
            enc.setBuffer(arena.tileDescs, offset: 0, index: 3)
            enc.setBuffer(arena.attnOut.buffer, offset: arena.attnOut.offset, index: 4)
            enc.setBytes(&attnP, length: MemoryLayout<BackboneAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: tiles.count, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            // o_proj -> arena.blockDelta [S, 2048]
            dispatchQMM(
                enc: enc, A: arena.attnOut.buffer, aOff: arena.attnOut.offset, W: L.attnO,
                resid: arena.resid, out: arena.blockDelta,
                M: S, N: H, K: H
            )

            // Fused resid += attn_delta + post_attention_layernorm -> arena.normed
            var rnPost = RmsNormParams(S: UInt32(S), H: 2048, addDelta: 1, eps: rmsEps)
            enc.setComputePipelineState(pipelines.fusedAddRMSNorm)
            enc.setBuffer(arena.resid, offset: 0, index: 0)
            enc.setBuffer(arena.blockDelta, offset: 0, index: 1)
            enc.setBuffer(store.buffer, offset: L.postAttnNorm, index: 2)
            enc.setBuffer(arena.normed, offset: 0, index: 3)
            enc.setBytes(&rnPost, length: MemoryLayout<RmsNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // Fused SwiGLU MLP: silu(gate(normed)) * up(normed) -> arena.mlpMid [S, 6144]
            dispatchSwiGLU(
                enc: enc, A: arena.normed, gate: L.mlpGate, up: L.mlpUp,
                out: arena.mlpMid.buffer, outOff: arena.mlpMid.offset,
                M: S, N: inter, K: H
            )

            // MLP down_proj: add directly into resid on DeepStack layers (0, 1) so DeepStack adds cleanly,
            // otherwise write to blockDelta and fuse into next layer's input_layernorm!
            let isDSLayer = hasImages && (L.index == 0 || L.index == 1)
            dispatchQMM(
                enc: enc, A: arena.mlpMid.buffer, aOff: arena.mlpMid.offset, W: L.mlpDown,
                resid: arena.resid, out: isDSLayer ? arena.resid : arena.blockDelta,
                M: S, N: H, K: inter, addResidual: isDSLayer
            )

            // DeepStack visual injection after text layers 0 & 1!
            if isDSLayer {
                enc.setComputePipelineState(pipelines.deepstackVisualAdd)
                enc.setBuffer(arena.resid, offset: 0, index: 0)
                enc.setBuffer(arena.imgMap, offset: 0, index: 1)
                enc.setBuffer(L.index == 0 ? ds0Buf : ds1Buf, offset: 0, index: 2)
                enc.setBytes(&embP, length: MemoryLayout<EmbedParams>.size, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 16, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }

        // 3. Final resid += last_mlp_delta + F.norm -> arena.normed [S, 2048]
        var rnFinal = RmsNormParams(S: UInt32(S), H: 2048, addDelta: 1, eps: rmsEps)
        enc.setComputePipelineState(pipelines.fusedAddRMSNorm)
        enc.setBuffer(arena.resid, offset: 0, index: 0)
        enc.setBuffer(arena.blockDelta, offset: 0, index: 1)
        enc.setBuffer(store.buffer, offset: finalNormOff, index: 2)
        enc.setBuffer(arena.normed, offset: 0, index: 3)
        enc.setBytes(&rnFinal, length: MemoryLayout<RmsNormParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 4. Mean pooling across packed segments -> arena.pooledOutFP32 [B, 2048] float
        var poolP = PoolParams(batchSize: UInt32(B), H: 2048)
        enc.setComputePipelineState(pipelines.meanPoolVarlen)
        enc.setBuffer(arena.normed, offset: 0, index: 0)
        enc.setBuffer(arena.segStarts, offset: 0, index: 1)
        enc.setBuffer(arena.segEnds, offset: 0, index: 2)
        enc.setBuffer(arena.pooledOutFP32, offset: 0, index: 3)
        enc.setBytes(&poolP, length: MemoryLayout<PoolParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let totalBackboneMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        let perItemBbMs = totalBackboneMs / Double(B)
        let outPtr = arena.pooledOutFP32.contents().bindMemory(to: Float.self, capacity: B * 2048)

        var results = [EmbeddingResult]()
        results.reserveCapacity(B)
        for b in 0..<B {
            var vec = [Float](repeating: 0, count: 2048)
            memcpy(&vec, outPtr.advanced(by: b * 2048), 2048 * MemoryLayout<Float>.size)
            var sumSq: Double = 0
            for v in vec { sumSq += Double(v) * Double(v) }
            let norm = Float(sqrt(sumSq))
            if normalize && norm > 1e-12 {
                let inv = 1.0 / norm
                for i in 0..<2048 { vec[i] *= inv }
            }
            results.append(EmbeddingResult(
                embedding: vec,
                norm: normalize ? 1.0 : norm,
                seqLen: segments[b].1 - segments[b].0,
                visionMs: perItemVisionMs[b],
                audioMs: perItemAudioMs[b],
                backboneMs: perItemBbMs
            ))
        }
        return results
    }

    /// Exact FP64-accumulated cosine similarity between two embeddings.
    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var dot: Double = 0, na: Double = 0, nb: Double = 0
        for i in 0..<a.count {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y
            na += x * x
            nb += y * y
        }
        let denom = sqrt(na * nb)
        return denom > 0 ? Float(dot / denom) : 0
    }
}
