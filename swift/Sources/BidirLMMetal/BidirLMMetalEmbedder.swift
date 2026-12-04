import CoreGraphics
import Foundation
@_exported import BidirLMHost
import Metal

/// Bare-metal Swift 6.4 + Metal 4 / MPP omnimodal embedding engine for `BidirLM-Omni-2.5B-Embedding` (macOS 26.2+).
///
/// Zero runtime shader compilation (precompiled `.metallib`), zero-copy `mmap` `.bidirmetal` weights (<16 ms),
/// zero sequence-length padding, lazy Vision & Audio towers (`0 MiB` until used) with `releaseTransientMemory()`,
/// dual FP16/`int8_g32` tower support, DeepStack injection at backbone layers 0 & 1, and packed variable-length
/// GPU batching (`embedBatch`) across text, image, audio, and interleaved multimodal inputs.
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

        public init(url: URL, geometry: VisionGeometry? = nil, applyExifOrientation: Bool = true) throws {
            let decoded = try ImagePreprocess.loadRGB(from: url, applyExifOrientation: applyExifOrientation)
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

    public struct VideoInput: Sendable {
        public let framesRGB: [[UInt8]]
        public let width: Int
        public let height: Int
        public let sliceTimestamps: [Double]
        public let geometry: VideoGeometry?
        public let maxPixels: Int?

        public var numFrames: Int { framesRGB.count }

        /// Create a video input from raw RGB `[height * width * 3]` frames.
        /// Supply either explicit per-frame `frameTimestampsSeconds` or a constant `fps` (default 2.0).
        public init(
            framesRGB: [[UInt8]],
            width: Int,
            height: Int,
            fps: Double = VideoGeometry.defaultFPS,
            frameTimestampsSeconds: [Double]? = nil,
            geometry: VideoGeometry? = nil,
            maxPixels: Int? = nil
        ) throws {
            guard framesRGB.count >= VideoGeometry.temporalPatchSize else {
                throw VideoPreprocess.VideoError.invalidFrameCount(framesRGB.count)
            }
            let expectedBytes = width * height * 3
            guard width > 0, height > 0 else {
                throw ImagePreprocess.ImageError.invalidDimensions(width: width, height: height, byteCount: expectedBytes)
            }
            for (i, frame) in framesRGB.enumerated() where frame.count != expectedBytes {
                throw VideoPreprocess.VideoError.inconsistentFrameDimensions(
                    expectedWidth: width, expectedHeight: height, frameIndex: i, gotBytes: frame.count
                )
            }
            let sliceTs: [Double]
            if let explicit = frameTimestampsSeconds {
                guard explicit.count == framesRGB.count else {
                    throw VideoPreprocess.VideoError.invalidTimestamps(expected: framesRGB.count, got: explicit.count)
                }
                sliceTs = try VideoPreprocess.calculateSliceTimestamps(frameTimestampsSeconds: explicit)
            } else {
                let indices = Array(0..<framesRGB.count)
                sliceTs = try VideoPreprocess.calculateSliceTimestamps(frameIndices: indices, videoFPS: fps)
            }
            self.framesRGB = framesRGB
            self.width = width
            self.height = height
            self.sliceTimestamps = sliceTs
            self.geometry = geometry
            self.maxPixels = maxPixels
        }

        /// Create a video input from an array of equal-dimension `ImageInput` frames.
        public init(
            frames: [ImageInput],
            fps: Double = VideoGeometry.defaultFPS,
            frameTimestampsSeconds: [Double]? = nil,
            geometry: VideoGeometry? = nil,
            maxPixels: Int? = nil
        ) throws {
            guard let first = frames.first else {
                throw VideoPreprocess.VideoError.invalidFrameCount(0)
            }
            for (i, f) in frames.enumerated() where f.width != first.width || f.height != first.height {
                throw VideoPreprocess.VideoError.inconsistentFrameDimensions(
                    expectedWidth: first.width, expectedHeight: first.height, frameIndex: i, gotBytes: f.rgb.count
                )
            }
            try self.init(
                framesRGB: frames.map(\.rgb),
                width: first.width,
                height: first.height,
                fps: fps,
                frameTimestampsSeconds: frameTimestampsSeconds,
                geometry: geometry,
                maxPixels: maxPixels
            )
        }

        /// Create a video input from an array of equal-dimension `CGImage` frames.
        public init(
            cgImages: [CGImage],
            fps: Double = VideoGeometry.defaultFPS,
            frameTimestampsSeconds: [Double]? = nil,
            geometry: VideoGeometry? = nil,
            maxPixels: Int? = nil
        ) throws {
            guard cgImages.count >= VideoGeometry.temporalPatchSize else {
                throw VideoPreprocess.VideoError.invalidFrameCount(cgImages.count)
            }
            var framesRGB = [[UInt8]]()
            framesRGB.reserveCapacity(cgImages.count)
            var expectedW = 0
            var expectedH = 0
            for (i, img) in cgImages.enumerated() {
                let decoded = try ImagePreprocess.extractRGB(from: img)
                if i == 0 {
                    expectedW = decoded.width
                    expectedH = decoded.height
                } else if decoded.width != expectedW || decoded.height != expectedH {
                    throw VideoPreprocess.VideoError.inconsistentFrameDimensions(
                        expectedWidth: expectedW, expectedHeight: expectedH, frameIndex: i, gotBytes: decoded.rgb.count
                    )
                }
                framesRGB.append(decoded.rgb)
            }
            try self.init(
                framesRGB: framesRGB,
                width: expectedW,
                height: expectedH,
                fps: fps,
                frameTimestampsSeconds: frameTimestampsSeconds,
                geometry: geometry,
                maxPixels: maxPixels
            )
        }

        /// Decode sampled RGB frames synchronously from a local movie file (`.mp4`, `.mov`, etc.).
        public init(
            url: URL,
            fps: Double? = nil,
            numFrames: Int? = nil,
            minFrames: Int = VideoGeometry.defaultMinFrames,
            maxFrames: Int = VideoGeometry.defaultMaxFrames,
            geometry: VideoGeometry? = nil,
            maxPixels: Int? = nil
        ) throws {
            let loaded = try VideoPreprocess.loadFrames(
                from: url, fps: fps, numFrames: numFrames, minFrames: minFrames, maxFrames: maxFrames
            )
            let sliceTs = try VideoPreprocess.calculateSliceTimestamps(
                frameIndices: loaded.frameIndices, videoFPS: loaded.sourceFPS
            )
            self.framesRGB = loaded.framesRGB
            self.width = loaded.width
            self.height = loaded.height
            self.sliceTimestamps = sliceTs
            self.geometry = geometry
            self.maxPixels = maxPixels
        }

        /// Decode sampled RGB frames asynchronously from a local movie file without blocking caller threads.
        public static func load(
            url: URL,
            fps: Double? = nil,
            numFrames: Int? = nil,
            minFrames: Int = VideoGeometry.defaultMinFrames,
            maxFrames: Int = VideoGeometry.defaultMaxFrames,
            geometry: VideoGeometry? = nil,
            maxPixels: Int? = nil
        ) async throws -> VideoInput {
            let loaded = try await VideoPreprocess.loadFramesAsync(
                from: url, fps: fps, numFrames: numFrames, minFrames: minFrames, maxFrames: maxFrames
            )
            let sliceTs = try VideoPreprocess.calculateSliceTimestamps(
                frameIndices: loaded.frameIndices, videoFPS: loaded.sourceFPS
            )
            return VideoInput(
                prevalidatedFrames: loaded.framesRGB,
                width: loaded.width,
                height: loaded.height,
                sliceTimestamps: sliceTs,
                geometry: geometry,
                maxPixels: maxPixels
            )
        }

        private init(
            prevalidatedFrames: [[UInt8]],
            width: Int,
            height: Int,
            sliceTimestamps: [Double],
            geometry: VideoGeometry?,
            maxPixels: Int?
        ) {
            self.framesRGB = prevalidatedFrames
            self.width = width
            self.height = height
            self.sliceTimestamps = sliceTimestamps
            self.geometry = geometry
            self.maxPixels = maxPixels
        }
    }

    public enum MultimodalPart: @unchecked Sendable {
        case text(String)
        case image(ImageInput)
        case encodedImage(EncodedImageBuffer)
        case video(VideoInput)
        case encodedVideo(EncodedVideoBuffer)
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

        public static func image(_ image: ImageInput) -> EmbedRequest {
            EmbedRequest(parts: [.image(image)], prompt: nil)
        }

        public static func encodedImage(_ image: EncodedImageBuffer) -> EmbedRequest {
            EmbedRequest(parts: [.encodedImage(image)], prompt: nil)
        }

        public static func video(_ video: VideoInput) -> EmbedRequest {
            EmbedRequest(parts: [.video(video)], prompt: nil)
        }

        public static func encodedVideo(_ video: EncodedVideoBuffer) -> EmbedRequest {
            EmbedRequest(parts: [.encodedVideo(video)], prompt: nil)
        }

        public static func audio(_ audio: AudioInput) -> EmbedRequest {
            EmbedRequest(parts: [.audio(audio)], prompt: nil)
        }

        public static func encodedAudio(_ audio: EncodedAudioBuffer) -> EmbedRequest {
            EmbedRequest(parts: [.encodedAudio(audio)], prompt: nil)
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
        case mismatchedQuantDtypes(String)

        public var errorDescription: String? {
            switch self {
            case .noMetalDevice: return "MTLCreateSystemDefaultDevice() returned nil"
            case .missingWeights(let d): return "No .bidirmetal weight archive found in \(d)"
            case .missingTokenizer(let d): return "No tokenizer.json found in \(d)"
            case .commandBufferFailed: return "Failed to create Metal command buffer or encoder"
            case .mismatchedQuantDtypes(let msg): return "Mismatched quantized weight dtypes: \(msg)"
            }
        }
    }

    private struct LayerOffsets {
        let index: Int
        let inputNorm: Int
        let postAttnNorm: Int
        let qNorm: Int
        let kNorm: Int
        let attnQkv: MetalWeightStore.QuantWeight
        let attnO: MetalWeightStore.QuantWeight
        let mlpGate: MetalWeightStore.QuantWeight
        let mlpUp: MetalWeightStore.QuantWeight
        let mlpDown: MetalWeightStore.QuantWeight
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
    private let vocabSize: UInt32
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
        self.pipelines = try MetalPipelineLibrary(
            device: dev,
            profile: self.profile,
            warmUpBackbone: true,
            includeUInt4: wStore.hasUInt4Weights
        )
        self.arena = try MetalScratchArena(device: dev, initialMaxSeq: self.profile.defaultInitialMaxSeq)
        self.visionEncoder = try MetalVisionEncoder(device: dev, queue: q, store: wStore, pipelines: pipelines, profile: self.profile)
        self.audioEncoder = try MetalAudioEncoder(device: dev, queue: q, store: wStore, pipelines: pipelines, profile: self.profile)
        self.tokenizer = try Qwen3Tokenizer(tokenizerJSONURL: tURL)

        let embE = try wStore.tensor("E.embed")
        guard let embScales = embE.scalesOffset else {
            throw MetalWeightStore.StoreError.missingScales("E.embed")
        }
        self.embedQOff = embE.offset
        self.embedSOff = embScales
        self.finalNormOff = try wStore.tensor("F.norm").offset
        self.rmsEps = wStore.manifest.textConfig.rmsNormEps
        self.vocabSize = UInt32(wStore.manifest.textConfig.vocabSize)

        var lArr = [LayerOffsets]()
        for i in 0..<wStore.manifest.textConfig.numHiddenLayers {
            let gate = try wStore.quantTensor("L\(i).mlp.gate")
            let up = try wStore.quantTensor("L\(i).mlp.up")
            guard gate.isUInt4 == up.isUInt4 else {
                throw EmbedderError.mismatchedQuantDtypes("Layer \(i) mlp.gate and mlp.up must share quantization dtype")
            }
            lArr.append(LayerOffsets(
                index: i,
                inputNorm: try wStore.tensor("L\(i).input_norm").offset,
                postAttnNorm: try wStore.tensor("L\(i).post_attn_norm").offset,
                qNorm: try wStore.tensor("L\(i).attn.q_norm").offset,
                kNorm: try wStore.tensor("L\(i).attn.k_norm").offset,
                attnQkv: try wStore.quantTensor("L\(i).attn.qkv"),
                attnO: try wStore.quantTensor("L\(i).attn.o"),
                mlpGate: gate,
                mlpUp: up,
                mlpDown: try wStore.quantTensor("L\(i).mlp.down")
            ))
        }
        self.layers = lArr

        let d = ContinuousClock.now - t0
        self.initSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    /// Release lazily allocated Vision & Audio scratch buffers (reclaiming them to 0 B),
    /// and optionally trim oversized backbone scratch back to initial baseline capacity.
    public func releaseTransientMemory(resetBackboneArena: Bool = false) throws {
        lock.lock()
        defer { lock.unlock() }
        visionEncoder.releaseScratch()
        audioEncoder.releaseScratch()
        if resetBackboneArena {
            try arena.trimMemory()
        }
    }

    // MARK: - Adaptive M1–M6 / NAX Quantized GEMM & SwiGLU Dispatch

    @inline(__always)
    private func selectQMM(M: Int, N: Int, isUInt4: Bool) throws -> (MTLComputePipelineState, Int) {
        if profile.useNAXKernels && profile.useNativeQuantMPP && M > profile.qmvMaxM {
            let kern: MetalPipelineLibrary.Kernel
            let bm: Int
            if M >= 256 {
                bm = 128; kern = isUInt4 ? .qmmUInt4G32NAXM128 : .qmmInt8G32NAXM128
            } else if M <= 24 {
                bm = 16; kern = isUInt4 ? .qmmUInt4G32NAXM16 : .qmmInt8G32NAXM16
            } else if M <= 48 {
                bm = 32; kern = isUInt4 ? .qmmUInt4G32NAXM32 : .qmmInt8G32NAXM32
            } else {
                bm = 64; kern = isUInt4 ? .qmmUInt4G32NAX : .qmmInt8G32NAX
            }
            return (try pipelines.pso(kern), bm)
        }
        if profile.useNAXKernels && M >= 256 {
            return (try pipelines.pso(isUInt4 ? .qmmUInt4G32M128 : .qmmInt8G32M128), 128)
        }
        let bm: Int
        if M <= 24 {
            bm = 16
        } else if M <= 48 || (!profile.preferBM64OnNarrowN && N <= 2048 && M <= 160) {
            bm = 32
        } else {
            bm = 64
        }
        let kern: MetalPipelineLibrary.Kernel
        if isUInt4 {
            switch bm {
            case 16: kern = .qmmUInt4G32M16
            case 32: kern = .qmmUInt4G32M32
            default: kern = .qmmUInt4G32
            }
        } else {
            switch bm {
            case 16: kern = .qmmInt8G32M16
            case 32: kern = .qmmInt8G32M32
            default: kern = .qmmInt8G32
            }
        }
        return (try pipelines.pso(kern), bm)
    }

    @inline(__always)
    private func selectSwiGLU(M: Int, isUInt4: Bool) throws -> (MTLComputePipelineState, Int) {
        if profile.useNAXKernels && profile.useNativeQuantMPP && M > profile.qmvMaxM {
            let kern: MetalPipelineLibrary.Kernel
            let bm: Int
            if M >= 256 {
                bm = 128; kern = isUInt4 ? .qmmSwiGLUUInt4G32NAXM128 : .qmmSwiGLUInt8G32NAXM128
            } else if M <= 24 {
                bm = 16; kern = isUInt4 ? .qmmSwiGLUUInt4G32NAXM16 : .qmmSwiGLUInt8G32NAXM16
            } else if M <= 48 {
                bm = 32; kern = isUInt4 ? .qmmSwiGLUUInt4G32NAXM32 : .qmmSwiGLUInt8G32NAXM32
            } else {
                bm = 64; kern = isUInt4 ? .qmmSwiGLUUInt4G32NAX : .qmmSwiGLUInt8G32NAX
            }
            return (try pipelines.pso(kern), bm)
        }
        if profile.useNAXKernels && M >= 256 {
            return (try pipelines.pso(isUInt4 ? .qmmSwiGLUUInt4G32M128 : .qmmSwiGLUInt8G32M128), 128)
        }
        let bm: Int
        if M <= 24 {
            bm = 16
        } else if M <= 48 || profile.useLowRegFallback {
            bm = 32
        } else {
            bm = 64
        }
        let kern: MetalPipelineLibrary.Kernel
        if isUInt4 {
            switch bm {
            case 16: kern = .qmmSwiGLUUInt4G32M16
            case 32: kern = .qmmSwiGLUUInt4G32M32
            default: kern = .qmmSwiGLUUInt4G32
            }
        } else {
            switch bm {
            case 16: kern = .qmmSwiGLUInt8G32M16
            case 32: kern = .qmmSwiGLUInt8G32M32
            default: kern = .qmmSwiGLUInt8G32
            }
        }
        return (try pipelines.pso(kern), bm)
    }

    @inline(__always)
    private func dispatchQMM(
        enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        W w: MetalWeightStore.QuantWeight,
        resid: MTLBuffer, residOff: Int = 0,
        out: MTLBuffer, outOff: Int = 0,
        M: Int, N: Int, K: Int, addResidual: Bool = false
    ) throws {
        var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: addResidual ? 1 : 0)
        if M <= profile.qmvMaxM {
            enc.setComputePipelineState(try pipelines.pso(w.isUInt4 ? .qmvUInt4G32 : .qmvInt8G32))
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
        if M <= profile.batchedQmvMaxM {
            enc.setComputePipelineState(try pipelines.pso(w.isUInt4 ? .qmvBatchUInt4G32 : .qmvBatchInt8G32))
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(store.buffer, offset: w.qOff, index: 1)
            enc.setBuffer(store.buffer, offset: w.sOff, index: 2)
            enc.setBuffer(resid, offset: residOff, index: 3)
            enc.setBuffer(out, offset: outOff, index: 4)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 3) / 4, height: (M + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        let (pso, bm) = try selectQMM(M: M, N: N, isUInt4: w.isUInt4)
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
        gate: MetalWeightStore.QuantWeight, up: MetalWeightStore.QuantWeight,
        out: MTLBuffer, outOff: Int = 0,
        M: Int, N: Int, K: Int
    ) throws {
        var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        if M <= profile.qmvMaxM {
            enc.setComputePipelineState(try pipelines.pso(gate.isUInt4 ? .qmvSwiGLUUInt4G32 : .qmvSwiGLUInt8G32))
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
        if M <= profile.batchedQmvMaxM {
            enc.setComputePipelineState(try pipelines.pso(gate.isUInt4 ? .qmvBatchSwiGLUUInt4G32 : .qmvBatchSwiGLUInt8G32))
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(store.buffer, offset: gate.qOff, index: 1)
            enc.setBuffer(store.buffer, offset: gate.sOff, index: 2)
            enc.setBuffer(store.buffer, offset: up.qOff, index: 3)
            enc.setBuffer(store.buffer, offset: up.sOff, index: 4)
            enc.setBuffer(out, offset: outOff, index: 5)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: (N + 3) / 4, height: (M + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        let (pso, bm) = try selectSwiGLU(M: M, isUInt4: gate.isUInt4)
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
        let prep = try MetalVisionEncoder.prepareCPU(
            rgb: input.rgb, width: input.width, height: input.height, geometry: input.geometry
        )
        lock.lock()
        defer { lock.unlock() }
        let (cmd, outBuf, ds0Buf, ds1Buf) = try visionEncoder.enqueueEncode(prepared: prep, useDedicatedStaging: false)
        cmd.waitUntilCompleted()
        let gpuMs = try MetalPipelineLibrary.verifyCompleted(cmd, stage: "BidirLMMetalEmbedder.encodeImage")
        return EncodedImageBuffer(buffer: outBuf, deepstack0: ds0Buf, deepstack1: ds1Buf, geometry: prep.geometry, gpuMs: gpuMs)
    }

    public func encodeVideo(_ input: VideoInput) throws -> EncodedVideoBuffer {
        let prep = try MetalVisionEncoder.prepareVideoCPU(
            framesRGB: input.framesRGB,
            width: input.width,
            height: input.height,
            sliceTimestamps: input.sliceTimestamps,
            geometry: input.geometry,
            maxPixels: input.maxPixels
        )
        lock.lock()
        defer { lock.unlock() }
        let (cmds, outBuf, ds0Buf, ds1Buf) = try visionEncoder.enqueueEncodeChunkedVideo(prepared: prep)
        var totalMs = 0.0
        for c in cmds {
            c.commandBuffer.waitUntilCompleted()
            totalMs += try MetalPipelineLibrary.verifyCompleted(c.commandBuffer, stage: "BidirLMMetalEmbedder.encodeVideo")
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

    public func encodeAudio(_ input: AudioInput) throws -> EncodedAudioBuffer {
        let prep = try MetalAudioEncoder.prepareCPU(samples16k: input.samples16k)
        lock.lock()
        defer { lock.unlock() }
        let (cmd, outBuf) = try audioEncoder.enqueueEncode(prepared: prep, useDedicatedStaging: false)
        cmd.waitUntilCompleted()
        let gpuMs = try MetalPipelineLibrary.verifyCompleted(cmd, stage: "BidirLMMetalEmbedder.encodeAudio")
        return EncodedAudioBuffer(buffer: outBuf, numTokens: prep.totalTokens, melFrames: prep.numFrames, gpuMs: gpuMs)
    }

    // MARK: - High-Level Embedding API

    public func embedText(_ text: String, prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.text(text, prompt: prompt)], normalize: normalize)[0]
    }

    public func embedImage(_ input: ImageInput, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.image(input)], normalize: normalize)[0]
    }

    public func embedImage(encoded: EncodedImageBuffer, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.encodedImage(encoded)], normalize: normalize)[0]
    }

    public func embedVideo(_ input: VideoInput, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.video(input)], normalize: normalize)[0]
    }

    public func embedVideo(encoded: EncodedVideoBuffer, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.encodedVideo(encoded)], normalize: normalize)[0]
    }

    public func embedAudio(_ input: AudioInput, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.audio(input)], normalize: normalize)[0]
    }

    public func embedAudio(encoded: EncodedAudioBuffer, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([.encodedAudio(encoded)], normalize: normalize)[0]
    }

    public func embedMultimodal(_ parts: [MultimodalPart], prompt: String? = nil, normalize: Bool = false) throws -> EmbeddingResult {
        try embedBatch([EmbedRequest(parts: parts, prompt: prompt)], normalize: normalize)[0]
    }

    private enum ResolvedImage {
        case preEncoded(buf: MTLBuffer, ds0: MTLBuffer, ds1: MTLBuffer, numTokens: Int)
        case raw(batchIdx: Int, prep: MetalVisionEncoder.PreparedCPU)
    }

    private enum ResolvedAudio {
        case preEncoded(EncodedAudioBuffer)
        case raw(batchIdx: Int, prep: MetalAudioEncoder.PreparedCPU)
    }

    /// True packed variable-length GPU batch embedding across arbitrary text, image, audio, and mixed requests.
    ///
    /// Runs all CPU preprocessing (tokenization, WhisperMel STFT, bicubic coeff tables, M-RoPE) outside the
    /// GPU lock, submits any raw Vision/Audio tower command buffers asynchronously on the FIFO command queue
    /// (zero CPU stall between towers and backbone), executes the entire 28-layer bidirectional backbone in
    /// one command buffer, and waits once at the end with full GPU status verification.
    public func embedBatch(_ requests: [EmbedRequest], normalize: Bool = false) throws -> [EmbeddingResult] {
        guard !requests.isEmpty else { return [] }

        // --- Stage 1: Pure CPU preparation (OUTSIDE GPU lock) ---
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

        var resolvedImages = [ResolvedImage]()
        var resolvedAudios = [ResolvedAudio]()
        var rawImageCount = 0
        var rawAudioCount = 0

        var globalImgTokOffset: Int32 = 0
        var globalAudTokOffset: Int32 = 0

        for (bIdx, req) in requests.enumerated() {
            var promptParts = [BidirLMChatTemplate.PromptPart]()
            for part in req.parts {
                switch part {
                case .text(let s):
                    promptParts.append(.text(s))
                case .image(let imgIn):
                    let prep = try MetalVisionEncoder.prepareCPU(
                        rgb: imgIn.rgb, width: imgIn.width, height: imgIn.height, geometry: imgIn.geometry
                    )
                    resolvedImages.append(.raw(batchIdx: bIdx, prep: prep))
                    rawImageCount += 1
                    promptParts.append(.image(numTokens: prep.geometry.numTokens, gridTHW: prep.geometry.gridTHW))
                case .encodedImage(let enc):
                    resolvedImages.append(.preEncoded(buf: enc.buffer, ds0: enc.deepstack0, ds1: enc.deepstack1, numTokens: enc.numTokens))
                    promptParts.append(.image(numTokens: enc.numTokens, gridTHW: enc.gridTHW))
                case .video(let vidIn):
                    let prep = try MetalVisionEncoder.prepareVideoCPU(
                        framesRGB: vidIn.framesRGB,
                        width: vidIn.width,
                        height: vidIn.height,
                        sliceTimestamps: vidIn.sliceTimestamps,
                        geometry: vidIn.geometry,
                        maxPixels: vidIn.maxPixels
                    )
                    resolvedImages.append(.raw(batchIdx: bIdx, prep: prep))
                    rawImageCount += 1
                    promptParts.append(.video(numTokens: prep.numTokens, gridTHW: prep.gridTHW, frameTimestamps: prep.sliceTimestamps))
                case .encodedVideo(let enc):
                    resolvedImages.append(.preEncoded(buf: enc.buffer, ds0: enc.deepstack0, ds1: enc.deepstack1, numTokens: enc.numTokens))
                    promptParts.append(.video(numTokens: enc.numTokens, gridTHW: enc.gridTHW, frameTimestamps: enc.sliceTimestamps))
                case .audio(let audIn):
                    let prep = try MetalAudioEncoder.prepareCPU(samples16k: audIn.samples16k)
                    resolvedAudios.append(.raw(batchIdx: bIdx, prep: prep))
                    rawAudioCount += 1
                    promptParts.append(.audio(numTokens: prep.totalTokens))
                case .encodedAudio(let enc):
                    resolvedAudios.append(.preEncoded(enc))
                    promptParts.append(.audio(numTokens: enc.numTokens))
                }
            }

            let prep = try BidirLMChatTemplate.prepare(parts: promptParts, prompt: req.prompt, tokenizer: tokenizer)
            let (pt, ph, pw) = try MRoPE.computePositions(prepared: prep)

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
        let (cos16, sin16) = try MRoPE.computeCosSinFloat16(posT: allPosT, posH: allPosH, posW: allPosW)
        let tiles = VarlenTileDesc.build(segments: segments, blockRows: 32)

        // --- Stage 2: GPU Encoding & Pipelined FIFO Submission (INSIDE GPU lock) ---
        lock.lock()
        defer { lock.unlock() }

        var rawImages = [MetalVisionEncoder.PreparedCPU]()
        var rawImageBatchIndices = [Int]()
        rawImages.reserveCapacity(rawImageCount)
        rawImageBatchIndices.reserveCapacity(rawImageCount)
        for item in resolvedImages {
            if case .raw(let bIdx, let prep) = item {
                rawImages.append(prep)
                rawImageBatchIndices.append(bIdx)
            }
        }
        let visionBatch = try visionEncoder.enqueueEncodeBatch(prepared: rawImages)

        var rawAudios = [MetalAudioEncoder.PreparedCPU]()
        var rawAudioBatchIndices = [Int]()
        rawAudios.reserveCapacity(rawAudioCount)
        rawAudioBatchIndices.reserveCapacity(rawAudioCount)
        for item in resolvedAudios {
            if case .raw(let bIdx, let prep) = item {
                rawAudios.append(prep)
                rawAudioBatchIndices.append(bIdx)
            }
        }
        let audioBatch = try audioEncoder.enqueueEncodeBatch(prepared: rawAudios)

        var allEncodedImages = [(buf: MTLBuffer, ds0: MTLBuffer, ds1: MTLBuffer, tokenOffset: Int, numTokens: Int)]()
        allEncodedImages.reserveCapacity(resolvedImages.count)
        var rawVisCursor = 0
        for item in resolvedImages {
            switch item {
            case .preEncoded(let buf, let ds0, let ds1, let numTokens):
                allEncodedImages.append((buf, ds0, ds1, 0, numTokens))
            case .raw:
                let sl = visionBatch.slices[rawVisCursor]
                rawVisCursor += 1
                allEncodedImages.append((sl.outBuf, sl.ds0Buf, sl.ds1Buf, sl.tokenOffset, sl.numTokens))
            }
        }

        var allEncodedAudios = [(buf: MTLBuffer, tokenOffset: Int, numTokens: Int)]()
        allEncodedAudios.reserveCapacity(resolvedAudios.count)
        var rawAudCursor = 0
        for item in resolvedAudios {
            switch item {
            case .preEncoded(let enc):
                allEncodedAudios.append((enc.buffer, 0, enc.numTokens))
            case .raw:
                let sl = audioBatch.slices[rawAudCursor]
                rawAudCursor += 1
                allEncodedAudios.append((sl.outBuf, sl.tokenOffset, sl.numTokens))
            }
        }

        try arena.ensureSeqCapacity(S)
        try arena.ensureBatchAndTileCapacity(batch: B, tiles: tiles.count)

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

        // Resolve multimodal GPU buffers (zero-copy when already contiguous in 1 buffer, GPU blit concat otherwise)
        let hasImages = !allEncodedImages.isEmpty
        let imgBuf: MTLBuffer
        let ds0Buf: MTLBuffer
        let ds1Buf: MTLBuffer
        if allEncodedImages.isEmpty {
            imgBuf = arena.dummyHalf
            ds0Buf = arena.dummyHalf
            ds1Buf = arena.dummyHalf
        } else {
            let first = allEncodedImages[0]
            var isContiguousSingleBuf = (first.tokenOffset == 0)
            var expectedOff = first.numTokens
            for i in 1..<allEncodedImages.count where isContiguousSingleBuf {
                let im = allEncodedImages[i]
                if im.buf !== first.buf || im.ds0 !== first.ds0 || im.ds1 !== first.ds1 || im.tokenOffset != expectedOff {
                    isContiguousSingleBuf = false
                }
                expectedOff += im.numTokens
            }
            if isContiguousSingleBuf {
                imgBuf = first.buf
                ds0Buf = first.ds0
                ds1Buf = first.ds1
            } else {
                let totalBytes = Int(globalImgTokOffset) * 2048 * 2
                if arena.multiImgConcat.length < totalBytes {
                    arena.multiImgConcat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalBytes, options: .storageModePrivate, label: "backbone.multiImgConcat")
                    arena.multiDS0Concat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalBytes, options: .storageModePrivate, label: "backbone.multiDS0Concat")
                    arena.multiDS1Concat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalBytes, options: .storageModePrivate, label: "backbone.multiDS1Concat")
                }
                guard let blit = cmd.makeBlitCommandEncoder() else {
                    throw EmbedderError.commandBufferFailed
                }
                var dstOff = 0
                for im in allEncodedImages {
                    let srcOff = im.tokenOffset * 2048 * 2
                    let bytes = im.numTokens * 2048 * 2
                    blit.copy(from: im.buf, sourceOffset: srcOff, to: arena.multiImgConcat, destinationOffset: dstOff, size: bytes)
                    blit.copy(from: im.ds0, sourceOffset: srcOff, to: arena.multiDS0Concat, destinationOffset: dstOff, size: bytes)
                    blit.copy(from: im.ds1, sourceOffset: srcOff, to: arena.multiDS1Concat, destinationOffset: dstOff, size: bytes)
                    dstOff += bytes
                }
                blit.endEncoding()
                imgBuf = arena.multiImgConcat
                ds0Buf = arena.multiDS0Concat
                ds1Buf = arena.multiDS1Concat
            }
        }

        let audBuf: MTLBuffer
        if allEncodedAudios.isEmpty {
            audBuf = arena.dummyHalf
        } else {
            let first = allEncodedAudios[0]
            var isContiguousSingleBuf = (first.tokenOffset == 0)
            var expectedOff = first.numTokens
            for i in 1..<allEncodedAudios.count where isContiguousSingleBuf {
                let au = allEncodedAudios[i]
                if au.buf !== first.buf || au.tokenOffset != expectedOff {
                    isContiguousSingleBuf = false
                }
                expectedOff += au.numTokens
            }
            if isContiguousSingleBuf {
                audBuf = first.buf
            } else {
                let totalBytes = Int(globalAudTokOffset) * 2048 * 2
                if arena.multiAudConcat.length < totalBytes {
                    arena.multiAudConcat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: totalBytes, options: .storageModePrivate, label: "backbone.multiAudConcat")
                }
                guard let blit = cmd.makeBlitCommandEncoder() else {
                    throw EmbedderError.commandBufferFailed
                }
                var dstOff = 0
                for au in allEncodedAudios {
                    let srcOff = au.tokenOffset * 2048 * 2
                    let bytes = au.numTokens * 2048 * 2
                    blit.copy(from: au.buf, sourceOffset: srcOff, to: arena.multiAudConcat, destinationOffset: dstOff, size: bytes)
                    dstOff += bytes
                }
                blit.endEncoding()
                audBuf = arena.multiAudConcat
            }
        }

        let psoEmbed = try pipelines.pso(.embedInt8MultimodalScatter)
        let psoRMS = try pipelines.pso(.fusedAddRMSNorm)
        let psoQKNorm = try pipelines.pso(.attnQKNormMRoPEScatter)
        let psoFA2 = try pipelines.pso(.flashAttn2BidirBackbone)
        let psoPool = try pipelines.pso(.meanPoolVarlen)
        let psoDSAdd: MTLComputePipelineState? = hasImages ? try pipelines.pso(.deepstackVisualAdd) : nil

        guard let enc = cmd.makeComputeCommandEncoder() else {
            throw EmbedderError.commandBufferFailed
        }

        // 1. Token embedding lookup + GPU vision & audio feature scatter -> arena.resid [S, 2048]
        var embP = EmbedParams(S: UInt32(S), H: 2048, vocabSize: vocabSize)
        enc.setComputePipelineState(psoEmbed)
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
            let addPrevMlp = (L.index > 0) && !(hasImages && (L.index == 1 || L.index == 2))
            var rnIn = RmsNormParams(S: UInt32(S), H: 2048, addDelta: addPrevMlp ? 1 : 0, eps: rmsEps)
            enc.setComputePipelineState(psoRMS)
            enc.setBuffer(arena.resid, offset: 0, index: 0)
            enc.setBuffer(arena.blockDelta, offset: 0, index: 1)
            enc.setBuffer(store.buffer, offset: L.inputNorm, index: 2)
            enc.setBuffer(arena.normed, offset: 0, index: 3)
            enc.setBytes(&rnIn, length: MemoryLayout<RmsNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try dispatchQMM(
                enc: enc, A: arena.normed, W: L.attnQkv,
                resid: arena.resid, out: arena.attnQkv.buffer, outOff: arena.attnQkv.offset,
                M: S, N: 4096, K: H
            )

            enc.setComputePipelineState(psoQKNorm)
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

            enc.setComputePipelineState(psoFA2)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 0)
            enc.setBuffer(arena.attnK.buffer, offset: arena.attnK.offset, index: 1)
            enc.setBuffer(arena.attnV.buffer, offset: arena.attnV.offset, index: 2)
            enc.setBuffer(arena.tileDescs, offset: 0, index: 3)
            enc.setBuffer(arena.attnOut.buffer, offset: arena.attnOut.offset, index: 4)
            enc.setBytes(&attnP, length: MemoryLayout<BackboneAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: tiles.count, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            try dispatchQMM(
                enc: enc, A: arena.attnOut.buffer, aOff: arena.attnOut.offset, W: L.attnO,
                resid: arena.resid, out: arena.blockDelta,
                M: S, N: H, K: H
            )

            var rnPost = RmsNormParams(S: UInt32(S), H: 2048, addDelta: 1, eps: rmsEps)
            enc.setComputePipelineState(psoRMS)
            enc.setBuffer(arena.resid, offset: 0, index: 0)
            enc.setBuffer(arena.blockDelta, offset: 0, index: 1)
            enc.setBuffer(store.buffer, offset: L.postAttnNorm, index: 2)
            enc.setBuffer(arena.normed, offset: 0, index: 3)
            enc.setBytes(&rnPost, length: MemoryLayout<RmsNormParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try dispatchSwiGLU(
                enc: enc, A: arena.normed, gate: L.mlpGate, up: L.mlpUp,
                out: arena.mlpMid.buffer, outOff: arena.mlpMid.offset,
                M: S, N: inter, K: H
            )

            let isDSLayer = hasImages && (L.index == 0 || L.index == 1)
            try dispatchQMM(
                enc: enc, A: arena.mlpMid.buffer, aOff: arena.mlpMid.offset, W: L.mlpDown,
                resid: arena.resid, out: isDSLayer ? arena.resid : arena.blockDelta,
                M: S, N: H, K: inter, addResidual: isDSLayer
            )

            if isDSLayer, let psoDSAdd {
                enc.setComputePipelineState(psoDSAdd)
                enc.setBuffer(arena.resid, offset: 0, index: 0)
                enc.setBuffer(arena.imgMap, offset: 0, index: 1)
                enc.setBuffer(L.index == 0 ? ds0Buf : ds1Buf, offset: 0, index: 2)
                enc.setBytes(&embP, length: MemoryLayout<EmbedParams>.size, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 16, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }

        // 3. Final resid += last_mlp_delta + F.norm -> arena.normed [S, 2048]
        var rnFinal = RmsNormParams(S: UInt32(S), H: 2048, addDelta: 1, eps: rmsEps)
        enc.setComputePipelineState(psoRMS)
        enc.setBuffer(arena.resid, offset: 0, index: 0)
        enc.setBuffer(arena.blockDelta, offset: 0, index: 1)
        enc.setBuffer(store.buffer, offset: finalNormOff, index: 2)
        enc.setBuffer(arena.normed, offset: 0, index: 3)
        enc.setBytes(&rnFinal, length: MemoryLayout<RmsNormParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 4. Mean pooling across packed segments -> arena.pooledOutFP32 [B, 2048] float
        var poolP = PoolParams(batchSize: UInt32(B), H: 2048)
        enc.setComputePipelineState(psoPool)
        enc.setBuffer(arena.normed, offset: 0, index: 0)
        enc.setBuffer(arena.segStarts, offset: 0, index: 1)
        enc.setBuffer(arena.segEnds, offset: 0, index: 2)
        enc.setBuffer(arena.pooledOutFP32, offset: 0, index: 3)
        enc.setBytes(&poolP, length: MemoryLayout<PoolParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()

        // Single wait point for all queued FIFO command buffers + full status verification
        let totalBackboneMs = try MetalPipelineLibrary.commitAndWait(cmd, stage: "BidirLMMetalEmbedder.backbone")

        var perItemVisionMs = [Double](repeating: 0, count: B)
        for chunk in visionBatch.commands {
            let ms = try MetalPipelineLibrary.verifyCompleted(chunk.commandBuffer, stage: "BidirLMMetalEmbedder.vision")
            let totalP = max(1, chunk.itemPatches.reduce(0) { $0 + $1.patches })
            for (itemIndex, patches) in chunk.itemPatches {
                let bIdx = rawImageBatchIndices[itemIndex]
                perItemVisionMs[bIdx] += ms * (Double(patches) / Double(totalP))
            }
        }
        var perItemAudioMs = [Double](repeating: 0, count: B)
        for chunk in audioBatch.commands {
            let ms = try MetalPipelineLibrary.verifyCompleted(chunk.commandBuffer, stage: "BidirLMMetalEmbedder.audio")
            let totalT = max(1, chunk.itemTokens.reduce(0) { $0 + $1.tokens })
            for (itemIndex, tokens) in chunk.itemTokens {
                let bIdx = rawAudioBatchIndices[itemIndex]
                perItemAudioMs[bIdx] += ms * (Double(tokens) / Double(totalT))
            }
        }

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
