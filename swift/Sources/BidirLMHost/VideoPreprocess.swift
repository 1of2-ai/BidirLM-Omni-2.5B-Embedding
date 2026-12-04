import AVFoundation
import CoreGraphics
import Foundation

/// Dynamic video geometry matching `Qwen3VLVideoProcessor` (`patch=16, merge=2, temporal_patch=2`,
/// `factor=32`, `shortest_edge=4096`, `longest_edge=25165824`).
public struct VideoGeometry: Sendable, Hashable, Codable {
    public enum GeometryError: Error, LocalizedError, Equatable {
        case tooFewFrames(Int, minimum: Int)
        case invalidDimensions(width: Int, height: Int, factor: Int)
        case invalidAspectRatio(width: Int, height: Int)

        public var errorDescription: String? {
            switch self {
            case .tooFewFrames(let n, let minF):
                return "VideoGeometry requires at least \(minF) frames (got \(n))"
            case .invalidDimensions(let w, let h, let f):
                return "VideoGeometry requires positive width/height divisible by \(f) (got \(w)x\(h))"
            case .invalidAspectRatio(let w, let h):
                return "Video aspect ratio exceeds 200:1 limit (got \(w)x\(h))"
            }
        }
    }

    public let numFrames: Int
    public let width: Int
    public let height: Int

    public static let patchSize = VisionGeometry.patchSize
    public static let spatialMergeSize = VisionGeometry.spatialMergeSize
    public static let temporalPatchSize = VisionGeometry.temporalPatchSize
    public static let factor = VisionGeometry.factor // 32
    public static let defaultMinPixels = 4_096
    public static let defaultMaxPixels = 25_165_824
    public static let defaultFPS: Double = 2.0
    public static let defaultMinFrames = 4
    public static let defaultMaxFrames = 768

    public init(numFrames: Int, width: Int, height: Int) throws {
        guard numFrames >= Self.temporalPatchSize else {
            throw GeometryError.tooFewFrames(numFrames, minimum: Self.temporalPatchSize)
        }
        guard width > 0, height > 0, width % Self.factor == 0, height % Self.factor == 0 else {
            throw GeometryError.invalidDimensions(width: width, height: height, factor: Self.factor)
        }
        self.numFrames = numFrames
        self.width = width
        self.height = height
    }

    public var frameGeometry: VisionGeometry { VisionGeometry(width: width, height: height) }
    public var temporalSlices: Int { (numFrames + Self.temporalPatchSize - 1) / Self.temporalPatchSize }
    public var patchH: Int { height / Self.patchSize }
    public var patchW: Int { width / Self.patchSize }
    public var gridH: Int { height / Self.factor }
    public var gridW: Int { width / Self.factor }
    public var patchesPerSlice: Int { patchH * patchW }
    public var tokensPerSlice: Int { gridH * gridW }
    public var numPatches: Int { temporalSlices * patchesPerSlice }
    public var numTokens: Int { temporalSlices * tokensPerSlice }
    public var gridTHW: (Int, Int, Int) { (temporalSlices, patchH, patchW) }

    /// Exact mirror of `transformers.models.qwen3_vl.video_processing_qwen3_vl.smart_resize`.
    public static func smartResize(
        numFrames: Int,
        width: Int,
        height: Int,
        factor: Int = VideoGeometry.factor,
        temporalFactor: Int = VideoGeometry.temporalPatchSize,
        minPixels: Int = VideoGeometry.defaultMinPixels,
        maxPixels: Int = VideoGeometry.defaultMaxPixels
    ) throws -> VideoGeometry {
        guard numFrames >= temporalFactor else {
            throw GeometryError.tooFewFrames(numFrames, minimum: temporalFactor)
        }
        guard width > 0, height > 0 else {
            throw GeometryError.invalidDimensions(width: width, height: height, factor: factor)
        }

        var h = height
        var w = width
        if h < factor || w < factor {
            let scale = max(Double(factor) / Double(h), Double(factor) / Double(w))
            h = Int(Double(h) * scale)
            w = Int(Double(w) * scale)
        }
        if Double(max(h, w)) / Double(min(h, w)) > 200.0 {
            throw GeometryError.invalidAspectRatio(width: width, height: height)
        }

        let fd = Double(factor)
        let td = Double(temporalFactor)
        var hBar = Int((Double(h) / fd).rounded(.toNearestOrEven)) * factor
        var wBar = Int((Double(w) / fd).rounded(.toNearestOrEven)) * factor
        let tBar = Int((Double(numFrames) / td).rounded(.toNearestOrEven)) * temporalFactor

        if tBar * hBar * wBar > maxPixels {
            let beta = sqrt(Double(numFrames * h * w) / Double(maxPixels))
            hBar = max(factor, Int(floor(Double(h) / beta / fd)) * factor)
            wBar = max(factor, Int(floor(Double(w) / beta / fd)) * factor)
        } else if tBar * hBar * wBar < minPixels {
            let beta = sqrt(Double(minPixels) / Double(numFrames * h * w))
            hBar = Int(ceil(Double(h) * beta / fd)) * factor
            wBar = Int(ceil(Double(w) * beta / fd)) * factor
        }

        return try VideoGeometry(numFrames: numFrames, width: max(factor, wBar), height: max(factor, hBar))
    }
}

/// Video frame decoding (AVFoundation), Qwen3-VL sampling, timestamp calculation, and CPU patchify reference.
public enum VideoPreprocess {
    public enum VideoError: Error, LocalizedError, Equatable {
        case cannotLoadVideo(String)
        case noVideoTrack(String)
        case emptyVideo(String)
        case frameDecodeFailed(index: Int, timeSeconds: Double, reason: String)
        case conflictingSamplingOptions
        case invalidFPS(Double)
        case invalidFrameCount(Int)
        case inconsistentFrameDimensions(expectedWidth: Int, expectedHeight: Int, frameIndex: Int, gotBytes: Int)
        case invalidTimestamps(expected: Int, got: Int)

        public var errorDescription: String? {
            switch self {
            case .cannotLoadVideo(let p): return "Failed to load video at \(p)"
            case .noVideoTrack(let p): return "No video track found in \(p)"
            case .emptyVideo(let p): return "Video at \(p) has zero duration or zero frames"
            case .frameDecodeFailed(let idx, let t, let r):
                return "Failed to decode frame \(idx) at \(String(format: "%.3fs", t)): \(r)"
            case .conflictingSamplingOptions:
                return "Specify at most one of `fps` or `numFrames` when sampling video frames"
            case .invalidFPS(let f):
                return "Video fps must be > 0 and finite (got \(f))"
            case .invalidFrameCount(let n):
                return "Video requires at least 2 frames (got \(n))"
            case .inconsistentFrameDimensions(let w, let h, let idx, let got):
                return "Video frame \(idx) size mismatch: expected \(w)x\(h) RGB (\(w * h * 3) bytes), got \(got)"
            case .invalidTimestamps(let exp, let got):
                return "Video frameTimestamps count mismatch: expected \(exp), got \(got)"
            }
        }
    }

    /// Decoded video RGB frames alongside exact source metadata and per-frame timestamps.
    public struct LoadedVideo: Sendable {
        public let framesRGB: [[UInt8]]
        public let width: Int
        public let height: Int
        public let sourceFPS: Double
        public let frameIndices: [Int]
        public let frameTimestampsSeconds: [Double]

        public var numFrames: Int { framesRGB.count }
    }

    /// Exact mirror of `Qwen3VLVideoProcessor.sample_frames`.
    public static func sampleFrameIndices(
        totalFrames: Int,
        sourceFPS: Double = 24.0,
        targetFPS: Double? = nil,
        numFrames: Int? = nil,
        minFrames: Int = VideoGeometry.defaultMinFrames,
        maxFrames: Int = VideoGeometry.defaultMaxFrames
    ) throws -> [Int] {
        guard totalFrames >= 1 else {
            throw VideoError.invalidFrameCount(totalFrames)
        }
        guard sourceFPS > 0 && sourceFPS.isFinite else {
            throw VideoError.invalidFPS(sourceFPS)
        }
        if targetFPS != nil && numFrames != nil {
            throw VideoError.conflictingSamplingOptions
        }
        if let f = targetFPS, !(f > 0 && f.isFinite) {
            throw VideoError.invalidFPS(f)
        }

        let count: Int
        if let n = numFrames {
            guard n >= VideoGeometry.temporalPatchSize else {
                throw VideoError.invalidFrameCount(n)
            }
            count = min(n, maxFrames, totalFrames)
        } else {
            let fps = targetFPS ?? VideoGeometry.defaultFPS
            let est = Int(Double(totalFrames) / sourceFPS * fps)
            count = min(max(est, minFrames), maxFrames, totalFrames)
        }

        if count <= 1 {
            // Single-frame clip: duplicate frame 0 so temporal_patch_size=2 is satisfied cleanly.
            return [0, 0]
        }

        var indices = [Int]()
        indices.reserveCapacity(count)
        let last = Double(totalFrames - 1)
        let denom = Double(count - 1)
        for i in 0..<count {
            let pos = (last * Double(i)) / denom
            indices.append(Int(pos.rounded(.toNearestOrEven)))
        }
        return indices
    }

    /// Exact mirror of `BidirLMOmniProcessor._calculate_timestamps(indices, video_fps, merge_size=2)`.
    public static func calculateSliceTimestamps(
        frameIndices: [Int],
        videoFPS: Double,
        temporalPatchSize: Int = VideoGeometry.temporalPatchSize
    ) throws -> [Double] {
        guard !frameIndices.isEmpty else {
            throw VideoError.invalidFrameCount(0)
        }
        guard videoFPS > 0 && videoFPS.isFinite else {
            throw VideoError.invalidFPS(videoFPS)
        }
        let frameTs = frameIndices.map { Double($0) / videoFPS }
        return try calculateSliceTimestamps(frameTimestampsSeconds: frameTs, temporalPatchSize: temporalPatchSize)
    }

    /// Pairwise midpoint timestamps (in seconds) per temporal grid slice, matching `_calculate_timestamps`.
    public static func calculateSliceTimestamps(
        frameTimestampsSeconds: [Double],
        temporalPatchSize: Int = VideoGeometry.temporalPatchSize
    ) throws -> [Double] {
        guard !frameTimestampsSeconds.isEmpty else {
            throw VideoError.invalidFrameCount(0)
        }
        var padded = frameTimestampsSeconds
        let rem = padded.count % temporalPatchSize
        if rem != 0, let last = padded.last {
            for _ in 0..<(temporalPatchSize - rem) {
                padded.append(last)
            }
        }
        var out = [Double]()
        out.reserveCapacity(padded.count / temporalPatchSize)
        var i = 0
        while i < padded.count {
            out.append((padded[i] + padded[i + temporalPatchSize - 1]) * 0.5)
            i += temporalPatchSize
        }
        return out
    }

    /// Format a temporal slice timestamp exactly like `f"<{curr_time:.1f} seconds>"` (POSIX locale).
    public static func formatSliceTimestamp(_ seconds: Double) -> String {
        String(format: "<%.1f seconds>", locale: Locale(identifier: "en_US_POSIX"), seconds)
    }

    /// Decode sampled RGB frames from a local movie file (`.mp4`, `.mov`, `.m4v`, etc.) asynchronously.
    public static func loadFramesAsync(
        from url: URL,
        fps: Double? = nil,
        numFrames: Int? = nil,
        minFrames: Int = VideoGeometry.defaultMinFrames,
        maxFrames: Int = VideoGeometry.defaultMaxFrames
    ) async throws -> LoadedVideo {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VideoError.cannotLoadVideo(url.path)
        }
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw VideoError.noVideoTrack(url.path)
        }
        let durationCM = try await asset.load(.duration)
        let durationSec = CMTimeGetSeconds(durationCM)
        guard durationSec.isFinite && durationSec > 0 else {
            throw VideoError.emptyVideo(url.path)
        }

        let nominalRate = try await videoTrack.load(.nominalFrameRate)
        let sourceFPS: Double = (nominalRate > 0 && nominalRate.isFinite) ? Double(nominalRate) : 24.0
        let totalFrames = max(2, Int((durationSec * sourceFPS).rounded()))

        let indices = try sampleFrameIndices(
            totalFrames: totalFrames,
            sourceFPS: sourceFPS,
            targetFPS: fps,
            numFrames: numFrames,
            minFrames: minFrames,
            maxFrames: maxFrames
        )

        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        var framesRGB = [[UInt8]]()
        framesRGB.reserveCapacity(indices.count)
        var timestamps = [Double]()
        timestamps.reserveCapacity(indices.count)
        var expectedW = 0
        var expectedH = 0

        let maxTimeSec = max(0.0, durationSec - (0.5 / sourceFPS))
        for (i, frameIdx) in indices.enumerated() {
            let rawSec = Double(frameIdx) / sourceFPS
            let clampedSec = min(rawSec, maxTimeSec)
            let reqTime = CMTime(seconds: clampedSec, preferredTimescale: 600_000)
            let cgImg: CGImage
            do {
                cgImg = try await generator.image(at: reqTime).image
            } catch {
                // Retry with small tolerance if exact zero-tolerance decode fails near EOF on sparse GOPs
                generator.requestedTimeToleranceBefore = CMTime(seconds: 0.5 / sourceFPS, preferredTimescale: 600_000)
                generator.requestedTimeToleranceAfter = CMTime(seconds: 0.5 / sourceFPS, preferredTimescale: 600_000)
                do {
                    cgImg = try await generator.image(at: reqTime).image
                } catch let retryErr {
                    throw VideoError.frameDecodeFailed(index: frameIdx, timeSeconds: rawSec, reason: retryErr.localizedDescription)
                }
            }
            let (rgb, w, h) = try ImagePreprocess.extractRGB(from: cgImg)
            if i == 0 {
                expectedW = w
                expectedH = h
            } else if w != expectedW || h != expectedH {
                throw VideoError.inconsistentFrameDimensions(
                    expectedWidth: expectedW, expectedHeight: expectedH, frameIndex: i, gotBytes: rgb.count
                )
            }
            framesRGB.append(rgb)
            timestamps.append(rawSec)
        }

        return LoadedVideo(
            framesRGB: framesRGB,
            width: expectedW,
            height: expectedH,
            sourceFPS: sourceFPS,
            frameIndices: indices,
            frameTimestampsSeconds: timestamps
        )
    }

    /// Synchronous wrapper around `loadFramesAsync(from:...)` for CLI and synchronous Swift callers.
    public static func loadFrames(
        from url: URL,
        fps: Double? = nil,
        numFrames: Int? = nil,
        minFrames: Int = VideoGeometry.defaultMinFrames,
        maxFrames: Int = VideoGeometry.defaultMaxFrames
    ) throws -> LoadedVideo {
        final class Box: @unchecked Sendable {
            var result: Result<LoadedVideo, Error>?
        }
        let box = Box()
        let sem = DispatchSemaphore(value: 0)
        Task.detached {
            do {
                let loaded = try await loadFramesAsync(
                    from: url, fps: fps, numFrames: numFrames, minFrames: minFrames, maxFrames: maxFrames
                )
                box.result = .success(loaded)
            } catch {
                box.result = .failure(error)
            }
            sem.signal()
        }
        sem.wait()
        return try box.result!.get()
    }

    /// Bilinear pos-embed tables repeated across `geometry.temporalSlices` matching `fast_pos_embed_interpolate`.
    public static func bilinearPosEmbedTables(geometry: VideoGeometry) -> (indices: [Int32], weights: [Float]) {
        let single = ImagePreprocess.bilinearPosEmbedTables(geometry: geometry.frameGeometry)
        let t = geometry.temporalSlices
        if t == 1 { return single }
        var idx = [Int32]()
        var w = [Float]()
        idx.reserveCapacity(single.indices.count * t)
        w.reserveCapacity(single.weights.count * t)
        for _ in 0..<t {
            idx.append(contentsOf: single.indices)
            w.append(contentsOf: single.weights)
        }
        return (idx, w)
    }

    /// 2D rotary embeddings repeated across `geometry.temporalSlices` matching `rot_pos_emb`.
    public static func visionRotaryCosSin(geometry: VideoGeometry) -> (cos: [Float], sin: [Float]) {
        let single = ImagePreprocess.visionRotaryCosSin(geometry: geometry.frameGeometry)
        let t = geometry.temporalSlices
        if t == 1 { return single }
        var c = [Float]()
        var s = [Float]()
        c.reserveCapacity(single.cos.count * t)
        s.reserveCapacity(single.sin.count * t)
        for _ in 0..<t {
            c.append(contentsOf: single.cos)
            s.append(contentsOf: single.sin)
        }
        return (c, s)
    }

    /// CPU reference video bicubic resize + temporal-pair (`temporal_patch_size = 2`) patchify into `[N, 1536]`.
    public static func preprocessToPatches(
        framesRGB: [[UInt8]],
        inWidth: Int,
        inHeight: Int,
        geometry: VideoGeometry
    ) throws -> [Float] {
        guard framesRGB.count == geometry.numFrames else {
            throw VideoError.invalidFrameCount(framesRGB.count)
        }
        let expectedBytes = inWidth * inHeight * 3
        for (i, frame) in framesRGB.enumerated() where frame.count != expectedBytes {
            throw VideoError.inconsistentFrameDimensions(
                expectedWidth: inWidth, expectedHeight: inHeight, frameIndex: i, gotBytes: frame.count
            )
        }

        let resizedFrames: [[UInt8]] = framesRGB.map { frame in
            ImagePreprocess.resizeBicubicPillowExact(
                rgb: frame, inWidth: inWidth, inHeight: inHeight, outWidth: geometry.width, outHeight: geometry.height
            )
        }

        let inv255: Float = 1.0 / 255.0
        let gridH = geometry.gridH
        let gridW = geometry.gridW
        let outW = geometry.width
        let slicePatches = geometry.patchesPerSlice
        var out = [Float](repeating: 0, count: geometry.numPatches * 1536)

        for t in 0..<geometry.temporalSlices {
            let f0 = resizedFrames[min(t * 2, resizedFrames.count - 1)]
            let f1 = resizedFrames[min(t * 2 + 1, resizedFrames.count - 1)]
            let sliceBase = t * slicePatches
            var localPatch = 0
            for gh in 0..<gridH {
                for gw in 0..<gridW {
                    for mh in 0..<2 {
                        for mw in 0..<2 {
                            let y0 = (gh * 2 + mh) * 16
                            let x0 = (gw * 2 + mw) * 16
                            let base = (sliceBase + localPatch) * 1536
                            for py in 0..<16 {
                                let rowBase = (y0 + py) * outW + x0
                                for px in 0..<16 {
                                    let pIdx = (rowBase + px) * 3
                                    let pixOff = py * 16 + px
                                    let r0 = (Float(f0[pIdx + 0]) * inv255 - 0.5) * 2.0
                                    let g0 = (Float(f0[pIdx + 1]) * inv255 - 0.5) * 2.0
                                    let b0 = (Float(f0[pIdx + 2]) * inv255 - 0.5) * 2.0
                                    let r1 = (Float(f1[pIdx + 0]) * inv255 - 0.5) * 2.0
                                    let g1 = (Float(f1[pIdx + 1]) * inv255 - 0.5) * 2.0
                                    let b1 = (Float(f1[pIdx + 2]) * inv255 - 0.5) * 2.0
                                    out[base + 0    + pixOff] = r0
                                    out[base + 256  + pixOff] = r1
                                    out[base + 512  + pixOff] = g0
                                    out[base + 768  + pixOff] = g1
                                    out[base + 1024 + pixOff] = b0
                                    out[base + 1280 + pixOff] = b1
                                }
                            }
                            localPatch += 1
                        }
                    }
                }
            }
        }
        return out
    }
}
