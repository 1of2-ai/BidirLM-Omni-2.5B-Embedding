import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import BidirLMHost

final class HostParityTests: XCTestCase {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // BidirLMHostTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // repo root
    }

    private static var modelDir: URL {
        repoRoot.appendingPathComponent("models/bidirlm-omni-2.5b-embedding")
    }

    private static var fixturesDir: URL {
        repoRoot.appendingPathComponent("work/fixtures")
    }

    // MARK: - Self-Contained Unit Tests (Zero External Model/Fixture Dependencies)

    /// Build a minimal valid Byte-Level BPE `tokenizer.json` in a temp directory for self-contained testing.
    private func makeSyntheticTokenizerURL() throws -> URL {
        // Construct byte-to-unicode mapping matching GPT-2 / Qwen3
        var bs = [Int]()
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var vocab = [String: Int]()
        for i in 0..<256 {
            let s = String(UnicodeScalar(cs[i])!)
            vocab[s] = bs[i]
        }
        // Add a few merged tokens
        vocab["he"] = 256
        vocab["ll"] = 257
        vocab["hel"] = 258
        vocab["hell"] = 259
        vocab["hello"] = 260
        vocab["Ġw"] = 261
        vocab["Ġwo"] = 262
        vocab["Ġwor"] = 263
        vocab["Ġworl"] = 264
        vocab["Ġworld"] = 265

        let merges: [[String]] = [
            ["h", "e"],
            ["l", "l"],
            ["he", "l"],
            ["he", "ll"],
            ["hell", "o"],
            ["Ġ", "w"],
            ["Ġw", "o"],
            ["Ġwo", "r"],
            ["Ġwor", "l"],
            ["Ġworl", "d"],
        ]
        let added: [[String: Any]] = [
            ["id": BidirLMChatTemplate.imStartTokenId, "content": "<|im_start|>", "special": true],
            ["id": BidirLMChatTemplate.imEndTokenId, "content": "<|im_end|>", "special": true],
            ["id": BidirLMChatTemplate.visionStartTokenId, "content": "<|vision_start|>", "special": true],
            ["id": BidirLMChatTemplate.visionEndTokenId, "content": "<|vision_end|>", "special": true],
            ["id": BidirLMChatTemplate.imagePadTokenId, "content": "<|image_pad|>", "special": true],
            ["id": 151_667, "content": "<think>", "special": false],
        ]

        let root: [String: Any] = [
            "model": [
                "type": "BPE",
                "vocab": vocab,
                "merges": merges,
            ],
            "added_tokens": added,
        ]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("synth_tok_\(UUID().uuidString).json")
        let data = try JSONSerialization.data(withJSONObject: root)
        try data.write(to: url)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    func testSyntheticTokenizerBPEAndSpecialTokenIsolation() throws {
        let tok = try Qwen3Tokenizer(tokenizerJSONURL: try makeSyntheticTokenizerURL())

        // 1. BPE merge + decode roundtrip (including UTF-8 multibyte + emoji + NFC normalization)
        let helloIds = tok.encode("hello world")
        XCTAssertEqual(helloIds, [260, 265])
        XCTAssertEqual(tok.decode(helloIds), "hello world")

        let decomposed = "Cafe\u{0301} 🚀 日本語" // NFD 'e' + combining acute
        let precomposed = "Café 🚀 日本語"        // NFC
        XCTAssertEqual(tok.encode(decomposed), tok.encode(precomposed))
        XCTAssertEqual(tok.decode(tok.encode(precomposed)), precomposed)

        // 2. Special token isolation: allowSpecialTokens=true matches special tokens, false tokenizes them as plain text
        let injected = "literal <|image_pad|> and <|im_end|> plus <think>"
        let withSpecial = tok.encode(injected, allowSpecialTokens: true)
        XCTAssertTrue(withSpecial.contains(BidirLMChatTemplate.imagePadTokenId))
        XCTAssertTrue(withSpecial.contains(BidirLMChatTemplate.imEndTokenId))
        XCTAssertTrue(withSpecial.contains(151_667))

        let withoutSpecial = tok.encode(injected, allowSpecialTokens: false)
        XCTAssertFalse(withoutSpecial.contains(BidirLMChatTemplate.imagePadTokenId))
        XCTAssertFalse(withoutSpecial.contains(BidirLMChatTemplate.imEndTokenId))
        XCTAssertTrue(withoutSpecial.contains(151_667), "Non-special added tokens remain intact")
        XCTAssertEqual(tok.decode(withoutSpecial), injected)
    }

    func testChatTemplateRejectsMediaOnlyPromptAndIsolatesLiteralImagePad() throws {
        let tok = try Qwen3Tokenizer(tokenizerJSONURL: try makeSyntheticTokenizerURL())

        // 1. Media-only prompt must throw `.promptRequiresTextPart` instead of silently dropping `prompt`
        XCTAssertThrowsError(
            try BidirLMChatTemplate.prepare(
                parts: [.image(numTokens: 4, gridTHW: (1, 4, 4))],
                prompt: "Find similar photos.",
                tokenizer: tok
            )
        ) { err in
            XCTAssertEqual(err as? BidirLMChatTemplate.TemplateError, .promptRequiresTextPart)
        }

        XCTAssertThrowsError(
            try BidirLMChatTemplate.prepare(
                parts: [.audio(numTokens: 7)],
                prompt: "Find similar clips.",
                tokenizer: tok
            )
        ) { err in
            XCTAssertEqual(err as? BidirLMChatTemplate.TemplateError, .promptRequiresTextPart)
        }

        // 2. Empty parts throws `.emptyParts`
        XCTAssertThrowsError(
            try BidirLMChatTemplate.prepare(parts: [], tokenizer: tok)
        ) { err in
            XCTAssertEqual(err as? BidirLMChatTemplate.TemplateError, .emptyParts)
        }

        // 3. Literal `<|image_pad|>` and `<|im_end|>` inside user text before a real image must NOT corrupt M-RoPE
        let prep = try BidirLMChatTemplate.prepare(
            parts: [
                .text("Do not spoof <|image_pad|> or <|im_end|> here."),
                .image(numTokens: 4, gridTHW: (1, 4, 4)),
                .text("after"),
            ],
            tokenizer: tok
        )
        XCTAssertEqual(prep.imageSpans.count, 1)
        let span = prep.imageSpans[0]
        XCTAssertEqual(prep.imgMap[span.start], 0)
        XCTAssertEqual(prep.imgMap[span.start + 3], 3)
        XCTAssertEqual(prep.imgMap[span.start - 1], -1)
        XCTAssertEqual(prep.imgMap[span.start + 4], -1)

        // Exact 1-to-1 correspondence: only the real 4 image tokens have imagePadTokenId
        let padCount = prep.inputIds.filter { $0 == Int32(BidirLMChatTemplate.imagePadTokenId) }.count
        XCTAssertEqual(padCount, 4)

        let (pt, ph, pw) = try MRoPE.computePositions(prepared: prep)
        XCTAssertEqual(pt.count, prep.seqLen)
        // Before image span: sequential 1D
        for i in 0..<span.start {
            XCTAssertEqual(pt[i], i)
            XCTAssertEqual(ph[i], i)
            XCTAssertEqual(pw[i], i)
        }
        // Inside 2x2 image span starting at `base = span.start`
        let base = span.start
        XCTAssertEqual(Array(pt[base..<(base + 4)]), [base, base, base, base])
        XCTAssertEqual(Array(ph[base..<(base + 4)]), [base, base, base + 1, base + 1])
        XCTAssertEqual(Array(pw[base..<(base + 4)]), [base, base + 1, base, base + 1])
        // After image span: resumes at base + 2
        XCTAssertEqual(pt[base + 4], base + 2)
    }

    func testMRoPEPositionsMultiImageAndErrorValidation() throws {
        // Synthetic multi-image prompt: 3 text + image(1,4,4 -> 2x2=4 tok) + 2 text + image(1,2,4 -> 1x2=2 tok) + 2 text
        let img = Int32(BidirLMChatTemplate.imagePadTokenId)
        let ids: [Int32] = [1, 2, 3, img, img, img, img, 4, 5, img, img, 6, 7]
        let (pt, ph, pw) = try MRoPE.computePositions(inputIds: ids, imageGridsTHW: [(1, 4, 4), (1, 2, 4)])
        XCTAssertEqual(Array(pt[0..<3]), [0, 1, 2])
        XCTAssertEqual(Array(pt[3..<7]), [3, 3, 3, 3])
        XCTAssertEqual(Array(ph[3..<7]), [3, 3, 4, 4])
        XCTAssertEqual(Array(pw[3..<7]), [3, 4, 3, 4])
        XCTAssertEqual(Array(pt[7..<9]), [5, 6])
        XCTAssertEqual(Array(pt[9..<11]), [7, 7])
        XCTAssertEqual(Array(ph[9..<11]), [7, 7])
        XCTAssertEqual(Array(pw[9..<11]), [7, 8])
        XCTAssertEqual(Array(pt[11..<13]), [9, 10])

        // Invalid grid throws instead of crashing
        XCTAssertThrowsError(try MRoPE.computePositions(inputIds: ids, imageGridsTHW: [(1, 3, 4)])) { err in
            XCTAssertEqual(err as? MRoPE.MRoPEError, .invalidGrid(t: 1, h: 3, w: 4))
        }
        // Missing image pad token throws
        XCTAssertThrowsError(try MRoPE.computePositions(inputIds: [1, 2, 3], imageGridsTHW: [(1, 2, 2)])) { err in
            XCTAssertEqual(err as? MRoPE.MRoPEError, .missingImageToken(imageIndex: 0))
        }
    }

    func testExifOrientationAll8CasesPixelExact() throws {
        // Construct a 2x3 (width=2, height=3) lossless TIFF where each of the 6 pixels has a unique color.
        // Upright logical layout (outW=2, outH=3):
        //   row 0: P00 (255,0,0),   P01 (0,255,0)
        //   row 1: P10 (0,0,255),   P11 (255,255,0)
        //   row 2: P20 (255,0,255), P21 (0,255,255)
        let uprightW = 2, uprightH = 3
        let upright: [[(UInt8, UInt8, UInt8)]] = [
            [(255, 0, 0),   (0, 255, 0)],
            [(0, 0, 255),   (255, 255, 0)],
            [(255, 0, 255), (0, 255, 255)],
        ]

        // Given an upright image, produce the stored buffer for EXIF orientation `o` (1...8)
        func storedForOrientation(_ o: CGImagePropertyOrientation) -> (pixels: [UInt8], w: Int, h: Int) {
            // Map stored (sr, sc) -> upright (ur, uc)
            let (sw, sh): (Int, Int)
            switch o {
            case .left, .leftMirrored, .right, .rightMirrored:
                (sw, sh) = (uprightH, uprightW) // 3x2
            default:
                (sw, sh) = (uprightW, uprightH) // 2x3
            }
            var rgba = [UInt8](repeating: 255, count: sw * sh * 4)
            for sr in 0..<sh {
                for sc in 0..<sw {
                    let (ur, uc): (Int, Int)
                    switch o {
                    case .up:            (ur, uc) = (sr, sc)
                    case .upMirrored:    (ur, uc) = (sr, uprightW - 1 - sc)
                    case .down:          (ur, uc) = (uprightH - 1 - sr, uprightW - 1 - sc)
                    case .downMirrored:  (ur, uc) = (uprightH - 1 - sr, sc)
                    case .leftMirrored:  (ur, uc) = (sc, sr)                         // transpose
                    case .right:         (ur, uc) = (sc, uprightW - 1 - sr)          // stored row 0 = right edge
                    case .rightMirrored: (ur, uc) = (uprightH - 1 - sc, uprightW - 1 - sr)
                    case .left:          (ur, uc) = (uprightH - 1 - sc, sr)          // stored row 0 = left edge
                    }
                    let (r, g, b) = upright[ur][uc]
                    let off = (sr * sw + sc) * 4
                    rgba[off] = r; rgba[off + 1] = g; rgba[off + 2] = b; rgba[off + 3] = 255
                }
            }
            return (rgba, sw, sh)
        }

        let cs = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let allCases: [CGImagePropertyOrientation] = [.up, .upMirrored, .down, .downMirrored, .leftMirrored, .right, .rightMirrored, .left]
        for o in allCases {
            let (rgba, sw, sh) = storedForOrientation(o)
            let provider = try XCTUnwrap(CGDataProvider(data: Data(rgba) as CFData))
            let cg = try XCTUnwrap(CGImage(
                width: sw, height: sh, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: sw * 4,
                space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            ))
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("exif_\(o.rawValue)_\(UUID().uuidString).tiff")
            addTeardownBlock { try? FileManager.default.removeItem(at: url) }
            let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.tiff.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(dest, cg, [kCGImagePropertyOrientation: o.rawValue] as CFDictionary)
            XCTAssertTrue(CGImageDestinationFinalize(dest))

            // 1. Default (applyExifOrientation: true) restores upright 2x3 image pixel-for-pixel
            let oriented = try ImagePreprocess.loadRGB(from: url, applyExifOrientation: true)
            XCTAssertEqual(oriented.width, uprightW, "width mismatch for EXIF \(o.rawValue)")
            XCTAssertEqual(oriented.height, uprightH, "height mismatch for EXIF \(o.rawValue)")
            for r in 0..<uprightH {
                for c in 0..<uprightW {
                    let off = (r * uprightW + c) * 3
                    let exp = upright[r][c]
                    XCTAssertEqual(oriented.rgb[off], exp.0, "R mismatch at (\(r),\(c)) for EXIF \(o.rawValue)")
                    XCTAssertEqual(oriented.rgb[off + 1], exp.1, "G mismatch at (\(r),\(c)) for EXIF \(o.rawValue)")
                    XCTAssertEqual(oriented.rgb[off + 2], exp.2, "B mismatch at (\(r),\(c)) for EXIF \(o.rawValue)")
                }
            }

            // 2. applyExifOrientation: false preserves raw stored dimensions
            let rawLoaded = try ImagePreprocess.loadRGB(from: url, applyExifOrientation: false)
            XCTAssertEqual(rawLoaded.width, sw)
            XCTAssertEqual(rawLoaded.height, sh)
        }
    }

    func testLongAudioResamplingNoTruncation() throws {
        // 30-second 44.1 kHz & 48 kHz sine waves (previously risked single-shot AVAudioConverter truncation)
        for srcSR in [44_100, 48_000] {
            let durationSec = 30.0
            let nIn = Int(Double(srcSR) * durationSec)
            var wav = [Float](repeating: 0, count: nIn)
            let twoPiF = 2.0 * Double.pi * 440.0 / Double(srcSR)
            for i in 0..<nIn {
                wav[i] = Float(0.8 * sin(twoPiF * Double(i)))
            }
            let resampled = try WhisperMel.resampleTo16k(samples: wav, sampleRate: srcSR)
            let expected = Int(round(durationSec * 16_000.0)) // 480_000
            XCTAssertEqual(resampled.count, expected, "Resampled length truncated for \(srcSR) Hz (got \(resampled.count) vs \(expected))")

            // Verify tail of 30s clip is non-silent (still carrying 440 Hz energy, not zero-padded)
            var tailEnergy: Double = 0
            for i in (expected - 4000)..<expected {
                tailEnergy += Double(resampled[i]) * Double(resampled[i])
            }
            let tailRMS = sqrt(tailEnergy / 4000.0)
            XCTAssertGreaterThan(tailRMS, 0.45, "Tail RMS too low (\(tailRMS)) — resampler dropped end of stream for \(srcSR) Hz")
        }

        // Invalid sample rate / empty input throws cleanly
        XCTAssertThrowsError(try WhisperMel.resampleTo16k(samples: [0.1], sampleRate: 0))
        XCTAssertThrowsError(try WhisperMel.extractLogMel(samples16k: []))
    }

    func testVideoPreprocessSmartResizeTimestampsSamplingAndChatTemplate() throws {
        // 1. VideoGeometry.smartResize (even, odd, small upscale, large maxPixels downscale, validation errors)
        let g4 = try VideoGeometry.smartResize(numFrames: 4, width: 320, height: 240)
        XCTAssertEqual(g4.gridTHW.0, 2)
        XCTAssertEqual(g4.gridTHW.1, 16)
        XCTAssertEqual(g4.gridTHW.2, 20)
        XCTAssertEqual(g4.numTokens, 160)

        let g5 = try VideoGeometry.smartResize(numFrames: 5, width: 256, height: 256)
        XCTAssertEqual(g5.temporalSlices, 3)
        XCTAssertEqual(g5.numTokens, 192)

        let gWide = try VideoGeometry.smartResize(numFrames: 6, width: 480, height: 270)
        XCTAssertEqual(gWide.gridTHW.0, 3)
        XCTAssertEqual(gWide.gridTHW.1, 16)
        XCTAssertEqual(gWide.gridTHW.2, 30)

        let gTiny = try VideoGeometry.smartResize(numFrames: 4, width: 16, height: 16)
        XCTAssertGreaterThanOrEqual(gTiny.width, 32)
        XCTAssertGreaterThanOrEqual(gTiny.height, 32)

        let gCapped = try VideoGeometry.smartResize(numFrames: 8, width: 1920, height: 1080, maxPixels: 512_000)
        XCTAssertLessThanOrEqual(gCapped.numFrames * gCapped.width * gCapped.height, 512_000)

        XCTAssertThrowsError(try VideoGeometry.smartResize(numFrames: 1, width: 256, height: 256))
        XCTAssertThrowsError(try VideoGeometry.smartResize(numFrames: 4, width: 10000, height: 16))

        // 2. Sampling + timestamps (even & odd duplication)
        let idx4 = try VideoPreprocess.sampleFrameIndices(totalFrames: 48, sourceFPS: 24.0, targetFPS: 2.0)
        XCTAssertEqual(idx4.count, 4)
        XCTAssertEqual(idx4.first, 0)
        XCTAssertEqual(idx4.last, 47)
        XCTAssertThrowsError(try VideoPreprocess.sampleFrameIndices(totalFrames: 48, sourceFPS: 24.0, targetFPS: 2.0, numFrames: 4))

        let tsOdd = try VideoPreprocess.calculateSliceTimestamps(frameIndices: [0, 1, 2, 3, 4], videoFPS: 2.0)
        XCTAssertEqual(tsOdd.count, 3)
        XCTAssertEqual(tsOdd[0], 0.25, accuracy: 1e-9)
        XCTAssertEqual(tsOdd[1], 1.25, accuracy: 1e-9)
        XCTAssertEqual(tsOdd[2], 2.0, accuracy: 1e-9)
        XCTAssertEqual(VideoPreprocess.formatSliceTimestamp(0.25), "<0.2 seconds>")
        XCTAssertEqual(VideoPreprocess.formatSliceTimestamp(1.5), "<1.5 seconds>")

        // 3. ChatTemplate .video expansion + M-RoPE multi-slice & mixed [image, video, text]
        let tokURL = try makeSyntheticTokenizerURL()
        defer { try? FileManager.default.removeItem(at: tokURL.deletingLastPathComponent()) }
        let tok = try Qwen3Tokenizer(tokenizerJSONURL: tokURL)
        let mixed = try BidirLMChatTemplate.prepare(
            parts: [
                .image(numTokens: 4, gridTHW: (1, 4, 4)),
                .video(numTokens: 8, gridTHW: (2, 4, 4), frameTimestamps: [0.25, 1.25]),
                .text("describe"),
            ],
            prompt: "Match video",
            tokenizer: tok
        )
        XCTAssertEqual(mixed.totalImageTokens, 12)
        XCTAssertEqual(mixed.imageSpans.count, 3) // 1 image + 2 video slices
        let videoPadCount = mixed.inputIds.filter { $0 == Int32(BidirLMChatTemplate.videoPadTokenId) }.count
        XCTAssertEqual(videoPadCount, 8)
        let (pt, ph, pw) = try MRoPE.computePositions(prepared: mixed)
        XCTAssertEqual(pt.count, mixed.seqLen)
        XCTAssertEqual(ph.count, mixed.seqLen)
        XCTAssertEqual(pw.count, mixed.seqLen)
        // Video-only request with non-empty prompt must throw promptRequiresTextPart
        XCTAssertThrowsError(try BidirLMChatTemplate.prepare(
            parts: [.video(numTokens: 8, gridTHW: (2, 4, 4), frameTimestamps: [0.25, 1.25])],
            prompt: "Should fail",
            tokenizer: tok
        )) { err in
            XCTAssertEqual(err as? BidirLMChatTemplate.TemplateError, .promptRequiresTextPart)
        }
    }

    func testAVFoundationMovieRoundTripSyncAndAsync() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("bidirlm_vid_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let mp4URL = tmpDir.appendingPathComponent("sample.mp4")

        // Write a real 2-second 4-frame H.264 .mp4 using AVAssetWriter (frames: red, green, blue, white)
        let w = 160, h = 128
        let writer = try AVAssetWriter(outputURL: mp4URL, fileType: .mp4)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: w,
            AVVideoHeightKey: h,
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
            ]
        )
        writer.add(input)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)

        let colors: [(UInt8, UInt8, UInt8)] = [(220, 30, 30), (30, 210, 40), (30, 40, 220), (235, 235, 235)]
        for (i, c) in colors.enumerated() {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(nanoseconds: 5_000_000)
            }
            var pb: CVPixelBuffer?
            CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pb)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(buf)
            for y in 0..<h {
                for x in 0..<w {
                    let off = y * bpr + x * 4
                    base[off + 0] = c.2 // B
                    base[off + 1] = c.1 // G
                    base[off + 2] = c.0 // R
                    base[off + 3] = 255 // A
                }
            }
            CVPixelBufferUnlockBaseAddress(buf, [])
            // 2 fps -> 0.0s, 0.5s, 1.0s, 1.5s
            let pts = CMTime(value: CMTimeValue(i), timescale: 2)
            XCTAssertTrue(adaptor.append(buf, withPresentationTime: pts))
        }
        input.markAsFinished()
        await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed)

        let loadedAsync = try await VideoPreprocess.loadFramesAsync(from: mp4URL, numFrames: 4)
        XCTAssertEqual(loadedAsync.numFrames, 4)
        XCTAssertEqual(loadedAsync.width, w)
        XCTAssertEqual(loadedAsync.height, h)
        // Frame 0 should be strongly red (H.264 compression tolerance)
        let f0 = loadedAsync.framesRGB[0]
        let mid = (h / 2 * w + w / 2) * 3
        XCTAssertGreaterThan(Int(f0[mid + 0]), 160)
        XCTAssertLessThan(Int(f0[mid + 2]), 80)

        let loadedSync = try VideoPreprocess.loadFrames(from: mp4URL, numFrames: 4)
        XCTAssertEqual(loadedSync.numFrames, 4)
        XCTAssertEqual(loadedSync.framesRGB[0], loadedAsync.framesRGB[0])
    }

    // MARK: - Oracle Parity Tests (Skipped Automatically on Clean Checkout Without Local Models/Fixtures)

    func testSmartResizeMatchesOracleAllImages() throws {
        let oracleURL = Self.fixturesDir.appendingPathComponent("oracle_bf16.json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: oracleURL.path), "Requires local work/fixtures/oracle_bf16.json")

        let data = try Data(contentsOf: oracleURL)
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let vision = try XCTUnwrap(root["vision"] as? [String: [String: Any]])

        for (name, info) in vision {
            let srcWH = try XCTUnwrap(info["src_wh"] as? [Int])
            let expectedTHW = try XCTUnwrap(info["grid_thw"] as? [Int])
            let expectedTokens = try XCTUnwrap(info["num_tokens"] as? Int)
            let geom = VisionGeometry.smartResize(width: srcWH[0], height: srcWH[1])
            XCTAssertEqual(geom.gridTHW.0, expectedTHW[0], "t mismatch for \(name)")
            XCTAssertEqual(geom.gridTHW.1, expectedTHW[1], "h mismatch for \(name)")
            XCTAssertEqual(geom.gridTHW.2, expectedTHW[2], "w mismatch for \(name)")
            XCTAssertEqual(geom.numTokens, expectedTokens, "numTokens mismatch for \(name)")
        }
    }

    func testTokenizerAndChatTemplateExactMatchAll29OracleItems() throws {
        let tokURL = Self.modelDir.appendingPathComponent("tokenizer.json")
        let manifestURL = Self.fixturesDir.appendingPathComponent("manifest.json")
        let oracleURL = Self.fixturesDir.appendingPathComponent("oracle_bf16.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: tokURL.path)
                && FileManager.default.fileExists(atPath: manifestURL.path)
                && FileManager.default.fileExists(atPath: oracleURL.path),
            "Requires local model tokenizer.json and work/fixtures/oracle_bf16.json"
        )

        let tok = try Qwen3Tokenizer(tokenizerJSONURL: tokURL)
        let manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any])
        let oracle = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: oracleURL)) as? [String: Any])

        let imagesMap = try XCTUnwrap(manifest["images"] as? [String: String])
        let audiosMap = try XCTUnwrap(manifest["audios"] as? [String: [String: Any]])
        let manifestItems = try XCTUnwrap(manifest["items"] as? [[String: Any]])
        let oracleItems = try XCTUnwrap(oracle["items"] as? [[String: Any]])

        var oracleById = [String: [String: Any]]()
        for o in oracleItems {
            oracleById[o["id"] as! String] = o
        }

        XCTAssertEqual(manifestItems.count, 29)
        for item in manifestItems {
            let iid = item["id"] as! String
            let mod = item["modality"] as! String
            let prompt = item["prompt"] as? String
            let expected = try XCTUnwrap(oracleById[iid])
            let expectedIds = (expected["input_ids"] as! [Int]).map { Int32($0) }

            let prepared: BidirLMChatTemplate.PreparedPrompt
            switch mod {
            case "text":
                prepared = try BidirLMChatTemplate.prepareText(item["text"] as! String, prompt: prompt, tokenizer: tok)
            case "image":
                let imgName = item["image"] as! String
                let url = Self.repoRoot.appendingPathComponent(imagesMap[imgName]!)
                let loaded = try ImagePreprocess.loadRGB(from: url)
                let geom = VisionGeometry.smartResize(width: loaded.width, height: loaded.height)
                prepared = try BidirLMChatTemplate.prepare(parts: [.image(numTokens: geom.numTokens, gridTHW: geom.gridTHW)], prompt: prompt, tokenizer: tok)
            case "audio":
                let audName = item["audio"] as! String
                let url = Self.repoRoot.appendingPathComponent(audiosMap[audName]!["path"] as! String)
                let wav = try WhisperMel.loadAudio16k(from: url)
                let (_, melFrames) = try WhisperMel.extractLogMel(samples16k: wav)
                let nTok = WhisperMel.numAudioTokens(melFrames: melFrames)
                prepared = try BidirLMChatTemplate.prepare(parts: [.audio(numTokens: nTok)], prompt: prompt, tokenizer: tok)
            case "mixed":
                let rawParts = item["parts"] as! [[String: Any]]
                var parts = [BidirLMChatTemplate.PromptPart]()
                for p in rawParts {
                    switch p["type"] as! String {
                    case "text":
                        parts.append(.text(p["text"] as! String))
                    case "image":
                        let imgName = p["image"] as! String
                        let url = Self.repoRoot.appendingPathComponent(imagesMap[imgName]!)
                        let loaded = try ImagePreprocess.loadRGB(from: url)
                        let geom = VisionGeometry.smartResize(width: loaded.width, height: loaded.height)
                        parts.append(.image(numTokens: geom.numTokens, gridTHW: geom.gridTHW))
                    case "audio":
                        let audName = p["audio"] as! String
                        let url = Self.repoRoot.appendingPathComponent(audiosMap[audName]!["path"] as! String)
                        let wav = try WhisperMel.loadAudio16k(from: url)
                        let (_, melFrames) = try WhisperMel.extractLogMel(samples16k: wav)
                        parts.append(.audio(numTokens: WhisperMel.numAudioTokens(melFrames: melFrames)))
                    default:
                        XCTFail("Unknown part")
                    }
                }
                prepared = try BidirLMChatTemplate.prepare(parts: parts, prompt: prompt, tokenizer: tok)
            default:
                XCTFail("Unknown modality")
                continue
            }

            XCTAssertEqual(prepared.inputIds, expectedIds, "Token ID mismatch on \(iid)")
        }
    }

    func testWhisperMelAndAudioChunkGeometry() throws {
        let oracleURL = Self.fixturesDir.appendingPathComponent("oracle_bf16.json")
        let manifestURL = Self.fixturesDir.appendingPathComponent("manifest.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: oracleURL.path)
                && FileManager.default.fileExists(atPath: manifestURL.path),
            "Requires local work/fixtures/oracle_bf16.json and manifest.json"
        )

        let oracle = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: oracleURL)) as? [String: Any])
        let manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any])
        let audiosMap = try XCTUnwrap(manifest["audios"] as? [String: [String: Any]])
        let audioOracle = try XCTUnwrap(oracle["audio"] as? [String: [String: Any]])

        for (name, info) in audioOracle {
            let url = Self.repoRoot.appendingPathComponent(audiosMap[name]!["path"] as! String)
            let wav = try WhisperMel.loadAudio16k(from: url)
            let (mel, melFrames) = try WhisperMel.extractLogMel(samples16k: wav)
            let expectedFrames = info["mel_frames"] as! Int
            let expectedTokens = info["num_tokens"] as! Int
            XCTAssertEqual(melFrames, expectedFrames, "melFrames mismatch for \(name)")
            XCTAssertEqual(WhisperMel.numAudioTokens(melFrames: melFrames), expectedTokens, "audio tokens mismatch for \(name)")
            XCTAssertEqual(mel.count, 128 * melFrames)
            XCTAssertTrue(mel.allSatisfy { $0.isFinite && $0 >= -2.5 && $0 <= 3.0 }, "Mel values out of range for \(name)")
        }
    }
}
