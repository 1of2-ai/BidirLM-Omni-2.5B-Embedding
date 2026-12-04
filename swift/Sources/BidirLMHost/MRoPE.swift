import Foundation

/// Exact 3-plane interleaved Multimodal RoPE (T/H/W) matching `BidirLMOmniModel.get_rope_index`
/// and `BidirLMOmniTextRotaryEmbedding` (`mrope_section = [24, 20, 20]`, `rotary_dim = 128`, `rope_theta = 5e6`).
public enum MRoPE {
    public static let rotaryDim = 128
    public static let halfRotary = 64
    public static let ropeTheta: Double = 5_000_000.0
    public static let mropeSection: (Int, Int, Int) = (24, 20, 20)
    public static let spatialMergeSize = 2

    public enum MRoPEError: Error, LocalizedError, Equatable {
        case missingImageToken(imageIndex: Int)
        case invalidGrid(t: Int, h: Int, w: Int)
        case spanOutOfBounds(start: Int, length: Int, seqLen: Int)
        case overlappingImageSpans(previousEnd: Int, nextStart: Int)
        case mismatchedPositionLengths(t: Int, h: Int, w: Int)

        public var errorDescription: String? {
            switch self {
            case .missingImageToken(let idx):
                return "Expected <|image_pad|> token for image \(idx)"
            case .invalidGrid(let t, let h, let w):
                return "Invalid M-RoPE image grid (\(t), \(h), \(w)) for spatialMergeSize=\(spatialMergeSize)"
            case .spanOutOfBounds(let start, let len, let seqLen):
                return "Image span [\(start)..<\(start + len)) exceeds sequence length \(seqLen)"
            case .overlappingImageSpans(let prevEnd, let nextStart):
                return "Overlapping or unordered image spans: previous end \(prevEnd) > next start \(nextStart)"
            case .mismatchedPositionLengths(let t, let h, let w):
                return "Mismatched M-RoPE position array counts: T=\(t), H=\(h), W=\(w)"
            }
        }
    }

    /// Compute 3-plane positions `(posT, posH, posW)` directly from `PreparedPrompt.imageSpans`
    /// (immune to literal `<|image_pad|>` strings in user text).
    public static func computePositions(
        prepared: BidirLMChatTemplate.PreparedPrompt
    ) throws -> (posT: [Int], posH: [Int], posW: [Int]) {
        try computePositions(seqLen: prepared.seqLen, imageSpans: prepared.imageSpans)
    }

    /// Compute 3-plane positions `(posT, posH, posW)` from explicit `imageSpans`.
    public static func computePositions(
        seqLen: Int,
        imageSpans: [BidirLMChatTemplate.ImageSpan]
    ) throws -> (posT: [Int], posH: [Int], posW: [Int]) {
        var posT = [Int](repeating: 0, count: seqLen)
        var posH = [Int](repeating: 0, count: seqLen)
        var posW = [Int](repeating: 0, count: seqLen)

        guard !imageSpans.isEmpty else {
            for i in 0..<seqLen {
                posT[i] = i
                posH[i] = i
                posW[i] = i
            }
            return (posT, posH, posW)
        }

        var st = 0
        var stIdx = 0

        for span in imageSpans {
            let t = span.t, h = span.h, w = span.w
            guard t > 0, h > 0, w > 0, h % spatialMergeSize == 0, w % spatialMergeSize == 0 else {
                throw MRoPEError.invalidGrid(t: t, h: h, w: w)
            }
            let ed = span.start
            guard ed >= st else {
                throw MRoPEError.overlappingImageSpans(previousEnd: st, nextStart: ed)
            }
            let llmT = t
            let llmH = h / spatialMergeSize
            let llmW = w / spatialMergeSize
            let spanLen = llmT * llmH * llmW
            guard ed + spanLen <= seqLen else {
                throw MRoPEError.spanOutOfBounds(start: ed, length: spanLen, seqLen: seqLen)
            }

            let textLen = ed - st
            for k in 0..<textLen {
                let p = stIdx + k
                posT[st + k] = p
                posH[st + k] = p
                posW[st + k] = p
            }

            let base = textLen + stIdx
            var idx = ed
            var maxVal = base
            for ti in 0..<llmT {
                for hi in 0..<llmH {
                    for wi in 0..<llmW {
                        let pt = base + ti
                        let ph = base + hi
                        let pw = base + wi
                        posT[idx] = pt
                        posH[idx] = ph
                        posW[idx] = pw
                        maxVal = max(maxVal, max(pt, max(ph, pw)))
                        idx += 1
                    }
                }
            }

            st = ed + spanLen
            stIdx = maxVal + 1
        }

        if st < seqLen {
            for k in 0..<(seqLen - st) {
                let p = stIdx + k
                posT[st + k] = p
                posH[st + k] = p
                posW[st + k] = p
            }
        }

        return (posT, posH, posW)
    }

    /// Compute 3-plane positions `(posT, posH, posW)` bit-exact with `BidirLMOmniModel.get_rope_index`.
    /// Audio tokens advance 1-D sequentially alongside text tokens; each image token span advances
    /// spatial coordinates `(t, h, w)` and bumps the next text position by `max(gh, gw)`.
    public static func computePositions(
        inputIds: [Int32],
        imageGridsTHW: [(Int, Int, Int)] = []
    ) throws -> (posT: [Int], posH: [Int], posW: [Int]) {
        let seqLen = inputIds.count
        guard !imageGridsTHW.isEmpty else {
            return try computePositions(seqLen: seqLen, imageSpans: [])
        }

        let imagePadId = Int32(BidirLMChatTemplate.imagePadTokenId)
        var spans = [BidirLMChatTemplate.ImageSpan]()
        spans.reserveCapacity(imageGridsTHW.count)
        var st = 0

        for (imgIdx, grid) in imageGridsTHW.enumerated() {
            let (t, h, w) = grid
            guard t > 0, h > 0, w > 0, h % spatialMergeSize == 0, w % spatialMergeSize == 0 else {
                throw MRoPEError.invalidGrid(t: t, h: h, w: w)
            }
            var ed = st
            while ed < seqLen && inputIds[ed] != imagePadId {
                ed += 1
            }
            guard ed < seqLen else {
                throw MRoPEError.missingImageToken(imageIndex: imgIdx)
            }
            let spanLen = t * (h / spatialMergeSize) * (w / spatialMergeSize)
            guard ed + spanLen <= seqLen else {
                throw MRoPEError.spanOutOfBounds(start: ed, length: spanLen, seqLen: seqLen)
            }
            spans.append(BidirLMChatTemplate.ImageSpan(start: ed, gridTHW: grid))
            st = ed + spanLen
        }

        return try computePositions(seqLen: seqLen, imageSpans: spans)
    }

    /// Precompute interleaved M-RoPE `cos` and `sin` as flat Float16 `[seqLen * 128]` arrays.
    public static func computeCosSinFloat16(
        posT: [Int],
        posH: [Int],
        posW: [Int]
    ) throws -> (cos: [Float16], sin: [Float16]) {
        let seqLen = posT.count
        guard posH.count == seqLen && posW.count == seqLen else {
            throw MRoPEError.mismatchedPositionLengths(t: posT.count, h: posH.count, w: posW.count)
        }

        var invFreq = [Float](repeating: 0, count: halfRotary)
        for f in 0..<halfRotary {
            let expVal = Double(2 * f) / Double(rotaryDim)
            invFreq[f] = Float(1.0 / pow(ropeTheta, expVal))
        }

        // Exact mirror of `apply_interleaved_mrope(freqs, [24, 20, 20])`:
        // dim=1 (H) -> slice(1, 60, 3), dim=2 (W) -> slice(2, 60, 3), remaining 24 slots -> dim=0 (T)
        var planeForSlot = [Int](repeating: 0, count: halfRotary)
        for f in stride(from: 1, to: mropeSection.1 * 3, by: 3) where f < halfRotary {
            planeForSlot[f] = 1
        }
        for f in stride(from: 2, to: mropeSection.2 * 3, by: 3) where f < halfRotary {
            planeForSlot[f] = 2
        }

        var cosOut = [Float16](repeating: 1, count: seqLen * rotaryDim)
        var sinOut = [Float16](repeating: 0, count: seqLen * rotaryDim)

        for s in 0..<seqLen {
            let pt = Float(posT[s])
            let ph = Float(posH[s])
            let pw = Float(posW[s])
            let base = s * rotaryDim
            for f in 0..<halfRotary {
                let p: Float
                switch planeForSlot[f] {
                case 1: p = ph
                case 2: p = pw
                default: p = pt
                }
                let angle = p * invFreq[f]
                let c = Float16(cosf(angle))
                let sn = Float16(sinf(angle))
                cosOut[base + f] = c
                cosOut[base + halfRotary + f] = c
                sinOut[base + f] = sn
                sinOut[base + halfRotary + f] = sn
            }
        }
        return (cosOut, sinOut)
    }
}
