import Foundation

/// Exact BidirLM-Omni SentenceTransformer / `chat_template.jinja` prompt formatter and special token contract.
public enum BidirLMChatTemplate {
    public static let padTokenId = 151_643
    public static let imStartTokenId = 151_644
    public static let imEndTokenId = 151_645
    public static let visionStartTokenId = 151_652
    public static let visionEndTokenId = 151_653
    public static let imagePadTokenId = 151_655
    public static let videoPadTokenId = 151_656
    public static let audioStartTokenId = 151_669
    public static let audioEndTokenId = 151_670
    public static let audioPadTokenId = 151_676

    public enum TemplateError: Error, LocalizedError, Equatable {
        case emptyParts
        case promptRequiresTextPart
        case invalidTokenCount(Int)
        case invalidImageGrid(t: Int, h: Int, w: Int, numTokens: Int)
        case invalidVideoTimestamps(expected: Int, got: Int)

        public var errorDescription: String? {
            switch self {
            case .emptyParts:
                return "Embed request must contain at least one part."
            case .promptRequiresTextPart:
                return "Instruction `prompt` requires at least one `.text` part (upstream chat_template.jinja only formats `Instruct: ...\\nQuery: ...` around text parts)."
            case .invalidTokenCount(let n):
                return "Multimodal part token count must be > 0 (got \(n))."
            case .invalidImageGrid(let t, let h, let w, let n):
                return "Image/video grid (\(t), \(h), \(w)) does not match numTokens=\(n) with spatialMergeSize=\(MRoPE.spatialMergeSize)."
            case .invalidVideoTimestamps(let exp, let got):
                return "Video frameTimestamps count must equal gridT=\(exp) (got \(got))."
            }
        }
    }

    /// Exact start offset and 3D grid of one image span inside `PreparedPrompt.inputIds`.
    public struct ImageSpan: Sendable, Equatable {
        public let start: Int
        public let t: Int
        public let h: Int
        public let w: Int

        public init(start: Int, gridTHW: (Int, Int, Int)) {
            self.start = start
            self.t = gridTHW.0
            self.h = gridTHW.1
            self.w = gridTHW.2
        }

        public var gridTHW: (Int, Int, Int) { (t, h, w) }
        public var numTokens: Int { t * (h / MRoPE.spatialMergeSize) * (w / MRoPE.spatialMergeSize) }
    }

    /// One piece of a multimodal user message.
    public enum PromptPart: Sendable {
        case text(String)
        case image(numTokens: Int, gridTHW: (Int, Int, Int))
        case video(numTokens: Int, gridTHW: (Int, Int, Int), frameTimestamps: [Double])
        case audio(numTokens: Int)
    }

    /// Tokenized prompt with exact modality scatter maps and image spans for M-RoPE / DeepStack.
    public struct PreparedPrompt: Sendable {
        public let inputIds: [Int32]
        /// Per-token visual feature row index (`-1` for non-image tokens, `0..<totalImageTokens` for `<|image_pad|>`).
        public let imgMap: [Int32]
        /// Per-token audio feature row index (`-1` for non-audio tokens, `0..<totalAudioTokens` for `<|audio_pad|>`).
        public let audMap: [Int32]
        public let imageGridsTHW: [(Int, Int, Int)]
        /// Exact span start offsets for each image in `inputIds` (immune to literal `<|image_pad|>` in user text).
        public let imageSpans: [ImageSpan]
        public let totalImageTokens: Int
        public let totalAudioTokens: Int
        public var seqLen: Int { inputIds.count }
    }

    /// Format and tokenize a user message matching `SentenceTransformer.encode` + `chat_template.jinja`.
    ///
    /// Rules (verified verbatim against `BidirLM/BidirLM-Omni-2.5B-Embedding`):
    /// - Always wrapped in `<|im_start|>user\n` ... `<|im_end|>\n` (with `add_generation_prompt=False`).
    /// - User text is encoded with `allowSpecialTokens: false` so literal control tokens in text cannot
    ///   spoof chat boundaries or corrupt M-RoPE spans.
    /// - If `prompt` (system instruction) is non-empty, requires at least one `.text` part and formats each
    ///   text part as `Instruct: \(prompt)\nQuery: \(text)`.
    /// - Image part expands to `<|vision_start|>` + `numTokens × <|image_pad|>` + `<|vision_end|>`.
    /// - Audio part expands to `<|audio_start|>` + `numTokens × <|audio_pad|>` + `<|audio_end|>`.
    public static func prepare(
        parts: [PromptPart],
        prompt: String? = nil,
        tokenizer: Qwen3Tokenizer
    ) throws -> PreparedPrompt {
        guard !parts.isEmpty else {
            throw TemplateError.emptyParts
        }
        let inst = (prompt?.isEmpty == false) ? prompt : nil
        if inst != nil {
            let hasText = parts.contains {
                if case .text = $0 { return true }
                return false
            }
            guard hasText else {
                throw TemplateError.promptRequiresTextPart
            }
        }

        var ids = [Int32]()
        var imgMap = [Int32]()
        var audMap = [Int32]()
        var grids = [(Int, Int, Int)]()
        var spans = [ImageSpan]()
        var imgCursor: Int32 = 0
        var audCursor: Int32 = 0

        @inline(__always)
        func appendSpecial(_ id: Int) {
            ids.append(Int32(id))
            imgMap.append(-1)
            audMap.append(-1)
        }

        func appendUserText(_ s: String) {
            for t in tokenizer.encode(s, allowSpecialTokens: false) {
                ids.append(Int32(t))
                imgMap.append(-1)
                audMap.append(-1)
            }
        }

        appendSpecial(imStartTokenId)
        appendUserText("user\n")

        for part in parts {
            switch part {
            case .text(let txt):
                if let inst {
                    appendUserText("Instruct: \(inst)\nQuery: \(txt)")
                } else {
                    appendUserText(txt)
                }
            case .image(let numTokens, let gridTHW):
                guard numTokens > 0 else {
                    throw TemplateError.invalidTokenCount(numTokens)
                }
                let merge = MRoPE.spatialMergeSize
                guard gridTHW.0 > 0, gridTHW.1 > 0, gridTHW.2 > 0,
                      gridTHW.1 % merge == 0, gridTHW.2 % merge == 0,
                      gridTHW.0 * (gridTHW.1 / merge) * (gridTHW.2 / merge) == numTokens
                else {
                    throw TemplateError.invalidImageGrid(t: gridTHW.0, h: gridTHW.1, w: gridTHW.2, numTokens: numTokens)
                }
                appendSpecial(visionStartTokenId)
                let spanStart = ids.count
                for _ in 0..<numTokens {
                    ids.append(Int32(imagePadTokenId))
                    imgMap.append(imgCursor)
                    audMap.append(-1)
                    imgCursor += 1
                }
                appendSpecial(visionEndTokenId)
                grids.append(gridTHW)
                spans.append(ImageSpan(start: spanStart, gridTHW: gridTHW))
            case .video(let numTokens, let gridTHW, let frameTimestamps):
                guard numTokens > 0 else {
                    throw TemplateError.invalidTokenCount(numTokens)
                }
                let merge = MRoPE.spatialMergeSize
                let gridT = gridTHW.0
                let gridH = gridTHW.1
                let gridW = gridTHW.2
                guard gridT > 0, gridH > 0, gridW > 0,
                      gridH % merge == 0, gridW % merge == 0,
                      gridT * (gridH / merge) * (gridW / merge) == numTokens
                else {
                    throw TemplateError.invalidImageGrid(t: gridT, h: gridH, w: gridW, numTokens: numTokens)
                }
                guard frameTimestamps.count == gridT else {
                    throw TemplateError.invalidVideoTimestamps(expected: gridT, got: frameTimestamps.count)
                }
                let frameSeqLen = (gridH / merge) * (gridW / merge)
                for sliceIdx in 0..<gridT {
                    appendUserText(VideoPreprocess.formatSliceTimestamp(frameTimestamps[sliceIdx]))
                    appendSpecial(visionStartTokenId)
                    let spanStart = ids.count
                    for _ in 0..<frameSeqLen {
                        ids.append(Int32(videoPadTokenId))
                        imgMap.append(imgCursor)
                        audMap.append(-1)
                        imgCursor += 1
                    }
                    appendSpecial(visionEndTokenId)
                    let sliceGrid = (1, gridH, gridW)
                    grids.append(sliceGrid)
                    spans.append(ImageSpan(start: spanStart, gridTHW: sliceGrid))
                }
            case .audio(let numTokens):
                guard numTokens > 0 else {
                    throw TemplateError.invalidTokenCount(numTokens)
                }
                appendSpecial(audioStartTokenId)
                for _ in 0..<numTokens {
                    ids.append(Int32(audioPadTokenId))
                    imgMap.append(-1)
                    audMap.append(audCursor)
                    audCursor += 1
                }
                appendSpecial(audioEndTokenId)
            }
        }

        appendSpecial(imEndTokenId)
        appendUserText("\n")

        return PreparedPrompt(
            inputIds: ids,
            imgMap: imgMap,
            audMap: audMap,
            imageGridsTHW: grids,
            imageSpans: spans,
            totalImageTokens: Int(imgCursor),
            totalAudioTokens: Int(audCursor)
        )
    }

    public static func prepareText(_ text: String, prompt: String? = nil, tokenizer: Qwen3Tokenizer) throws -> PreparedPrompt {
        try prepare(parts: [.text(text)], prompt: prompt, tokenizer: tokenizer)
    }
}
