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

    /// One piece of a multimodal user message.
    public enum PromptPart: Sendable {
        case text(String)
        case image(numTokens: Int, gridTHW: (Int, Int, Int))
        case audio(numTokens: Int)
    }

    /// Tokenized prompt with exact modality scatter maps and image grids for M-RoPE / DeepStack.
    public struct PreparedPrompt: Sendable {
        public let inputIds: [Int32]
        /// Per-token visual feature row index (`-1` for non-image tokens, `0..<totalImageTokens` for `<|image_pad|>`).
        public let imgMap: [Int32]
        /// Per-token audio feature row index (`-1` for non-audio tokens, `0..<totalAudioTokens` for `<|audio_pad|>`).
        public let audMap: [Int32]
        public let imageGridsTHW: [(Int, Int, Int)]
        public let totalImageTokens: Int
        public let totalAudioTokens: Int
        public var seqLen: Int { inputIds.count }
    }

    /// Format and tokenize a user message matching `SentenceTransformer.encode` + `chat_template.jinja`.
    ///
    /// Rules (verified verbatim against `BidirLM/BidirLM-Omni-2.5B-Embedding`):
    /// - Always wrapped in `<|im_start|>user\n` ... `<|im_end|>\n` (with `add_generation_prompt=False`).
    /// - If `prompt` (system instruction) is non-empty, each text part is formatted as:
    ///   `Instruct: \(prompt)\nQuery: \(text)`
    /// - Image part expands to `<|vision_start|>` + `numTokens × <|image_pad|>` + `<|vision_end|>`.
    /// - Audio part expands to `<|audio_start|>` + `numTokens × <|audio_pad|>` + `<|audio_end|>`.
    public static func prepare(
        parts: [PromptPart],
        prompt: String? = nil,
        tokenizer: Qwen3Tokenizer
    ) -> PreparedPrompt {
        var ids = [Int32]()
        var imgMap = [Int32]()
        var audMap = [Int32]()
        var grids = [(Int, Int, Int)]()
        var imgCursor: Int32 = 0
        var audCursor: Int32 = 0

        func appendText(_ s: String) {
            for t in tokenizer.encode(s) {
                ids.append(Int32(t))
                imgMap.append(-1)
                audMap.append(-1)
            }
        }

        appendText("<|im_start|>user\n")
        let inst = (prompt?.isEmpty == false) ? prompt : nil

        for part in parts {
            switch part {
            case .text(let txt):
                if let inst {
                    appendText("Instruct: \(inst)\nQuery: \(txt)")
                } else {
                    appendText(txt)
                }
            case .image(let numTokens, let gridTHW):
                ids.append(Int32(visionStartTokenId))
                imgMap.append(-1)
                audMap.append(-1)
                for _ in 0..<numTokens {
                    ids.append(Int32(imagePadTokenId))
                    imgMap.append(imgCursor)
                    audMap.append(-1)
                    imgCursor += 1
                }
                ids.append(Int32(visionEndTokenId))
                imgMap.append(-1)
                audMap.append(-1)
                grids.append(gridTHW)
            case .audio(let numTokens):
                ids.append(Int32(audioStartTokenId))
                imgMap.append(-1)
                audMap.append(-1)
                for _ in 0..<numTokens {
                    ids.append(Int32(audioPadTokenId))
                    imgMap.append(-1)
                    audMap.append(audCursor)
                    audCursor += 1
                }
                ids.append(Int32(audioEndTokenId))
                imgMap.append(-1)
                audMap.append(-1)
            }
        }

        appendText("<|im_end|>\n")

        return PreparedPrompt(
            inputIds: ids,
            imgMap: imgMap,
            audMap: audMap,
            imageGridsTHW: grids,
            totalImageTokens: Int(imgCursor),
            totalAudioTokens: Int(audCursor)
        )
    }

    public static func prepareText(_ text: String, prompt: String? = nil, tokenizer: Qwen3Tokenizer) -> PreparedPrompt {
        prepare(parts: [.text(text)], prompt: prompt, tokenizer: tokenizer)
    }
}
