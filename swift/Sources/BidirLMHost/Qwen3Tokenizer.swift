import Foundation

/// Pure-Swift Qwen3 Byte-Level BPE tokenizer reading BidirLM-Omni's bundled `tokenizer.json`
/// verbatim (NFC normalizer + ICU regex pre-tokenizer + ByteLevel + BPE).
///
/// Uses a zero-ObjC UTF-8 scanner for fast cold start and integer-pair BPE merges for
/// allocation-free encoding, with explicit control over special-token matching.
public final class Qwen3Tokenizer: @unchecked Sendable {
    public enum TokenizerError: Error, LocalizedError {
        case invalidJSON(String)
        public var errorDescription: String? {
            switch self {
            case .invalidJSON(let msg): return "Invalid tokenizer.json: \(msg)"
            }
        }
    }

    private struct MergeEntry {
        let rank: Int
        let mergedId: Int
    }

    public let vocab: [String: Int]
    public let loadSeconds: Double

    private let mergeTable: [UInt64: MergeEntry]
    private let allAddedTokens: [String: Int]
    private let nonSpecialAddedTokens: [String: Int]
    private let allAddedPattern: NSRegularExpression?
    private let nonSpecialAddedPattern: NSRegularExpression?
    private let splitRegex: NSRegularExpression
    private let byteToTokenId: [Int]
    private let unicodeToByte: [Character: UInt8]

    private var cachedIdToToken: [Int: String]?
    private var bpeCache: [String: [Int]] = [:]
    private let cacheLock = NSLock()
    private static let maxCacheEntries = 65_536

    public var idToToken: [Int: String] {
        cacheLock.lock()
        if let existing = cachedIdToToken {
            cacheLock.unlock()
            return existing
        }
        cacheLock.unlock()

        var inv = [Int: String](minimumCapacity: vocab.count)
        for (k, v) in vocab {
            inv[v] = k
        }
        for (k, v) in allAddedTokens {
            inv[v] = k
        }

        cacheLock.lock()
        cachedIdToToken = inv
        cacheLock.unlock()
        return inv
    }

    public init(tokenizerJSONURL: URL) throws {
        let t0 = ContinuousClock.now
        let data = try Data(contentsOf: tokenizerJSONURL)

        let parsed = try Self.parseTokenizerJSON(data: data)
        var vMap = parsed.vocab
        var allAdded = [String: Int]()
        var nonSpecialAdded = [String: Int]()

        for item in parsed.addedTokens {
            allAdded[item.content] = item.id
            vMap[item.content] = item.id
            if !item.special {
                nonSpecialAdded[item.content] = item.id
            }
        }

        var mTable = [UInt64: MergeEntry](minimumCapacity: parsed.merges.count)
        for (rank, pair) in parsed.merges.enumerated() {
            if let idA = vMap[pair.0], let idB = vMap[pair.1], let idMerged = vMap[pair.0 + pair.1] {
                let key = Self.packPair(idA, idB)
                mTable[key] = MergeEntry(rank: rank, mergedId: idMerged)
            }
        }

        let pattern = parsed.splitRegex ?? #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

        let (b2u, u2b) = Self.buildByteTables()
        var b2id = [Int](repeating: -1, count: 256)
        for b in 0..<256 {
            if let id = vMap[b2u[b]] {
                b2id[b] = id
            }
        }

        self.vocab = vMap
        self.mergeTable = mTable
        self.allAddedTokens = allAdded
        self.nonSpecialAddedTokens = nonSpecialAdded
        self.splitRegex = try NSRegularExpression(pattern: pattern, options: [])
        self.allAddedPattern = try Self.buildAddedRegex(from: allAdded)
        self.nonSpecialAddedPattern = try Self.buildAddedRegex(from: nonSpecialAdded)
        self.byteToTokenId = b2id
        self.unicodeToByte = u2b

        let d = ContinuousClock.now - t0
        self.loadSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    @inline(__always)
    private static func packPair(_ a: Int, _ b: Int) -> UInt64 {
        (UInt64(UInt32(bitPattern: Int32(a))) << 32) | UInt64(UInt32(bitPattern: Int32(b)))
    }

    private static func buildAddedRegex(from map: [String: Int]) throws -> NSRegularExpression? {
        guard !map.isEmpty else { return nil }
        let escaped = map.keys.sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
        return try NSRegularExpression(pattern: escaped.joined(separator: "|"), options: [])
    }

    private static func buildByteTables() -> ([String], [Character: UInt8]) {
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
        var b2u = [String](repeating: "", count: 256)
        var u2b = [Character: UInt8](minimumCapacity: 256)
        for i in 0..<256 {
            let scalar = UnicodeScalar(cs[i])!
            let s = String(scalar)
            b2u[bs[i]] = s
            u2b[Character(scalar)] = UInt8(bs[i])
        }
        return (b2u, u2b)
    }

    private func bpeIds(for piece: String) -> [Int] {
        cacheLock.lock()
        if let cached = bpeCache[piece] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()

        var word = [Int]()
        word.reserveCapacity(piece.utf8.count)
        for b in piece.utf8 {
            let id = byteToTokenId[Int(b)]
            if id >= 0 {
                word.append(id)
            }
        }

        while word.count > 1 {
            var bestRank = Int.max
            var bestFirst = -1
            var bestSecond = -1
            var bestMerged = -1

            let limit = word.count - 1
            for i in 0..<limit {
                let a = word[i]
                let b = word[i + 1]
                if let entry = mergeTable[Self.packPair(a, b)], entry.rank < bestRank {
                    bestRank = entry.rank
                    bestFirst = a
                    bestSecond = b
                    bestMerged = entry.mergedId
                }
            }
            if bestMerged < 0 {
                break
            }

            var writeIdx = 0
            var readIdx = 0
            let count = word.count
            while readIdx < count {
                if readIdx + 1 < count && word[readIdx] == bestFirst && word[readIdx + 1] == bestSecond {
                    word[writeIdx] = bestMerged
                    writeIdx += 1
                    readIdx += 2
                } else {
                    word[writeIdx] = word[readIdx]
                    writeIdx += 1
                    readIdx += 1
                }
            }
            word.removeLast(count - writeIdx)
        }

        cacheLock.lock()
        if bpeCache.count >= Self.maxCacheEntries {
            bpeCache.removeAll(keepingCapacity: true)
        }
        bpeCache[piece] = word
        cacheLock.unlock()
        return word
    }

    private func encodeNormalChunk(_ chunk: String, into out: inout [Int]) {
        guard !chunk.isEmpty else { return }
        let normalized = chunk.precomposedStringWithCanonicalMapping
        let ns = normalized as NSString
        let matches = splitRegex.matches(in: normalized, options: [], range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let piece = ns.substring(with: m.range)
            out.append(contentsOf: bpeIds(for: piece))
        }
    }

    /// Encode text with `add_special_tokens=false` (matching HF `Tokenizer.encode(text, add_special_tokens=False)`).
    ///
    /// Pass `allowSpecialTokens: false` when encoding untrusted user text inside a structured chat template
    /// so literal control strings like `<|im_end|>` or `<|image_pad|>` are tokenized as plain text instead of
    /// spoofing structural tokens.
    public func encode(_ text: String, allowSpecialTokens: Bool = true) -> [Int] {
        var ids = [Int]()
        guard !text.isEmpty else { return ids }
        let activeRx = allowSpecialTokens ? allAddedPattern : nonSpecialAddedPattern
        let activeMap = allowSpecialTokens ? allAddedTokens : nonSpecialAddedTokens
        guard let addedRx = activeRx else {
            encodeNormalChunk(text, into: &ids)
            return ids
        }
        let ns = text as NSString
        let matches = addedRx.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let normal = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                encodeNormalChunk(normal, into: &ids)
            }
            let special = ns.substring(with: m.range)
            if let sid = activeMap[special] {
                ids.append(sid)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            let tail = ns.substring(from: cursor)
            encodeNormalChunk(tail, into: &ids)
        }
        return ids
    }

    /// Decode token IDs back to UTF-8 text (preserving special tokens verbatim).
    public func decode(_ ids: [Int]) -> String {
        let inv = self.idToToken
        var bytes = [UInt8]()
        var result = ""
        func flushBytes() {
            if !bytes.isEmpty {
                result.append(String(decoding: bytes, as: UTF8.self))
                bytes.removeAll(keepingCapacity: true)
            }
        }
        for id in ids {
            guard let tok = inv[id] else { continue }
            if allAddedTokens[tok] != nil {
                flushBytes()
                result.append(tok)
            } else {
                for ch in tok {
                    if let b = unicodeToByte[ch] {
                        bytes.append(b)
                    }
                }
            }
        }
        flushBytes()
        return result
    }

    // MARK: - Zero-ObjC UTF-8 Tokenizer JSON Scanner

    private struct AddedTokenEntry {
        let id: Int
        let content: String
        let special: Bool
    }

    private struct ParsedTokenizer {
        var vocab: [String: Int] = [:]
        var merges: [(String, String)] = []
        var addedTokens: [AddedTokenEntry] = []
        var splitRegex: String?
    }

    private static func parseTokenizerJSON(data: Data) throws -> ParsedTokenizer {
        try data.withUnsafeBytes { raw in
            guard let base = raw.bindMemory(to: UInt8.self).baseAddress else {
                throw TokenizerError.invalidJSON("Empty tokenizer.json")
            }
            var scanner = UTF8JSONScanner(base: base, count: raw.count)
            return try scanner.parseRoot()
        }
    }

    private struct UTF8JSONScanner {
        let base: UnsafePointer<UInt8>
        let count: Int
        var pos: Int = 0
        var scratch: [UInt8] = []

        mutating func skipWS() {
            while pos < count {
                let b = base[pos]
                if b == 0x20 || b == 0x0A || b == 0x0D || b == 0x09 {
                    pos += 1
                } else {
                    break
                }
            }
        }

        mutating func expectByte(_ expected: UInt8) throws {
            skipWS()
            guard pos < count, base[pos] == expected else {
                throw TokenizerError.invalidJSON("Expected '\(Character(UnicodeScalar(expected)))' at byte \(pos)")
            }
            pos += 1
        }

        mutating func peek() -> UInt8? {
            skipWS()
            return pos < count ? base[pos] : nil
        }

        mutating func parseString() throws -> String {
            skipWS()
            guard pos < count, base[pos] == 0x22 else { // '"'
                throw TokenizerError.invalidJSON("Expected string at byte \(pos)")
            }
            pos += 1
            let start = pos
            while pos < count {
                let b = base[pos]
                if b == 0x22 {
                    let s = String(decoding: UnsafeBufferPointer(start: base.advanced(by: start), count: pos - start), as: UTF8.self)
                    pos += 1
                    return s
                }
                if b == 0x5C { // '\\'
                    break
                }
                pos += 1
            }

            // Escaped string path
            scratch.removeAll(keepingCapacity: true)
            if pos > start {
                scratch.append(contentsOf: UnsafeBufferPointer(start: base.advanced(by: start), count: pos - start))
            }
            while pos < count {
                let b = base[pos]
                if b == 0x22 {
                    pos += 1
                    return String(decoding: scratch, as: UTF8.self)
                }
                if b == 0x5C {
                    pos += 1
                    guard pos < count else { throw TokenizerError.invalidJSON("Unterminated escape") }
                    let esc = base[pos]
                    pos += 1
                    switch esc {
                    case 0x22: scratch.append(0x22) // "
                    case 0x5C: scratch.append(0x5C) // \
                    case 0x2F: scratch.append(0x2F) // /
                    case 0x62: scratch.append(0x08) // b
                    case 0x66: scratch.append(0x0C) // f
                    case 0x6E: scratch.append(0x0A) // n
                    case 0x72: scratch.append(0x0D) // r
                    case 0x74: scratch.append(0x09) // t
                    case 0x75: // uXXXX
                        let u1 = try parseHex4()
                        let scalarVal: UInt32
                        if u1 >= 0xD800 && u1 <= 0xDBFF {
                            guard pos + 1 < count, base[pos] == 0x5C, base[pos + 1] == 0x75 else {
                                throw TokenizerError.invalidJSON("Invalid UTF-16 high surrogate at byte \(pos)")
                            }
                            pos += 2
                            let u2 = try parseHex4()
                            guard u2 >= 0xDC00 && u2 <= 0xDFFF else {
                                throw TokenizerError.invalidJSON("Invalid UTF-16 low surrogate at byte \(pos)")
                            }
                            scalarVal = 0x10000 + ((UInt32(u1 - 0xD800) << 10) | UInt32(u2 - 0xDC00))
                        } else {
                            scalarVal = UInt32(u1)
                        }
                        guard let scalar = UnicodeScalar(scalarVal) else {
                            throw TokenizerError.invalidJSON("Invalid unicode scalar \(scalarVal)")
                        }
                        for u8 in scalar.utf8 {
                            scratch.append(u8)
                        }
                    default:
                        throw TokenizerError.invalidJSON("Invalid JSON escape byte \(esc) at \(pos)")
                    }
                } else {
                    scratch.append(b)
                    pos += 1
                }
            }
            throw TokenizerError.invalidJSON("Unterminated JSON string")
        }

        mutating func parseHex4() throws -> UInt16 {
            guard pos + 4 <= count else { throw TokenizerError.invalidJSON("Truncated \\u escape") }
            var val: UInt16 = 0
            for _ in 0..<4 {
                let c = base[pos]
                pos += 1
                val <<= 4
                if c >= 0x30 && c <= 0x39 {
                    val |= UInt16(c - 0x30)
                } else if c >= 0x61 && c <= 0x66 {
                    val |= UInt16(c - 0x61 + 10)
                } else if c >= 0x41 && c <= 0x46 {
                    val |= UInt16(c - 0x41 + 10)
                } else {
                    throw TokenizerError.invalidJSON("Invalid hex digit in \\u escape")
                }
            }
            return val
        }

        mutating func parseInt() throws -> Int {
            skipWS()
            guard pos < count else { throw TokenizerError.invalidJSON("Unexpected EOF expecting int") }
            var neg = false
            if base[pos] == 0x2D {
                neg = true
                pos += 1
            }
            var v = 0
            var digits = 0
            while pos < count {
                let b = base[pos]
                if b >= 0x30 && b <= 0x39 {
                    v = v * 10 + Int(b - 0x30)
                    digits += 1
                    pos += 1
                } else {
                    break
                }
            }
            guard digits > 0 else { throw TokenizerError.invalidJSON("Invalid int at byte \(pos)") }
            return neg ? -v : v
        }

        mutating func parseBool() throws -> Bool {
            skipWS()
            if pos + 4 <= count && base[pos] == 0x74 && base[pos + 1] == 0x72 && base[pos + 2] == 0x75 && base[pos + 3] == 0x65 {
                pos += 4
                return true
            }
            if pos + 5 <= count && base[pos] == 0x66 && base[pos + 1] == 0x61 && base[pos + 2] == 0x6C && base[pos + 3] == 0x73 && base[pos + 4] == 0x65 {
                pos += 5
                return false
            }
            throw TokenizerError.invalidJSON("Expected bool at byte \(pos)")
        }

        mutating func skipValue() throws {
            guard let b = peek() else { throw TokenizerError.invalidJSON("Unexpected EOF") }
            switch b {
            case 0x22: // string
                _ = try parseString()
            case 0x7B: // {
                pos += 1
                if peek() == 0x7D { pos += 1; return }
                while true {
                    _ = try parseString()
                    try expectByte(0x3A) // :
                    try skipValue()
                    guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated object") }
                    if nxt == 0x2C { pos += 1 }
                    else if nxt == 0x7D { pos += 1; return }
                    else { throw TokenizerError.invalidJSON("Malformed object at byte \(pos)") }
                }
            case 0x5B: // [
                pos += 1
                if peek() == 0x5D { pos += 1; return }
                while true {
                    try skipValue()
                    guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated array") }
                    if nxt == 0x2C { pos += 1 }
                    else if nxt == 0x5D { pos += 1; return }
                    else { throw TokenizerError.invalidJSON("Malformed array at byte \(pos)") }
                }
            case 0x74: // true
                guard pos + 4 <= count else { throw TokenizerError.invalidJSON("Truncated true") }
                pos += 4
            case 0x66: // false
                guard pos + 5 <= count else { throw TokenizerError.invalidJSON("Truncated false") }
                pos += 5
            case 0x6E: // null
                guard pos + 4 <= count else { throw TokenizerError.invalidJSON("Truncated null") }
                pos += 4
            default: // number
                while pos < count {
                    let c = base[pos]
                    if (c >= 0x30 && c <= 0x39) || c == 0x2D || c == 0x2B || c == 0x2E || c == 0x65 || c == 0x45 {
                        pos += 1
                    } else {
                        break
                    }
                }
            }
        }

        mutating func parseRoot() throws -> ParsedTokenizer {
            var out = ParsedTokenizer()
            var hasVocab = false
            var hasMerges = false
            try expectByte(0x7B) // {
            if peek() == 0x7D {
                throw TokenizerError.invalidJSON("Missing model.vocab or model.merges")
            }
            while true {
                let key = try parseString()
                try expectByte(0x3A)
                switch key {
                case "added_tokens":
                    out.addedTokens = try parseAddedTokens()
                case "pre_tokenizer":
                    out.splitRegex = try parsePreTokenizerRegex()
                case "model":
                    let (v, m, hv, hm) = try parseModel()
                    out.vocab = v
                    out.merges = m
                    hasVocab = hv
                    hasMerges = hm
                default:
                    try skipValue()
                }
                guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated root object") }
                if nxt == 0x2C { pos += 1 }
                else if nxt == 0x7D { pos += 1; break }
                else { throw TokenizerError.invalidJSON("Malformed root object at byte \(pos)") }
            }
            guard hasVocab && hasMerges else {
                throw TokenizerError.invalidJSON("Missing model.vocab or model.merges")
            }
            return out
        }

        mutating func parseAddedTokens() throws -> [AddedTokenEntry] {
            var list = [AddedTokenEntry]()
            guard peek() == 0x5B else { try skipValue(); return list }
            pos += 1
            if peek() == 0x5D { pos += 1; return list }
            while true {
                try expectByte(0x7B)
                var id: Int?
                var content: String?
                var special = false
                if peek() != 0x7D {
                    while true {
                        let k = try parseString()
                        try expectByte(0x3A)
                        switch k {
                        case "id": id = try parseInt()
                        case "content": content = try parseString()
                        case "special": special = try parseBool()
                        default: try skipValue()
                        }
                        guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated added_token") }
                        if nxt == 0x2C { pos += 1 }
                        else if nxt == 0x7D { break }
                        else { throw TokenizerError.invalidJSON("Malformed added_token") }
                    }
                }
                try expectByte(0x7D)
                if let id, let content {
                    list.append(AddedTokenEntry(id: id, content: content, special: special))
                }
                guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated added_tokens") }
                if nxt == 0x2C { pos += 1 }
                else if nxt == 0x5D { pos += 1; break }
                else { throw TokenizerError.invalidJSON("Malformed added_tokens array") }
            }
            return list
        }

        mutating func parsePreTokenizerRegex() throws -> String? {
            guard peek() == 0x7B else { try skipValue(); return nil }
            var foundRegex: String?
            pos += 1
            if peek() == 0x7D { pos += 1; return nil }
            while true {
                let k = try parseString()
                try expectByte(0x3A)
                if k == "pretokenizers" && peek() == 0x5B {
                    pos += 1
                    if peek() != 0x5D {
                        while true {
                            if let rx = try parseSplitPreTokenizerObj(), foundRegex == nil {
                                foundRegex = rx
                            }
                            guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated pretokenizers") }
                            if nxt == 0x2C { pos += 1 }
                            else if nxt == 0x5D { break }
                            else { throw TokenizerError.invalidJSON("Malformed pretokenizers") }
                        }
                    }
                    try expectByte(0x5D)
                } else {
                    try skipValue()
                }
                guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated pre_tokenizer") }
                if nxt == 0x2C { pos += 1 }
                else if nxt == 0x7D { pos += 1; break }
                else { throw TokenizerError.invalidJSON("Malformed pre_tokenizer") }
            }
            return foundRegex
        }

        mutating func parseSplitPreTokenizerObj() throws -> String? {
            guard peek() == 0x7B else { try skipValue(); return nil }
            pos += 1
            var isSplit = false
            var regex: String?
            if peek() != 0x7D {
                while true {
                    let k = try parseString()
                    try expectByte(0x3A)
                    if k == "type" {
                        isSplit = (try parseString() == "Split")
                    } else if k == "pattern" && peek() == 0x7B {
                        pos += 1
                        if peek() != 0x7D {
                            while true {
                                let pk = try parseString()
                                try expectByte(0x3A)
                                if pk == "Regex" {
                                    regex = try parseString()
                                } else {
                                    try skipValue()
                                }
                                guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated pattern") }
                                if nxt == 0x2C { pos += 1 }
                                else if nxt == 0x7D { break }
                                else { throw TokenizerError.invalidJSON("Malformed pattern") }
                            }
                        }
                        try expectByte(0x7D)
                    } else {
                        try skipValue()
                    }
                    guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated sub-pretokenizer") }
                    if nxt == 0x2C { pos += 1 }
                    else if nxt == 0x7D { break }
                    else { throw TokenizerError.invalidJSON("Malformed sub-pretokenizer") }
                }
            }
            try expectByte(0x7D)
            return isSplit ? regex : nil
        }

        mutating func parseModel() throws -> ([String: Int], [(String, String)], Bool, Bool) {
            var vocab = [String: Int]()
            var merges = [(String, String)]()
            var hasVocab = false
            var hasMerges = false
            try expectByte(0x7B)
            if peek() == 0x7D { pos += 1; return (vocab, merges, false, false) }
            while true {
                let k = try parseString()
                try expectByte(0x3A)
                switch k {
                case "vocab":
                    hasVocab = true
                    vocab.reserveCapacity(152_000)
                    try expectByte(0x7B)
                    if peek() != 0x7D {
                        while true {
                            let tok = try parseString()
                            try expectByte(0x3A)
                            let id = try parseInt()
                            vocab[tok] = id
                            guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated vocab") }
                            if nxt == 0x2C { pos += 1 }
                            else if nxt == 0x7D { break }
                            else { throw TokenizerError.invalidJSON("Malformed vocab at byte \(pos)") }
                        }
                    }
                    try expectByte(0x7D)
                case "merges":
                    hasMerges = true
                    merges.reserveCapacity(152_000)
                    try expectByte(0x5B)
                    if peek() != 0x5D {
                        while true {
                            guard let entryByte = peek() else { throw TokenizerError.invalidJSON("Unterminated merges") }
                            if entryByte == 0x22 {
                                let s = try parseString()
                                if let sp = s.firstIndex(of: " ") {
                                    merges.append((String(s[..<sp]), String(s[s.index(after: sp)...])))
                                }
                            } else if entryByte == 0x5B {
                                pos += 1
                                let a = try parseString()
                                try expectByte(0x2C)
                                let b = try parseString()
                                try expectByte(0x5D)
                                merges.append((a, b))
                            } else {
                                try skipValue()
                            }
                            guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated merges") }
                            if nxt == 0x2C { pos += 1 }
                            else if nxt == 0x5D { break }
                            else { throw TokenizerError.invalidJSON("Malformed merges at byte \(pos)") }
                        }
                    }
                    try expectByte(0x5D)
                default:
                    try skipValue()
                }
                guard let nxt = peek() else { throw TokenizerError.invalidJSON("Unterminated model object") }
                if nxt == 0x2C { pos += 1 }
                else if nxt == 0x7D { pos += 1; break }
                else { throw TokenizerError.invalidJSON("Malformed model object at byte \(pos)") }
            }
            return (vocab, merges, hasVocab, hasMerges)
        }
    }
}
