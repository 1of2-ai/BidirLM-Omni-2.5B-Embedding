import BidirLMHost
import BidirLMMetal
import Foundation
import Metal

private func usage(exitCode: Int32 = 2) -> Never {
    fputs("""
    bidirlm-cli — Native Metal 4 / MPP CLI for BidirLM-Omni-2.5B-Embedding (macOS 26.2+)

    Commands:
      probe       --bundle <dir> | (--weights <file> --tokenizer <file>) [--profile <preset>] [--nax-mode auto|native|tiled] [--out <json>]
      embed       --bundle <dir> | (--weights <file> --tokenizer <file>) [--text <str>]... [--image <path>]... [--video <path>]... [--audio <path>]... [--video-fps <f> | --video-frames <n>] [--video-max-frames <n>] [--video-max-pixels <n>] [--prompt <str>] [--normalize] [--no-exif] [--out <json>]
      embed-batch --bundle <dir> | (--weights <file> --tokenizer <file>) [--input <jsonl|->] [--batch-size <N>] [--video-fps <f> | --video-frames <n>] [--video-max-frames <n>] [--video-max-pixels <n>] [--normalize] [--no-exif] [--profile <preset>] [--nax-mode auto|native|tiled] [--out <jsonl>]
      gate        --bundle <dir> | (--weights <file> --tokenizer <file>) --manifest <path> --repo-root <dir> [--dump-towers] [--profile <preset>] [--nax-mode auto|native|tiled] --out <json> [--out-bin <bin>]
      bench       --bundle <dir> | (--weights <file> --tokenizer <file>) [--image <path>]... [--video <path>]... [--audio <path>]... [--video-fps <f> | --video-frames <n>] [--profile <preset>] [--nax-mode auto|native|tiled] [--out <json>]

    Note: `embed` preserves the exact CLI order and multiplicity of `--text`, `--image`, `--video`, and `--audio`.

    """, stderr)
    exit(exitCode)
}

private func failArgs(_ message: String) -> Never {
    fputs("ERROR: \(message)\n\n", stderr)
    usage(exitCode: 2)
}

private enum OrderedMediaArg {
    case text(String)
    case image(String)
    case video(String)
    case audio(String)
}

private struct ParsedArgs {
    var bundle: String?
    var weights: String?
    var tokenizer: String?
    var profile: String?
    var naxMode: String = "auto"
    var out: String?
    var outBin: String?
    var manifest: String?
    var repoRoot: String?
    var prompt: String?
    var input: String?
    var batchSize: Int = 16
    var videoFPS: Double?
    var videoFrames: Int?
    var videoMaxFrames: Int = VideoGeometry.defaultMaxFrames
    var videoMaxPixels: Int?
    var normalize = false
    var dumpTowers = false
    var applyExif = true
    var orderedMedia: [OrderedMediaArg] = []
    var images: [String] = []
    var videos: [String] = []
    var audios: [String] = []
}

private func parseArgs(command: String, args: [String]) -> ParsedArgs {
    let commonValueKeys: Set<String> = ["bundle", "weights", "tokenizer", "profile", "nax-mode", "out"]
    let videoOptKeys: Set<String> = ["video-fps", "video-frames", "video-max-frames", "video-max-pixels"]
    let allowedValueKeys: Set<String>
    let allowedBoolFlags: Set<String>

    switch command {
    case "probe":
        allowedValueKeys = commonValueKeys
        allowedBoolFlags = []
    case "embed":
        allowedValueKeys = commonValueKeys.union(["text", "image", "video", "audio", "prompt"]).union(videoOptKeys)
        allowedBoolFlags = ["normalize", "no-exif"]
    case "embed-batch":
        allowedValueKeys = commonValueKeys.union(["input", "batch-size"]).union(videoOptKeys)
        allowedBoolFlags = ["normalize", "no-exif"]
    case "gate":
        allowedValueKeys = commonValueKeys.union(["manifest", "repo-root", "out-bin"])
        allowedBoolFlags = ["dump-towers"]
    case "bench":
        allowedValueKeys = commonValueKeys.union(["image", "video", "audio"]).union(videoOptKeys)
        allowedBoolFlags = ["no-exif"]
    default:
        failArgs("Unknown command '\(command)'")
    }

    var p = ParsedArgs()
    var i = 0
    while i < args.count {
        let arg = args[i]
        if arg == "-h" || arg == "--help" {
            usage(exitCode: 0)
        }
        guard arg.hasPrefix("--") else {
            failArgs("Unexpected positional argument '\(arg)' for command '\(command)'")
        }
        let key = String(arg.dropFirst(2))
        if allowedBoolFlags.contains(key) {
            switch key {
            case "normalize": p.normalize = true
            case "dump-towers": p.dumpTowers = true
            case "no-exif": p.applyExif = false
            default: break
            }
            i += 1
            continue
        }
        guard allowedValueKeys.contains(key) else {
            failArgs("Unknown flag '--\(key)' for command '\(command)'")
        }
        guard i + 1 < args.count else {
            failArgs("Missing value for '--\(key)'")
        }
        let val = args[i + 1]
        switch key {
        case "bundle": p.bundle = val
        case "weights": p.weights = val
        case "tokenizer": p.tokenizer = val
        case "profile": p.profile = val
        case "nax-mode": p.naxMode = val
        case "out": p.out = val
        case "out-bin": p.outBin = val
        case "manifest": p.manifest = val
        case "repo-root": p.repoRoot = val
        case "prompt": p.prompt = val
        case "input": p.input = val
        case "batch-size":
            guard let n = Int(val), n > 0 else {
                failArgs("Invalid --batch-size '\(val)' (must be a positive integer)")
            }
            p.batchSize = n
        case "video-fps":
            guard let f = Double(val), f > 0, f.isFinite else {
                failArgs("Invalid --video-fps '\(val)' (must be a positive number)")
            }
            p.videoFPS = f
        case "video-frames":
            guard let n = Int(val), n >= VideoGeometry.temporalPatchSize else {
                failArgs("Invalid --video-frames '\(val)' (must be an integer >= 2)")
            }
            p.videoFrames = n
        case "video-max-frames":
            guard let n = Int(val), n >= VideoGeometry.temporalPatchSize else {
                failArgs("Invalid --video-max-frames '\(val)' (must be an integer >= 2)")
            }
            p.videoMaxFrames = n
        case "video-max-pixels":
            guard let n = Int(val), n >= VideoGeometry.defaultMinPixels else {
                failArgs("Invalid --video-max-pixels '\(val)' (must be >= \(VideoGeometry.defaultMinPixels))")
            }
            p.videoMaxPixels = n
        case "text":
            p.orderedMedia.append(.text(val))
        case "image":
            p.orderedMedia.append(.image(val))
            p.images.append(val)
        case "video":
            p.orderedMedia.append(.video(val))
            p.videos.append(val)
        case "audio":
            p.orderedMedia.append(.audio(val))
            p.audios.append(val)
        default:
            failArgs("Unhandled flag '--\(key)'")
        }
        i += 2
    }
    if p.videoFPS != nil && p.videoFrames != nil {
        failArgs("Specify at most one of --video-fps or --video-frames")
    }
    return p
}

private func makeEmbedder(_ p: ParsedArgs) throws -> BidirLMMetalEmbedder {
    guard let nax = MetalDeviceProfile.NAXKernelMode(rawValue: p.naxMode) else {
        failArgs("Invalid --nax-mode '\(p.naxMode)' (expected: auto, native, or tiled)")
    }
    let profOverride: MetalDeviceProfile?
    if let pName = p.profile {
        guard let preset = MetalDeviceProfile.Preset(rawValue: pName) else {
            failArgs("Unknown --profile '\(pName)' (expected: m1-base, m1-max, m4-base, m4-max, m5-base, m5-max, m5-ultra, m6-base)")
        }
        profOverride = MetalDeviceProfile.preset(preset, naxMode: nax)
    } else {
        profOverride = nil
    }
    let bundleURL = URL(fileURLWithPath: p.bundle ?? ".")
    let wURL = p.weights.map { URL(fileURLWithPath: $0) }
    let tURL = p.tokenizer.map { URL(fileURLWithPath: $0) }
    return try BidirLMMetalEmbedder(
        bundleDir: bundleURL,
        weightsURL: wURL,
        tokenizerURL: tURL,
        profileOverride: profOverride,
        naxMode: nax
    )
}

private func writeJSON(_ obj: Any, to path: String?) throws {
    let data = try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
    if let path {
        let url = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    } else {
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}

private func runProbe(_ p: ParsedArgs) throws {
    let emb = try makeEmbedder(p)

    let texts = [
        "An image with a red background.",
        "An image with a blue background.",
        "A deep bass sound.",
        "A high-pitched sound.",
    ]

    var redRGB = [UInt8](repeating: 0, count: 256 * 256 * 3)
    var blueRGB = [UInt8](repeating: 0, count: 256 * 256 * 3)
    for i in 0..<(256 * 256) {
        redRGB[i * 3] = 220; redRGB[i * 3 + 1] = 30; redRGB[i * 3 + 2] = 30
        blueRGB[i * 3] = 30; blueRGB[i * 3 + 1] = 30; blueRGB[i * 3 + 2] = 220
    }
    let redImg = BidirLMMetalEmbedder.ImageInput(rgb: redRGB, width: 256, height: 256)
    let blueImg = BidirLMMetalEmbedder.ImageInput(rgb: blueRGB, width: 256, height: 256)

    let sr = 16_000
    var bass = [Float](repeating: 0, count: sr * 2)
    var high = [Float](repeating: 0, count: sr * 2)
    for i in 0..<(sr * 2) {
        let t = Double(i) / Double(sr)
        bass[i] = Float(sin(2.0 * Double.pi * 80.0 * t))
        high[i] = Float(sin(2.0 * Double.pi * 7500.0 * t))
    }

    let textRes = try texts.map { try emb.embedText($0) }
    let textResRepeat = try emb.embedText(texts[0])
    let repeatBitEqual = (textRes[0].embedding == textResRepeat.embedding)

    let imgRes = [try emb.embedImage(redImg), try emb.embedImage(blueImg)]
    let audRes = [
        try emb.embedAudio(.init(samples16k: bass)),
        try emb.embedAudio(.init(samples16k: high)),
    ]

    let tiSim = textRes.map { t in imgRes.map { Double(BidirLMMetalEmbedder.cosineSimilarity(t.embedding, $0.embedding)) } }
    let taSim = textRes.map { t in audRes.map { Double(BidirLMMetalEmbedder.cosineSimilarity(t.embedding, $0.embedding)) } }

    let tiOk = tiSim[0][0] > tiSim[0][1] && tiSim[1][1] > tiSim[1][0]
    let taOk = taSim[2][0] > taSim[2][1] && taSim[3][1] > taSim[3][0]

    let out: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "tower_quant": emb.store.manifest.resolvedTowerQuant,
        "mmap_ms": emb.store.loadSeconds * 1000.0,
        "tokenizer_ms": emb.tokenizer.loadSeconds * 1000.0,
        "pipeline_ms": emb.pipelines.loadSeconds * 1000.0,
        "init_ms": emb.initSeconds * 1000.0,
        "repeat_bit_equal": repeatBitEqual,
        "text_image_sim": tiSim,
        "text_audio_sim": taSim,
        "text_image_top1_ok": tiOk,
        "text_audio_top1_ok": taOk,
        "pass": repeatBitEqual && tiOk && taOk,
    ]
    try writeJSON(out, to: p.out)
    if !(repeatBitEqual && tiOk && taOk) { exit(1) }
}

private func runEmbed(_ p: ParsedArgs) throws {
    guard !p.orderedMedia.isEmpty else {
        failArgs("`embed` requires at least one --text, --image, --video, or --audio argument")
    }
    let emb = try makeEmbedder(p)
    var parts = [BidirLMMetalEmbedder.MultimodalPart]()
    parts.reserveCapacity(p.orderedMedia.count)
    for item in p.orderedMedia {
        switch item {
        case .text(let s):
            parts.append(.text(s))
        case .image(let path):
            parts.append(.image(try BidirLMMetalEmbedder.ImageInput(
                url: URL(fileURLWithPath: path),
                applyExifOrientation: p.applyExif
            )))
        case .video(let path):
            parts.append(.video(try BidirLMMetalEmbedder.VideoInput(
                url: URL(fileURLWithPath: path),
                fps: p.videoFPS,
                numFrames: p.videoFrames,
                maxFrames: p.videoMaxFrames,
                maxPixels: p.videoMaxPixels
            )))
        case .audio(let path):
            parts.append(.audio(try BidirLMMetalEmbedder.AudioInput(url: URL(fileURLWithPath: path))))
        }
    }
    let res = try emb.embedMultimodal(parts, prompt: p.prompt, normalize: p.normalize)
    let out: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "tower_quant": emb.store.manifest.resolvedTowerQuant,
        "seq_len": res.seqLen,
        "norm": res.norm,
        "vision_ms": res.visionMs,
        "audio_ms": res.audioMs,
        "backbone_ms": res.backboneMs,
        "total_ms": res.totalMs,
        "embedding": res.embedding,
    ]
    try writeJSON(out, to: p.out)
}

private func runEmbedBatch(_ p: ParsedArgs) throws {
    let emb = try makeEmbedder(p)

    let inputData: Data
    if let path = p.input, path != "-" {
        inputData = try Data(contentsOf: URL(fileURLWithPath: path))
    } else {
        inputData = FileHandle.standardInput.readDataToEndOfFile()
    }
    guard let text = String(data: inputData, encoding: .utf8) else {
        failArgs("`embed-batch` input is not valid UTF-8")
    }

    let outHandle: FileHandle
    var shouldCloseOut = false
    if let outPath = p.out {
        let url = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: outPath, contents: nil)
        outHandle = try FileHandle(forWritingTo: url)
        shouldCloseOut = true
    } else {
        outHandle = FileHandle.standardOutput
    }
    defer {
        if shouldCloseOut { try? outHandle.close() }
    }

    var pendingReqs = [BidirLMMetalEmbedder.EmbedRequest]()
    var pendingIds = [Any?]()
    pendingReqs.reserveCapacity(p.batchSize)
    pendingIds.reserveCapacity(p.batchSize)

    func flushBatch() throws {
        guard !pendingReqs.isEmpty else { return }
        let results = try emb.embedBatch(pendingReqs, normalize: p.normalize)
        for (idx, res) in results.enumerated() {
            var row: [String: Any] = [
                "seq_len": res.seqLen,
                "norm": res.norm,
                "vision_ms": res.visionMs,
                "audio_ms": res.audioMs,
                "backbone_ms": res.backboneMs,
                "total_ms": res.totalMs,
                "embedding": res.embedding,
            ]
            if let idVal = pendingIds[idx] {
                row["id"] = idVal
            }
            let lineData = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
            outHandle.write(lineData)
            outHandle.write(Data("\n".utf8))
        }
        pendingReqs.removeAll(keepingCapacity: true)
        pendingIds.removeAll(keepingCapacity: true)
    }

    let lines = text.split(whereSeparator: \.isNewline)
    for (lineNo, rawLine) in lines.enumerated() {
        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        guard let obj = try JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any] else {
            throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Line \(lineNo + 1) is not a JSON object"
            ])
        }

        let prompt = obj["prompt"] as? String
        var parts = [BidirLMMetalEmbedder.MultimodalPart]()
        if let rawParts = obj["parts"] as? [[String: Any]] {
            for part in rawParts {
                guard let kind = part["type"] as? String else {
                    throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [
                        NSLocalizedDescriptionKey: "Line \(lineNo + 1): part missing 'type'"
                    ])
                }
                switch kind {
                case "text":
                    guard let s = part["text"] as? String else {
                        throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [NSLocalizedDescriptionKey: "Line \(lineNo + 1): text part missing 'text'"])
                    }
                    parts.append(.text(s))
                case "image":
                    guard let path = part["image"] as? String ?? part["path"] as? String else {
                        throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [NSLocalizedDescriptionKey: "Line \(lineNo + 1): image part missing 'image' or 'path'"])
                    }
                    parts.append(.image(try .init(url: URL(fileURLWithPath: path), applyExifOrientation: p.applyExif)))
                case "video":
                    guard let path = part["video"] as? String ?? part["path"] as? String else {
                        throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [NSLocalizedDescriptionKey: "Line \(lineNo + 1): video part missing 'video' or 'path'"])
                    }
                    let fps = (part["fps"] as? NSNumber)?.doubleValue ?? p.videoFPS
                    let numF = (part["num_frames"] as? NSNumber)?.intValue ?? p.videoFrames
                    let maxF = (part["max_frames"] as? NSNumber)?.intValue ?? p.videoMaxFrames
                    let maxPx = (part["max_pixels"] as? NSNumber)?.intValue ?? p.videoMaxPixels
                    parts.append(.video(try .init(
                        url: URL(fileURLWithPath: path), fps: fps, numFrames: numF, maxFrames: maxF, maxPixels: maxPx
                    )))
                case "audio":
                    guard let path = part["audio"] as? String ?? part["path"] as? String else {
                        throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [NSLocalizedDescriptionKey: "Line \(lineNo + 1): audio part missing 'audio' or 'path'"])
                    }
                    parts.append(.audio(try .init(url: URL(fileURLWithPath: path))))
                default:
                    throw NSError(domain: "bidirlm-cli", code: 2, userInfo: [NSLocalizedDescriptionKey: "Line \(lineNo + 1): unknown part type '\(kind)'"])
                }
            }
        } else {
            if let imgPath = obj["image"] as? String {
                parts.append(.image(try .init(url: URL(fileURLWithPath: imgPath), applyExifOrientation: p.applyExif)))
            }
            if let vidPath = obj["video"] as? String {
                let fps = (obj["fps"] as? NSNumber)?.doubleValue ?? p.videoFPS
                let numF = (obj["num_frames"] as? NSNumber)?.intValue ?? p.videoFrames
                let maxF = (obj["max_frames"] as? NSNumber)?.intValue ?? p.videoMaxFrames
                let maxPx = (obj["max_pixels"] as? NSNumber)?.intValue ?? p.videoMaxPixels
                parts.append(.video(try .init(
                    url: URL(fileURLWithPath: vidPath), fps: fps, numFrames: numF, maxFrames: maxF, maxPixels: maxPx
                )))
            }
            if let audPath = obj["audio"] as? String {
                parts.append(.audio(try .init(url: URL(fileURLWithPath: audPath))))
            }
            if let t = obj["text"] as? String {
                parts.append(.text(t))
            }
        }

        pendingReqs.append(BidirLMMetalEmbedder.EmbedRequest(parts: parts, prompt: prompt))
        pendingIds.append(obj["id"])
        if pendingReqs.count >= p.batchSize {
            try flushBatch()
        }
    }
    try flushBatch()
}

private func runGate(_ p: ParsedArgs) throws {
    guard let manifestPath = p.manifest,
          let repoRootPath = p.repoRoot,
          let outPath = p.out
    else { failArgs("`gate` requires --manifest, --repo-root, and --out") }

    let wallStart = ContinuousClock.now
    let emb = try makeEmbedder(p)
    let textOnlyScratchBytes = emb.arena.totalAllocatedBytes
    let initialVisScratch = emb.visionEncoder.allocatedScratchBytes
    let initialAudScratch = emb.audioEncoder.allocatedScratchBytes

    let repoRoot = URL(fileURLWithPath: repoRootPath)
    let manifestData = try Data(contentsOf: URL(fileURLWithPath: manifestPath))
    let manifest = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
    let imagesMap = manifest["images"] as! [String: String]
    let audiosMap = manifest["audios"] as! [String: [String: Any]]
    let videosMap = (manifest["videos"] as? [String: [String: Any]]) ?? [:]
    let items = manifest["items"] as! [[String: Any]]

    func loadManifestVideo(_ info: [String: Any]) throws -> BidirLMMetalEmbedder.VideoInput {
        if let frameRels = info["frames"] as? [String] {
            let frames = try frameRels.map { rel in
                try BidirLMMetalEmbedder.ImageInput(url: repoRoot.appendingPathComponent(rel), applyExifOrientation: false)
            }
            let fps = (info["fps"] as? NSNumber)?.doubleValue ?? VideoGeometry.defaultFPS
            let ts = (info["frame_timestamps"] as? [NSNumber])?.map(\.doubleValue)
            return try BidirLMMetalEmbedder.VideoInput(frames: frames, fps: fps, frameTimestampsSeconds: ts)
        }
        let rel = info["path"] as! String
        let fps = (info["fps"] as? NSNumber)?.doubleValue
        let numF = (info["num_frames"] as? NSNumber)?.intValue
        return try BidirLMMetalEmbedder.VideoInput(
            url: repoRoot.appendingPathComponent(rel), fps: fps, numFrames: numF
        )
    }

    var binData = Data()
    var binEntries = [String: [String: Any]]()
    func appendFloat32(_ key: String, shape: [Int], floats: [Float]) {
        let off = binData.count
        floats.withUnsafeBytes { binData.append(contentsOf: $0) }
        binEntries[key] = ["offset": off, "count": floats.count, "shape": shape]
    }
    func readFP16AsFloat32(_ buf: MTLBuffer, count: Int) -> [Float] {
        let ptr = buf.contents().bindMemory(to: Float16.self, capacity: count)
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count { out[i] = Float(ptr[i]) }
        return out
    }

    // 1. Optional tower dumps (Vision + DeepStack + Video + Audio)
    var visionBench = [String: [String: Any]]()
    var videoBench = [String: [String: Any]]()
    var audioBench = [String: [String: Any]]()
    if p.dumpTowers {
        for (name, rel) in imagesMap.sorted(by: { $0.key < $1.key }) {
            let imgIn = try BidirLMMetalEmbedder.ImageInput(url: repoRoot.appendingPathComponent(rel))
            _ = try emb.encodeImage(imgIn) // warm
            let enc = try emb.encodeImage(imgIn)
            let n = enc.numTokens
            appendFloat32("vis_emb__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.buffer, count: n * 2048))
            appendFloat32("vis_ds0__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.deepstack0, count: n * 2048))
            appendFloat32("vis_ds1__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.deepstack1, count: n * 2048))
            visionBench[name] = [
                "grid_thw": [enc.gridTHW.0, enc.gridTHW.1, enc.gridTHW.2],
                "num_tokens": n,
                "gpu_ms": enc.gpuMs,
            ]
        }
        for (name, info) in videosMap.sorted(by: { $0.key < $1.key }) {
            let vidIn = try loadManifestVideo(info)
            _ = try emb.encodeVideo(vidIn) // warm
            let enc = try emb.encodeVideo(vidIn)
            let n = enc.numTokens
            appendFloat32("vid_emb__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.buffer, count: n * 2048))
            appendFloat32("vid_ds0__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.deepstack0, count: n * 2048))
            appendFloat32("vid_ds1__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.deepstack1, count: n * 2048))
            videoBench[name] = [
                "grid_thw": [enc.gridTHW.0, enc.gridTHW.1, enc.gridTHW.2],
                "num_tokens": n,
                "slice_timestamps": enc.sliceTimestamps,
                "gpu_ms": enc.gpuMs,
            ]
        }
        for (name, info) in audiosMap.sorted(by: { $0.key < $1.key }) {
            let rel = info["path"] as! String
            let audIn = try BidirLMMetalEmbedder.AudioInput(url: repoRoot.appendingPathComponent(rel))
            _ = try emb.encodeAudio(audIn) // warm
            let enc = try emb.encodeAudio(audIn)
            let n = enc.numTokens
            appendFloat32("aud_emb__\(name)", shape: [n, 2048], floats: readFP16AsFloat32(enc.buffer, count: n * 2048))
            audioBench[name] = [
                "mel_frames": enc.melFrames,
                "num_tokens": n,
                "gpu_ms": enc.gpuMs,
            ]
        }
    }

    // 2. Run all 29 items individually
    var itemRecords = [[String: Any]]()
    var requestsForBatch = [BidirLMMetalEmbedder.EmbedRequest]()
    var batchIds = [String]()
    var singleEmbById = [String: [Float]]()

    for item in items {
        let iid = item["id"] as! String
        let mod = item["modality"] as! String
        let prompt = item["prompt"] as? String

        let req: BidirLMMetalEmbedder.EmbedRequest
        switch mod {
        case "text":
            req = .text(item["text"] as! String, prompt: prompt)
        case "image":
            let rel = imagesMap[item["image"] as! String]!
            req = .image(try .init(url: repoRoot.appendingPathComponent(rel)))
        case "video":
            let info = videosMap[item["video"] as! String]!
            req = .video(try loadManifestVideo(info))
        case "audio":
            let rel = audiosMap[item["audio"] as! String]!["path"] as! String
            req = .audio(try .init(url: repoRoot.appendingPathComponent(rel)))
        case "mixed":
            let rawParts = item["parts"] as! [[String: Any]]
            var parts = [BidirLMMetalEmbedder.MultimodalPart]()
            for mp in rawParts {
                switch mp["type"] as! String {
                case "text":
                    parts.append(.text(mp["text"] as! String))
                case "image":
                    let rel = imagesMap[mp["image"] as! String]!
                    parts.append(.image(try .init(url: repoRoot.appendingPathComponent(rel))))
                case "video":
                    let info = videosMap[mp["video"] as! String]!
                    parts.append(.video(try loadManifestVideo(info)))
                case "audio":
                    let rel = audiosMap[mp["audio"] as! String]!["path"] as! String
                    parts.append(.audio(try .init(url: repoRoot.appendingPathComponent(rel))))
                default: break
                }
            }
            req = .init(parts: parts, prompt: prompt)
        default:
            continue
        }

        let res = try emb.embedBatch([req])[0]
        singleEmbById[iid] = res.embedding
        appendFloat32("emb__\(iid)", shape: [2048], floats: res.embedding)
        itemRecords.append([
            "id": iid,
            "split": item["split"] as! String,
            "modality": mod,
            "seq_len": res.seqLen,
            "norm": res.norm,
            "vision_ms": res.visionMs,
            "audio_ms": res.audioMs,
            "backbone_ms": res.backboneMs,
        ])

        if ["text_red", "text_long_500", "img_red_256", "aud_bass_80hz_2s", "mix_img_text", "mix_trimodal"].contains(iid) {
            requestsForBatch.append(req)
            batchIds.append(iid)
        }
    }

    // 3. Determinism repeat check
    let rep1 = try emb.embedText("An image with a red background.")
    let rep2 = try emb.embedText("An image with a red background.")
    let repeatBitEqual = (rep1.embedding == rep2.embedding)

    // 4. Packed variable-length multimodal batch vs single-item parity
    let batchResults = try emb.embedBatch(requestsForBatch)
    var minBatchCos: Float = 1.0
    var batchCheck = [String: Double]()
    for (idx, iid) in batchIds.enumerated() {
        let cos = BidirLMMetalEmbedder.cosineSimilarity(singleEmbById[iid]!, batchResults[idx].embedding)
        batchCheck[iid] = Double(cos)
        minBatchCos = min(minBatchCos, cos)
    }

    if let binPath = p.outBin {
        let url = URL(fileURLWithPath: binPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try binData.write(to: url)
    }

    let wallDur = ContinuousClock.now - wallStart
    let wallSec = Double(wallDur.components.seconds) + Double(wallDur.components.attoseconds) * 1e-18

    let payload: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "tower_quant": emb.store.manifest.resolvedTowerQuant,
        "mmap_ms": emb.store.loadSeconds * 1000.0,
        "tokenizer_ms": emb.tokenizer.loadSeconds * 1000.0,
        "pipeline_ms": emb.pipelines.loadSeconds * 1000.0,
        "init_ms": emb.initSeconds * 1000.0,
        "wall_total_s": wallSec,
        "memory_bytes": [
            "text_only_scratch": textOnlyScratchBytes,
            "initial_vision_scratch": initialVisScratch,
            "initial_audio_scratch": initialAudScratch,
            "peak_vision_scratch": emb.visionEncoder.allocatedScratchBytes,
            "peak_audio_scratch": emb.audioEncoder.allocatedScratchBytes,
        ],
        "repeat_bit_equal": repeatBitEqual,
        "packed_batch_cos_vs_single": batchCheck,
        "packed_batch_min_cos": Double(minBatchCos),
        "vision_bench": visionBench,
        "video_bench": videoBench,
        "audio_bench": audioBench,
        "items": itemRecords,
        "bin_entries": binEntries,
    ]
    try writeJSON(payload, to: outPath)
}

private func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    guard !s.isEmpty else { return 0 }
    return s[s.count / 2]
}

private func runBench(_ p: ParsedArgs) throws {
    let emb = try makeEmbedder(p)
    let textOnlyScratch = emb.arena.totalAllocatedBytes

    let shortText = "An image with a red background."
    let medText = String(repeating: "Apple Silicon Metal 4 unified memory bidirectional omnimodal embedding benchmark. ", count: 8)
    let longText = String(repeating: "Apple Silicon Metal 4 unified memory bidirectional omnimodal embedding benchmark with variable length attention. ", count: 32)

    _ = try emb.embedText(shortText)
    _ = try emb.embedText(medText)
    _ = try emb.embedText(longText)

    func benchSingle(_ label: String, iters: Int = 7, fn: () throws -> BidirLMMetalEmbedder.EmbeddingResult) throws -> [String: Any] {
        var totals = [Double](), bbs = [Double](), viss = [Double](), auds = [Double]()
        var lastSeq = 0
        for _ in 0..<iters {
            let t0 = ContinuousClock.now
            let r = try fn()
            let dt = ContinuousClock.now - t0
            let wallMs = (Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18) * 1000.0
            totals.append(wallMs)
            bbs.append(r.backboneMs)
            viss.append(r.visionMs)
            auds.append(r.audioMs)
            lastSeq = r.seqLen
        }
        let p50 = median(totals)
        return [
            "label": label,
            "seq_len": lastSeq,
            "wall_p50_ms": p50,
            "gpu_backbone_p50_ms": median(bbs),
            "gpu_vision_p50_ms": median(viss),
            "gpu_audio_p50_ms": median(auds),
            "emb_per_sec": 1000.0 / max(p50, 0.001),
        ]
    }

    var results = [[String: Any]]()
    results.append(try benchSingle("text_short") { try emb.embedText(shortText) })
    results.append(try benchSingle("text_medium") { try emb.embedText(medText) })
    results.append(try benchSingle("text_long") { try emb.embedText(longText) })

    let batchReqs = (0..<16).map { i in BidirLMMetalEmbedder.EmbedRequest.text("Query #\(i): " + medText) }
    _ = try emb.embedBatch(batchReqs)
    var batchWalls = [Double](), batchBb = [Double]()
    for _ in 0..<5 {
        let t0 = ContinuousClock.now
        let rs = try emb.embedBatch(batchReqs)
        let dt = ContinuousClock.now - t0
        batchWalls.append((Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18) * 1000.0)
        batchBb.append(rs[0].backboneMs * Double(batchReqs.count))
    }
    let batchP50 = median(batchWalls)
    results.append([
        "label": "batch_text_16x_medium",
        "batch_size": 16,
        "wall_total_p50_ms": batchP50,
        "wall_per_item_ms": batchP50 / 16.0,
        "gpu_backbone_total_p50_ms": median(batchBb),
        "emb_per_sec": 16_000.0 / max(batchP50, 0.001),
    ])

    let imgSizes: [(String, Int, Int)] = [("img_256x256", 256, 256), ("img_640x360", 640, 360), ("img_1280x736", 1280, 736)]
    for (lbl, w, h) in imgSizes {
        let rgb = [UInt8](repeating: 128, count: w * h * 3)
        let inp = BidirLMMetalEmbedder.ImageInput(rgb: rgb, width: w, height: h)
        _ = try emb.embedImage(inp)
        results.append(try benchSingle(lbl, iters: 5) { try emb.embedImage(inp) })
    }
    for path in p.images {
        let url = URL(fileURLWithPath: path)
        let inp = try BidirLMMetalEmbedder.ImageInput(url: url, applyExifOrientation: p.applyExif)
        _ = try emb.embedImage(inp)
        results.append(try benchSingle("custom_image_\(url.lastPathComponent)", iters: 5) { try emb.embedImage(inp) })
    }

    // Batched Vision tower benchmark (4 x 256x256 in a single batched ViT + backbone pass)
    let imgBatchReqs = (0..<4).map { i -> BidirLMMetalEmbedder.EmbedRequest in
        let rgb = [UInt8](repeating: UInt8(64 + i * 40), count: 256 * 256 * 3)
        return .image(.init(rgb: rgb, width: 256, height: 256))
    }
    _ = try emb.embedBatch(imgBatchReqs)
    var imgBatchWalls = [Double](), imgBatchVis = [Double](), imgBatchBb = [Double]()
    for _ in 0..<5 {
        let t0 = ContinuousClock.now
        let rs = try emb.embedBatch(imgBatchReqs)
        let dt = ContinuousClock.now - t0
        imgBatchWalls.append((Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18) * 1000.0)
        imgBatchVis.append(rs.reduce(0.0) { $0 + $1.visionMs })
        imgBatchBb.append(rs[0].backboneMs * Double(imgBatchReqs.count))
    }
    let imgBatchP50 = median(imgBatchWalls)
    results.append([
        "label": "batch_img_4x_256",
        "batch_size": 4,
        "wall_total_p50_ms": imgBatchP50,
        "wall_per_item_ms": imgBatchP50 / 4.0,
        "gpu_vision_total_p50_ms": median(imgBatchVis),
        "gpu_backbone_total_p50_ms": median(imgBatchBb),
        "emb_per_sec": 4_000.0 / max(imgBatchP50, 0.001),
    ])

    // Multi-frame video benchmark (4 frames @ 320x240, 2 fps -> 2 temporal slices)
    let synthFrames: [[UInt8]] = (0..<4).map { f in
        [UInt8](repeating: UInt8(40 + f * 50), count: 320 * 240 * 3)
    }
    let vidSynth = try BidirLMMetalEmbedder.VideoInput(framesRGB: synthFrames, width: 320, height: 240, fps: 2.0)
    _ = try emb.embedVideo(vidSynth)
    results.append(try benchSingle("video_4f_320x240", iters: 5) { try emb.embedVideo(vidSynth) })

    for path in p.videos {
        let url = URL(fileURLWithPath: path)
        let inp = try BidirLMMetalEmbedder.VideoInput(
            url: url, fps: p.videoFPS, numFrames: p.videoFrames, maxFrames: p.videoMaxFrames, maxPixels: p.videoMaxPixels
        )
        _ = try emb.embedVideo(inp)
        results.append(try benchSingle("custom_video_\(url.lastPathComponent)", iters: 5) { try emb.embedVideo(inp) })
    }

    for (lbl, dur) in [("audio_2s", 2.0), ("audio_5p2s", 5.2), ("audio_9p5s", 9.5)] {
        let n = Int(16_000.0 * dur)
        let wav = (0..<n).map { i in Float(sin(2.0 * Double.pi * 440.0 * Double(i) / 16_000.0)) }
        let inp = BidirLMMetalEmbedder.AudioInput(samples16k: wav)
        _ = try emb.embedAudio(inp)
        results.append(try benchSingle(lbl, iters: 5) { try emb.embedAudio(inp) })
    }

    // Batched Audio tower benchmark (4 x 2s clips in a single batched Audio Transformer + backbone pass)
    let audBatchReqs = (0..<4).map { i -> BidirLMMetalEmbedder.EmbedRequest in
        let freq = 220.0 * Double(i + 1)
        let wav = (0..<32_000).map { k in Float(sin(2.0 * Double.pi * freq * Double(k) / 16_000.0)) }
        return .audio(.init(samples16k: wav))
    }
    _ = try emb.embedBatch(audBatchReqs)
    var audBatchWalls = [Double](), audBatchAud = [Double](), audBatchBb = [Double]()
    for _ in 0..<5 {
        let t0 = ContinuousClock.now
        let rs = try emb.embedBatch(audBatchReqs)
        let dt = ContinuousClock.now - t0
        audBatchWalls.append((Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18) * 1000.0)
        audBatchAud.append(rs.reduce(0.0) { $0 + $1.audioMs })
        audBatchBb.append(rs[0].backboneMs * Double(audBatchReqs.count))
    }
    let audBatchP50 = median(audBatchWalls)
    results.append([
        "label": "batch_aud_4x_2s",
        "batch_size": 4,
        "wall_total_p50_ms": audBatchP50,
        "wall_per_item_ms": audBatchP50 / 4.0,
        "gpu_audio_total_p50_ms": median(audBatchAud),
        "gpu_backbone_total_p50_ms": median(audBatchBb),
        "emb_per_sec": 4_000.0 / max(audBatchP50, 0.001),
    ])

    for path in p.audios {
        let url = URL(fileURLWithPath: path)
        let inp = try BidirLMMetalEmbedder.AudioInput(url: url)
        _ = try emb.embedAudio(inp)
        results.append(try benchSingle("custom_audio_\(url.lastPathComponent)", iters: 5) { try emb.embedAudio(inp) })
    }

    let report: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "tower_quant": emb.store.manifest.resolvedTowerQuant,
        "file_size_bytes": emb.store.fileSize,
        "mmap_ms": emb.store.loadSeconds * 1000.0,
        "tokenizer_ms": emb.tokenizer.loadSeconds * 1000.0,
        "pipeline_ms": emb.pipelines.loadSeconds * 1000.0,
        "init_ms": emb.initSeconds * 1000.0,
        "scratch_bytes": [
            "text_only_backbone": textOnlyScratch,
            "vision_peak": emb.visionEncoder.allocatedScratchBytes,
            "audio_peak": emb.audioEncoder.allocatedScratchBytes,
        ],
        "workloads": results,
    ]
    try writeJSON(report, to: p.out)
}

do {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let cmd = args.first else { usage(exitCode: 2) }
    if cmd == "-h" || cmd == "--help" { usage(exitCode: 0) }
    let parsed = parseArgs(command: cmd, args: Array(args.dropFirst()))
    switch cmd {
    case "probe":       try runProbe(parsed)
    case "embed":       try runEmbed(parsed)
    case "embed-batch": try runEmbedBatch(parsed)
    case "gate":        try runGate(parsed)
    case "bench":       try runBench(parsed)
    default:            usage(exitCode: 2)
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
