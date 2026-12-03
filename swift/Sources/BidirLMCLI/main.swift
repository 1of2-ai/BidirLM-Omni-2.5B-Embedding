import BidirLMHost
import BidirLMMetal
import Foundation
import Metal

private func usage() -> Never {
    fputs("""
    bidirlm-cli — Native Metal 4 / MPP CLI for BidirLM-Omni-2.5B-Embedding (macOS 26.2+)

    Commands:
      probe  --bundle <dir> | (--weights <file> --tokenizer <file>) [--profile <preset>] [--nax-mode auto|native|tiled] [--out <json>]
      embed  --bundle <dir> | (--weights <file> --tokenizer <file>) [--text <str>] [--image <path>] [--audio <path>] [--prompt <str>] [--normalize] [--out <json>]
      gate   --bundle <dir> | (--weights <file> --tokenizer <file>) --manifest <path> --repo-root <dir> [--profile <preset>] [--nax-mode auto|native|tiled] --out <json> [--out-bin <bin>]
      bench  --bundle <dir> | (--weights <file> --tokenizer <file>) [--image <path>] [--audio <path>] [--profile <preset>] [--nax-mode auto|native|tiled] [--out <json>]

    """, stderr)
    exit(2)
}

private struct CommonArgs {
    var bundle: String?
    var weights: String?
    var tokenizer: String?
    var profile: String?
    var naxMode: String = "auto"
    var out: String?
}

private func parseCommon(_ args: [String]) -> (CommonArgs, [String: String], Set<String>) {
    var c = CommonArgs()
    var kv = [String: String]()
    var flags = Set<String>()
    var i = 0
    while i < args.count {
        let a = args[i]
        if a.hasPrefix("--") {
            let key = String(a.dropFirst(2))
            if key == "normalize" || key == "dump-towers" {
                flags.insert(key)
                i += 1
                continue
            }
            guard i + 1 < args.count else { usage() }
            let val = args[i + 1]
            switch key {
            case "bundle": c.bundle = val
            case "weights": c.weights = val
            case "tokenizer": c.tokenizer = val
            case "profile": c.profile = val
            case "nax-mode": c.naxMode = val
            case "out": c.out = val
            default: kv[key] = val
            }
            i += 2
        } else {
            i += 1
        }
    }
    return (c, kv, flags)
}

private func makeEmbedder(_ c: CommonArgs) throws -> BidirLMMetalEmbedder {
    let nax = MetalDeviceProfile.NAXKernelMode(rawValue: c.naxMode) ?? .auto
    let profOverride: MetalDeviceProfile?
    if let pName = c.profile {
        guard let preset = MetalDeviceProfile.Preset(rawValue: pName) else {
            fputs("Unknown --profile '\(pName)'\n", stderr)
            exit(2)
        }
        profOverride = MetalDeviceProfile.preset(preset, naxMode: nax)
    } else {
        profOverride = nil
    }
    let bundleURL = URL(fileURLWithPath: c.bundle ?? ".")
    let wURL = c.weights.map { URL(fileURLWithPath: $0) }
    let tURL = c.tokenizer.map { URL(fileURLWithPath: $0) }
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

private func runProbe(_ c: CommonArgs) throws {
    let emb = try makeEmbedder(c)

    let texts = [
        "An image with a red background.",
        "An image with a blue background.",
        "A deep bass sound.",
        "A high-pitched sound.",
    ]

    // Synthetic 256x256 solid red & blue images (matching upstream README)
    var redRGB = [UInt8](repeating: 0, count: 256 * 256 * 3)
    var blueRGB = [UInt8](repeating: 0, count: 256 * 256 * 3)
    for i in 0..<(256 * 256) {
        redRGB[i * 3] = 220; redRGB[i * 3 + 1] = 30; redRGB[i * 3 + 2] = 30
        blueRGB[i * 3] = 30; blueRGB[i * 3 + 1] = 30; blueRGB[i * 3 + 2] = 220
    }
    let redImg = BidirLMMetalEmbedder.ImageInput(rgb: redRGB, width: 256, height: 256)
    let blueImg = BidirLMMetalEmbedder.ImageInput(rgb: blueRGB, width: 256, height: 256)

    // Synthetic 2s 16 kHz sine waves (80 Hz bass & 7500 Hz high)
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
        "mmap_ms": emb.store.loadSeconds * 1000.0,
        "init_ms": emb.initSeconds * 1000.0,
        "repeat_bit_equal": repeatBitEqual,
        "text_image_sim": tiSim,
        "text_audio_sim": taSim,
        "text_image_top1_ok": tiOk,
        "text_audio_top1_ok": taOk,
        "pass": repeatBitEqual && tiOk && taOk,
    ]
    try writeJSON(out, to: c.out)
    if !(repeatBitEqual && tiOk && taOk) { exit(1) }
}

private func runEmbed(_ c: CommonArgs, kv: [String: String], flags: Set<String>) throws {
    let emb = try makeEmbedder(c)
    var parts = [BidirLMMetalEmbedder.MultimodalPart]()
    if let imgPath = kv["image"] {
        parts.append(.image(try BidirLMMetalEmbedder.ImageInput(url: URL(fileURLWithPath: imgPath))))
    }
    if let audPath = kv["audio"] {
        parts.append(.audio(try BidirLMMetalEmbedder.AudioInput(url: URL(fileURLWithPath: audPath))))
    }
    if let text = kv["text"] {
        parts.append(.text(text))
    }
    guard !parts.isEmpty else { usage() }
    let res = try emb.embedMultimodal(parts, prompt: kv["prompt"], normalize: flags.contains("normalize"))
    let out: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "seq_len": res.seqLen,
        "norm": res.norm,
        "vision_ms": res.visionMs,
        "audio_ms": res.audioMs,
        "backbone_ms": res.backboneMs,
        "total_ms": res.totalMs,
        "embedding": res.embedding,
    ]
    try writeJSON(out, to: c.out)
}

private func runGate(_ c: CommonArgs, kv: [String: String], flags: Set<String>) throws {
    guard let manifestPath = kv["manifest"],
          let repoRootPath = kv["repo-root"],
          let outPath = c.out
    else { usage() }

    let wallStart = ContinuousClock.now
    let emb = try makeEmbedder(c)
    let textOnlyScratchBytes = emb.arena.totalAllocatedBytes
    let initialVisScratch = emb.visionEncoder.allocatedScratchBytes
    let initialAudScratch = emb.audioEncoder.allocatedScratchBytes

    let repoRoot = URL(fileURLWithPath: repoRootPath)
    let manifestData = try Data(contentsOf: URL(fileURLWithPath: manifestPath))
    let manifest = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
    let imagesMap = manifest["images"] as! [String: String]
    let audiosMap = manifest["audios"] as! [String: [String: Any]]
    let items = manifest["items"] as! [[String: Any]]

    // Binary blob builder for float32 arrays (embeddings + optional tower tensors)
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

    // 1. Optional tower dumps (Vision + DeepStack + Audio)
    var visionBench = [String: [String: Any]]()
    var audioBench = [String: [String: Any]]()
    let dumpTowers = flags.contains("dump-towers")
    if dumpTowers {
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
            req = .image(try .init(url: repoRoot.appendingPathComponent(rel)), prompt: prompt)
        case "audio":
            let rel = audiosMap[item["audio"] as! String]!["path"] as! String
            req = .audio(try .init(url: repoRoot.appendingPathComponent(rel)), prompt: prompt)
        case "mixed":
            let rawParts = item["parts"] as! [[String: Any]]
            var parts = [BidirLMMetalEmbedder.MultimodalPart]()
            for p in rawParts {
                switch p["type"] as! String {
                case "text":
                    parts.append(.text(p["text"] as! String))
                case "image":
                    let rel = imagesMap[p["image"] as! String]!
                    parts.append(.image(try .init(url: repoRoot.appendingPathComponent(rel))))
                case "audio":
                    let rel = audiosMap[p["audio"] as! String]!["path"] as! String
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

        // Collect diverse subset (text + image + audio + mixed) for packed batch parity check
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

    if let binPath = kv["out-bin"] {
        let url = URL(fileURLWithPath: binPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try binData.write(to: url)
    }

    let wallDur = ContinuousClock.now - wallStart
    let wallSec = Double(wallDur.components.seconds) + Double(wallDur.components.attoseconds) * 1e-18

    let payload: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "mmap_ms": emb.store.loadSeconds * 1000.0,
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

private func runBench(_ c: CommonArgs, kv: [String: String]) throws {
    let emb = try makeEmbedder(c)
    let textOnlyScratch = emb.arena.totalAllocatedBytes

    // Text workloads: short (S~12), medium (S~110), long (S~550)
    let shortText = "An image with a red background."
    let medText = String(repeating: "Apple Silicon Metal 4 unified memory bidirectional omnimodal embedding benchmark. ", count: 8)
    let longText = String(repeating: "Apple Silicon Metal 4 unified memory bidirectional omnimodal embedding benchmark with variable length attention. ", count: 32)

    // Warmup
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

    // Packed batch text (16x medium texts in one command buffer!)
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

    // Image benchmarks (if --image provided, plus synthetic 256 & 640x360 & 1280x736)
    let imgSizes: [(String, Int, Int)] = [("img_256x256", 256, 256), ("img_640x360", 640, 360), ("img_1280x736", 1280, 736)]
    for (lbl, w, h) in imgSizes {
        let rgb = [UInt8](repeating: 128, count: w * h * 3)
        let inp = BidirLMMetalEmbedder.ImageInput(rgb: rgb, width: w, height: h)
        _ = try emb.embedImage(inp)
        results.append(try benchSingle(lbl, iters: 5) { try emb.embedImage(inp) })
    }

    // Audio benchmarks (2.0s & 5.2s & 9.5s at 16 kHz)
    for (lbl, dur) in [("audio_2s", 2.0), ("audio_5p2s", 5.2), ("audio_9p5s", 9.5)] {
        let n = Int(16_000.0 * dur)
        let wav = (0..<n).map { i in Float(sin(2.0 * Double.pi * 440.0 * Double(i) / 16_000.0)) }
        let inp = BidirLMMetalEmbedder.AudioInput(samples16k: wav)
        _ = try emb.embedAudio(inp)
        results.append(try benchSingle(lbl, iters: 5) { try emb.embedAudio(inp) })
    }

    let report: [String: Any] = [
        "profile": emb.profile.summary,
        "recipe": emb.store.manifest.recipe,
        "file_size_bytes": emb.store.fileSize,
        "mmap_ms": emb.store.loadSeconds * 1000.0,
        "init_ms": emb.initSeconds * 1000.0,
        "scratch_bytes": [
            "text_only_backbone": textOnlyScratch,
            "vision_peak": emb.visionEncoder.allocatedScratchBytes,
            "audio_peak": emb.audioEncoder.allocatedScratchBytes,
        ],
        "workloads": results,
    ]
    try writeJSON(report, to: c.out)
}

do {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let cmd = args.first else { usage() }
    let (common, kv, flags) = parseCommon(Array(args.dropFirst()))
    switch cmd {
    case "probe": try runProbe(common)
    case "embed": try runEmbed(common, kv: kv, flags: flags)
    case "gate":  try runGate(common, kv: kv, flags: flags)
    case "bench": try runBench(common, kv: kv)
    default: usage()
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
