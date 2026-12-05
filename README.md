# BidirLM-Omni-2.5B-Embedding — Native Metal 4 / MPP Engine (macOS 26.2+)

Bare-metal **Swift 6.4 + Metal 4.0 / `MetalPerformancePrimitives` (`MPP`)** omnimodal embedding engine (`BidirLMMetal`, **macOS 26.2+** across **M1–M6+**) for **[BidirLM/BidirLM-Omni-2.5B-Embedding](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding) (Apache-2.0)** — jointly embedding **text, images, multi-frame video, audio, and interleaved multimodal prompts** into a shared 2048-dimensional space with zero Python, zero PyTorch, and zero CoreML static-shape constraints.

Built around a single-file zero-copy `mmap` weight architecture (`BIDIRM01`), a precompiled Metal 4.0 / MPP shader library, an M1–M6 cross-chip `MetalDeviceProfile`, and end-to-end verification gates against the upstream PyTorch oracle.

## Measured Performance — Pure Metal 4 (`BidirLMMetal`) vs PyTorch MPS BF16 (M4 Max, 40-Core GPU)

| Metric / Workload | PyTorch MPS (BF16) | Metal Standard (`q8`, `2.39 GiB` / `1.40 GiB` active) | Metal Compact (`q4_compact`, `2.14 GiB` / `1.15 GiB` active) | Speedup vs PyTorch MPS |
|---|---:|---:|---:|---:|
| **Cold Start (Init / Weight Load)** | 1,327 ms *(excl. Python)* | **93–120 ms** (`mmap` `7.4–9.6 ms`, `tok` `49–51 ms`, `pso` `2.6–3.1 ms`) | **92–98 ms** (`mmap` `6.9–7.6 ms`, `tok` `50 ms`, `pso` `2.9–3.1 ms`) | **11–14× faster** |
| **Full 29-Item Multimodal Gate Suite** | — | **3.82 s** *(incl. tower dumps)* | **2.54 s** | — |
| **Text Short (`S = 12`, warm p50)** | 22.3 ms (`44.9 emb/s`) | **13.9 ms** (**72.0 emb/s**) | **13.9 ms** (**71.7 emb/s**) | **1.60× faster** |
| **Text Medium (`S = 126`, warm p50)** | 51.8 ms (`19.3 emb/s`) | **36.2 ms** (**27.7 emb/s**) | **36.2 ms** (**27.6 emb/s**) | **1.43× faster** |
| **Text Long (`S = 614`, warm p50)** | 184.1 ms (`5.4 emb/s`) | **151.0 ms** (**6.6 emb/s**) | **151.0 ms** (**6.6 emb/s**) | **1.22× faster** |
| **Packed Batch Text (`16× S = 126`, `embedBatch`)** | 33.0 ms/emb (`30.3 emb/s`) | **27.9 ms/emb** (**35.8 emb/s**) | **28.0 ms/emb** (**35.7 emb/s**) | **1.18× faster** |
| **Image `256×256` (`S = 71`, total)** | 86.9 ms | **53.7 ms** (`20.1` vis + `33.1` bb) | **54.2 ms** (`20.3` vis + `33.4` bb) | **1.60–1.62× faster** |
| **Image `640×360` (`S = 227`, total)** | 183.7 ms | **122.2 ms** (`56.7` vis + `64.9` bb) | **122.2 ms** (`56.7` vis + `64.8` bb) | **1.50× faster** |
| **Image `1280×736` (`S = 927`, total)** | 898.6 ms | **527.5 ms** (`307.9` vis + `218.4` bb) | **585.8 ms** (`340.9` vis + `239.3` bb) | **1.53–1.70× faster** |
| **Audio `2.0s` (`S = 32`, total)** | 47.3 ms | **28.4 ms** (`9.5` aud + `18.4` bb) | **29.4 ms** (`9.7` aud + `18.8` bb) | **1.61–1.67× faster** |
| **Audio `5.2s` (`S = 72`, total)** | 64.0 ms | **49.7 ms** (`15.8` aud + `33.1` bb) | **49.8 ms** (`15.8` aud + `33.1` bb) | **1.29× faster** |
| **Audio `9.5s` (`S = 126`, total)** | 78.6 ms | **54.8 ms** (`17.7` aud + `35.7` bb) | **54.6 ms** (`17.6` aud + `35.7` bb) | **1.43–1.44× faster** |
| **Peak Scratch RAM (`S=512` / `1024` / `2048`)** | — | **18.4** / **35.6** / **65.5 MiB** backbone · **`45.9 MiB`** audio *(O(1) micro-batched)* · **`97.2 MiB`** vision | Same (`0 B` vision/audio until used; reclaimable via `releaseTransientMemory()`) | Constant audio scratch even at 30 s+ |

## Cross-Chip Apple Silicon Architecture (M1–M6+, macOS 26.2+)

`BidirLMMetal` compiles a single precompiled `.metallib` (`-std=metal4.0 -mmacosx-version-min=26.2`) using Metal 4 C++ templates with `[[host_name(...)]]`. Non-MPP kernels are verified offline with `metal-tt` across `applegpu_g13s` (M1) through `applegpu_g18g` (M6); all 62 compute pipelines (including driver-lowered `mpp::tensor_ops` cooperative-tensor kernels) are verified for compilation and occupancy (`>= 128` threads/TG, SIMD width 32) in `MetalKernelTests`.

- **Memory Diet, Demand-Paged Towers & Explicit Reclamation:** Single 256B-aligned aliased backbone scratch workspace (`MetalScratchArena`: `18.4 MiB` at `S=512` on 8 GB Macs) + lazy `MetalVisionEncoder` (`0 B` until first image, `97.2 MiB` peak at `1280×736`) + lazy `MetalAudioEncoder` (`0 B` until first audio, capped at `45.9 MiB` via 1–2 chunk CNN micro-batching even on 30-second clips). Zero-copy `mmap` ensures text-only workloads page in **0 MiB** of vision or audio weights — total resident text footprint is **~1.42 GiB** (Standard `q8`) or **~1.17 GiB** (Compact `q4_compact`). Call `releaseTransientMemory(resetBackboneArena:)` to return tower scratch to `0 B`.
- **Dual-Dtype `int8_g32` / `fp16` Towers:** Both release bundles default to `int8_g32` linear weights in the Vision and Audio towers (saving **603 MiB** on disk — `2.390 GiB` Standard / `2.144 GiB` Compact — with `<0.00005` end-to-end cosine impact). Pass `--fp16-towers` to `scripts/pack_metal_weights.py` if you want lossless FP16 towers; `BidirLMMetal` reads either archive transparently from the manifest.
- **Packed Variable-Length Bidirectional FlashAttention-2 (`Bc = 128`) & Batched Multimodal Towers:** Both `flash_attn2_bidir_backbone` (`D = 128`, GQA 2:1, `Bc = 128`, 8 KB in-place shared memory) and `flash_attn2_tower_windowed` (`D = 64`, 16 heads, `Bc = 128`, 8 KB shared memory) dispatch per-segment `VarlenTileDesc` tiles (-12% FA2 latency on `1280×736` Vision, -38% on small/audio tiles). `embedBatch` runs CPU preprocessing outside the GPU lock and packs raw images/videos into a single memory-bounded batched ViT pass and raw audio clips into a single batched Audio Transformer pass (`0.999999` parity vs single-item execution).
- **Native Multi-Frame Video (`temporal_patch_size = 2`) & Swift 6 `async/await`:** `VideoPreprocess` mirrors `Qwen3VLVideoProcessor` (`VideoGeometry.smartResize`, uniform `fps=2` / `numFrames` sampling, `<%.1f seconds>` midpoint timestamps, and `AVAssetImageGenerator` `.mp4`/`.mov` decoding) while `MetalVisionEncoder` pairs consecutive frames directly on GPU via `bicubic_vert_pack_pillow` (`temporalSlot`), isolates each temporal slice with `VarlenTileDesc`, and chunks long videos automatically to bound scratch RAM. `BidirLMMetalEmbedder` exposes a full non-blocking `async/await` surface (`loadAsync`, `embed*Async`, `embedBatchAsync`, `VideoInput.load(url:)`, `releaseTransientMemoryAsync`) off Swift's cooperative thread pool with cooperative `Task` cancellation.
- **Zero-ObjC BPE Tokenizer, Full EXIF Orientation & Streaming Audio Resampling:** `Qwen3Tokenizer` parses the 11 MB `tokenizer.json` directly over UTF-8 bytes (`~49 ms`), isolates special tokens on untrusted user text (`allowSpecialTokens: false`), and rejects media-only `prompt:` overrides (`TemplateError.promptRequiresTextPart`) matching upstream `chat_template.jinja`. `ImagePreprocess.loadRGB` honors all 8 EXIF orientation tags by default (`applyExifOrientation: true`), and `WhisperMel` reads/resamples arbitrarily long audio without truncation.
- **M1–M4 & M5/M6+ NAX Dispatch:** Automatically selects `qmv` (`M ≤ 4`), multi-row `qmv_batch` (`5 ≤ M ≤ 8`), and tiled `BM ∈ {16, 32, 64}` MPP kernels on M1–M4 (capping SwiGLU at `BM ≤ 32` on static-register M1/M2), and activates native `half × int8_t` and `half × uint4b_format` `mpp::tensor_ops::matmul2d` (`BK = 32`, `BM ∈ {16, 32, 64, 128}`, `qmvMaxM = 8`) on M5/M6+ (`Apple10+`). Supports `--nax-mode auto|native|tiled` and `--profile <preset>` for deterministic A/B benchmarking.

## Choosing Between the Two Metal Weight Profiles

Pre-packed release bundles (weights, tokenizer, configs, receipts, and `SHA256SUMS`) are published on Hugging Face:

| Bundle / Hugging Face Repo | Recipe | File Size | Active Backbone | Heldout Mean Cosine vs Oracle | Cross-Modal Top-1 | Best For |
|---|---|---:|---:|---:|---:|---|
| **[`1of2/bidirlm-omni-2.5b-metal-q8`](https://huggingface.co/1of2/bidirlm-omni-2.5b-metal-q8)** (`BidirLM-Omni-2.5B-Metal`) | `affine_q8_g32` (`341× int8`, `int8_g32` towers) | **`2.390 GiB`** | **`1.395 GiB`** | **`0.999542`** (min `0.999117`) | **100%** | **Default for all Macs (8 GB+)** — near-lossless retrieval cosine similarity across text, image, audio, and mixed prompts |
| **[`1of2/bidirlm-omni-2.5b-metal-q4-compact`](https://huggingface.co/1of2/bidirlm-omni-2.5b-metal-q4-compact)** (`BidirLM-Omni-2.5B-Metal-Compact`) | `affine_q4_q8_down8_g32` (`293× int8`, `48× uint4`, `int8_g32` towers) | **`2.144 GiB`** | **`1.148 GiB`** | **`0.994128`** (min `0.991501`) | **100%** | Tight 8 GB memory budgets, bandwidth-bound Base/Pro chips, and M5/M6 native `uint4b_format` NAX |

```bash
# Standard Q8 (recommended)
hf download 1of2/bidirlm-omni-2.5b-metal-q8 --local-dir exports/release/BidirLM-Omni-2.5B-Metal

# Compact Q4/Q8
hf download 1of2/bidirlm-omni-2.5b-metal-q4-compact --local-dir exports/release/BidirLM-Omni-2.5B-Metal-Compact
```

*(Need FP16 vision/audio towers instead of `int8_g32`? Run `python scripts/pack_metal_weights.py --recipe affine_q8_g32 --fp16-towers` — verified at `0.99991` Vision / `0.99999` FP32 Audio / `0.99958` Heldout cosine, `2.993 GiB`.)*

## Verified Gate Summary (M4 Max, macOS 27.2.1, Swift 6.4)

| Gate | Scope | Metal Standard (`q8`, `int8_g32` towers) | Metal Compact (`q4_compact`, `int8_g32` towers) | Receipt |
|---|---|---|---|---|
| **M0 / Unit / XC** | Affine quant gate + 25 Swift host, kernel, video, batched-tower, async & M1–M6 tests | **25/25 Swift PASS** (`dev mean = 0.999546`, all 62 PSOs verified, M1/M4/M5 cos `> 0.9999`) | **M0 PASS** (`dev mean = 0.993799`) | `receipts/gate_m0_*.json` |
| **M-G1 (Vision)** | 7 dynamic images (`100×100` to `1280×736`) + DeepStack taps 0 & 1 vs HF FP32 | Worst img **`0.998457`**, DS0 **`0.999933`**, DS1 **`0.999102`** | Shared identical `int8_g32` vision tower | `receipts/gate_metal_vision_g1.json` |
| **M-G2 (Audio)** | 6 clips (`0.5s`–`9.5s`, 16 kHz + 44.1 kHz CoreAudio resampled) vs **HF FP32** | Worst 16 kHz **`0.999453`**, worst row **`0.976807`**, 44.1 kHz **`0.999911`** | Shared identical `int8_g32` audio tower | `receipts/gate_metal_audio_g2.json` |
| **M-G3 (`dev`)** | 18 text + prompted + multilingual + 549-tok + image + audio + mixed items | **18/18 PASS**, mean **`0.999536`**, min **`0.998869`** | **18/18 PASS**, mean **`0.993815`**, min **`0.988831`** | `receipts/gate_metal_*all.json` |
| **M-G3 (`heldout`)** | 11 untouched held-out items (incl. multi-image & tri-modal text+img+audio) | **11/11 PASS**, mean **`0.999543`**, min **`0.999141`** | **11/11 PASS**, mean **`0.994125`**, min **`0.991515`** | `receipts/gate_metal_*all.json` |
| **M-G3V (Video)** | 4/5/6-frame videos (odd pad + non-32 resize) + `[image, video, text]` + Text↔Video vs HF BF16/FP32 | **7/7 PASS**, mean **`0.999572`** (min **`0.999447`**), tower **`0.999043`**, DS0 **`0.999957`**, TV top-1 **100%** | **7/7 PASS**, mean **`0.994201`** (min **`0.991731`**), TV top-1 **100%** | `receipts/gate_metal_video.json` |
| **M-G4 (Batch/Det)** | Cross-modal retrieval + repeat bit-equality + packed varlen multimodal batch | **PASS** (`TI/TA 100%`, `repeat_bit_equal = true`, batch min cos **`0.999999`**) | **PASS** (`TI/TA 100%`, `repeat_bit_equal = true`, batch min cos **`0.999999`**) | `receipts/gate_metal_*all.json` |
| **M-G5 (Bench)** | End-to-end Swift 6.4 CLI latency & throughput across all modalities | **`13.9 ms`** short text, **`35.8 emb/s`** batch, **`53.7 ms`** img, **`28.4 ms`** 2s audio | **`13.9 ms`** short text, **`35.7 emb/s`** batch, **`54.2 ms`** img, **`29.4 ms`** 2s audio | `receipts/bench_metal*.json` |

## Quick Usage (Swift 6.4, Pure Metal 4, macOS 26.2+)

Add the SwiftPM dependency in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/1of2-ai/BidirLM-Omni-2.5B-Embedding", from: "1.0.0"),
]
```

```swift
import BidirLMMetal

// Auto-detects M1..M6 GPU tier & mmaps bidirlm_omni_2.5b_q8.bidirmetal (<10 ms mmap, ~95 ms total init)
// Also available non-blocking off MainActor: `try await BidirLMMetalEmbedder.loadAsync(bundleDir: ...)`
let embedder = try BidirLMMetalEmbedder(bundleDir: metalBundleDir)

// 1. Text embedding (~13.9 ms short, ~36.2 ms medium on M4 Max)
let textEmb = try await embedder.embedTextAsync("An image with a red background.")

// 2. Reusable GPU-resident image (EXIF-aware), video (.mp4/.mov @ 2 fps), & audio encodings (zero CPU readback!)
let img = try await embedder.encodeImageAsync(.init(url: photoURL))
let vid = try await embedder.encodeVideoAsync(try await .load(url: clipMovieURL, fps: 2.0))
let aud = try await embedder.encodeAudioAsync(.init(url: clipURL))
let imgEmb = try await embedder.embedImageAsync(encoded: img)
let vidEmb = try await embedder.embedVideoAsync(encoded: vid)
let audEmb = try await embedder.embedAudioAsync(encoded: aud)

// Direct cross-modal cosine similarity in the shared 2048-d space
let textImgSim = BidirLMMetalEmbedder.cosineSimilarity(textEmb.embedding, imgEmb.embedding)
let textVidSim = BidirLMMetalEmbedder.cosineSimilarity(textEmb.embedding, vidEmb.embedding)
let textAudSim = BidirLMMetalEmbedder.cosineSimilarity(textEmb.embedding, audEmb.embedding)

// 3. Interleaved omni prompts + packed variable-length batching (batched Vision/Audio towers + backbone!)
let batch = try await embedder.embedBatchAsync([
    .text("Retrieve technical documentation.", prompt: "Match relevant engineering notes."),
    .encodedImage(img),
    .encodedVideo(vid),
    .encodedAudio(aud),
    .init(parts: [.encodedImage(img), .encodedVideo(vid), .encodedAudio(aud), .text("Scene with video and audio.")]),
])

// 4. Optional: reclaim Vision & Audio scratch buffers back to 0 B after media bursts
try await embedder.releaseTransientMemoryAsync(resetBackboneArena: false)
```

## Build, Test & Benchmark CLI

```bash
# Recompile Metal 4.0 + MPP shader library (macOS 26.2+) and verify M1..M6 offline translation
./swift/build_metallib.sh --verify-archs

# Run all 25 Swift host, kernel, video, batched-tower, async & cross-chip tests
swift test

# Build release CLI and run startup cross-modal probe or benchmark (including custom media)
swift build -c release
.build/release/bidirlm-cli probe --bundle exports/release/BidirLM-Omni-2.5B-Metal
.build/release/bidirlm-cli bench --bundle exports/release/BidirLM-Omni-2.5B-Metal \
  --image work/fixtures/images/blue_256.png \
  --audio work/fixtures/audio/long_9p5s.wav

# Simulate 8 GB M1 Base or M5 Max native NAX profile
.build/release/bidirlm-cli probe \
  --bundle exports/release/BidirLM-Omni-2.5B-Metal-Compact \
  --profile m1-base

.build/release/bidirlm-cli probe \
  --bundle exports/release/BidirLM-Omni-2.5B-Metal-Compact \
  --profile m5-max --nax-mode native

# Embed any ordered sequence of text, images, videos (.mp4/.mov), and/or audio directly from CLI
.build/release/bidirlm-cli embed \
  --bundle exports/release/BidirLM-Omni-2.5B-Metal \
  --image work/fixtures/images/landscape_640x360.png \
  --video /path/to/clip.mp4 --video-fps 2 \
  --audio work/fixtures/audio/short_0p5s.wav \
  --text "Geometric scene paired with video and an A-major chord." \
  --normalize

# Stream JSONL batches over stdin/stdout with batched Vision/Audio towers & packed GPU backbone
printf '%s\n%s\n%s\n' \
  '{"id":"q1","text":"A red square"}' \
  '{"id":"img1","image":"work/fixtures/images/red_256.png"}' \
  '{"id":"vid1","video":"/path/to/clip.mp4","fps":2.0}' \
  | .build/release/bidirlm-cli embed-batch \
      --bundle exports/release/BidirLM-Omni-2.5B-Metal \
      --batch-size 16 --normalize
```

## Repository Layout

- `src/bidirlm_metal/quant.py` — Shared quantization, recipe policy, audio WAV loading, SHA-256, and cosine metric helpers used across `scripts/` and `gates/`.
- `swift/Sources/BidirLMHost/` — Zero-dependency Swift host modules (`Qwen3Tokenizer`, `BidirLMChatTemplate`, `MRoPE`, `VisionGeometry` / `ImagePreprocess`, `VideoGeometry` / `VideoPreprocess` via `AVFoundation`, `WhisperMel` via `Accelerate` + `AVFoundation`).
- `swift/Sources/BidirLMMetal/` — Bare-metal Metal 4 + MPP inference engine (`MetalDeviceProfile`, `MetalWeightStore`, `MetalPipelineLibrary`, `MetalScratchArena`, `MetalVisionEncoder`, `MetalAudioEncoder`, `BidirLMMetalEmbedder`, `BidirLMMetalEmbedder+Async`), precompiled `Resources/BidirLMShaders.metallib`, and MSL kernels (`Shaders/{MathUtils.h,QuantMatMul.metal,FlashAttention.metal,AudioConv.metal,NormAndPreprocess.metal}`).
- `swift/Sources/BidirLMCLI/` — CLI supporting `probe`, `embed`, `embed-batch` (JSONL), `gate`, and `bench` with strict flag validation, `--video` / `--video-fps` / `--video-frames`, `--profile`, `--nax-mode`, and `--no-exif`.
- `scripts/pack_metal_weights.py` & `scripts/package_release.py` — Packs `bidirlm_omni_2.5b_{q8,q4_compact}.bidirmetal` (`BIDIRM01`, default `int8_g32` towers or `--fp16-towers`) and assembles `exports/release/BidirLM-Omni-2.5B-{Metal,Metal-Compact}/` bundles with `SHA256SUMS`.
- `gates/` & `receipts/` — Authoritative PyTorch BF16/FP32 oracle (`record_oracle.py`), M0 affine quantization gate (`quant_affine_eval.py`), end-to-end Metal verification runner (`gate_metal_all.py`), PyTorch video oracle gate (`gate_metal_video.py`), and JSON verification receipts.

## License

Apache-2.0, matching upstream `BidirLM/BidirLM-Omni-2.5B-Embedding`.
