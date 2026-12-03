# BidirLM-Omni-2.5B-Embedding — Native Metal 4 / MPP Engine (macOS 26.2+)

Bare-metal **Swift 6.4 + Metal 4.0 / `MetalPerformancePrimitives` (`MPP`)** omnimodal embedding engine (`BidirLMMetal`, **macOS 26.2+** across **M1–M6+**) for **[BidirLM/BidirLM-Omni-2.5B-Embedding](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding) (Apache-2.0)** — jointly embedding **text, images, audio, and interleaved multimodal prompts** into a shared 2048-dimensional space with zero Python, zero PyTorch, and zero CoreML static-shape constraints.

Designed as a sibling project to `H2O-Lightning-4B` (`H2OLightningMetal`), sharing the same single-file zero-copy `mmap` weight architecture, precompiled Metal 4.0 / MPP shader library, M1–M6 cross-chip `MetalDeviceProfile`, and verification-gate discipline.

## Measured Performance — Pure Metal 4 (`BidirLMMetal`) vs PyTorch MPS BF16 (M4 Max, 40-Core GPU)

| Metric / Workload | PyTorch MPS (BF16) | Metal Standard (`q8`, `1.40 GiB` active) | Metal Compact (`q4_compact`, `1.15 GiB` active) | Speedup vs PyTorch MPS |
|---|---:|---:|---:|---:|
| **Cold Start (Init / Weight Load)** | 1,327 ms *(excl. Python)* | **382 ms** (`mmap`: **1.9–15.9 ms**) | **392 ms** (`mmap`: **1.9–13.8 ms**) | **3.4–3.5× faster** |
| **Full 29-Item Multimodal Gate Suite** | — | **4.14 s** *(incl. tower dumps)* | **2.90 s** | — |
| **Text Short (`S = 12`, warm p50)** | 22.3 ms (`44.9 emb/s`) | **14.2 ms** (**70.2 emb/s**) | **14.2 ms** (**70.4 emb/s**) | **1.57× faster** |
| **Text Medium (`S = 126`, warm p50)** | 51.8 ms (`19.3 emb/s`) | **36.8 ms** (**27.2 emb/s**) | **36.9 ms** (`27.1 emb/s`) | **1.41× faster** |
| **Text Long (`S = 614`, warm p50)** | 184.1 ms (`5.4 emb/s`) | **152.4 ms** (`6.6 emb/s`) | **152.2 ms** (`6.6 emb/s`) | **1.21× faster** |
| **Packed Batch Text (`16× S = 126`, `embedBatch`)** | 33.0 ms/emb (`30.3 emb/s`) | **28.3 ms/emb** (**35.4 emb/s**) | **28.3 ms/emb** (**35.4 emb/s**) | **1.17× faster** |
| **Image `256×256` (`S = 71`, total)** | 86.9 ms | **51.9 ms** (`17.7` vis + `33.6` bb) | **52.0 ms** (`17.8` vis + `33.6` bb) | **1.68× faster** |
| **Image `640×360` (`S = 227`, total)** | 183.7 ms | **121.2 ms** (`55.0` vis + `65.6` bb) | **118.9 ms** (`53.6` vis + `64.6` bb) | **1.52–1.54× faster** |
| **Image `1280×736` (`S = 927`, total)** | 898.6 ms | **524.1 ms** (`302.2` vis + `220.7` bb) | **524.3 ms** (`301.9` vis + `221.2` bb) | **1.71× faster** |
| **Audio `2.0s` (`S = 32`, total)** | 47.3 ms | **30.7 ms** (`11.2` aud + `18.7` bb) | **29.5 ms** (`10.8` aud + `18.0` bb) | **1.54–1.61× faster** |
| **Audio `5.2s` (`S = 72`, total)** | 64.0 ms | **47.9 ms** (`13.3` aud + `33.6` bb) | **46.8 ms** (`13.0` aud + `32.9` bb) | **1.34–1.37× faster** |
| **Audio `9.5s` (`S = 126`, total)** | 78.6 ms | **51.6 ms** (`14.8` aud + `35.5` bb) | **53.0 ms** (`15.2` aud + `36.3` bb) | **1.52× faster** |
| **Text-Only Scratch RAM (`S=512` / `1024` / `2048`)** | — | **18.4** / **35.6** / **65.5 MiB** | **18.4** / **35.6** / **65.5 MiB** | **`0 B`** vision/audio until used |

## Cross-Chip Apple Silicon Architecture (M1–M6+, macOS 26.2+)

`BidirLMMetal` compiles a single precompiled `.metallib` (`-std=metal4.0 -mmacosx-version-min=26.2`, verified offline via `metal-tt` across `applegpu_g13s` M1 through `applegpu_g18g` M6) and auto-profiles the active GPU at runtime via `MetalDeviceProfile`:

- **Memory Diet & Demand-Paged Towers for 8 GB+ Macs:** Single 256B-aligned aliased backbone scratch workspace (`MetalScratchArena`: `18.4 MiB` at `S=512` on 8 GB Macs) + lazy `MetalVisionEncoder` (`0 MiB` until first image, `97.2 MiB` peak at `1280×736`) + lazy `MetalAudioEncoder` (`0 MiB` until first audio, `107.4 MiB` peak at `9.5s`). Zero-copy `mmap` ensures text-only workloads page in **0 MiB** of vision or audio weights — total resident text footprint is **~1.42 GiB** (Standard `q8`) or **~1.17 GiB** (Compact `q4_compact`).
- **Packed Variable-Length Bidirectional FlashAttention-2:** Both `flash_attn2_bidir_backbone` (`D = 128`, GQA 2:1, only two `32×64` cooperative accumulators and 8 KB shared memory) and `flash_attn2_tower_windowed` (`D = 64`, 16 heads) dispatch per-segment `VarlenTileDesc` tiles, letting `embedBatch` pack heterogeneous text, image, audio, and mixed inputs into one GPU pass with zero padding waste and `0.999999` parity vs single-item execution.
- **Dynamic Vision + DeepStack & Full Audio Pipeline:** Supports arbitrary image dimensions via `VisionGeometry.smartResize` (GPU bit-exact Pillow 22-bit BICUBIC + dynamic bilinear pos-embed + 2D RoPE + DeepStack mergers tapped after ViT blocks 8 and 16, omitting the unreachable dead `deepstack_merger_list.2` from the upstream 24-block checkpoint). Audio runs pure-Swift `Accelerate`/`vDSP` Whisper 128-bin log-mel extraction (+ `AVAudioConverter` 16 kHz resampling) followed by 3× stride-2 `Conv2d` (NHWC im2col + MPP GEMM), per-chunk FP32 sinusoidal position embeddings, and 24 bidirectional Transformer layers.
- **M1–M4 & M5/M6+ NAX Dispatch:** Automatically selects `BM ∈ {16, 32, 64}` quantized MPP kernels on M1–M4 (capping SwiGLU at `BM ≤ 32` on static-register M1/M2), and activates native `half × int8_t` and `half × uint4b_format` `mpp::tensor_ops::matmul2d` (`BK = 32`, `BM ∈ {64, 128}`, `qmvMaxM = 8`) on M5/M6+ (`Apple10+`). Supports `--nax-mode auto|native|tiled` and `--profile <preset>` for deterministic A/B benchmarking.

## Choosing Between the Two Metal Weight Profiles

| Bundle | Recipe | File Size | Active Backbone | Heldout Mean Cosine vs BF16 | Cross-Modal Top-1 | Best For |
|---|---|---:|---:|---:|---:|---|
| **`BidirLM-Omni-2.5B-Metal`** | `affine_q8_g32` (`140× int8`, `0× uint4`) | `2.993 GiB` | **`1.395 GiB`** | **`0.999580`** (min `0.999160`) | **100%** | **Default for all Macs (8 GB+)** — near-lossless retrieval cosine similarity across text, image, audio, and mixed prompts |
| **`BidirLM-Omni-2.5B-Metal-Compact`** | `affine_q4_q8_down8_g32` (`92× int8`, `48× uint4`) | `2.747 GiB` | **`1.148 GiB`** | **`0.994158`** (min `0.991647`) | **100%** | Tight 8 GB memory budgets, bandwidth-bound Base/Pro chips, and M5/M6 native `uint4b_format` NAX |

## Verified Gate Summary (M4 Max, macOS 27.2.1, Swift 6.4)

| Gate | Scope | Metal Standard (`q8`) | Metal Compact (`q4_compact`) | Receipt |
|---|---|---|---|---|
| **M0 / Unit / XC** | Affine quant gate + 10 Swift host/kernel/occupancy/M1–M6 tests | **10/10 Swift PASS** (`dev mean = 0.999632`, exact 29/29 tokens, M1/M4/M5 cos `> 0.99995`) | **M0 PASS** (`dev mean = 0.993950`) | `receipts/gate_m0_*.json` |
| **M-G1 (Vision)** | 7 dynamic images (`100×100` to `1280×736`) + DeepStack taps 0 & 1 vs HF FP32 | Worst img **`0.999911`**, worst row **`0.996078`**, DS0 **`0.999999`**, DS1 **`0.999817`** | Shared identical FP16 vision tower | `receipts/gate_metal_vision_g1.json` |
| **M-G2 (Audio)** | 6 clips (`0.5s`–`9.5s`, 16 kHz + 44.1 kHz CoreAudio resampled) vs HF BF16 | Worst 16 kHz **`0.998466`**, 2s **`0.999932`**, 44.1 kHz **`0.999900`** | Shared identical FP16 audio tower | `receipts/gate_metal_audio_g2.json` |
| **M-G3 (`dev`)** | 18 text + prompted + multilingual + 549-tok + image + audio + mixed items | **18/18 PASS**, mean **`0.999575`**, min **`0.999257`** | **18/18 PASS**, mean **`0.993920`**, min **`0.989513`** | `receipts/gate_metal_*all.json` |
| **M-G3 (`heldout`)** | 11 untouched held-out items (incl. multi-image & tri-modal text+img+audio) | **11/11 PASS**, mean **`0.999580`**, min **`0.999160`** | **11/11 PASS**, mean **`0.994158`**, min **`0.991647`** | `receipts/gate_metal_*all.json` |
| **M-G4 (Batch/Det)** | Cross-modal retrieval + repeat bit-equality + packed varlen multimodal batch | **PASS** (`TI/TA 100%`, `repeat_bit_equal = true`, batch min cos **`0.999999`**) | **PASS** (`TI/TA 100%`, `repeat_bit_equal = true`, batch min cos **`0.999999`**) | `receipts/gate_metal_*all.json` |
| **M-G5 (Bench)** | End-to-end Swift 6.4 CLI latency & throughput across all 3 modalities | **`14.2 ms`** short text, **`35.4 emb/s`** batch, **`51.9 ms`** img, **`30.7 ms`** 2s audio | **`14.2 ms`** short text, **`35.4 emb/s`** batch, **`52.0 ms`** img, **`29.5 ms`** 2s audio | `receipts/bench_metal*.json` |

## Quick Usage (Swift 6.4, Pure Metal 4, macOS 26.2+)

```swift
import BidirLMMetal

// Auto-detects M1..M6 GPU tier & mmaps bidirlm_omni_2.5b_q8.bidirmetal (<16 ms!)
let embedder = try BidirLMMetalEmbedder(bundleDir: metalBundleDir)

// 1. Text embedding (~14.2 ms short, ~36.8 ms medium on M4 Max)
let textEmb = try embedder.embedText("An image with a red background.")

// 2. Reusable GPU-resident image & audio encodings (zero CPU readback!)
let img = try embedder.encodeImage(.init(url: photoURL))
let aud = try embedder.encodeAudio(.init(url: clipURL))
let imgEmb = try embedder.embedImage(encoded: img)
let audEmb = try embedder.embedAudio(encoded: aud)

// Direct cross-modal cosine similarity in the shared 2048-d space
let textImgSim = BidirLMMetalEmbedder.cosineSimilarity(textEmb.embedding, imgEmb.embedding)
let textAudSim = BidirLMMetalEmbedder.cosineSimilarity(textEmb.embedding, audEmb.embedding)

// 3. Interleaved tri-modal prompt + packed variable-length batching (~35.4 emb/s!)
let batch = try embedder.embedBatch([
    .text("Retrieve technical documentation.", prompt: "Match relevant engineering notes."),
    .encodedImage(img),
    .encodedAudio(aud),
    .init(parts: [.encodedImage(img), .encodedAudio(aud), .text("Scene with audio context.")]),
])
```

## Build, Test & Benchmark CLI

```bash
# Recompile Metal 4.0 + MPP shader library (macOS 26.2+) and verify M1..M6 offline translation
./swift/build_metallib.sh --verify-archs

# Run all Swift host parity, kernel, memory-budget & cross-chip tests
cd swift && swift test

# Build release CLI and run startup cross-modal probe or benchmark
swift build -c release
.build/release/bidirlm-cli probe --bundle ../exports/release/BidirLM-Omni-2.5B-Metal
.build/release/bidirlm-cli bench --bundle ../exports/release/BidirLM-Omni-2.5B-Metal

# Simulate 8 GB M1 Base or M5 Max native NAX profile
.build/release/bidirlm-cli probe \
  --bundle ../exports/release/BidirLM-Omni-2.5B-Metal-Compact \
  --profile m1-base

.build/release/bidirlm-cli probe \
  --bundle ../exports/release/BidirLM-Omni-2.5B-Metal-Compact \
  --profile m5-max --nax-mode native

# Embed any combination of text, image, and/or audio directly from CLI
.build/release/bidirlm-cli embed \
  --bundle ../exports/release/BidirLM-Omni-2.5B-Metal \
  --image ../work/fixtures/images/landscape_640x360.png \
  --audio ../work/fixtures/audio/short_0p5s.wav \
  --text "Geometric scene paired with an A-major chord." \
  --normalize
```

## Repository Layout

- `swift/Sources/BidirLMHost/` — Zero-dependency Swift host modules (`Qwen3Tokenizer`, `BidirLMChatTemplate`, `MRoPE`, `VisionGeometry` / `ImagePreprocess`, `WhisperMel` via `Accelerate` + `AVFoundation`).
- `swift/Sources/BidirLMMetal/` — Bare-metal Metal 4 + MPP inference engine (`MetalDeviceProfile`, `MetalWeightStore`, `MetalPipelineLibrary`, `MetalScratchArena`, `MetalVisionEncoder`, `MetalAudioEncoder`, `BidirLMMetalEmbedder`), precompiled `Resources/BidirLMShaders.metallib`, and MSL kernels (`Shaders/{QuantMatMul,FlashAttention,AudioConv,NormAndPreprocess}.metal`).
- `swift/Sources/BidirLMCLI/` — CLI supporting `probe`, `embed`, `gate`, and `bench` with `--profile` and `--nax-mode`.
- `scripts/pack_metal_weights.py` & `scripts/package_release.py` — Packs `bidirlm_omni_2.5b_{q8,q4_compact}.bidirmetal` (`BIDIRM01`) and assembles `exports/release/BidirLM-Omni-2.5B-{Metal,Metal-Compact}/` bundles with `SHA256SUMS`.
- `gates/` & `receipts/` — Authoritative PyTorch BF16/FP32 oracle (`record_oracle.py`), M0 affine quantization gate (`quant_affine_eval.py`), end-to-end Metal verification runner (`gate_metal_all.py`), and JSON verification receipts.

## License

Apache-2.0, matching upstream `BidirLM/BidirLM-Omni-2.5B-Embedding`.
