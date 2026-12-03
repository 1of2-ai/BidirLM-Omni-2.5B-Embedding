"""Generate deterministic multimodal test fixtures (text, images, WAV audio, mixed conversations)
for BidirLM-Omni-2.5B-Embedding oracle recording and Metal 4 verification gates.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = ROOT / "work" / "fixtures"
IMG_DIR = FIX_DIR / "images"
AUD_DIR = FIX_DIR / "audio"


def save_wav_pcm16(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def make_images() -> dict[str, str]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    def save(name: str, arr: np.ndarray) -> None:
        p = IMG_DIR / f"{name}.png"
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(p)
        paths[name] = str(p.relative_to(ROOT))

    # 1-2: Upstream README solid color benchmarks
    save("red_256", np.full((256, 256, 3), (220, 30, 30), dtype=np.uint8))
    save("blue_256", np.full((256, 256, 3), (30, 30, 220), dtype=np.uint8))

    # 3: 16:9 landscape synthetic scene (640x360 -> smart_resize 640x352)
    w, h = 640, 360
    img = Image.new("RGB", (w, h), (22, 34, 54))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        c = int(20 + 180 * (y / h))
        draw.line([(0, y), (w, y)], fill=(c // 3, c // 2, min(255, c + 40)))
    draw.rectangle([40, 50, 280, 220], fill=(235, 180, 45), outline=(255, 255, 255), width=4)
    draw.ellipse([360, 80, 580, 300], fill=(210, 55, 65), outline=(245, 245, 245), width=3)
    draw.polygon([(120, 330), (240, 240), (360, 330)], fill=(45, 190, 110))
    save("landscape_640x360", np.asarray(img))

    # 4: 9:16 portrait synthetic card UI (360x640 -> smart_resize 352x640)
    w, h = 360, 640
    img = Image.new("RGB", (w, h), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 96], fill=(24, 98, 220))
    for i in range(4):
        top = 120 + i * 120
        draw.rounded_rectangle([24, top, w - 24, top + 96], radius=14, fill=(255, 255, 255), outline=(205, 212, 224), width=2)
        draw.ellipse([42, top + 20, 98, top + 76], fill=(40 + 50 * i, 180 - 30 * i, 210 - 20 * i))
        draw.rectangle([118, top + 28, w - 54, top + 44], fill=(45, 55, 72))
        draw.rectangle([118, top + 56, w - 110, top + 68], fill=(140, 152, 168))
    save("portrait_360x640", np.asarray(img))

    # 5: 448x448 checkerboard + diagonal stripes
    yy, xx = np.mgrid[0:448, 0:448]
    chk = (((xx // 32) + (yy // 32)) % 2).astype(np.float32)
    r = np.clip(40 + 180 * chk + 30 * np.sin(xx * 0.05), 0, 255)
    g = np.clip(200 - 140 * chk + 25 * np.cos(yy * 0.04), 0, 255)
    b = np.clip(90 + 110 * ((xx + yy) / 896.0), 0, 255)
    save("square_448", np.stack([r, g, b], axis=-1))

    # 6: 1280x736 high-res dense pattern (920 vision tokens)
    yy, xx = np.mgrid[0:736, 0:1280]
    r = np.clip(127.5 + 110.0 * np.sin(xx * 0.025) * np.cos(yy * 0.02), 0, 255)
    g = np.clip(127.5 + 110.0 * np.cos((xx + yy) * 0.015), 0, 255)
    b = np.clip(60.0 + 180.0 * (xx / 1280.0), 0, 255)
    save("highres_1280x736", np.stack([r, g, b], axis=-1))

    # 7: Small 100x100 (tests smart_resize upscaling to 256x256)
    yy, xx = np.mgrid[0:100, 0:100]
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(xx * 2.5, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(yy * 2.5, 0, 255).astype(np.uint8)
    arr[:, :, 2] = 160
    save("small_100x100", arr)

    return paths


def make_audios() -> dict[str, dict[str, Any]]:
    AUD_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict[str, Any]] = {}

    def save(name: str, samples: np.ndarray, sr: int) -> None:
        p = AUD_DIR / f"{name}.wav"
        save_wav_pcm16(p, samples, sr)
        meta[name] = {
            "path": str(p.relative_to(ROOT)),
            "sample_rate": sr,
            "num_samples": int(len(samples)),
            "duration_s": round(len(samples) / sr, 3),
        }

    # 1-2: Upstream README bass & high-pitched 2s sine waves at 16 kHz
    sr = 16000
    t2 = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    save("bass_80hz_2s", 0.9 * np.sin(2.0 * np.pi * 80.0 * t2), sr)
    save("high_7500hz_2s", 0.9 * np.sin(2.0 * np.pi * 7500.0 * t2), sr)

    # 3: Short 0.5s harmonic chord (50 mel frames, <1 conv chunk)
    t05 = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    chord = (
        0.4 * np.sin(2.0 * np.pi * 440.0 * t05)
        + 0.3 * np.sin(2.0 * np.pi * 554.37 * t05)
        + 0.25 * np.sin(2.0 * np.pi * 659.25 * t05)
    )
    save("short_0p5s", chord, sr)

    # 4: Multi-window 5.2s chirp + rhythmic envelope (crosses both 2.0s conv chunk & 4.0s attn window!)
    n52 = int(sr * 5.2)
    t52 = np.linspace(0.0, 5.2, n52, endpoint=False, dtype=np.float32)
    freq = 180.0 + 320.0 * t52
    phase = 2.0 * np.pi * (180.0 * t52 + 160.0 * t52 * t52)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t52)
    save("multiwindow_5p2s", 0.8 * env * np.sin(phase), sr)

    # 5: Long 9.5s multi-tone (5 conv chunks, 3 attention windows)
    n95 = int(sr * 9.5)
    t95 = np.linspace(0.0, 9.5, n95, endpoint=False, dtype=np.float32)
    sig95 = (
        0.45 * np.sin(2.0 * np.pi * 261.63 * t95) * (t95 < 3.5)
        + 0.45 * np.sin(2.0 * np.pi * 523.25 * t95) * ((t95 >= 3.0) & (t95 < 6.5))
        + 0.45 * np.sin(2.0 * np.pi * 1046.5 * t95) * (t95 >= 6.0)
    )
    save("long_9p5s", sig95.astype(np.float32), sr)

    # 6: 44.1 kHz non-native sample rate (tests host resampling vs librosa)
    sr44 = 44100
    t44 = np.linspace(0.0, 2.0, sr44 * 2, endpoint=False, dtype=np.float32)
    sig44 = 0.5 * np.sin(2.0 * np.pi * 220.0 * t44) + 0.35 * np.sin(2.0 * np.pi * 660.0 * t44)
    save("resampled_44100hz_2s", sig44, sr44)

    return meta


def main() -> None:
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    images = make_images()
    audios = make_audios()

    long_para = (
        "Apple Silicon unified memory lets CPU host preprocessing and Metal 4 GPU compute "
        "share zero-copy memory-mapped model weights without staging copies across PCIe. "
        "For bidirectional omnimodal embedding models, packed variable-length attention eliminates "
        "padding overhead across heterogeneous document, image, and audio batches while preserving "
        "exact cosine similarity against the BF16 PyTorch reference. "
    ) * 8

    items: list[dict[str, Any]] = [
        # --- Text items (dev + heldout) ---
        {"id": "text_red", "split": "dev", "modality": "text", "text": "An image with a red background."},
        {"id": "text_blue", "split": "dev", "modality": "text", "text": "An image with a blue background."},
        {"id": "text_bass", "split": "dev", "modality": "text", "text": "A deep bass sound."},
        {"id": "text_high", "split": "dev", "modality": "text", "text": "A high-pitched sound."},
        {
            "id": "text_prompted",
            "split": "dev",
            "modality": "text",
            "text": "How does MetalPerformancePrimitives accelerate matrix multiplication?",
            "prompt": "Retrieve technical documentation that answers the query.",
        },
        {
            "id": "text_short_edge",
            "split": "dev",
            "modality": "text",
            "text": "OK",
        },
        {
            "id": "text_multilingual",
            "split": "dev",
            "modality": "text",
            "text": "L'intelligence artificielle multimodale — マルチモーダル埋め込み — التضمين متعدد الوسائط.",
        },
        {
            "id": "text_long_500",
            "split": "dev",
            "modality": "text",
            "text": long_para.strip(),
        },
        # Heldout text items
        {
            "id": "text_ho_ui",
            "split": "heldout",
            "modality": "text",
            "text": "A mobile application interface with blue header bar and white rounded cards.",
        },
        {
            "id": "text_ho_geometry",
            "split": "heldout",
            "modality": "text",
            "text": "Colorful geometric shapes with a yellow rectangle, red circle, and green triangle.",
        },
        {
            "id": "text_ho_chord",
            "split": "heldout",
            "modality": "text",
            "text": "A short bright musical chord played in A major.",
        },
        {
            "id": "text_ho_chirp",
            "split": "heldout",
            "modality": "text",
            "text": "A rising frequency sweep siren sound with pulsing volume.",
        },
        # --- Image items ---
        {"id": "img_red_256", "split": "dev", "modality": "image", "image": "red_256"},
        {"id": "img_blue_256", "split": "dev", "modality": "image", "image": "blue_256"},
        {"id": "img_landscape_640x360", "split": "dev", "modality": "image", "image": "landscape_640x360"},
        {"id": "img_portrait_360x640", "split": "heldout", "modality": "image", "image": "portrait_360x640"},
        {"id": "img_square_448", "split": "heldout", "modality": "image", "image": "square_448"},
        {"id": "img_highres_1280x736", "split": "dev", "modality": "image", "image": "highres_1280x736"},
        {"id": "img_small_100x100", "split": "heldout", "modality": "image", "image": "small_100x100"},
        # --- Audio items ---
        {"id": "aud_bass_80hz_2s", "split": "dev", "modality": "audio", "audio": "bass_80hz_2s"},
        {"id": "aud_high_7500hz_2s", "split": "dev", "modality": "audio", "audio": "high_7500hz_2s"},
        {"id": "aud_short_0p5s", "split": "dev", "modality": "audio", "audio": "short_0p5s"},
        {"id": "aud_multiwindow_5p2s", "split": "dev", "modality": "audio", "audio": "multiwindow_5p2s"},
        {"id": "aud_long_9p5s", "split": "heldout", "modality": "audio", "audio": "long_9p5s"},
        {"id": "aud_resampled_44100hz_2s", "split": "heldout", "modality": "audio", "audio": "resampled_44100hz_2s"},
        # --- Mixed / Multimodal items ---
        {
            "id": "mix_img_text",
            "split": "dev",
            "modality": "mixed",
            "parts": [
                {"type": "image", "image": "red_256"},
                {"type": "text", "text": "A bright red square canvas."},
            ],
        },
        {
            "id": "mix_aud_text",
            "split": "dev",
            "modality": "mixed",
            "parts": [
                {"type": "audio", "audio": "bass_80hz_2s"},
                {"type": "text", "text": "Low frequency subwoofer bass tone."},
            ],
        },
        {
            "id": "mix_multi_img_text",
            "split": "heldout",
            "modality": "mixed",
            "parts": [
                {"type": "image", "image": "red_256"},
                {"type": "image", "image": "blue_256"},
                {"type": "text", "text": "Compare the red and blue panels."},
            ],
        },
        {
            "id": "mix_trimodal",
            "split": "heldout",
            "modality": "mixed",
            "parts": [
                {"type": "image", "image": "landscape_640x360"},
                {"type": "audio", "audio": "short_0p5s"},
                {"type": "text", "text": "Geometric scene paired with an A-major chord."},
            ],
        },
    ]

    manifest = {
        "version": 1,
        "images": images,
        "audios": audios,
        "items": items,
    }
    out = FIX_DIR / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(images)} images, {len(audios)} audios, {len(items)} items)")


if __name__ == "__main__":
    main()
