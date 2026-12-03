"""Assemble final macOS shipping bundles under `exports/release/`:
  1. `BidirLM-Omni-2.5B-Metal/`         — Primary Standard Metal 4 / MPP bundle (macOS 26.2+,
     `affine_q8_g32`, ~1.40 GiB active text backbone, ~2.99 GiB single-file zero-copy `mmap`
     `.bidirmetal` + verbatim tokenizer & configs + verification receipts + SHA256SUMS).
  2. `BidirLM-Omni-2.5B-Metal-Compact/` — Compact Metal 4 / MPP bundle (macOS 26.2+,
     `affine_q4_q8_down8_g32`, ~1.15 GiB active text backbone, ~2.75 GiB `.bidirmetal`
     + verbatim tokenizer & configs + verification receipts + SHA256SUMS).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_REPO = "BidirLM/BidirLM-Omni-2.5B-Embedding"
UPSTREAM_REVISION = "447a6e31be61b84443144afda21374339ce408e6"

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)

CONFIG_FILES = (
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_sha256sums(bundle_dir: Path) -> int:
    entries: list[tuple[str, str]] = []
    for f in sorted(bundle_dir.rglob("*")):
        if f.is_file() and f.name != "SHA256SUMS":
            rel = f.relative_to(bundle_dir).as_posix()
            entries.append((rel, sha256_file(f)))
    entries.sort(key=lambda x: x[0])
    (bundle_dir / "SHA256SUMS").write_text(
        "\n".join(f"{digest}  {rel}" for rel, digest in entries) + "\n",
        encoding="utf-8",
    )
    return len(entries)


def package_bundle(model_dir: Path, compact: bool, out_dir: Path | None = None) -> Path:
    base = out_dir or (ROOT / "exports/release")
    if compact:
        weights_src = ROOT / "exports/metal/bidirlm_omni_2.5b_q4_compact.bidirmetal"
        rel = base / "BidirLM-Omni-2.5B-Metal-Compact"
        bundle_name = "BidirLM-Omni-2.5B-Metal-Compact"
        recipe = "affine_q4_q8_down8_g32"
        receipt_files = (
            "receipts/gate_m0_q4_compact.json",
            "receipts/gate_metal_vision_g1.json",
            "receipts/gate_metal_audio_g2.json",
            "receipts/gate_metal_compact_all.json",
            "receipts/bench_metal_compact.json",
        )
        quant_desc = (
            "affine_q4_q8_down8_g32 (92x int8_g32 boundary layers 0/1/26/27 + all attn + all mlp.down, "
            "48x uint4_g32 interior mlp.gate/up, per-row int8 embeddings, FP16 vision & audio towers; "
            "~1.15 GiB active text backbone)"
        )
    else:
        weights_src = ROOT / "exports/metal/bidirlm_omni_2.5b_q8.bidirmetal"
        rel = base / "BidirLM-Omni-2.5B-Metal"
        bundle_name = "BidirLM-Omni-2.5B-Metal"
        recipe = "affine_q8_g32"
        receipt_files = (
            "receipts/gate_m0_q8.json",
            "receipts/gate_metal_vision_g1.json",
            "receipts/gate_metal_audio_g2.json",
            "receipts/gate_metal_all.json",
            "receipts/bench_metal.json",
        )
        quant_desc = (
            "affine_q8_g32 (140x int8_g32 across all 28 backbone layers, per-row int8 embeddings, "
            "FP16 vision & audio towers; ~1.40 GiB active text backbone, near-lossless cosine parity)"
        )

    if not weights_src.exists():
        raise FileNotFoundError(f"Missing weights file: {weights_src}")

    if rel.exists():
        shutil.rmtree(rel)
    rel.mkdir(parents=True, exist_ok=True)

    # 1. Hardlink/copy single-file zero-copy .bidirmetal weights
    link_or_copy(weights_src, rel / weights_src.name)

    # 2. Verbatim tokenizer & upstream configs
    tok_dir = rel / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for fn in TOKENIZER_FILES:
        src = model_dir / fn
        if src.exists():
            shutil.copy2(src, tok_dir / fn)
    for fn in CONFIG_FILES:
        src = model_dir / fn
        if src.exists():
            shutil.copy2(src, rel / fn)
    if (model_dir / "1_Pooling" / "config.json").exists():
        (rel / "1_Pooling").mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_dir / "1_Pooling" / "config.json", rel / "1_Pooling" / "config.json")

    # 3. Receipts
    rec_dir = rel / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    for rf in receipt_files:
        p = ROOT / rf
        if p.exists():
            shutil.copy2(p, rec_dir / p.name)

    # 4. LICENSE, NOTICE & bundle_manifest.json
    if (ROOT / "LICENSE").exists():
        shutil.copy2(ROOT / "LICENSE", rel / "LICENSE")
    notice = (
        f"{bundle_name} (Metal 4 / MPP, {recipe})\n"
        f"Licensed under the Apache License, Version 2.0.\n\n"
        f"Converted from {UPSTREAM_REPO} (revision {UPSTREAM_REVISION}, Apache-2.0).\n"
        f"Weights in {weights_src.name} are packed into a 16 KB page-aligned zero-copy BIDIRM01 archive\n"
        f"for the native Swift 6.4 + Metal 4 / MPP engine (`BidirLMMetal`).\n"
        f"Quantization: {quant_desc}.\n"
        f"Dead upstream tensor `visual.deepstack_merger_list.2` (index 24 unreachable in 24-block ViT) is omitted.\n"
        f"Not an official BidirLM, Qwen, or Apple release.\n"
    )
    (rel / "NOTICE").write_text(notice, encoding="utf-8")

    manifest = {
        "bundle_name": bundle_name,
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REVISION,
        "license": "Apache-2.0",
        "min_os": "macOS 26.2",
        "backend": "BidirLMMetal (Swift 6.4 + Metal 4.0 / MPP)",
        "recipe": recipe,
        "weights_file": weights_src.name,
        "weights_bytes": weights_src.stat().st_size,
        "quantization_summary": quant_desc,
    }
    (rel / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    n_files = write_sha256sums(rel)
    print(f"Assembled {rel} ({weights_src.stat().st_size / (1024**3):.3f} GiB weights, {n_files} hashed files)")
    return rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/bidirlm-omni-2.5b-embedding")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    out_dir = Path(args.out_dir) if args.out_dir else None
    package_bundle(model_dir, compact=False, out_dir=out_dir)
    package_bundle(model_dir, compact=True, out_dir=out_dir)


if __name__ == "__main__":
    main()
