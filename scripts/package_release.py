"""Assemble final macOS shipping bundles under `exports/release/`:
  1. `BidirLM-Omni-2.5B-Metal/`         — Primary Standard Metal 4 / MPP bundle (macOS 26.2+)
  2. `BidirLM-Omni-2.5B-Metal-Compact/` — Compact Metal 4 / MPP bundle (macOS 26.2+)

Reads the packed `.bidirmetal` manifest dynamically so `NOTICE` and `bundle_manifest.json`
always accurately reflect the exact backbone recipe, tower quantization, and byte sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from bidirlm_metal.quant import (
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    read_bidirmetal_manifest,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]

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
    "video_preprocessor_config.json",
    "processor_config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
)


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


def summarize_weights(weights_path: Path) -> tuple[str, str, str, dict[str, float]]:
    meta = read_bidirmetal_manifest(weights_path)
    recipe = str(meta["recipe"])
    tower_quant = str(meta.get("tower_quant", "fp16"))
    tensors = meta["tensors"]

    bb_q8 = bb_q4 = 0
    bb_bytes = emb_bytes = vis_bytes = aud_bytes = 0
    for name, e in tensors.items():
        total_t = int(e["bytes"]) + int(e.get("scales_bytes", 0))
        if name.startswith("L") or name == "F.norm":
            bb_bytes += total_t
            if e["dtype"] == "int8_g32":
                bb_q8 += 1
            elif e["dtype"] == "uint4_g32":
                bb_q4 += 1
        elif name.startswith("E."):
            emb_bytes += total_t
        elif name.startswith("V."):
            vis_bytes += total_t
        elif name.startswith("A."):
            aud_bytes += total_t

    gib = 1024**3
    sizes_gib = {
        "total_gib": round(weights_path.stat().st_size / gib, 3),
        "active_backbone_gib": round(bb_bytes / gib, 3),
        "embed_gib": round(emb_bytes / gib, 3),
        "vision_gib": round(vis_bytes / gib, 3),
        "audio_gib": round(aud_bytes / gib, 3),
    }
    tower_label = (
        "int8_g32 vision & audio linear towers (FP16 conv stems)"
        if tower_quant == "int8_g32"
        else "FP16 vision & audio towers"
    )
    desc = (
        f"{recipe} ({bb_q8}x int8_g32, {bb_q4}x uint4_g32 backbone linears, per-row int8 embeddings, "
        f"{tower_label}; {sizes_gib['active_backbone_gib']:.3f} GiB active backbone, "
        f"{sizes_gib['total_gib']:.3f} GiB total)"
    )
    return recipe, tower_quant, desc, sizes_gib


def package_bundle(model_dir: Path, compact: bool, out_dir: Path | None = None) -> Path:
    base = out_dir or (ROOT / "exports/release")
    if compact:
        weights_src = ROOT / "exports/metal/bidirlm_omni_2.5b_q4_compact.bidirmetal"
        rel = base / "BidirLM-Omni-2.5B-Metal-Compact"
        bundle_name = "BidirLM-Omni-2.5B-Metal-Compact"
        receipt_files = (
            "receipts/gate_m0_q4_compact.json",
            "receipts/gate_metal_vision_g1.json",
            "receipts/gate_metal_audio_g2.json",
            "receipts/gate_metal_video.json",
            "receipts/gate_metal_compact_all.json",
            "receipts/bench_metal_compact.json",
        )
    else:
        weights_src = ROOT / "exports/metal/bidirlm_omni_2.5b_q8.bidirmetal"
        rel = base / "BidirLM-Omni-2.5B-Metal"
        bundle_name = "BidirLM-Omni-2.5B-Metal"
        receipt_files = (
            "receipts/gate_m0_q8.json",
            "receipts/gate_metal_vision_g1.json",
            "receipts/gate_metal_audio_g2.json",
            "receipts/gate_metal_video.json",
            "receipts/gate_metal_all.json",
            "receipts/bench_metal.json",
        )

    if not weights_src.exists():
        raise FileNotFoundError(f"Missing weights file: {weights_src}")

    recipe, tower_quant, quant_desc, sizes_gib = summarize_weights(weights_src)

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
        f"{bundle_name} (Metal 4 / MPP, {recipe}, towers={tower_quant})\n"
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
        "tower_quant": tower_quant,
        "weights_file": weights_src.name,
        "weights_bytes": weights_src.stat().st_size,
        "sizes_gib": sizes_gib,
        "quantization_summary": quant_desc,
    }
    (rel / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    n_files = write_sha256sums(rel)
    print(f"Assembled {rel} ({sizes_gib['total_gib']:.3f} GiB weights, towers={tower_quant}, {n_files} hashed files)")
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
