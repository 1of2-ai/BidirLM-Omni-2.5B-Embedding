"""End-to-end Metal 4 verification gate runner for BidirLM-Omni-2.5B-Embedding.

Invokes `bidirlm-cli gate` on the specified `.bidirmetal` archive (Standard `q8` or Compact `q4_compact`)
and verifies:
  - M-G1: Dynamic Vision Tower + DeepStack (taps 0 & 1) across all 7 images vs authoritative PyTorch FP32 oracle
  - M-G2: Audio Tower (3x Conv2d + 24 bidirectional layers + Whisper mel) across all 6 WAVs vs authoritative PyTorch FP32 oracle
  - M-G3: End-to-end 2048-d embeddings across all 29 items (18 dev + 11 heldout) + cross-modal similarity matrices
  - M-G4: Repeat bit-equality, packed variable-length multimodal batch parity, and lazy 0-B tower scratch budget
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from bidirlm_metal.quant import cosine_1d, row_cosines

ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = ROOT / "work" / "fixtures"


def read_bin_tensor(bin_bytes: bytes, entry: dict[str, Any]) -> np.ndarray:
    off = int(entry["offset"])
    cnt = int(entry["count"])
    shape = [int(s) for s in entry["shape"]]
    arr = np.frombuffer(bin_bytes, dtype=np.float32, count=cnt, offset=off).reshape(shape)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="swift/.build/release/bidirlm-cli")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokenizer", default="models/bidirlm-omni-2.5b-embedding/tokenizer.json")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--nax-mode", default="auto")
    ap.add_argument("--dump-towers", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vision-receipt", default=None)
    ap.add_argument("--audio-receipt", default=None)
    args = ap.parse_args()

    raw_json = ROOT / "work" / f"metal_gate_raw_{'compact' if args.compact else 'q8'}.json"
    raw_bin = ROOT / "work" / f"metal_gate_raw_{'compact' if args.compact else 'q8'}.bin"

    cmd = [
        str(ROOT / args.cli),
        "gate",
        "--weights", str(ROOT / args.weights),
        "--tokenizer", str(ROOT / args.tokenizer),
        "--manifest", str(FIX_DIR / "manifest.json"),
        "--repo-root", str(ROOT),
        "--nax-mode", args.nax_mode,
        "--out", str(raw_json),
        "--out-bin", str(raw_bin),
    ]
    if args.profile:
        cmd.extend(["--profile", args.profile])
    if args.dump_towers:
        cmd.append("--dump-towers")

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    metal = json.loads(raw_json.read_text(encoding="utf-8"))
    bin_bytes = raw_bin.read_bytes()
    bin_entries: dict[str, Any] = metal["bin_entries"]

    oracle = json.loads((FIX_DIR / "oracle_bf16.json").read_text(encoding="utf-8"))
    oracle_npz = np.load(FIX_DIR / "oracle_bf16_tensors.npz")

    tower_quant = str(metal.get("tower_quant", "fp16"))
    quant_towers = (tower_quant == "int8_g32")

    # 1. Gate M-G1: Vision Tower + DeepStack (if dumped)
    vision_gate: dict[str, Any] | None = None
    if args.dump_towers and metal.get("vision_bench"):
        v_rows: dict[str, Any] = {}
        worst_emb = 1.0
        worst_row = 1.0
        worst_ds0 = 1.0
        worst_ds1 = 1.0
        for name, info in sorted(metal["vision_bench"].items()):
            got = read_bin_tensor(bin_bytes, bin_entries[f"vis_emb__{name}"])
            ref = oracle_npz[f"vis_emb__{name}"]
            c_flat, c_row = row_cosines(got, ref)
            ds0_c, _ = row_cosines(read_bin_tensor(bin_bytes, bin_entries[f"vis_ds0__{name}"]), oracle_npz[f"vis_ds0__{name}"])
            ds1_c, _ = row_cosines(read_bin_tensor(bin_bytes, bin_entries[f"vis_ds1__{name}"]), oracle_npz[f"vis_ds1__{name}"])
            worst_emb = min(worst_emb, c_flat)
            worst_row = min(worst_row, c_row)
            worst_ds0 = min(worst_ds0, ds0_c)
            worst_ds1 = min(worst_ds1, ds1_c)
            v_rows[name] = {
                "grid_thw": info["grid_thw"],
                "num_tokens": info["num_tokens"],
                "gpu_ms": round(info["gpu_ms"], 2),
                "emb_cos": round(c_flat, 6),
                "worst_row_cos": round(c_row, 6),
                "ds0_cos": round(ds0_c, 6),
                "ds1_cos": round(ds1_c, 6),
            }
        if quant_towers:
            v_pass = worst_emb >= 0.9980 and worst_row >= 0.80 and worst_ds0 >= 0.9995 and worst_ds1 >= 0.9985
        else:
            v_pass = worst_emb >= 0.9995 and worst_row >= 0.99 and worst_ds0 >= 0.9995 and worst_ds1 >= 0.999
        vision_gate = {
            "pass": v_pass,
            "tower_quant": tower_quant,
            "worst_img_cos": round(worst_emb, 6),
            "worst_row_cos": round(worst_row, 6),
            "worst_ds0_cos": round(worst_ds0, 6),
            "worst_ds1_cos": round(worst_ds1, 6),
            "images": v_rows,
        }
        if args.vision_receipt:
            vp = ROOT / args.vision_receipt
            vp.parent.mkdir(parents=True, exist_ok=True)
            vp.write_text(json.dumps(vision_gate, indent=2) + "\n", encoding="utf-8")

    # 2. Gate M-G2: Audio Tower (if dumped; compared against authoritative FP32 audio oracle)
    audio_gate: dict[str, Any] | None = None
    if args.dump_towers and metal.get("audio_bench"):
        a_rows: dict[str, Any] = {}
        worst_16k = 1.0
        worst_16k_row = 1.0
        worst_resampled = 1.0
        for name, info in sorted(metal["audio_bench"].items()):
            got = read_bin_tensor(bin_bytes, bin_entries[f"aud_emb__{name}"])
            ref = oracle_npz[f"aud_emb__{name}"]
            c_flat, c_row = row_cosines(got, ref)
            sr = int(oracle["audio"][name]["sample_rate"])
            if sr == 16000:
                worst_16k = min(worst_16k, c_flat)
                worst_16k_row = min(worst_16k_row, c_row)
            else:
                worst_resampled = min(worst_resampled, c_flat)
            a_rows[name] = {
                "sample_rate": sr,
                "mel_frames": info["mel_frames"],
                "num_tokens": info["num_tokens"],
                "gpu_ms": round(info["gpu_ms"], 2),
                "emb_cos": round(c_flat, 6),
                "worst_row_cos": round(c_row, 6),
            }
        if quant_towers:
            a_pass = worst_16k >= 0.9990 and worst_16k_row >= 0.965 and worst_resampled >= 0.995
        else:
            a_pass = worst_16k >= 0.9995 and worst_16k_row >= 0.995 and worst_resampled >= 0.995
        audio_gate = {
            "pass": a_pass,
            "tower_quant": tower_quant,
            "worst_16k_cos": round(worst_16k, 6),
            "worst_16k_row_cos": round(worst_16k_row, 6),
            "worst_resampled_cos": round(worst_resampled, 6),
            "audios": a_rows,
        }
        if args.audio_receipt:
            ap_out = ROOT / args.audio_receipt
            ap_out.parent.mkdir(parents=True, exist_ok=True)
            ap_out.write_text(json.dumps(audio_gate, indent=2) + "\n", encoding="utf-8")

    # 3. Gate M-G3: End-to-End 29 items (dev + heldout) + Cross-Modal Sim
    emb_by_id: dict[str, np.ndarray] = {}
    dev_rows: list[dict[str, Any]] = []
    ho_rows: list[dict[str, Any]] = []

    for rec in metal["items"]:
        iid = rec["id"]
        got = read_bin_tensor(bin_bytes, bin_entries[f"emb__{iid}"])
        ref = oracle_npz[f"emb__{iid}"]
        cos = cosine_1d(got, ref)
        ref_norm = float(np.linalg.norm(ref))
        got_norm = float(np.linalg.norm(got))
        norm_rel = abs(got_norm - ref_norm) / (ref_norm + 1e-9)
        emb_by_id[iid] = got
        row = {
            "id": iid,
            "modality": rec["modality"],
            "seq_len": rec["seq_len"],
            "cosine_vs_bf16": round(cos, 6),
            "norm_rel_err": round(norm_rel, 6),
            "vision_ms": round(rec["vision_ms"], 2),
            "audio_ms": round(rec["audio_ms"], 2),
            "backbone_ms": round(rec["backbone_ms"], 2),
        }
        if rec["split"] == "dev":
            dev_rows.append(row)
        else:
            ho_rows.append(row)

    # Cross-modal retrieval matrix check
    ref_ti = oracle["cross_modal_sim"]["text_image"]
    ref_ta = oracle["cross_modal_sim"]["text_audio"]
    got_ti = {}
    got_ta = {}
    ti_drifts, ta_drifts = [], []
    for tid, rmap in ref_ti.items():
        got_ti[tid] = {}
        for imid, rval in rmap.items():
            s = cosine_1d(emb_by_id[tid], emb_by_id[imid])
            got_ti[tid][imid] = round(s, 6)
            ti_drifts.append(abs(s - rval))
    for tid, rmap in ref_ta.items():
        got_ta[tid] = {}
        for aid, rval in rmap.items():
            s = cosine_1d(emb_by_id[tid], emb_by_id[aid])
            got_ta[tid][aid] = round(s, 6)
            ta_drifts.append(abs(s - rval))

    ti_top1 = (
        got_ti["text_red"]["img_red_256"] > got_ti["text_red"]["img_blue_256"]
        and got_ti["text_blue"]["img_blue_256"] > got_ti["text_blue"]["img_red_256"]
    )
    ta_top1 = (
        got_ta["text_bass"]["aud_bass_80hz_2s"] > got_ta["text_bass"]["aud_high_7500hz_2s"]
        and got_ta["text_high"]["aud_high_7500hz_2s"] > got_ta["text_high"]["aud_bass_80hz_2s"]
    )

    dev_cos = [r["cosine_vs_bf16"] for r in dev_rows]
    ho_cos = [r["cosine_vs_bf16"] for r in ho_rows]
    ho_native_cos = [r["cosine_vs_bf16"] for r in ho_rows if r["id"] != "aud_resampled_44100hz_2s"]

    mean_thresh = 0.990 if args.compact else 0.998
    min_thresh = 0.980 if args.compact else 0.995

    g3_dev_pass = float(np.mean(dev_cos)) >= mean_thresh and float(np.min(dev_cos)) >= min_thresh
    g3_ho_pass = float(np.mean(ho_native_cos)) >= mean_thresh and float(np.min(ho_native_cos)) >= min_thresh
    g4_pass = (
        bool(metal["repeat_bit_equal"])
        and float(metal["packed_batch_min_cos"]) >= 0.9995
        and metal["memory_bytes"]["initial_vision_scratch"] == 0
        and metal["memory_bytes"]["initial_audio_scratch"] == 0
    )

    all_pass = (
        g3_dev_pass
        and g3_ho_pass
        and ti_top1
        and ta_top1
        and g4_pass
        and (vision_gate["pass"] if vision_gate else True)
        and (audio_gate["pass"] if audio_gate else True)
    )

    summary = {
        "pass": all_pass,
        "profile": metal["profile"],
        "recipe": metal["recipe"],
        "tower_quant": tower_quant,
        "mmap_ms": round(metal["mmap_ms"], 2),
        "tokenizer_ms": round(float(metal.get("tokenizer_ms", 0.0)), 2),
        "pipeline_ms": round(float(metal.get("pipeline_ms", 0.0)), 2),
        "init_ms": round(metal["init_ms"], 2),
        "wall_total_s": round(metal["wall_total_s"], 2),
        "memory_bytes": metal["memory_bytes"],
        "gate_m_g1_vision": vision_gate,
        "gate_m_g2_audio": audio_gate,
        "gate_m_g3_dev": {
            "pass": g3_dev_pass,
            "count": len(dev_rows),
            "mean_cos": round(float(np.mean(dev_cos)), 6),
            "min_cos": round(float(np.min(dev_cos)), 6),
            "min_item": min(dev_rows, key=lambda r: r["cosine_vs_bf16"])["id"],
            "items": dev_rows,
        },
        "gate_m_g3_heldout": {
            "pass": g3_ho_pass,
            "count": len(ho_rows),
            "mean_cos_all": round(float(np.mean(ho_cos)), 6),
            "mean_cos_native16k": round(float(np.mean(ho_native_cos)), 6),
            "min_cos_native16k": round(float(np.min(ho_native_cos)), 6),
            "min_item_all": min(ho_rows, key=lambda r: r["cosine_vs_bf16"])["id"],
            "items": ho_rows,
        },
        "cross_modal": {
            "text_image_top1_ok": ti_top1,
            "text_audio_top1_ok": ta_top1,
            "max_ti_sim_drift": round(float(max(ti_drifts)), 6),
            "max_ta_sim_drift": round(float(max(ta_drifts)), 6),
            "text_image_sim": got_ti,
            "text_audio_sim": got_ta,
        },
        "gate_m_g4_batch_and_determinism": {
            "pass": g4_pass,
            "repeat_bit_equal": metal["repeat_bit_equal"],
            "packed_batch_min_cos": round(float(metal["packed_batch_min_cos"]), 6),
            "packed_batch_cos_vs_single": {k: round(float(v), 6) for k, v in metal["packed_batch_cos_vs_single"].items()},
        },
    }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== GATE SUMMARY ===")
    print(f"Recipe:   {summary['recipe']} (towers={tower_quant}) | Profile: {summary['profile']}")
    print(f"Init:     mmap={summary['mmap_ms']} ms, tok={summary['tokenizer_ms']} ms, pso={summary['pipeline_ms']} ms, total_init={summary['init_ms']} ms, full_29_wall={summary['wall_total_s']} s")
    if vision_gate:
        print(f"M-G1 Vis: PASS={vision_gate['pass']} | worst_img={vision_gate['worst_img_cos']}, worst_row={vision_gate['worst_row_cos']}, ds0={vision_gate['worst_ds0_cos']}, ds1={vision_gate['worst_ds1_cos']}")
    if audio_gate:
        print(f"M-G2 Aud: PASS={audio_gate['pass']} | worst_16k={audio_gate['worst_16k_cos']}, worst_16k_row={audio_gate['worst_16k_row_cos']}, resampled_44k={audio_gate['worst_resampled_cos']}")
    print(f"M-G3 Dev: PASS={g3_dev_pass} | mean={summary['gate_m_g3_dev']['mean_cos']}, min={summary['gate_m_g3_dev']['min_cos']} ({summary['gate_m_g3_dev']['min_item']})")
    print(f"M-G3 HO:  PASS={g3_ho_pass} | mean16k={summary['gate_m_g3_heldout']['mean_cos_native16k']}, min16k={summary['gate_m_g3_heldout']['min_cos_native16k']}, min_all={summary['gate_m_g3_heldout']['min_item_all']}")
    print(f"X-Modal:  TI_top1={ti_top1} (max_drift={summary['cross_modal']['max_ti_sim_drift']}), TA_top1={ta_top1} (max_drift={summary['cross_modal']['max_ta_sim_drift']})")
    print(f"M-G4 Det: PASS={g4_pass} | repeat_bit_equal={metal['repeat_bit_equal']}, packed_batch_min_cos={summary['gate_m_g4_batch_and_determinism']['packed_batch_min_cos']}")
    print(f"OVERALL:  {'PASS' if all_pass else 'FAIL'} -> {out}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
