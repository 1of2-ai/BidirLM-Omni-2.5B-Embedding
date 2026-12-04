"""PyTorch BF16 / FP32-tower video oracle & Metal 4 verification gate for BidirLM-Omni-2.5B-Embedding.

Validates:
  - Multi-frame temporal pairing (`temporal_patch_size = 2`) with distinct consecutive frames
  - Odd frame count padding (5 frames -> 3 temporal slices, last frame duplicated)
  - Non-multiple-of-32 `VideoGeometry.smartResize` + GPU Pillow bicubic
  - `<%.1f seconds>` timestamp formatting + M-RoPE per-slice positions + DeepStack taps 0 & 1
  - Interleaved `[image, video, text]` joint visual + DeepStack + prompt formatting
  - Cross-modal Text <-> Video retrieval parity and Standard (`q8`) + Compact (`q4_compact`) accuracy
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor
from transformers.video_utils import VideoMetadata

from bidirlm_metal.quant import cosine_1d, row_cosines

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "bidirlm-omni-2.5b-embedding"
VID_FIX_DIR = ROOT / "work" / "fixtures" / "video"


def read_bin_tensor(bin_bytes: bytes, entry: dict[str, Any]) -> np.ndarray:
    off = int(entry["offset"])
    cnt = int(entry["count"])
    shape = [int(s) for s in entry["shape"]]
    return np.frombuffer(bin_bytes, dtype=np.float32, count=cnt, offset=off).reshape(shape)


def generate_video_fixtures() -> dict[str, Any]:
    VID_FIX_DIR.mkdir(parents=True, exist_ok=True)

    # Anchor image (checkerboard orange)
    anchor_path = VID_FIX_DIR / "img_anchor_256.png"
    anchor = Image.new("RGB", (256, 256), (220, 140, 30))
    d = ImageDraw.Draw(anchor)
    d.rectangle([64, 64, 192, 192], fill=(240, 240, 240))
    anchor.save(anchor_path)

    videos_spec = [
        ("vid_4f_red_sweep", 4, 320, 240, 2.0, (210, 35, 35), (245, 235, 60)),
        ("vid_5f_odd_blue", 5, 256, 256, 2.0, (30, 50, 215), (240, 240, 240)),
        ("vid_6f_wide_green", 6, 480, 270, 2.0, (35, 175, 55), (25, 25, 25)),
    ]

    videos_map: dict[str, Any] = {}
    for name, n_frames, w, h, fps, bg, fg in videos_spec:
        rels: list[str] = []
        for fi in range(n_frames):
            img = Image.new("RGB", (w, h), bg)
            draw = ImageDraw.Draw(img)
            box = min(w, h) // 4
            cx = int((w - box) * (fi / max(1, n_frames - 1)))
            cy = int((h - box) * (0.25 + 0.5 * (fi / max(1, n_frames - 1))))
            draw.rectangle([cx, cy, cx + box, cy + box], fill=fg)
            # Subtle per-frame luminance ramp so consecutive frames in a pair always differ everywhere
            arr = np.asarray(img, dtype=np.int16)
            arr = np.clip(arr + (fi * 7 - 10), 0, 255).astype(np.uint8)
            fp = VID_FIX_DIR / f"{name}_f{fi:02d}.png"
            Image.fromarray(arr, mode="RGB").save(fp)
            rels.append(str(fp.relative_to(ROOT)))
        videos_map[name] = {"frames": rels, "fps": fps}

    manifest = {
        "images": {"img_anchor_256": str(anchor_path.relative_to(ROOT))},
        "audios": {},
        "videos": videos_map,
        "items": [
            {"id": "vid_4f_red_sweep", "split": "video", "modality": "video", "video": "vid_4f_red_sweep"},
            {"id": "vid_5f_odd_blue", "split": "video", "modality": "video", "video": "vid_5f_odd_blue"},
            {"id": "vid_6f_wide_green", "split": "video", "modality": "video", "video": "vid_6f_wide_green"},
            {
                "id": "mix_vid_text",
                "split": "video",
                "modality": "mixed",
                "prompt": "Retrieve matching video description.",
                "parts": [
                    {"type": "video", "video": "vid_4f_red_sweep"},
                    {"type": "text", "text": "A moving yellow square on red background."},
                ],
            },
            {
                "id": "mix_img_vid_text",
                "split": "video",
                "modality": "mixed",
                "parts": [
                    {"type": "image", "image": "img_anchor_256"},
                    {"type": "video", "video": "vid_5f_odd_blue"},
                    {"type": "text", "text": "Compare the orange picture and the blue video."},
                ],
            },
            {"id": "text_red_video", "split": "video", "modality": "text", "text": "A video with a red background and a yellow square."},
            {"id": "text_blue_video", "split": "video", "modality": "text", "text": "A video with a blue background and a white square."},
        ],
    }
    manifest_path = VID_FIX_DIR / "video_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_pillow_video_patches(pil_frames: list[Image.Image], grid_thw: list[int]) -> np.ndarray:
    grid_t, grid_h, grid_w = grid_thw
    out_w, out_h = grid_w * 16, grid_h * 16
    frames = list(pil_frames)
    if len(frames) % 2 != 0:
        frames.append(frames[-1])
    resized = [
        (np.asarray(f.resize((out_w, out_h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0 - 0.5) * 2.0
        for f in frames
    ]
    gh, gw = grid_h // 2, grid_w // 2
    slice_patches = grid_h * grid_w
    patches = np.zeros((grid_t * slice_patches, 1536), dtype=np.float32)
    for t in range(grid_t):
        f0 = resized[2 * t]
        f1 = resized[2 * t + 1]
        for bh in range(gh):
            for bw in range(gw):
                for mh in range(2):
                    for mw in range(2):
                        pidx = t * slice_patches + ((bh * gw + bw) * 4) + (mh * 2 + mw)
                        y0, x0 = bh * 32 + mh * 16, bw * 32 + mw * 16
                        b0 = np.transpose(f0[y0 : y0 + 16, x0 : x0 + 16, :], (2, 0, 1))
                        b1 = np.transpose(f1[y0 : y0 + 16, x0 : x0 + 16, :], (2, 0, 1))
                        patches[pidx] = np.stack([b0, b1], axis=1).reshape(-1)
    return patches


def run_pytorch_video_oracle(manifest: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading PyTorch BidirLM-Omni oracle on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        str(MODEL_DIR), trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
    ).to(device)
    model.eval()

    images_map = manifest["images"]
    videos_map = manifest["videos"]
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"videos": {}, "items": {}}

    # 1. Authoritative FP32 Vision Tower + DeepStack oracle on all videos
    visual_fp32 = model.visual.to(device="cpu", dtype=torch.float32)
    video_grids: dict[str, list[int]] = {}
    for vname, vinfo in sorted(videos_map.items()):
        pil_frames = [Image.open(ROOT / rel).convert("RGB") for rel in vinfo["frames"]]
        fps = float(vinfo["fps"])
        vid_np = np.stack([np.asarray(f, dtype=np.uint8) for f in pil_frames], axis=0)  # [T, H, W, 3]
        vp_out = proc.video_processor(
            videos=[vid_np],
            do_sample_frames=False,
            return_metadata=True,
            return_tensors="pt",
        )
        grid = vp_out["video_grid_thw"][0].tolist()
        video_grids[vname] = grid
        pv = torch.from_numpy(build_pillow_video_patches(pil_frames, grid))
        with torch.no_grad():
            vis_out, ds_list = visual_fp32(pv, grid_thw=vp_out["video_grid_thw"].cpu())
        arrays[f"vid_emb__{vname}"] = vis_out.float().numpy()
        arrays[f"vid_ds0__{vname}"] = ds_list[0].float().numpy()
        arrays[f"vid_ds1__{vname}"] = ds_list[1].float().numpy()
        meta["videos"][vname] = {
            "num_frames": len(pil_frames),
            "fps": fps,
            "grid_thw": grid,
            "num_tokens": int(vis_out.shape[0]),
        }
        print(f"  [PyTorch FP32 video tower] {vname}: frames={len(pil_frames)} -> grid={grid} ({vis_out.shape[0]} tok)")
    model.visual.to(device=device, dtype=torch.bfloat16)

    # 2. End-to-end 2048-d embeddings in BF16 using exact BidirLMOmniProcessor + chat_template.jinja
    for item in manifest["items"]:
        iid = item["id"]
        mod = item["modality"]
        prompt = item.get("prompt")

        messages: list[dict[str, Any]] = []
        if prompt:
            messages.append({"role": "system", "content": prompt})

        content: list[dict[str, Any]] = []
        pil_images: list[Image.Image] = []
        vid_arrays: list[np.ndarray] = []
        vid_metas: list[VideoMetadata] = []

        if mod == "text":
            content.append({"type": "text", "text": item["text"]})
        elif mod == "video":
            vinfo = videos_map[item["video"]]
            frames = [Image.open(ROOT / rel).convert("RGB") for rel in vinfo["frames"]]
            vid_arrays.append(np.stack([np.asarray(f, dtype=np.uint8) for f in frames], axis=0))
            vid_metas.append(VideoMetadata(
                total_num_frames=len(frames),
                fps=float(vinfo["fps"]),
                frames_indices=list(range(len(frames))),
            ))
            content.append({"type": "video"})
        elif mod == "mixed":
            for part in item["parts"]:
                pt = part["type"]
                if pt == "text":
                    content.append({"type": "text", "text": part["text"]})
                elif pt == "image":
                    pil_images.append(Image.open(ROOT / images_map[part["image"]]).convert("RGB"))
                    content.append({"type": "image"})
                elif pt == "video":
                    vinfo = videos_map[part["video"]]
                    frames = [Image.open(ROOT / rel).convert("RGB") for rel in vinfo["frames"]]
                    vid_arrays.append(np.stack([np.asarray(f, dtype=np.uint8) for f in frames], axis=0))
                    vid_metas.append(VideoMetadata(
                        total_num_frames=len(frames),
                        fps=float(vinfo["fps"]),
                        frames_indices=list(range(len(frames))),
                    ))
                    content.append({"type": "video"})
        messages.append({"role": "user", "content": content})

        text_str = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        proc_kwargs: dict[str, Any] = {"text": [text_str], "return_tensors": "pt", "padding": True}
        if pil_images:
            proc_kwargs["images"] = pil_images
        if vid_arrays:
            proc_kwargs["videos"] = vid_arrays
            proc_kwargs["videos_kwargs"] = {
                "do_sample_frames": False,
                "video_metadata": vid_metas,
            }
        inputs = proc(**proc_kwargs)
        inputs_dev = {
            k: (v.to(device=device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()
        }
        with torch.no_grad():
            out = model(**inputs_dev)
            hidden = out.last_hidden_state.float()  # [1, S, 2048]
            mask = inputs_dev["attention_mask"].unsqueeze(-1).float()
            emb = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9))[0].cpu().numpy()

        arrays[f"emb__{iid}"] = emb
        meta["items"][iid] = {
            "seq_len": int(inputs["input_ids"].shape[1]),
            "norm": float(np.linalg.norm(emb)),
        }
        print(f"  [PyTorch BF16 e2e] {iid:20s} seq_len={inputs['input_ids'].shape[1]:4d} norm={np.linalg.norm(emb):.3f}")

    return arrays, meta


def eval_metal_profile(
    cli_path: Path,
    weights_path: Path,
    tokenizer_path: Path,
    manifest_path: Path,
    oracle_arrays: dict[str, np.ndarray],
    oracle_meta: dict[str, Any],
    label: str,
    dump_towers: bool,
    compact: bool,
) -> dict[str, Any]:
    raw_json = ROOT / "work" / f"metal_video_gate_raw_{label}.json"
    raw_bin = ROOT / "work" / f"metal_video_gate_raw_{label}.bin"
    cmd = [
        str(cli_path),
        "gate",
        "--weights", str(weights_path),
        "--tokenizer", str(tokenizer_path),
        "--manifest", str(manifest_path),
        "--repo-root", str(ROOT),
        "--out", str(raw_json),
        "--out-bin", str(raw_bin),
    ]
    if dump_towers:
        cmd.append("--dump-towers")
    subprocess.run(cmd, check=True)

    metal = json.loads(raw_json.read_text(encoding="utf-8"))
    bin_bytes = raw_bin.read_bytes()
    entries = metal["bin_entries"]

    tower_report: dict[str, Any] = {}
    worst_vid_emb = 1.0
    worst_vid_ds0 = 1.0
    worst_vid_ds1 = 1.0
    if dump_towers:
        for vname, vinfo in sorted(metal.get("video_bench", {}).items()):
            c_emb, c_row = row_cosines(read_bin_tensor(bin_bytes, entries[f"vid_emb__{vname}"]), oracle_arrays[f"vid_emb__{vname}"])
            c_ds0, _ = row_cosines(read_bin_tensor(bin_bytes, entries[f"vid_ds0__{vname}"]), oracle_arrays[f"vid_ds0__{vname}"])
            c_ds1, _ = row_cosines(read_bin_tensor(bin_bytes, entries[f"vid_ds1__{vname}"]), oracle_arrays[f"vid_ds1__{vname}"])
            worst_vid_emb = min(worst_vid_emb, c_emb)
            worst_vid_ds0 = min(worst_vid_ds0, c_ds0)
            worst_vid_ds1 = min(worst_vid_ds1, c_ds1)
            tower_report[vname] = {
                "grid_thw": vinfo["grid_thw"],
                "num_tokens": vinfo["num_tokens"],
                "slice_timestamps": vinfo["slice_timestamps"],
                "gpu_ms": round(float(vinfo["gpu_ms"]), 2),
                "emb_cos": round(c_emb, 6),
                "worst_row_cos": round(c_row, 6),
                "ds0_cos": round(c_ds0, 6),
                "ds1_cos": round(c_ds1, 6),
            }

    item_report: dict[str, Any] = {}
    seq_len_exact = True
    metal_embs: dict[str, np.ndarray] = {}
    cos_vals: list[float] = []
    for rec in metal["items"]:
        iid = rec["id"]
        got = read_bin_tensor(bin_bytes, entries[f"emb__{iid}"])
        ref = oracle_arrays[f"emb__{iid}"]
        metal_embs[iid] = got
        c = cosine_1d(got, ref)
        cos_vals.append(c)
        expected_len = int(oracle_meta["items"][iid]["seq_len"])
        len_ok = int(rec["seq_len"]) == expected_len
        seq_len_exact = seq_len_exact and len_ok
        item_report[iid] = {
            "seq_len": int(rec["seq_len"]),
            "oracle_seq_len": expected_len,
            "seq_len_exact": len_ok,
            "cos_vs_bf16": round(c, 6),
            "vision_ms": round(float(rec["vision_ms"]), 2),
            "backbone_ms": round(float(rec["backbone_ms"]), 2),
        }

    # Text <-> Video top-1 retrieval parity
    tv_metal = [
        [cosine_1d(metal_embs["text_red_video"], metal_embs["vid_4f_red_sweep"]),
         cosine_1d(metal_embs["text_red_video"], metal_embs["vid_5f_odd_blue"])],
        [cosine_1d(metal_embs["text_blue_video"], metal_embs["vid_4f_red_sweep"]),
         cosine_1d(metal_embs["text_blue_video"], metal_embs["vid_5f_odd_blue"])],
    ]
    tv_ref = [
        [cosine_1d(oracle_arrays["emb__text_red_video"], oracle_arrays["emb__vid_4f_red_sweep"]),
         cosine_1d(oracle_arrays["emb__text_red_video"], oracle_arrays["emb__vid_5f_odd_blue"])],
        [cosine_1d(oracle_arrays["emb__text_blue_video"], oracle_arrays["emb__vid_4f_red_sweep"]),
         cosine_1d(oracle_arrays["emb__text_blue_video"], oracle_arrays["emb__vid_5f_odd_blue"])],
    ]
    tv_top1_ok = (tv_metal[0][0] > tv_metal[0][1]) and (tv_metal[1][1] > tv_metal[1][0])
    tv_max_drift = max(abs(tv_metal[r][c] - tv_ref[r][c]) for r in range(2) for c in range(2))

    min_cos = min(cos_vals)
    mean_cos = float(np.mean(cos_vals))
    tower_ok = (not dump_towers) or (worst_vid_emb >= 0.9980 and worst_vid_ds0 >= 0.9990 and worst_vid_ds1 >= 0.9985)
    e2e_ok = (mean_cos >= 0.990 and min_cos >= 0.985) if compact else (mean_cos >= 0.9990 and min_cos >= 0.9980)
    passed = seq_len_exact and tower_ok and e2e_ok and tv_top1_ok and tv_max_drift < 0.02

    return {
        "pass": passed,
        "recipe": metal["recipe"],
        "tower_quant": metal.get("tower_quant", "fp16"),
        "seq_len_exact": seq_len_exact,
        "mean_cos": round(mean_cos, 6),
        "min_cos": round(min_cos, 6),
        "tower_pass": tower_ok,
        "worst_vid_emb_cos": round(worst_vid_emb, 6) if dump_towers else None,
        "worst_vid_ds0_cos": round(worst_vid_ds0, 6) if dump_towers else None,
        "worst_vid_ds1_cos": round(worst_vid_ds1, 6) if dump_towers else None,
        "text_video_top1_ok": tv_top1_ok,
        "text_video_max_drift": round(tv_max_drift, 6),
        "text_video_sim_metal": [[round(x, 6) for x in row] for row in tv_metal],
        "text_video_sim_oracle": [[round(x, 6) for x in row] for row in tv_ref],
        "video_towers": tower_report,
        "items": item_report,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="swift/.build/release/bidirlm-cli")
    ap.add_argument("--weights-q8", default="exports/metal/bidirlm_omni_2.5b_q8.bidirmetal")
    ap.add_argument("--weights-compact", default="exports/metal/bidirlm_omni_2.5b_q4_compact.bidirmetal")
    ap.add_argument("--tokenizer", default="models/bidirlm-omni-2.5b-embedding/tokenizer.json")
    ap.add_argument("--out", default="receipts/gate_metal_video.json")
    args = ap.parse_args()

    manifest = generate_video_fixtures()
    manifest_path = VID_FIX_DIR / "video_manifest.json"
    oracle_arrays, oracle_meta = run_pytorch_video_oracle(manifest)

    q8_res = eval_metal_profile(
        ROOT / args.cli, ROOT / args.weights_q8, ROOT / args.tokenizer,
        manifest_path, oracle_arrays, oracle_meta, label="q8", dump_towers=True, compact=False,
    )
    compact_res = eval_metal_profile(
        ROOT / args.cli, ROOT / args.weights_compact, ROOT / args.tokenizer,
        manifest_path, oracle_arrays, oracle_meta, label="compact", dump_towers=False, compact=True,
    )

    receipt = {
        "pass": bool(q8_res["pass"] and compact_res["pass"]),
        "oracle_meta": oracle_meta,
        "standard_q8": q8_res,
        "compact_q4": compact_res,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n=== VIDEO ORACLE GATE SUMMARY ===")
    print(f"Standard (q8):     PASS={q8_res['pass']} | seq_exact={q8_res['seq_len_exact']} | "
          f"mean={q8_res['mean_cos']:.6f} min={q8_res['min_cos']:.6f} | "
          f"vid_tower={q8_res['worst_vid_emb_cos']:.6f} ds0={q8_res['worst_vid_ds0_cos']:.6f} ds1={q8_res['worst_vid_ds1_cos']:.6f} | "
          f"TV_top1={q8_res['text_video_top1_ok']} (drift={q8_res['text_video_max_drift']:.6f})")
    print(f"Compact (q4):      PASS={compact_res['pass']} | seq_exact={compact_res['seq_len_exact']} | "
          f"mean={compact_res['mean_cos']:.6f} min={compact_res['min_cos']:.6f} | "
          f"TV_top1={compact_res['text_video_top1_ok']} (drift={compact_res['text_video_max_drift']:.6f})")
    print(f"Receipt -> {out_path}")
    if not receipt["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
