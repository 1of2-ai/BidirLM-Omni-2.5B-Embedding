"""Record authoritative PyTorch BF16 (MPS/CPU) oracle embeddings, tower outputs, and
processor metadata for BidirLM-Omni-2.5B-Embedding.

Outputs under `work/fixtures/`:
  - `oracle_bf16.json`          — Token IDs, grids, norms, cross-modal similarity matrices, metadata
  - `oracle_bf16_tensors.npz`   — Exact 2048-d embeddings, vision/DeepStack features, audio features,
                                  Whisper log-mel spectrograms, and M-RoPE position_ids
"""

from __future__ import annotations

import json
import time
import wave
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "bidirlm-omni-2.5b-embedding"
FIX_DIR = ROOT / "work" / "fixtures"


def load_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads((FIX_DIR / "manifest.json").read_text(encoding="utf-8"))
    images_map: dict[str, str] = manifest["images"]
    audios_map: dict[str, dict[str, Any]] = manifest["audios"]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading BidirLM-Omni-2.5B-Embedding oracle on {device} (bfloat16)...")
    proc = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    st = SentenceTransformer(
        str(MODEL_DIR),
        trust_remote_code=True,
        local_files_only=True,
        device=device,
        model_kwargs={"dtype": torch.bfloat16},
    )
    st.eval()
    model = st[0].model

    npz_arrays: dict[str, np.ndarray] = {}
    oracle_items: list[dict[str, Any]] = []

    # 1. Record per-image vision tower + DeepStack outputs in authoritative FP32
    #    (matching H2O-Lightning-4B G1: BF16 ViT loses precision in blocks 10-23 where residuals reach 2800+)
    vision_meta: dict[str, Any] = {}
    visual_fp32 = model.visual.to(device="cpu", dtype=torch.float32)
    for img_name, rel_path in images_map.items():
        pil = Image.open(ROOT / rel_path).convert("RGB")
        img_in = proc.image_processor(images=pil, return_tensors="pt")
        # Also evaluate exact Pillow BICUBIC patches matching Metal's GPU Pillow kernel
        thw = img_in["image_grid_thw"][0].tolist()
        out_w, out_h = thw[2] * 16, thw[1] * 16
        pil_res = np.asarray(pil.resize((out_w, out_h), Image.Resampling.BICUBIC), dtype=np.float32)
        norm = (pil_res / 255.0 - 0.5) * 2.0
        gh, gw = thw[1] // 2, thw[2] // 2
        patches = np.zeros((thw[1] * thw[2], 1536), dtype=np.float32)
        for bh in range(gh):
            for bw in range(gw):
                for mh in range(2):
                    for mw in range(2):
                        pidx = ((bh * gw + bw) * 4) + (mh * 2 + mw)
                        y0, x0 = bh * 32 + mh * 16, bw * 32 + mw * 16
                        blk = np.transpose(norm[y0 : y0 + 16, x0 : x0 + 16, :], (2, 0, 1))
                        patches[pidx] = np.stack([blk, blk], axis=1).reshape(-1)
        pv = torch.from_numpy(patches)
        grid = img_in["image_grid_thw"].cpu()
        with torch.no_grad():
            vis_out, ds_list = visual_fp32(pv, grid_thw=grid)
        vis_np = vis_out.float().numpy()
        npz_arrays[f"vis_pv__{img_name}"] = patches
        npz_arrays[f"vis_emb__{img_name}"] = vis_np
        for di, dfeat in enumerate(ds_list):
            npz_arrays[f"vis_ds{di}__{img_name}"] = dfeat.float().numpy()
        vision_meta[img_name] = {
            "src_wh": [pil.width, pil.height],
            "grid_thw": thw,
            "resized_wh": [out_w, out_h],
            "num_patches": int(thw[0] * thw[1] * thw[2]),
            "num_tokens": int(vis_np.shape[0]),
            "num_deepstack_taps": len(ds_list),
            "emb_norm_mean": float(np.linalg.norm(vis_np, axis=-1).mean()),
        }
        print(f"  [vision FP32] {img_name}: {pil.width}x{pil.height} -> {thw} ({vis_np.shape[0]} tok, {len(ds_list)} DS taps)")
    model.visual.to(device=device, dtype=torch.bfloat16)

    # 2. Record per-audio Whisper log-mel + audio tower outputs
    audio_meta: dict[str, Any] = {}
    for aud_name, ainfo in audios_map.items():
        wav, sr = load_wav_float32(ROOT / ainfo["path"])
        wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
        fe_out = proc.feature_extractor(
            [wav16],
            sampling_rate=16000,
            padding=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        feats = fe_out["input_features"].to(device=device, dtype=torch.bfloat16)  # [1, 128, T]
        fmask = fe_out["attention_mask"].to(device=device)
        flen = fmask.sum(dim=1)
        with torch.no_grad():
            aud_out = model.get_audio_features(feats, feature_attention_mask=fmask)
        aud_np = aud_out.float().cpu().numpy()
        npz_arrays[f"aud_mel__{aud_name}"] = fe_out["input_features"][0].float().numpy()  # [128, T]
        npz_arrays[f"aud_emb__{aud_name}"] = aud_np
        audio_meta[aud_name] = {
            "sample_rate": sr,
            "num_samples_orig": int(len(wav)),
            "num_samples_16k": int(len(wav16)),
            "mel_frames": int(fe_out["input_features"].shape[-1]),
            "num_tokens": int(aud_np.shape[0]),
            "emb_norm_mean": float(np.linalg.norm(aud_np, axis=-1).mean()),
        }
        print(f"  [audio]  {aud_name}: sr={sr}, mel_frames={fe_out['input_features'].shape[-1]} -> {aud_np.shape[0]} tok")

    # 3. Record end-to-end 2048-d embeddings + exact input_ids & position_ids for every item
    emb_by_id: dict[str, np.ndarray] = {}
    for item in manifest["items"]:
        iid = item["id"]
        mod = item["modality"]
        prompt = item.get("prompt")

        if mod == "text":
            st_input: Any = item["text"]
        elif mod == "image":
            st_input = Image.open(ROOT / images_map[item["image"]]).convert("RGB")
        elif mod == "audio":
            wav, sr = load_wav_float32(ROOT / audios_map[item["audio"]]["path"])
            st_input = {"array": wav, "sampling_rate": sr}
        elif mod == "mixed":
            content = []
            for part in item["parts"]:
                pt = part["type"]
                if pt == "text":
                    content.append({"type": "text", "text": part["text"]})
                elif pt == "image":
                    content.append({"type": "image", "image": Image.open(ROOT / images_map[part["image"]]).convert("RGB")})
                elif pt == "audio":
                    wav, sr = load_wav_float32(ROOT / audios_map[part["audio"]]["path"])
                    content.append({"type": "audio", "audio": {"array": wav, "sampling_rate": sr}})
            st_input = [{"role": "user", "content": content}]
        else:
            raise ValueError(f"Unknown modality {mod}")

        pp_kwargs = {"prompt": prompt} if prompt else {}
        feats = st.preprocess([st_input], **pp_kwargs)
        input_ids = feats["input_ids"]
        attn_mask = feats["attention_mask"]
        img_grid = feats.get("image_grid_thw")
        pos_ids = model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=img_grid,
            attention_mask=attn_mask,
        )  # [3, 1, S]

        # Run single-item encode via SentenceTransformer
        enc_kwargs = {"prompt": prompt} if prompt else {}
        emb = st.encode([st_input], convert_to_numpy=True, normalize_embeddings=False, **enc_kwargs)[0].astype(np.float32)
        emb_by_id[iid] = emb

        npz_arrays[f"emb__{iid}"] = emb
        npz_arrays[f"pos__{iid}"] = pos_ids[:, 0, :].cpu().numpy().astype(np.int32)

        rec: dict[str, Any] = {
            "id": iid,
            "split": item["split"],
            "modality": mod,
            "seq_len": int(input_ids.shape[1]),
            "input_ids": input_ids[0].tolist(),
            "emb_norm": float(np.linalg.norm(emb)),
            "emb_head8": [round(float(x), 6) for x in emb[:8]],
        }
        if img_grid is not None:
            rec["image_grid_thw"] = img_grid.tolist()
        oracle_items.append(rec)
        print(f"  [item]   {iid:<24} ({mod:<6}, S={input_ids.shape[1]:<4}) norm={rec['emb_norm']:.3f}")

    # 4. Reference cross-modal cosine similarity matrices
    text_ids = ["text_red", "text_blue", "text_bass", "text_high"]
    img_ids = ["img_red_256", "img_blue_256"]
    aud_ids = ["aud_bass_80hz_2s", "aud_high_7500hz_2s"]

    text_image_sim = {
        tid: {imid: round(cosine(emb_by_id[tid], emb_by_id[imid]), 6) for imid in img_ids}
        for tid in text_ids
    }
    text_audio_sim = {
        tid: {aid: round(cosine(emb_by_id[tid], emb_by_id[aid]), 6) for aid in aud_ids}
        for tid in text_ids
    }

    oracle_json = {
        "model_repo": "BidirLM/BidirLM-Omni-2.5B-Embedding",
        "device": device,
        "dtype": "bfloat16",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "vision": vision_meta,
        "audio": audio_meta,
        "items": oracle_items,
        "cross_modal_sim": {
            "text_image": text_image_sim,
            "text_audio": text_audio_sim,
        },
    }

    json_path = FIX_DIR / "oracle_bf16.json"
    npz_path = FIX_DIR / "oracle_bf16_tensors.npz"
    json_path.write_text(json.dumps(oracle_json, indent=2) + "\n", encoding="utf-8")
    np.savez(npz_path, **npz_arrays)
    print(f"\nSaved oracle to {json_path} and {npz_path} in {oracle_json['elapsed_s']}s")
    print("Text-Image sim:", json.dumps(text_image_sim, indent=2))
    print("Text-Audio sim:", json.dumps(text_audio_sim, indent=2))


if __name__ == "__main__":
    main()
