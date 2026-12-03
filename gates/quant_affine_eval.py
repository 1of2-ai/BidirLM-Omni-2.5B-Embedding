"""Phase M0 Quantization Gate for BidirLM-Omni-2.5B-Embedding.

Evaluates candidate affine group-32 quantization recipes (`affine_q8_g32`, `affine_q4_q8_g32`,
`affine_q4_all_g32`, optionally with `int8_g32` towers) on the `dev` split against the
authoritative PyTorch BF16 oracle (never touches `heldout`).

Checks:
  1. Per-item embedding cosine similarity vs BF16 oracle (text, image, audio, mixed)
  2. Cross-modal similarity matrix max drift (text<->image, text<->audio) & top-1 retrieval match
  3. Active backbone & total bundle byte budgets
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "bidirlm-omni-2.5b-embedding"
FIX_DIR = ROOT / "work" / "fixtures"
GROUP_SIZE = 32


def load_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def qdq_int8_g32(w: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, GROUP_SIZE)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8)
    return (q.to(torch.float16) * scale).reshape(orig_shape).to(orig_dtype)


def qdq_uint4_g32(w: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, GROUP_SIZE)
    w_min = wf.amin(dim=-1, keepdim=True).to(torch.float16)
    w_max = wf.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((w_max.float() - w_min.float()) / 15.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round((wf - w_min.float()) / scale.float()).clamp(0, 15).to(torch.uint8)
    return (q.to(torch.float16) * scale + w_min).reshape(orig_shape).to(orig_dtype)


def qdq_int8_row(w: torch.Tensor) -> torch.Tensor:
    orig_dtype = w.dtype
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8)
    return (q.to(torch.float16) * scale).to(orig_dtype)


def classify_backbone_linear(layer_idx: int, proj: str, recipe: str) -> str:
    if recipe == "affine_q8_g32":
        return "int8_g32"
    if recipe == "affine_q4_q8_down8_g32":
        if layer_idx in (0, 1, 26, 27):
            return "int8_g32"
        if proj in ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"):
            return "int8_g32"
        return "uint4_g32"
    if recipe == "affine_q4_q8_g32":
        if layer_idx in (0, 27):
            return "int8_g32"
        if proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            return "int8_g32"
        return "uint4_g32"
    if recipe == "affine_q4_all_g32":
        if layer_idx in (0, 27):
            return "int8_g32"
        return "uint4_g32"
    raise ValueError(f"Unknown recipe: {recipe}")


@torch.no_grad()
def evaluate_recipe(recipe: str, quant_towers_int8: bool, device: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest = json.loads((FIX_DIR / "manifest.json").read_text(encoding="utf-8"))
    oracle = json.loads((FIX_DIR / "oracle_bf16.json").read_text(encoding="utf-8"))
    oracle_npz = np.load(FIX_DIR / "oracle_bf16_tensors.npz")
    images_map: dict[str, str] = manifest["images"]
    audios_map: dict[str, dict[str, Any]] = manifest["audios"]

    # Load model on CPU in FP16 (mirroring Metal FP16 activations + affine quantized weights)
    # Note: keep Vision/Audio residuals & LayerNorm math via BF16/FP32-safe execution on MPS/CPU
    st = SentenceTransformer(
        str(MODEL_DIR),
        trust_remote_code=True,
        local_files_only=True,
        device="cpu",
        model_kwargs={"dtype": torch.float16},
    )
    st.eval()
    model = st[0].model

    # 1. Quantize embed_tokens (per-row int8)
    emb_w = model.language_model.embed_tokens.weight
    emb_w.copy_(qdq_int8_row(emb_w))
    embed_bytes = emb_w.numel() + emb_w.shape[0] * 2

    # 2. Quantize language_model 28 layers
    counts = {"int8_g32": 0, "uint4_g32": 0, "fp16": 0}
    backbone_bytes = 0
    for layer_idx, layer in enumerate(model.language_model.layers):
        for proj_name, mod in [
            ("q_proj", layer.self_attn.q_proj),
            ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj),
            ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj),
            ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            kind = classify_backbone_linear(layer_idx, proj_name, recipe)
            counts[kind] += 1
            n = mod.weight.numel()
            if kind == "int8_g32":
                mod.weight.copy_(qdq_int8_g32(mod.weight))
                backbone_bytes += n + (n // GROUP_SIZE) * 2
            else:
                mod.weight.copy_(qdq_uint4_g32(mod.weight))
                backbone_bytes += n // 2 + (n // GROUP_SIZE) * 4

    # 3. Vision & Audio towers: FP16 or int8_g32 (skipping dead deepstack_merger_list.2)
    vision_bytes = 0
    for name, mod in model.visual.named_modules():
        if "deepstack_merger_list.2" in name:
            continue
        if isinstance(mod, torch.nn.Linear):
            n = mod.weight.numel()
            if quant_towers_int8 and mod.weight.shape[1] % GROUP_SIZE == 0:
                mod.weight.copy_(qdq_int8_g32(mod.weight))
                vision_bytes += n + (n // GROUP_SIZE) * 2
            else:
                vision_bytes += n * 2
        elif isinstance(mod, torch.nn.Conv3d):
            vision_bytes += mod.weight.numel() * 2
    vision_bytes += model.visual.pos_embed.weight.numel() * 4

    audio_bytes = 0
    for name, mod in model.audio_tower.named_modules():
        if isinstance(mod, torch.nn.Linear):
            n = mod.weight.numel()
            if quant_towers_int8 and mod.weight.shape[1] % GROUP_SIZE == 0:
                mod.weight.copy_(qdq_int8_g32(mod.weight))
                audio_bytes += n + (n // GROUP_SIZE) * 2
            else:
                audio_bytes += n * 2
        elif isinstance(mod, torch.nn.Conv2d):
            audio_bytes += mod.weight.numel() * 2

    # Move to MPS in FP16 for fast forward (cast visual & audio to bfloat16/fp32-safe residuals like Metal FP32 residual)
    st.to(device)
    model.visual.to(dtype=torch.bfloat16)
    model.audio_tower.to(dtype=torch.bfloat16)
    model.language_model.to(dtype=torch.float16)

    # Evaluate ONLY `dev` split (never touch `heldout`!)
    dev_items = [it for it in manifest["items"] if it["split"] == "dev"]
    per_item: list[dict[str, Any]] = []
    emb_by_id: dict[str, np.ndarray] = {}

    for item in dev_items:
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
            raise ValueError(mod)

        # Temporarily ensure language_model input embeddings match fp16 when visual/audio are bf16
        # (BidirLMOmniModel casts visual/audio outputs to inputs_embeds.dtype automatically!)
        enc_kwargs = {"prompt": prompt} if prompt else {}
        # Run manual forward using st.preprocess so mixed dtype towers work cleanly
        feats = st.preprocess([st_input], **enc_kwargs)
        for k, v in list(feats.items()):
            if isinstance(v, torch.Tensor):
                v = v.to(device)
                if k in ("pixel_values", "input_features"):
                    v = v.to(torch.bfloat16)
                feats[k] = v
        out = model(
            input_ids=feats["input_ids"],
            attention_mask=feats["attention_mask"],
            pixel_values=feats.get("pixel_values"),
            image_grid_thw=feats.get("image_grid_thw"),
            input_features=feats.get("input_features"),
            feature_attention_mask=feats.get("feature_attention_mask"),
        )
        lhs = out.last_hidden_state.float()
        mask = feats["attention_mask"].unsqueeze(-1).float()
        pooled = ((lhs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9))[0].cpu().numpy()

        ref = oracle_npz[f"emb__{iid}"]
        cos = cosine(pooled, ref)
        norm_rel_err = abs(float(np.linalg.norm(pooled)) - float(np.linalg.norm(ref))) / (float(np.linalg.norm(ref)) + 1e-9)
        emb_by_id[iid] = pooled
        per_item.append({
            "id": iid,
            "modality": mod,
            "cosine_vs_bf16": round(cos, 6),
            "norm_rel_err": round(norm_rel_err, 6),
        })

    # Cross-modal similarity drift vs oracle
    ref_ti = oracle["cross_modal_sim"]["text_image"]
    ref_ta = oracle["cross_modal_sim"]["text_audio"]
    ti_drifts = []
    ta_drifts = []
    for tid, row in ref_ti.items():
        for imid, ref_s in row.items():
            ti_drifts.append(abs(cosine(emb_by_id[tid], emb_by_id[imid]) - ref_s))
    for tid, row in ref_ta.items():
        for aid, ref_s in row.items():
            ta_drifts.append(abs(cosine(emb_by_id[tid], emb_by_id[aid]) - ref_s))

    # Retrieval argmax checks
    ti_top1_ok = (
        cosine(emb_by_id["text_red"], emb_by_id["img_red_256"]) > cosine(emb_by_id["text_red"], emb_by_id["img_blue_256"])
        and cosine(emb_by_id["text_blue"], emb_by_id["img_blue_256"]) > cosine(emb_by_id["text_blue"], emb_by_id["img_red_256"])
    )
    ta_top1_ok = (
        cosine(emb_by_id["text_bass"], emb_by_id["aud_bass_80hz_2s"]) > cosine(emb_by_id["text_bass"], emb_by_id["aud_high_7500hz_2s"])
        and cosine(emb_by_id["text_high"], emb_by_id["aud_high_7500hz_2s"]) > cosine(emb_by_id["text_high"], emb_by_id["aud_bass_80hz_2s"])
    )

    cosines = [x["cosine_vs_bf16"] for x in per_item]
    res = {
        "recipe": recipe,
        "quant_towers_int8": quant_towers_int8,
        "linear_counts": counts,
        "active_backbone_gib": round(backbone_bytes / (1024**3), 3),
        "embed_gib": round(embed_bytes / (1024**3), 3),
        "vision_gib": round(vision_bytes / (1024**3), 3),
        "audio_gib": round(audio_bytes / (1024**3), 3),
        "est_file_gib": round((backbone_bytes + embed_bytes + vision_bytes + audio_bytes) / (1024**3), 3),
        "dev_count": len(per_item),
        "mean_cosine": round(float(np.mean(cosines)), 6),
        "min_cosine": round(float(np.min(cosines)), 6),
        "min_cosine_item": min(per_item, key=lambda x: x["cosine_vs_bf16"])["id"],
        "max_ti_sim_drift": round(float(max(ti_drifts)), 6),
        "max_ta_sim_drift": round(float(max(ta_drifts)), 6),
        "ti_top1_ok": ti_top1_ok,
        "ta_top1_ok": ta_top1_ok,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "items": per_item,
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=("affine_q8_g32", "affine_q4_q8_down8_g32", "affine_q4_q8_g32", "affine_q4_all_g32"), required=True)
    ap.add_argument("--quant-towers-int8", action="store_true")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = evaluate_recipe(args.recipe, args.quant_towers_int8, args.device)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{res['recipe']}{'+int8towers' if args.quant_towers_int8 else ''}] "
        f"active_bb={res['active_backbone_gib']:.3f} GiB, est_file={res['est_file_gib']:.3f} GiB | "
        f"mean_cos={res['mean_cosine']:.6f}, min_cos={res['min_cosine']:.6f} ({res['min_cosine_item']}) | "
        f"max_ti_drift={res['max_ti_sim_drift']:.5f}, max_ta_drift={res['max_ta_sim_drift']:.5f} | "
        f"top1={res['ti_top1_ok'] and res['ta_top1_ok']}"
    )


if __name__ == "__main__":
    main()
