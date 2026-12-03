"""Pack `BidirLM/BidirLM-Omni-2.5B-Embedding` into a single 16 KB page-aligned zero-copy
`.bidirmetal` memory-mapped binary for `BidirLMMetal` (Swift 6.4 + Metal 4 / MPP).

Format (`BIDIRM01`):
  [0..8)    magic = b"BIDIRM01"
  [8..16)   uint64 LE header_json_len
  [16..24)  uint64 LE data_offset (multiple of 16,384)
  [24..32)  uint64 LE total_file_bytes (multiple of 16,384)
  [32..32+header_json_len) UTF-8 JSON manifest with exact tensor offsets/dtypes/shapes
  [data_offset..total_file_bytes) 256-byte-aligned raw binary tensor payloads

Recipes (group_size=32):
  - `affine_q8_g32`    (Standard): All 28 backbone layers in symmetric int8_g32 (~1.40 GiB active),
                       per-row int8 embeddings, FP16 vision & audio towers (~2.99 GiB total).
  - `affine_q4_q8_g32` (Compact):  Boundary layers 0 & 27 + all attention in int8_g32, interior
                       MLPs in asymmetric uint4_g32 (~0.97 GiB active).
  - `affine_q4_all_g32` (Ultra):   Only boundary layers 0 & 27 in int8_g32, all interior attn+MLP
                       in uint4_g32 (~0.83 GiB active).

Notes:
  - Omits dead `visual.deepstack_merger_list.2` (index 24 is unreachable in 24-block ViT 0..23).
  - Packs audio conv2/conv3 weights in NHWC-friendly `[out_c, 3, 3, in_c]` order and `conv_out`
    in `[1024, 16, 480]` `(f, c)` order for fully coalesced Metal 4 MPP execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
PAGE_SIZE = 16384
TENSOR_ALIGN = 256
GROUP_SIZE = 32
UPSTREAM_REPO = "BidirLM/BidirLM-Omni-2.5B-Embedding"
UPSTREAM_REVISION = "447a6e31be61b84443144afda21374339ce408e6"


def use_int8_for_proj(recipe: str, layer_idx: int, proj: str) -> bool:
    """Return True for symmetric int8_g32, False for asymmetric uint4_g32."""
    if recipe == "affine_q8_g32":
        return True
    if recipe == "affine_q4_q8_down8_g32":
        if layer_idx in (0, 1, 26, 27):
            return True
        return proj in ("attn.qkv", "attn.o", "mlp.down")
    if recipe == "affine_q4_q8_g32":
        if layer_idx in (0, 27):
            return True
        return proj in ("attn.qkv", "attn.o")
    if recipe == "affine_q4_all_g32":
        return layer_idx in (0, 27)
    raise ValueError(f"Unknown recipe: {recipe}")


def align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quant_int8_g32(w: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    assert w.ndim == 2 and w.shape[1] % GROUP_SIZE == 0, f"bad shape {w.shape}"
    N, K = w.shape
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8).reshape(N, K).contiguous()
    s = scale.squeeze(-1).contiguous()
    return q.numpy().tobytes(), s.numpy().tobytes(), [N, K]


def quant_uint4_g32(w: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    assert w.ndim == 2 and w.shape[1] % GROUP_SIZE == 0, f"bad shape {w.shape}"
    N, K = w.shape
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    w_min = wf.amin(dim=-1, keepdim=True).to(torch.float16)
    w_max = wf.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((w_max.float() - w_min.float()) / 15.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round((wf - w_min.float()) / scale.float()).clamp(0, 15).to(torch.uint8).reshape(N, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    sm = torch.cat([scale, w_min], dim=-1).contiguous()  # [N, K/32, 2] fp16 (half2)
    return packed.numpy().tobytes(), sm.numpy().tobytes(), [N, K]


def quant_int8_row(w: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    V, H = w.shape
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8).contiguous()
    s = scale.squeeze(-1).contiguous()
    return q.numpy().tobytes(), s.numpy().tobytes(), [V, H]


class BinaryPacker:
    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        self.blobs: list[tuple[int, bytes]] = []
        self.cursor: int = 0

    def _alloc(self, data: bytes) -> tuple[int, int]:
        self.cursor = align_up(self.cursor, TENSOR_ALIGN)
        off = self.cursor
        self.blobs.append((off, data))
        self.cursor += len(data)
        return off, len(data)

    def add_fp32(self, name: str, t: torch.Tensor) -> None:
        arr = t.to(torch.float32).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "fp32", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_fp16(self, name: str, t: torch.Tensor) -> None:
        arr = t.to(torch.float16).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "fp16", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_int8_g32(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_int8_g32(t)
        q_off, q_bytes = self._alloc(qb)
        s_off, s_bytes = self._alloc(sb)
        self.entries[name] = {
            "dtype": "int8_g32",
            "shape": shape,
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def add_uint4_g32(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_uint4_g32(t)
        q_off, q_bytes = self._alloc(qb)
        s_off, s_bytes = self._alloc(sb)
        self.entries[name] = {
            "dtype": "uint4_g32",
            "shape": shape,
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def add_int8_row(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_int8_row(t)
        q_off, q_bytes = self._alloc(qb)
        s_off, s_bytes = self._alloc(sb)
        self.entries[name] = {
            "dtype": "int8_row",
            "shape": shape,
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def add_quant(self, name: str, t: torch.Tensor, use_int8: bool) -> None:
        if use_int8:
            self.add_int8_g32(name, t)
        else:
            self.add_uint4_g32(name, t)

    def write(self, out_path: Path, meta: dict[str, Any]) -> int:
        tmp_meta = dict(meta)
        tmp_meta["tensors"] = self.entries
        header_len_est = len(json.dumps(tmp_meta, separators=(",", ":")).encode("utf-8"))
        data_offset = align_up(32 + header_len_est + 4096, PAGE_SIZE)

        abs_entries: dict[str, dict[str, Any]] = {}
        for k, v in self.entries.items():
            nv = dict(v)
            nv["offset"] = v["offset"] + data_offset
            if "scales_offset" in v:
                nv["scales_offset"] = v["scales_offset"] + data_offset
            abs_entries[k] = nv

        final_meta = dict(meta)
        final_meta["data_offset"] = data_offset
        final_meta["tensors"] = abs_entries
        header_bytes = json.dumps(final_meta, separators=(",", ":")).encode("utf-8")
        assert 32 + len(header_bytes) <= data_offset, "Header overflowed reserved data_offset!"

        total_bytes = align_up(data_offset + self.cursor, PAGE_SIZE)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(b"BIDIRM01")
            f.write(struct.pack("<QQQ", len(header_bytes), data_offset, total_bytes))
            f.write(header_bytes)
            f.write(b"\x00" * (data_offset - (32 + len(header_bytes))))
            cur_rel = 0
            for rel_off, blob in self.blobs:
                if rel_off > cur_rel:
                    f.write(b"\x00" * (rel_off - cur_rel))
                    cur_rel = rel_off
                f.write(blob)
                cur_rel += len(blob)
            tail = total_bytes - (data_offset + cur_rel)
            if tail > 0:
                f.write(b"\x00" * tail)
        return total_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/bidirlm-omni-2.5b-embedding")
    ap.add_argument("--recipe", choices=("affine_q8_g32", "affine_q4_q8_down8_g32", "affine_q4_q8_g32", "affine_q4_all_g32"), default="affine_q8_g32")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model_dir = ROOT / args.model_dir
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    st_path = model_dir / "model.safetensors"

    if args.out:
        out_path = ROOT / args.out
    else:
        suffix = {
            "affine_q8_g32": "q8",
            "affine_q4_q8_down8_g32": "q4_compact",
            "affine_q4_q8_g32": "q4q8",
            "affine_q4_all_g32": "q4_ultra",
        }[args.recipe]
        out_path = ROOT / f"exports/metal/bidirlm_omni_2.5b_{suffix}.bidirmetal"

    packer = BinaryPacker()
    counts = {"int8_g32": 0, "uint4_g32": 0, "int8_row": 0, "fp16": 0, "fp32": 0}

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        def get(k: str) -> torch.Tensor:
            return sf.get_tensor(k)

        # 1. Token embeddings (per-row int8)
        packer.add_int8_row("E.embed", get("language_model.embed_tokens.weight"))
        counts["int8_row"] += 1

        # 2. 28-layer bidirectional Qwen3 language backbone
        n_layers = int(cfg["text_config"]["num_hidden_layers"])
        for i in range(n_layers):
            p = f"language_model.layers.{i}"
            packer.add_fp32(f"L{i}.input_norm", get(f"{p}.input_layernorm.weight"))
            packer.add_fp32(f"L{i}.post_attn_norm", get(f"{p}.post_attention_layernorm.weight"))
            packer.add_fp32(f"L{i}.attn.q_norm", get(f"{p}.self_attn.q_norm.weight"))
            packer.add_fp32(f"L{i}.attn.k_norm", get(f"{p}.self_attn.k_norm.weight"))
            counts["fp32"] += 4

            # Fused QKV [4096, 2048]
            qkv = torch.cat(
                [
                    get(f"{p}.self_attn.q_proj.weight"),
                    get(f"{p}.self_attn.k_proj.weight"),
                    get(f"{p}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            for name, tensor, proj_key in [
                (f"L{i}.attn.qkv", qkv, "attn.qkv"),
                (f"L{i}.attn.o", get(f"{p}.self_attn.o_proj.weight"), "attn.o"),
                (f"L{i}.mlp.gate", get(f"{p}.mlp.gate_proj.weight"), "mlp.gate"),
                (f"L{i}.mlp.up", get(f"{p}.mlp.up_proj.weight"), "mlp.up"),
                (f"L{i}.mlp.down", get(f"{p}.mlp.down_proj.weight"), "mlp.down"),
            ]:
                is_q8 = use_int8_for_proj(args.recipe, i, proj_key)
                packer.add_quant(name, tensor, use_int8=is_q8)
                counts["int8_g32" if is_q8 else "uint4_g32"] += 1

        packer.add_fp32("F.norm", get("language_model.norm.weight"))
        counts["fp32"] += 1

        # 3. 24-block Qwen3-VL Vision Tower + 2 active DeepStack mergers (blocks 8 & 16; skip dead merger 2!)
        pe_w = get("visual.patch_embed.proj.weight").reshape(1024, 1536)
        packer.add_fp16("V.patch_embed.w", pe_w)
        packer.add_fp32("V.patch_embed.b", get("visual.patch_embed.proj.bias"))
        packer.add_fp32("V.pos_embed.raw", get("visual.pos_embed.weight"))
        counts["fp16"] += 1
        counts["fp32"] += 2

        vis_depth = int(cfg["vision_config"]["depth"])
        for j in range(vis_depth):
            vp = f"visual.blocks.{j}"
            packer.add_fp32(f"V.B{j}.norm1.w", get(f"{vp}.norm1.weight"))
            packer.add_fp32(f"V.B{j}.norm1.b", get(f"{vp}.norm1.bias"))
            packer.add_fp16(f"V.B{j}.qkv.w", get(f"{vp}.attn.qkv.weight"))
            packer.add_fp32(f"V.B{j}.qkv.b", get(f"{vp}.attn.qkv.bias"))
            packer.add_fp16(f"V.B{j}.proj.w", get(f"{vp}.attn.proj.weight"))
            packer.add_fp32(f"V.B{j}.proj.b", get(f"{vp}.attn.proj.bias"))
            packer.add_fp32(f"V.B{j}.norm2.w", get(f"{vp}.norm2.weight"))
            packer.add_fp32(f"V.B{j}.norm2.b", get(f"{vp}.norm2.bias"))
            packer.add_fp16(f"V.B{j}.fc1.w", get(f"{vp}.mlp.linear_fc1.weight"))
            packer.add_fp32(f"V.B{j}.fc1.b", get(f"{vp}.mlp.linear_fc1.bias"))
            packer.add_fp16(f"V.B{j}.fc2.w", get(f"{vp}.mlp.linear_fc2.weight"))
            packer.add_fp32(f"V.B{j}.fc2.b", get(f"{vp}.mlp.linear_fc2.bias"))
            counts["fp16"] += 4
            counts["fp32"] += 8

        # Main vision merger
        packer.add_fp32("V.merger.norm.w", get("visual.merger.norm.weight"))
        packer.add_fp32("V.merger.norm.b", get("visual.merger.norm.bias"))
        packer.add_fp16("V.merger.fc1.w", get("visual.merger.linear_fc1.weight"))
        packer.add_fp32("V.merger.fc1.b", get("visual.merger.linear_fc1.bias"))
        packer.add_fp16("V.merger.fc2.w", get("visual.merger.linear_fc2.weight"))
        packer.add_fp32("V.merger.fc2.b", get("visual.merger.linear_fc2.bias"))
        counts["fp16"] += 2
        counts["fp32"] += 4

        # Active DeepStack mergers (0 -> ViT block 8 -> Text layer 0; 1 -> ViT block 16 -> Text layer 1)
        active_ds = [idx for idx in cfg["vision_config"]["deepstack_visual_indexes"] if idx < vis_depth]
        for d in range(len(active_ds)):
            dp = f"visual.deepstack_merger_list.{d}"
            packer.add_fp32(f"V.ds{d}.norm.w", get(f"{dp}.norm.weight"))
            packer.add_fp32(f"V.ds{d}.norm.b", get(f"{dp}.norm.bias"))
            packer.add_fp16(f"V.ds{d}.fc1.w", get(f"{dp}.linear_fc1.weight"))
            packer.add_fp32(f"V.ds{d}.fc1.b", get(f"{dp}.linear_fc1.bias"))
            packer.add_fp16(f"V.ds{d}.fc2.w", get(f"{dp}.linear_fc2.weight"))
            packer.add_fp32(f"V.ds{d}.fc2.b", get(f"{dp}.linear_fc2.bias"))
            counts["fp16"] += 2
            counts["fp32"] += 4

        # 4. Audio Tower (3x Conv2d + conv_out + 24 windowed Transformer layers + ln_post + proj1/proj2)
        c1w = get("audio_tower.conv2d1.weight").reshape(480, 9)
        packer.add_fp16("A.conv1.w", c1w)
        packer.add_fp32("A.conv1.b", get("audio_tower.conv2d1.bias"))
        # Permute conv2/conv3 from [out_c, in_c, kh, kw] -> [out_c, kh, kw, in_c] -> [480, 4320] for NHWC im2col!
        c2w = get("audio_tower.conv2d2.weight").permute(0, 2, 3, 1).contiguous().reshape(480, 4320)
        packer.add_fp16("A.conv2.w", c2w)
        packer.add_fp32("A.conv2.b", get("audio_tower.conv2d2.bias"))
        c3w = get("audio_tower.conv2d3.weight").permute(0, 2, 3, 1).contiguous().reshape(480, 4320)
        packer.add_fp16("A.conv3.w", c3w)
        packer.add_fp32("A.conv3.b", get("audio_tower.conv2d3.bias"))
        # Permute conv_out [1024, c=480, f=16] -> [1024, f=16, c=480] -> [1024, 7680] for coalesced NHWC gather!
        cout_w = get("audio_tower.conv_out.weight").reshape(1024, 480, 16).permute(0, 2, 1).contiguous().reshape(1024, 7680)
        packer.add_fp16("A.conv_out.w", cout_w)
        counts["fp16"] += 4
        counts["fp32"] += 3

        aud_layers = int(cfg["audio_config"]["encoder_layers"])
        for j in range(aud_layers):
            ap_pfx = f"audio_tower.layers.{j}"
            packer.add_fp32(f"A.L{j}.norm1.w", get(f"{ap_pfx}.self_attn_layer_norm.weight"))
            packer.add_fp32(f"A.L{j}.norm1.b", get(f"{ap_pfx}.self_attn_layer_norm.bias"))
            aqkv_w = torch.cat(
                [
                    get(f"{ap_pfx}.self_attn.q_proj.weight"),
                    get(f"{ap_pfx}.self_attn.k_proj.weight"),
                    get(f"{ap_pfx}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            aqkv_b = torch.cat(
                [
                    get(f"{ap_pfx}.self_attn.q_proj.bias"),
                    get(f"{ap_pfx}.self_attn.k_proj.bias"),
                    get(f"{ap_pfx}.self_attn.v_proj.bias"),
                ],
                dim=0,
            )
            packer.add_fp16(f"A.L{j}.qkv.w", aqkv_w)
            packer.add_fp32(f"A.L{j}.qkv.b", aqkv_b)
            packer.add_fp16(f"A.L{j}.out.w", get(f"{ap_pfx}.self_attn.out_proj.weight"))
            packer.add_fp32(f"A.L{j}.out.b", get(f"{ap_pfx}.self_attn.out_proj.bias"))
            packer.add_fp32(f"A.L{j}.norm2.w", get(f"{ap_pfx}.final_layer_norm.weight"))
            packer.add_fp32(f"A.L{j}.norm2.b", get(f"{ap_pfx}.final_layer_norm.bias"))
            packer.add_fp16(f"A.L{j}.fc1.w", get(f"{ap_pfx}.fc1.weight"))
            packer.add_fp32(f"A.L{j}.fc1.b", get(f"{ap_pfx}.fc1.bias"))
            packer.add_fp16(f"A.L{j}.fc2.w", get(f"{ap_pfx}.fc2.weight"))
            packer.add_fp32(f"A.L{j}.fc2.b", get(f"{ap_pfx}.fc2.bias"))
            counts["fp16"] += 4
            counts["fp32"] += 8

        packer.add_fp32("A.ln_post.w", get("audio_tower.ln_post.weight"))
        packer.add_fp32("A.ln_post.b", get("audio_tower.ln_post.bias"))
        packer.add_fp16("A.proj1.w", get("audio_tower.proj1.weight"))
        packer.add_fp32("A.proj1.b", get("audio_tower.proj1.bias"))
        packer.add_fp16("A.proj2.w", get("audio_tower.proj2.weight"))
        packer.add_fp32("A.proj2.b", get("audio_tower.proj2.bias"))
        counts["fp16"] += 2
        counts["fp32"] += 4

    tc = cfg["text_config"]
    vc = cfg["vision_config"]
    ac = cfg["audio_config"]
    meta = {
        "format": "BIDIRM01",
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "recipe": args.recipe,
        "group_size": GROUP_SIZE,
        "text_config": {
            "hidden_size": int(tc["hidden_size"]),
            "intermediate_size": int(tc["intermediate_size"]),
            "num_hidden_layers": int(tc["num_hidden_layers"]),
            "num_attention_heads": int(tc["num_attention_heads"]),
            "num_key_value_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]),
            "rotary_dim": int(tc["head_dim"]),
            "rms_norm_eps": float(tc["rms_norm_eps"]),
            "vocab_size": int(tc["vocab_size"]),
            "rope_theta": float(tc["rope_theta"]),
            "mrope_section": [int(x) for x in tc["rope_scaling"]["mrope_section"]],
        },
        "vision_config": {
            "depth": int(vc["depth"]),
            "hidden_size": int(vc["hidden_size"]),
            "intermediate_size": int(vc["intermediate_size"]),
            "num_heads": int(vc["num_heads"]),
            "head_dim": int(vc["hidden_size"]) // int(vc["num_heads"]),
            "out_hidden_size": int(vc["out_hidden_size"]),
            "patch_size": int(vc["patch_size"]),
            "spatial_merge_size": int(vc["spatial_merge_size"]),
            "temporal_patch_size": int(vc["temporal_patch_size"]),
            "in_channels": int(vc["in_channels"]),
            "num_position_embeddings": int(vc["num_position_embeddings"]),
            "deepstack_active_indexes": active_ds,
        },
        "audio_config": {
            "encoder_layers": int(ac["encoder_layers"]),
            "d_model": int(ac["d_model"]),
            "encoder_ffn_dim": int(ac["encoder_ffn_dim"]),
            "encoder_attention_heads": int(ac["encoder_attention_heads"]),
            "head_dim": int(ac["d_model"]) // int(ac["encoder_attention_heads"]),
            "num_mel_bins": int(ac["num_mel_bins"]),
            "downsample_hidden_size": int(ac["downsample_hidden_size"]),
            "output_dim": int(ac["output_dim"]),
            "n_window": int(ac["n_window"]),
            "n_window_infer": int(ac["n_window_infer"]),
            "max_source_positions": int(ac["max_source_positions"]),
        },
        "special_tokens": {
            "im_start": 151644,
            "im_end": 151645,
            "pad": 151643,
            "vision_start": 151652,
            "vision_end": 151653,
            "image_pad": 151655,
            "video_pad": 151656,
            "audio_start": 151669,
            "audio_end": 151670,
            "audio_pad": 151676,
        },
    }

    total_bytes = packer.write(out_path, meta)
    digest = sha256_file(out_path)
    elapsed = time.perf_counter() - t0
    print(
        f"Packed {out_path} ({total_bytes / (1024**3):.3f} GiB, {len(packer.entries)} tensors, "
        f"counts={counts}) in {elapsed:.2f}s"
    )
    print(f"SHA256: {digest}")


if __name__ == "__main__":
    main()
