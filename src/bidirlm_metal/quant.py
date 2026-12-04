"""Shared quantization math, recipe definitions, audio I/O, and similarity utilities
for BidirLM-Omni-2.5B-Embedding Metal 4 tooling.
"""

from __future__ import annotations

import hashlib
import json
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

GROUP_SIZE = 32
PAGE_SIZE = 16384
TENSOR_ALIGN = 256
UPSTREAM_REPO = "BidirLM/BidirLM-Omni-2.5B-Embedding"
UPSTREAM_REVISION = "447a6e31be61b84443144afda21374339ce408e6"

RECIPES = (
    "affine_q8_g32",
    "affine_q4_q8_down8_g32",
    "affine_q4_q8_g32",
    "affine_q4_all_g32",
)

RECIPE_SUFFIX = {
    "affine_q8_g32": "q8",
    "affine_q4_q8_down8_g32": "q4_compact",
    "affine_q4_q8_g32": "q4q8",
    "affine_q4_all_g32": "q4_ultra",
}

_PROJ_ALIASES = {
    "q_proj": "attn.qkv",
    "k_proj": "attn.qkv",
    "v_proj": "attn.qkv",
    "o_proj": "attn.o",
    "gate_proj": "mlp.gate",
    "up_proj": "mlp.up",
    "down_proj": "mlp.down",
    "attn.qkv": "attn.qkv",
    "attn.o": "attn.o",
    "mlp.gate": "mlp.gate",
    "mlp.up": "mlp.up",
    "mlp.down": "mlp.down",
}


def use_int8_for_proj(recipe: str, layer_idx: int, proj: str) -> bool:
    """Return True for symmetric int8_g32, False for asymmetric uint4_g32.

    Accepts both packed projection names (`attn.qkv`, `attn.o`, `mlp.gate`, `mlp.up`, `mlp.down`)
    and HuggingFace module names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
    """
    norm = _PROJ_ALIASES.get(proj)
    if norm is None:
        raise ValueError(f"Unknown projection name: {proj}")
    if recipe == "affine_q8_g32":
        return True
    if recipe == "affine_q4_q8_down8_g32":
        if layer_idx in (0, 1, 26, 27):
            return True
        return norm in ("attn.qkv", "attn.o", "mlp.down")
    if recipe == "affine_q4_q8_g32":
        if layer_idx in (0, 27):
            return True
        return norm in ("attn.qkv", "attn.o")
    if recipe == "affine_q4_all_g32":
        return layer_idx in (0, 27)
    raise ValueError(f"Unknown recipe: {recipe}")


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 0.0


def row_cosines(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (overall_flat_cosine, worst_row_cosine)."""
    flat = cosine_1d(a, b)
    a2 = a.astype(np.float64).reshape(-1, a.shape[-1])
    b2 = b.astype(np.float64).reshape(-1, b.shape[-1])
    dots = np.sum(a2 * b2, axis=-1)
    norms = np.linalg.norm(a2, axis=-1) * np.linalg.norm(b2, axis=-1) + 1e-12
    rc = dots / norms
    return flat, float(np.min(rc))


def read_bidirmetal_manifest(path: Path) -> dict[str, Any]:
    """Read the JSON header manifest from a BIDIRM01 archive."""
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != b"BIDIRM01":
            raise ValueError(f"Invalid .bidirmetal magic in {path}: {magic!r}")
        header_len, _data_off, _total_bytes = struct.unpack("<QQQ", f.read(24))
        raw = f.read(header_len)
    return json.loads(raw.decode("utf-8"))
