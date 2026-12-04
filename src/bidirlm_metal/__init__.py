"""BidirLM-Omni-2.5B-Embedding Metal 4 Python tooling (oracle, quantization gate, weight packer, bundler)."""

from bidirlm_metal.quant import (
    GROUP_SIZE,
    PAGE_SIZE,
    RECIPES,
    RECIPE_SUFFIX,
    TENSOR_ALIGN,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    cosine_1d,
    load_wav_float32,
    qdq_int8_g32,
    qdq_int8_row,
    qdq_uint4_g32,
    quant_int8_g32,
    quant_int8_row,
    quant_uint4_g32,
    read_bidirmetal_manifest,
    row_cosines,
    sha256_file,
    use_int8_for_proj,
)

__version__ = "0.2.0"

__all__ = [
    "GROUP_SIZE",
    "PAGE_SIZE",
    "RECIPES",
    "RECIPE_SUFFIX",
    "TENSOR_ALIGN",
    "UPSTREAM_REPO",
    "UPSTREAM_REVISION",
    "__version__",
    "cosine_1d",
    "load_wav_float32",
    "qdq_int8_g32",
    "qdq_int8_row",
    "qdq_uint4_g32",
    "quant_int8_g32",
    "quant_int8_row",
    "quant_uint4_g32",
    "read_bidirmetal_manifest",
    "row_cosines",
    "sha256_file",
    "use_int8_for_proj",
]
