"""Canonical Triton and reference kernels for Kilat models."""

from kilat.models.kernels.chunked_ce import (
    ChunkedLinearCrossEntropyFunction,
    chunked_linear_cross_entropy,
)
from kilat.models.kernels.flash_decay import (
    HAS_TRITON,
    ChunkedFlashDecayBNHDFunction,
    FlashDecayFunction,
    _cpu_global_decay,
    _reference_global_decay_fp64,
    compute_decay_normalizer_from_logit,
    flash_decay_fwd_kernel,
    triton_global_decay,
    triton_global_decay_bnhd,
)
from kilat.models.kernels.flash_mla import (
    TritonFlashMLAFunction,
    can_use_triton_flash_mla,
    triton_flash_mla,
)
from kilat.models.kernels.swiglu import (
    TritonSiLUMulPairFunction,
    triton_silu_mul,
)

__all__ = [
    "HAS_TRITON",
    "FlashDecayFunction",
    "ChunkedFlashDecayBNHDFunction",
    "flash_decay_fwd_kernel",
    "triton_global_decay",
    "triton_global_decay_bnhd",
    "compute_decay_normalizer_from_logit",
    "_cpu_global_decay",
    "_reference_global_decay_fp64",
    "TritonFlashMLAFunction",
    "can_use_triton_flash_mla",
    "triton_flash_mla",
    "ChunkedLinearCrossEntropyFunction",
    "chunked_linear_cross_entropy",
    "TritonSiLUMulPairFunction",
    "triton_silu_mul",
]
