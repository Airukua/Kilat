from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_NATIVE_RMS_NORM = hasattr(F, "rms_norm")


def resolve_amp_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Resolve active CUDA/CPU autocast dtype while preserving FP64 for gradcheck."""
    if tensor.dtype == torch.float64:
        return torch.float64
    dev_type = tensor.device.type
    try:
        is_amp = torch.is_autocast_enabled(dev_type)
    except TypeError:
        is_amp = torch.is_autocast_enabled() if dev_type == "cuda" else False
    if is_amp:
        if hasattr(torch, "get_autocast_dtype"):
            return torch.get_autocast_dtype(dev_type)
        return torch.get_autocast_gpu_dtype()
    return tensor.dtype


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Normalizes the input tensor along the last dimension by dividing by the
    root mean square of its elements, then applies a learnable per-dimension
    scale. Acts as a single-source AMP boundary: computes variance in FP32
    (preserving FP64 for ``torch.autograd.gradcheck`` and CPU FP16 overflow
    safety) and emits the active autocast dtype (``bf16``/``fp16``) on CUDA
    so downstream Attention, MoE, and LM-head modules never leak into FP32.
    """

    def __init__(self, normalized_shape, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = resolve_amp_dtype(x)
        if _HAS_NATIVE_RMS_NORM and x.dtype != torch.float64 and (x.is_cuda or x.dtype != torch.float16):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            out = F.rms_norm(x, (x.shape[-1],), w, self.eps)
            return out if out.dtype == out_dtype else out.to(out_dtype)
        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_up = x.to(compute_dtype)
        variance = x_up.pow(2).mean(dim=-1, keepdim=True)
        x_normed = (x_up * torch.rsqrt(variance + self.eps)).to(out_dtype)
        w_out = self.weight if self.weight.dtype == out_dtype else self.weight.to(out_dtype)
        return x_normed * w_out
