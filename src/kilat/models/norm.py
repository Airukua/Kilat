import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_NATIVE_RMS_NORM = hasattr(F, "rms_norm")


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Normalizes the input tensor along the last dimension by dividing by the
    root mean square of its elements, then applies a learnable per-dimension
    scale. Uses PyTorch's fused native ``F.rms_norm`` on CUDA (and CPU for
    non-FP16/FP64) while preserving explicit FP32 variance upcast for CPU FP16
    overflow protection and exact FP64 for ``torch.autograd.gradcheck``.
    """

    def __init__(self, normalized_shape, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_NATIVE_RMS_NORM and x.dtype != torch.float64 and (x.is_cuda or x.dtype != torch.float16):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_up = x.to(compute_dtype)
        variance = x_up.pow(2).mean(dim=-1, keepdim=True)
        x_normed = (x_up * torch.rsqrt(variance + self.eps)).to(x.dtype)
        return x_normed * self.weight
