"""Fused Triton SiLU-Multiply activation kernel for SwiGLU and DeepSeekMoE.

Fuses ``F.silu(gate) * up`` forward and backward into a single elementwise kernel
on CUDA BF16/FP16 while keeping separate ``gate`` and ``up`` tensors for 100%
``state_dict`` compatibility with existing Kilat checkpoints.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from .flash_decay import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _silu_mul_pair_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_pair_bwd_kernel(
        gate_ptr,
        up_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dout * silu_g
        dg = dout * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_ptr + offs, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + offs, du.to(dup_ptr.dtype.element_ty), mask=mask)

else:  # pragma: no cover
    _silu_mul_pair_fwd_kernel = None  # type: ignore[assignment]
    _silu_mul_pair_bwd_kernel = None  # type: ignore[assignment]


class TritonSiLUMulPairFunction(torch.autograd.Function):
    """Differentiable fused ``silu(gate) * up`` over two matching tensors."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        n_elements = g_c.numel()
        if n_elements > 0:
            block = 1024
            grid = (triton.cdiv(n_elements, block),)
            _silu_mul_pair_fwd_kernel[grid](g_c, u_c, out, n_elements, BLOCK=block)
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g_c, u_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        n_elements = g_c.numel()
        if n_elements > 0:
            block = 1024
            grid = (triton.cdiv(n_elements, block),)
            _silu_mul_pair_bwd_kernel[grid](g_c, u_c, dout_c, dg, du, n_elements, BLOCK=block)
        return dg, du


def triton_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up``, using fused Triton kernel on eager CUDA BF16/FP16.

    Under ``torch.compile``, delegates directly to ``F.silu(gate) * up`` so Inductor
    fuses the pointwise op natively with zero graph break and zero triton_kernel_wrap overhead.
    """
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if (
        HAS_TRITON
        and not is_compiling
        and gate.is_cuda
        and up.is_cuda
        and gate.dtype == up.dtype
        and gate.dtype in (torch.bfloat16, torch.float16)
    ):
        out: torch.Tensor = TritonSiLUMulPairFunction.apply(gate, up)
        return out
    return F.silu(gate) * up
