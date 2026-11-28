"""Fused Triton SiLU-Multiply activation kernels for SwiGLU and DeepSeekMoE.

Provides:
- ``triton_silu_mul(gate, up)``: Fuses ``F.silu(gate) * up`` over two separate tensors
  (dense SwiGLU & shared experts).
- ``triton_silu_mul_fused(gate_up)``: Zero-copy 2D strided fused ``silu(gate) * up``
  directly over a packed ``(..., 2 * H)`` tensor from fused ``gate_up_proj`` (3D MoE).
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
        dg = dout * u * sig * (tl.full((), 1.0, dtype=tl.float32) + g * (tl.full((), 1.0, dtype=tl.float32) - sig))
        tl.store(dgate_ptr + offs, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + offs, du.to(dup_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_fused_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        stride_in_row,
        stride_out_row,
        H,
        BLOCK_H: tl.constexpr,
    ):
        """Zero-copy strided forward over packed ``(N_rows, 2 * H)`` -> ``(N_rows, H)``."""
        row = tl.program_id(0)
        in_row = gate_up_ptr + row * stride_in_row
        out_row = out_ptr + row * stride_out_row
        for off in range(0, H, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < H
            g = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(in_row + H + cols, mask=mask, other=0.0).to(tl.float32)
            out = (g * tl.sigmoid(g)) * u
            tl.store(out_row + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_fused_bwd_kernel(
        gate_up_ptr,
        dout_ptr,
        dgate_up_ptr,
        stride_in_row,
        stride_out_row,
        H,
        BLOCK_H: tl.constexpr,
    ):
        """Zero-copy strided backward producing packed ``(N_rows, 2 * H)`` gradients."""
        row = tl.program_id(0)
        in_row = gate_up_ptr + row * stride_in_row
        dout_row = dout_ptr + row * stride_out_row
        din_row = dgate_up_ptr + row * stride_in_row
        one_f32 = tl.full((), 1.0, dtype=tl.float32)
        for off in range(0, H, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < H
            g = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(in_row + H + cols, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_row + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            du = dout * silu_g
            dg = dout * u * sig * (one_f32 + g * (one_f32 - sig))
            tl.store(din_row + cols, dg.to(dgate_up_ptr.dtype.element_ty), mask=mask)
            tl.store(din_row + H + cols, du.to(dgate_up_ptr.dtype.element_ty), mask=mask)

else:  # pragma: no cover
    _silu_mul_pair_fwd_kernel = None  # type: ignore[assignment]
    _silu_mul_pair_bwd_kernel = None  # type: ignore[assignment]
    _silu_mul_fused_fwd_kernel = None  # type: ignore[assignment]
    _silu_mul_fused_bwd_kernel = None  # type: ignore[assignment]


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
            _silu_mul_pair_fwd_kernel[grid](g_c, u_c, out, n_elements, BLOCK=block, num_warps=8)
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
            _silu_mul_pair_bwd_kernel[grid](g_c, u_c, dout_c, dg, du, n_elements, BLOCK=block, num_warps=8)
        return dg, du


class TritonSiLUMulFusedFunction(torch.autograd.Function):
    """Differentiable zero-copy strided ``silu(gate) * up`` over packed ``(..., 2 * H)``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        gu_c = gate_up.contiguous()
        orig_shape = gu_c.shape
        two_h = orig_shape[-1]
        h = two_h // 2
        gu_2d = gu_c.view(-1, two_h)
        n_rows = gu_2d.shape[0]
        out_2d = torch.empty((n_rows, h), device=gu_c.device, dtype=gu_c.dtype)
        if n_rows > 0 and h > 0:
            block_h = min(2048, triton.next_power_of_2(max(64, h)))
            num_warps = 8 if block_h >= 1024 else 4
            _silu_mul_fused_fwd_kernel[(n_rows,)](
                gu_2d,
                out_2d,
                gu_2d.stride(0),
                out_2d.stride(0),
                h,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        ctx.save_for_backward(gu_c)
        return out_2d.view(*orig_shape[:-1], h)

    @staticmethod
    def backward(ctx, dout: torch.Tensor) -> Tuple[torch.Tensor]:
        (gu_c,) = ctx.saved_tensors
        orig_shape = gu_c.shape
        two_h = orig_shape[-1]
        h = two_h // 2
        gu_2d = gu_c.view(-1, two_h)
        dout_2d = dout.contiguous().view(-1, h)
        n_rows = gu_2d.shape[0]
        dgu_2d = torch.empty_like(gu_2d)
        if n_rows > 0 and h > 0:
            block_h = min(2048, triton.next_power_of_2(max(64, h)))
            num_warps = 8 if block_h >= 1024 else 4
            _silu_mul_fused_bwd_kernel[(n_rows,)](
                gu_2d,
                dout_2d,
                dgu_2d,
                gu_2d.stride(0),
                dout_2d.stride(0),
                h,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        return (dgu_2d.view(orig_shape),)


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


def triton_silu_mul_fused(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` from packed ``(..., 2 * H)`` with zero intermediate copies."""
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if (
        HAS_TRITON
        and not is_compiling
        and gate_up.is_cuda
        and gate_up.dtype in (torch.bfloat16, torch.float16)
    ):
        out: torch.Tensor = TritonSiLUMulFusedFunction.apply(gate_up)
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up
