"""Single-Pass Fused Chunked Linear Cross-Entropy for Kilat.

Avoids materializing the full ``(B, N, V)`` logits tensor during training by
projecting hidden states against ``lm_head.weight`` in token chunks of size
``chunk_size`` and computing exact FP32/FP64 NLL, optional PaLM z-loss, and
chunked analytical gradients in a single pass.

On CUDA BF16/FP16 with Triton available, uses a fused in-place Triton CE kernel
with transparent 64-aligned vocab padding (zero ``state_dict`` / ``vocab_size``
changes) that eliminates ``torch.autograd.grad`` overhead and cuts chunk HBM
traffic and peak VRAM in half.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .flash_decay import HAS_TRITON, tl, triton


def _resolve_amp_dtype(tensor: torch.Tensor) -> torch.dtype:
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


if HAS_TRITON:

    @triton.jit
    def _fused_ce_inplace_kernel(
        logits_ptr,
        labels_ptr,
        nll_ptr,
        z_ptr,
        inv_valid_ptr,
        stride_row,
        V,
        V_pad,
        ignore_index,
        z_loss_coef,
        HAS_Z: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused online log-sum-exp CE (+ optional PaLM z-loss) + in-place dlogits.

        Uses strict ``tl.float32`` scalar accumulators for Triton 3.2/3.3+ safety
        and zeroes any alignment padding columns ``[V .. V_pad - 1]`` in-place so
        subsequent ``dlogits @ W_pad`` and ``dlogits.T @ X`` GEMMs are exact.
        """
        row = tl.program_id(0)
        y = tl.load(labels_ptr + row)
        row_ptr = logits_ptr + row * stride_row
        zero_f32 = tl.full((), 0.0, dtype=tl.float32)

        if (y == ignore_index) or (y < 0) or (y >= V):
            for off in range(0, V_pad, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                tl.store(
                    row_ptr + cols,
                    zero_f32.to(logits_ptr.dtype.element_ty),
                    mask=cols < V_pad,
                )
            tl.store(nll_ptr + row, zero_f32)
            if HAS_Z:
                tl.store(z_ptr + row, zero_f32)
            return

        m = tl.full((), -float("inf"), dtype=tl.float32)
        s = tl.full((), 0.0, dtype=tl.float32)
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            x = tl.load(row_ptr + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m, m_blk)
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new

        lse = m + tl.log(s)
        y_logit = tl.load(row_ptr + y).to(tl.float32)
        tl.store(nll_ptr + row, lse - y_logit)

        inv_valid = tl.load(inv_valid_ptr).to(tl.float32)
        z_scale = tl.full((), 0.0, dtype=tl.float32)
        if HAS_Z:
            tl.store(z_ptr + row, lse * lse)
            z_scale = tl.full((), 2.0, dtype=tl.float32) * z_loss_coef * lse

        grad_coeff = (tl.full((), 1.0, dtype=tl.float32) + z_scale) * inv_valid
        for off in range(0, V_pad, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            in_v = cols < V
            x = tl.load(row_ptr + cols, mask=in_v, other=-float("inf")).to(tl.float32)
            p = tl.exp(x - lse)
            g = tl.where(
                in_v,
                p * grad_coeff - tl.where(cols == y, inv_valid, zero_f32),
                zero_f32,
            )
            tl.store(
                row_ptr + cols,
                g.to(logits_ptr.dtype.element_ty),
                mask=cols < V_pad,
            )

else:  # pragma: no cover
    _fused_ce_inplace_kernel = None  # type: ignore[assignment]


class ChunkedLinearCrossEntropyFunction(torch.autograd.Function):
    """Single-pass chunked causal linear + cross-entropy (+ optional PaLM z-loss)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        z_loss_coef: float = 0.0,
        chunk_size: int = 4096,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = hidden.shape
        V = weight.shape[0]
        compute_dtype = _resolve_amp_dtype(hidden)
        loss_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        need_gx = ctx.needs_input_grad[0]
        need_gw = ctx.needs_input_grad[1]
        need_grad = need_gx or need_gw
        ctx.hidden_dtype = hidden.dtype

        if N <= 1:
            zero = torch.zeros((), device=hidden.device, dtype=loss_dtype)
            zero_tok = torch.zeros((), device=hidden.device, dtype=torch.long)
            gh = torch.zeros_like(hidden) if need_gx else None
            gw = torch.zeros_like(weight) if need_gw else None
            ctx.save_for_backward(gh, gw)
            ctx.mark_non_differentiable(zero, zero_tok)
            return zero.clone(), zero.detach(), zero.detach(), zero.detach(), zero_tok

        x_flat = hidden[:, :-1, :].reshape(-1, D)
        if x_flat.dtype != compute_dtype:
            x_flat = x_flat.to(compute_dtype)
        y_flat = labels[:, 1:].reshape(-1).contiguous()
        total_tokens = x_flat.shape[0]
        w_cast = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)

        valid_tokens = (y_flat != ignore_index).sum()
        safe_denom = valid_tokens.clamp(min=1).to(loss_dtype)
        inv_valid = 1.0 / safe_denom

        total_nll = torch.zeros((), device=hidden.device, dtype=loss_dtype)
        total_z_sum = torch.zeros((), device=hidden.device, dtype=loss_dtype)

        use_triton_inplace = (
            HAS_TRITON
            and need_grad
            and hidden.is_cuda
            and compute_dtype in (torch.bfloat16, torch.float16)
        )

        if use_triton_inplace:
            # Transparent 64-column vocab alignment for Tensor Core cuBLAS epilogue
            # (e.g. GPT-2 V=50257 -> V_pad=50304) with zero state_dict changes.
            v_pad = ((V + 63) // 64) * 64
            w_pad = F.pad(w_cast, (0, 0, 0, v_pad - V)) if v_pad > V else w_cast
            grad_x_flat: Optional[torch.Tensor] = (
                torch.empty((total_tokens, D), device=hidden.device, dtype=compute_dtype)
                if need_gx
                else None
            )
            grad_w_pad: Optional[torch.Tensor] = (
                torch.zeros((v_pad, D), device=weight.device, dtype=weight.dtype)
                if need_gw
                else None
            )
            block_v = min(4096, triton.next_power_of_2(max(128, V)))
            num_warps = 8 if block_v >= 2048 else 4
            has_z = z_loss_coef > 0.0

            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                c_len = end - start
                x_c = x_flat[start:end]
                y_c = y_flat[start:end]
                logits_c = F.linear(x_c, w_pad)
                nll_buf = torch.empty((c_len,), device=hidden.device, dtype=torch.float32)
                z_buf = torch.empty((c_len,), device=hidden.device, dtype=torch.float32) if has_z else nll_buf

                _fused_ce_inplace_kernel[(c_len,)](
                    logits_c,
                    y_c,
                    nll_buf,
                    z_buf,
                    inv_valid,
                    logits_c.stride(0),
                    V,
                    v_pad,
                    ignore_index,
                    float(z_loss_coef),
                    HAS_Z=has_z,
                    BLOCK_V=block_v,
                    num_warps=num_warps,
                )
                total_nll = total_nll + nll_buf.sum()
                if has_z:
                    total_z_sum = total_z_sum + z_buf.sum()

                if grad_x_flat is not None:
                    grad_x_flat[start:end] = logits_c @ w_pad
                if grad_w_pad is not None:
                    dw_c = logits_c.t() @ x_c
                    grad_w_pad.add_(dw_c if dw_c.dtype == grad_w_pad.dtype else dw_c.to(grad_w_pad.dtype))
                del logits_c

            grad_w: Optional[torch.Tensor] = (
                (grad_w_pad[:V].contiguous() if v_pad > V else grad_w_pad)
                if grad_w_pad is not None
                else None
            )
        else:
            grad_x_flat = (
                torch.empty((total_tokens, D), device=hidden.device, dtype=compute_dtype)
                if need_gx
                else None
            )
            grad_w = torch.zeros_like(weight) if need_gw else None

            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                x_c = x_flat[start:end]
                y_c = y_flat[start:end]
                logits_c = F.linear(x_c, w_cast)

                if need_grad:
                    with torch.enable_grad():
                        logits_leaf = logits_c.detach().requires_grad_(True)
                        nll_vec = F.cross_entropy(
                            logits_leaf,
                            y_c,
                            ignore_index=ignore_index,
                            reduction="none",
                        )
                        nll_c = nll_vec.to(loss_dtype).sum()
                        if z_loss_coef > 0.0:
                            log_z = torch.logsumexp(logits_leaf.to(loss_dtype), dim=-1)
                            active_mask = (y_c != ignore_index).to(loss_dtype)
                            z_sum_c = (log_z.pow(2) * active_mask).sum()
                            chunk_loss = (nll_c + z_loss_coef * z_sum_c) * inv_valid
                        else:
                            z_sum_c = None
                            chunk_loss = nll_c * inv_valid
                        (dlogits_c,) = torch.autograd.grad(chunk_loss, logits_leaf)

                    total_nll = total_nll + nll_c.detach()
                    if z_sum_c is not None:
                        total_z_sum = total_z_sum + z_sum_c.detach()
                    del logits_c, logits_leaf, nll_vec

                    dlogits_cast = dlogits_c if dlogits_c.dtype == w_cast.dtype else dlogits_c.to(w_cast.dtype)
                    if grad_x_flat is not None:
                        grad_x_flat[start:end] = dlogits_cast @ w_cast
                    if grad_w is not None:
                        dw_c = dlogits_cast.t() @ x_c
                        grad_w.add_(dw_c if dw_c.dtype == grad_w.dtype else dw_c.to(grad_w.dtype))
                    del dlogits_c, dlogits_cast
                else:
                    nll_c = F.cross_entropy(
                        logits_c,
                        y_c,
                        ignore_index=ignore_index,
                        reduction="none",
                    ).to(loss_dtype).sum()
                    total_nll = total_nll + nll_c
                    if z_loss_coef > 0.0:
                        log_z = torch.logsumexp(logits_c.to(loss_dtype), dim=-1)
                        active_mask = (y_c != ignore_index).to(loss_dtype)
                        total_z_sum = total_z_sum + (log_z.pow(2) * active_mask).sum()

        ce_loss_up = total_nll * inv_valid
        z_loss_up = (z_loss_coef * total_z_sum * inv_valid) if z_loss_coef > 0.0 else (ce_loss_up * 0.0)
        total_loss = ce_loss_up + z_loss_up

        if grad_x_flat is not None:
            grad_hidden: Optional[torch.Tensor] = torch.zeros(
                (B, N, D), device=hidden.device, dtype=grad_x_flat.dtype
            )
            grad_hidden[:, :-1, :] = grad_x_flat.view(B, N - 1, D)
        else:
            grad_hidden = None

        ctx.save_for_backward(grad_hidden, grad_w)
        ce_det = ce_loss_up.detach()
        z_det = z_loss_up.detach()
        nll_det = total_nll.detach()
        valid_det = valid_tokens.detach()
        ctx.mark_non_differentiable(ce_det, z_det, nll_det, valid_det)
        return total_loss, ce_det, z_det, nll_det, valid_det

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, *_unused):
        grad_hidden, grad_w = ctx.saved_tensors
        if grad_hidden is not None:
            gh_scaled = grad_hidden * grad_loss.to(grad_hidden.dtype)
            gh = gh_scaled if gh_scaled.dtype == ctx.hidden_dtype else gh_scaled.to(ctx.hidden_dtype)
        else:
            gh = None
        gw = grad_w * grad_loss.to(grad_w.dtype) if grad_w is not None else None
        return gh, gw, None, None, None, None


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    z_loss_coef: float = 0.0,
    chunk_size: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute causal shifted cross-entropy (+ optional z-loss) directly from final
    hidden states and ``lm_head.weight`` without allocating ``(B, N, V)`` logits.

    Returns ``(total_loss, ce_loss_det, z_loss_det, nll_sum_det, valid_tokens_det)``.
    """
    return ChunkedLinearCrossEntropyFunction.apply(
        hidden,
        weight,
        labels,
        ignore_index,
        float(z_loss_coef),
        int(chunk_size),
    )
