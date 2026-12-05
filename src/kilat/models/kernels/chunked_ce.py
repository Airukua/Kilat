"""Single-Pass Fused Chunked Linear Cross-Entropy for Kilat.

Avoids materializing the full ``(B, N, V)`` logits tensor during training and
evaluation by projecting hidden states against ``lm_head.weight`` in token
chunks of size ``chunk_size`` and computing exact FP32/FP64 NLL, optional PaLM
z-loss, and chunked analytical gradients in a single pass.

On CUDA BF16 with Triton available, uses a fused in-place Triton CE kernel
with transparent 64-aligned vocab padding (zero ``state_dict`` / ``vocab_size``
changes), preallocated reusable chunk buffers, and cuBLAS ``addmm(..., out_dtype=fp32)``
weight-gradient accumulation on SM >= 8.0. FP16 autocast is promoted to an FP32
loss region (see ``_resolve_loss_compute_dtype``).
"""
from __future__ import annotations

import inspect
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ..norm import resolve_amp_dtype
from .flash_decay import HAS_TRITON, tl, triton

_ADDMM_SUPPORTS_OUT_DTYPE = False
try:
    _ADDMM_SUPPORTS_OUT_DTYPE = "out_dtype" in inspect.signature(torch.addmm).parameters
except (TypeError, ValueError):
    _ADDMM_SUPPORTS_OUT_DTYPE = hasattr(torch, "addmm")


def _can_use_addmm_fp32_out(device: torch.device, weight_dtype: torch.dtype, act_dtype: torch.dtype) -> bool:
    """Return True on CUDA SM >= 8.0 when fused BF16/FP16 -> FP32 addmm is supported."""
    if not _ADDMM_SUPPORTS_OUT_DTYPE or device.type != "cuda":
        return False
    if weight_dtype != torch.float32 or act_dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8
    except Exception:
        return False


def _resolve_loss_compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    """AMP dtype for the loss region, with FP16 promoted to FP32.

    Mean-reduced dlogits are ~1/(T*V) (~2e-8 at T=1024, V=50257), below half the
    smallest FP16 subnormal, and GradScaler's scale is only applied in backward:
    storing them in FP16 silently zeroes most head/embedding gradients.
    """
    dtype = resolve_amp_dtype(hidden)
    return torch.float32 if dtype == torch.float16 else dtype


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
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused online log-sum-exp CE (+ optional PaLM z-loss) + optional in-place dlogits.

        Uses strict ``tl.float32`` scalar accumulators for Triton 3.2/3.3+ safety
        and zeroes any alignment padding columns ``[V .. V_pad - 1]`` in-place when
        ``COMPUTE_GRAD`` is True so subsequent ``dlogits @ W_pad`` and ``dlogits.T @ X``
        GEMMs are exact.
        """
        row = tl.program_id(0)
        y = tl.load(labels_ptr + row)
        row_ptr = logits_ptr + row * stride_row
        zero_f32 = tl.full((), 0.0, dtype=tl.float32)

        if (y == ignore_index) or (y < 0) or (y >= V):
            if COMPUTE_GRAD:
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

        z_scale = tl.full((), 0.0, dtype=tl.float32)
        if HAS_Z:
            tl.store(z_ptr + row, lse * lse)
            z_scale = tl.full((), 2.0, dtype=tl.float32) * z_loss_coef * lse

        if not COMPUTE_GRAD:
            return

        inv_valid = tl.load(inv_valid_ptr).to(tl.float32)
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


def _chunked_ce_forward_impl(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    z_loss_coef: float,
    chunk_size: int,
    compute_dtype: torch.dtype,
    need_gx: bool,
    need_gw: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Core functional implementation returning fresh tensors (custom_op & autograd safe)."""
    # Operands are cast to compute_dtype explicitly; outer autocast must not re-cast them
    # (would turn the FP16->FP32 promoted loss region back into FP16 matmuls).
    with torch.autocast(hidden.device.type, enabled=False):
        return _chunked_ce_forward_body(
            hidden, weight, labels, ignore_index, z_loss_coef, chunk_size, compute_dtype, need_gx, need_gw
        )


def _chunked_ce_forward_body(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    z_loss_coef: float,
    chunk_size: int,
    compute_dtype: torch.dtype,
    need_gx: bool,
    need_gw: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, N, D = hidden.shape
    V = weight.shape[0]
    loss_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    need_grad = need_gx or need_gw
    empty_gx = hidden.new_empty((0,), dtype=compute_dtype)
    empty_gw = weight.new_empty((0,), dtype=weight.dtype)

    if N <= 1:
        zero = torch.zeros((), device=hidden.device, dtype=loss_dtype)
        zero_tok = torch.zeros((), device=hidden.device, dtype=torch.long)
        gh = torch.zeros((B, N, D), device=hidden.device, dtype=compute_dtype) if need_gx else empty_gx
        gw = torch.zeros_like(weight) if need_gw else empty_gw
        return zero.clone(), zero.clone(), zero.clone(), zero.clone(), zero_tok, gh, gw

    x_flat = hidden[:, :-1, :].reshape(-1, D)
    if x_flat.dtype != compute_dtype:
        x_flat = x_flat.to(compute_dtype)
    y_flat = labels[:, 1:].reshape(-1).contiguous()
    total_tokens = x_flat.shape[0]
    w_cast = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)

    valid_tokens = (y_flat != ignore_index).sum()
    safe_denom = valid_tokens.clamp(min=1).to(loss_dtype)
    inv_valid = 1.0 / safe_denom

    use_triton_path = (
        HAS_TRITON
        and hidden.is_cuda
        and compute_dtype in (torch.bfloat16, torch.float16)
    )

    if use_triton_path:
        # Transparent 64-column vocab alignment for Tensor Core cuBLAS epilogue
        # (e.g. GPT-2 V=50257 -> V_pad=50304) with zero state_dict changes.
        v_pad = ((V + 63) // 64) * 64
        w_pad = F.pad(w_cast, (0, 0, 0, v_pad - V)) if v_pad > V else w_cast
        w_pad_t = w_pad.t()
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
        use_addmm = need_gw and _can_use_addmm_fp32_out(weight.device, weight.dtype, compute_dtype)

        # Preallocate reusable chunk logits + per-token loss buffers (zero loop alloc churn)
        max_chunk = min(chunk_size, total_tokens)
        logits_buf = torch.empty((max_chunk, v_pad), device=hidden.device, dtype=compute_dtype)
        nll_all = torch.empty((total_tokens,), device=hidden.device, dtype=torch.float32)
        z_all = torch.empty((total_tokens,), device=hidden.device, dtype=torch.float32) if has_z else nll_all

        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            c_len = end - start
            x_c = x_flat[start:end]
            y_c = y_flat[start:end]
            logits_c = logits_buf[:c_len]
            torch.mm(x_c, w_pad_t, out=logits_c)

            _fused_ce_inplace_kernel[(c_len,)](
                logits_c,
                y_c,
                nll_all[start:end],
                z_all[start:end],
                inv_valid,
                logits_c.stride(0),
                V,
                v_pad,
                ignore_index,
                float(z_loss_coef),
                HAS_Z=has_z,
                COMPUTE_GRAD=need_grad,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )

            if grad_x_flat is not None:
                torch.mm(logits_c, w_pad, out=grad_x_flat[start:end])
            if grad_w_pad is not None:
                if use_addmm:
                    try:
                        torch.addmm(
                            grad_w_pad,
                            logits_c.t(),
                            x_c,
                            out_dtype=torch.float32,
                            out=grad_w_pad,
                        )
                    except (TypeError, RuntimeError):
                        use_addmm = False
                        grad_w_pad.add_(logits_c.t() @ x_c)
                else:
                    # Mixed-dtype in-place add avoids allocating a temporary FP32 copy of dw_c
                    grad_w_pad.add_(logits_c.t() @ x_c)

        total_nll = nll_all.sum().to(loss_dtype)
        total_z_sum = z_all.sum().to(loss_dtype) if has_z else torch.zeros((), device=hidden.device, dtype=loss_dtype)
        if grad_w_pad is None:
            grad_w_out = empty_gw
        elif v_pad > V:
            grad_w_out = grad_w_pad[:V].contiguous()
        else:
            grad_w_out = grad_w_pad
    else:
        # Pure PyTorch analytical path (CPU, FP32, FP64 gradcheck, or non-Triton builds).
        # Analytical softmax gradient avoids nested torch.autograd.grad (opcheck/compile safe).
        total_nll = torch.zeros((), device=hidden.device, dtype=loss_dtype)
        total_z_sum = torch.zeros((), device=hidden.device, dtype=loss_dtype)
        grad_x_flat = (
            torch.empty((total_tokens, D), device=hidden.device, dtype=compute_dtype)
            if need_gx
            else None
        )
        grad_w_acc: Optional[torch.Tensor] = torch.zeros_like(weight) if need_gw else None

        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            x_c = x_flat[start:end]
            y_c = y_flat[start:end]
            logits_c = F.linear(x_c, w_cast)
            logits_up = logits_c.to(loss_dtype)
            active = y_c != ignore_index
            safe_y = torch.where(active, y_c, torch.zeros_like(y_c))
            log_z = torch.logsumexp(logits_up, dim=-1)
            target_logits = logits_up.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1)
            active_f = active.to(loss_dtype)
            nll_c = ((log_z - target_logits) * active_f).sum()
            total_nll = total_nll + nll_c
            if z_loss_coef > 0.0:
                total_z_sum = total_z_sum + (log_z.pow(2) * active_f).sum()

            if need_grad:
                probs = torch.exp(logits_up - log_z.unsqueeze(-1))
                z_factor = (
                    (1.0 + 2.0 * z_loss_coef * log_z) if z_loss_coef > 0.0 else torch.ones_like(log_z)
                )
                dlogits_up = probs * (z_factor * active_f).unsqueeze(-1)
                dlogits_up.scatter_add_(
                    dim=-1,
                    index=safe_y.unsqueeze(-1),
                    src=(-active_f).unsqueeze(-1),
                )
                dlogits_up.mul_(inv_valid)
                dlogits_cast = dlogits_up if dlogits_up.dtype == w_cast.dtype else dlogits_up.to(w_cast.dtype)
                if grad_x_flat is not None:
                    grad_x_flat[start:end] = dlogits_cast @ w_cast
                if grad_w_acc is not None:
                    grad_w_acc.add_(dlogits_cast.t() @ x_c)

        grad_w_out = grad_w_acc if grad_w_acc is not None else empty_gw

    ce_loss_up = total_nll * inv_valid
    z_loss_up = (z_loss_coef * total_z_sum * inv_valid) if z_loss_coef > 0.0 else (ce_loss_up * 0.0)
    total_loss = ce_loss_up + z_loss_up

    if grad_x_flat is not None:
        grad_hidden_out = torch.zeros((B, N, D), device=hidden.device, dtype=grad_x_flat.dtype)
        grad_hidden_out[:, :-1, :] = grad_x_flat.view(B, N - 1, D)
    else:
        grad_hidden_out = empty_gx

    return (
        total_loss,
        ce_loss_up.detach().clone(),
        z_loss_up.detach().clone(),
        total_nll.detach().clone(),
        valid_tokens.detach().clone(),
        grad_hidden_out,
        grad_w_out,
    )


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
        compute_dtype = _resolve_loss_compute_dtype(hidden)
        need_gx = ctx.needs_input_grad[0]
        need_gw = ctx.needs_input_grad[1]
        ctx.hidden_dtype = hidden.dtype
        ctx.need_gx = need_gx
        ctx.need_gw = need_gw

        total_loss, ce_det, z_det, nll_det, valid_det, grad_hidden, grad_w = _chunked_ce_forward_impl(
            hidden,
            weight,
            labels,
            ignore_index,
            float(z_loss_coef),
            int(chunk_size),
            compute_dtype,
            need_gx,
            need_gw,
        )
        ctx.save_for_backward(
            grad_hidden if need_gx else None,
            grad_w if need_gw else None,
        )
        ctx.mark_non_differentiable(ce_det, z_det, nll_det, valid_det)
        return total_loss, ce_det, z_det, nll_det, valid_det

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, *_unused):
        grad_hidden, grad_w = ctx.saved_tensors
        # Scale in grad_loss.dtype (FP32/FP64) BEFORE casting to hidden_dtype to prevent
        # FP16 GradScaler overflow when init_scale=65536.0 > 65504.0 (FP16 max)!
        if grad_hidden is not None:
            gh = (grad_hidden.to(grad_loss.dtype) * grad_loss).to(ctx.hidden_dtype)
        else:
            gh = None
        if grad_w is not None:
            gw = (grad_w.to(grad_loss.dtype) * grad_loss).to(grad_w.dtype)
        else:
            gw = None
        return gh, gw, None, None, None, None


_HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")

if _HAS_CUSTOM_OP:

    @torch.library.custom_op("kilat::chunked_ce_fwd", mutates_args=())
    def _chunked_ce_fwd_op(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int,
        z_loss_coef: float,
        chunk_size: int,
        compute_dtype: torch.dtype,
        need_gx: bool,
        need_gw: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return _chunked_ce_forward_impl(
            hidden,
            weight,
            labels,
            ignore_index,
            z_loss_coef,
            chunk_size,
            compute_dtype,
            need_gx,
            need_gw,
        )

    @_chunked_ce_fwd_op.register_fake
    def _chunked_ce_fwd_fake(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int,
        z_loss_coef: float,
        chunk_size: int,
        compute_dtype: torch.dtype,
        need_gx: bool,
        need_gw: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        loss_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        s = hidden.new_empty((), dtype=loss_dtype)
        gh = hidden.new_empty(hidden.shape, dtype=compute_dtype) if need_gx else hidden.new_empty((0,), dtype=compute_dtype)
        gw = weight.new_empty(weight.shape) if need_gw else weight.new_empty((0,), dtype=weight.dtype)
        return (
            s.clone(),
            s.clone(),
            s.clone(),
            s.clone(),
            labels.new_empty((), dtype=torch.long),
            gh,
            gw,
        )

    def _chunked_ce_setup_context(ctx, inputs, output):
        hidden, _weight, _labels, _ign, _z, _cs, _cdt, need_gx, need_gw = inputs
        _loss, _ce, _z_out, _nll, _valid, grad_hidden, grad_w = output
        ctx.hidden_dtype = hidden.dtype
        ctx.need_gx = bool(need_gx)
        ctx.need_gw = bool(need_gw)
        ctx.save_for_backward(grad_hidden, grad_w)

    def _chunked_ce_autograd_bwd(ctx, grad_loss, *_unused):
        grad_hidden, grad_w = ctx.saved_tensors
        gh = (grad_hidden.to(grad_loss.dtype) * grad_loss).to(ctx.hidden_dtype) if ctx.need_gx else None
        gw = (grad_w.to(grad_loss.dtype) * grad_loss).to(grad_w.dtype) if ctx.need_gw else None
        return gh, gw, None, None, None, None, None, None, None

    _chunked_ce_fwd_op.register_autograd(_chunked_ce_autograd_bwd, setup_context=_chunked_ce_setup_context)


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
    if _HAS_CUSTOM_OP:
        compute_dtype = _resolve_loss_compute_dtype(hidden)
        grad_enabled = torch.is_grad_enabled()
        need_gx = bool(grad_enabled and hidden.requires_grad)
        need_gw = bool(grad_enabled and weight.requires_grad)
        total_loss, ce_det, z_det, nll_det, valid_det, _, _ = _chunked_ce_fwd_op(
            hidden,
            weight,
            labels,
            ignore_index,
            float(z_loss_coef),
            int(chunk_size),
            compute_dtype,
            need_gx,
            need_gw,
        )
        return total_loss, ce_det.detach(), z_det.detach(), nll_det.detach(), valid_det.detach()
    return ChunkedLinearCrossEntropyFunction.apply(
        hidden,
        weight,
        labels,
        ignore_index,
        float(z_loss_coef),
        int(chunk_size),
    )
