"""Fused Triton FlashMLA kernel for Decoupled-RoPE Multi-head Latent Attention.

Computes causal ``softmax((Q_sem K_sem^T + Q_rope K_rope^T) / scale) V`` directly
in SRAM without concatenating ``[Q_sem | Q_rope]``, concatenating ``[K_sem | K_rope]``,
zero-padding ``V``, or materializing head-expanded ``K_rope`` in HBM.
"""
from __future__ import annotations

from typing import Tuple

import torch

from .flash_decay import HAS_TRITON, tl, triton

_SUPPORTED_DH = (16, 32, 64, 128)
_SUPPORTED_RD = (16, 32, 64)

if HAS_TRITON:

    @triton.jit
    def _flash_mla_fwd_kernel(
        q_sem_ptr,
        q_rope_ptr,
        k_sem_ptr,
        k_rope_ptr,
        v_ptr,
        out_ptr,
        lse_ptr,
        sqb,
        sqh,
        sqn,
        sqd,
        sqrb,
        sqrh,
        sqrn,
        sqrd,
        skb,
        skh,
        skn,
        skd,
        skrb,
        skrh,
        skrn,
        skrd,
        svb,
        svh,
        svn,
        svd,
        sob,
        soh,
        son,
        sod,
        H,
        N,
        inv_scale,
        DH: tl.constexpr,
        RD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H
        h_idx = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, DH)
        offs_r = tl.arange(0, RD)
        m_mask = offs_m < N

        q_sem = tl.load(
            q_sem_ptr + b_idx * sqb + h_idx * sqh + offs_m[:, None] * sqn + offs_d[None, :] * sqd,
            mask=m_mask[:, None],
            other=0.0,
        )
        q_rope = tl.load(
            q_rope_ptr + b_idx * sqrb + h_idx * sqrh + offs_m[:, None] * sqrn + offs_r[None, :] * sqrd,
            mask=m_mask[:, None],
            other=0.0,
        )

        qk_scale = inv_scale * 1.4426950408889634
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, DH), dtype=tl.float32)

        end_n = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < N

            k_sem = tl.load(
                k_sem_ptr + b_idx * skb + h_idx * skh + offs_n[:, None] * skn + offs_d[None, :] * skd,
                mask=n_mask[:, None],
                other=0.0,
            )
            k_rope = tl.load(
                k_rope_ptr + b_idx * skrb + h_idx * skrh + offs_n[:, None] * skrn + offs_r[None, :] * skrd,
                mask=n_mask[:, None],
                other=0.0,
            )
            v_blk = tl.load(
                v_ptr + b_idx * svb + h_idx * svh + offs_n[:, None] * svn + offs_d[None, :] * svd,
                mask=n_mask[:, None],
                other=0.0,
            )

            qk = (tl.dot(q_sem, tl.trans(k_sem)) + tl.dot(q_rope, tl.trans(k_rope))) * qk_scale
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & n_mask[None, :]
            qk = tl.where(causal_mask, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_ij_safe = tl.where(m_mask, m_ij, 0.0)
            p = tl.where(causal_mask, tl.exp2(qk - m_ij_safe[:, None]), 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_ij_safe), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_ij_safe

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        lse = tl.where(m_mask, m_i + tl.log2(tl.maximum(l_i, 1e-38)), 0.0)

        tl.store(
            out_ptr + b_idx * sob + h_idx * soh + offs_m[:, None] * son + offs_d[None, :] * sod,
            out.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )
        tl.store(lse_ptr + pid_bh * N + offs_m, lse, mask=m_mask)

    @triton.jit
    def _flash_mla_bwd_dkdv_kernel(
        q_sem_ptr,
        q_rope_ptr,
        k_sem_ptr,
        k_rope_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_sem_ptr,
        dk_rope_h_ptr,
        dv_ptr,
        sqb,
        sqh,
        sqn,
        sqd,
        sqrb,
        sqrh,
        sqrn,
        sqrd,
        skb,
        skh,
        skn,
        skd,
        skrb,
        skrh,
        skrn,
        skrd,
        svb,
        svh,
        svn,
        svd,
        sdob,
        sdoh,
        sdon,
        sdod,
        sdkrb,
        sdkrh,
        sdkrn,
        sdkrd,
        H,
        N,
        inv_scale,
        DH: tl.constexpr,
        RD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H
        h_idx = pid_bh % H

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, DH)
        offs_r = tl.arange(0, RD)
        n_mask = offs_n < N

        k_sem = tl.load(
            k_sem_ptr + b_idx * skb + h_idx * skh + offs_n[:, None] * skn + offs_d[None, :] * skd,
            mask=n_mask[:, None],
            other=0.0,
        )
        k_rope = tl.load(
            k_rope_ptr + b_idx * skrb + h_idx * skrh + offs_n[:, None] * skrn + offs_r[None, :] * skrd,
            mask=n_mask[:, None],
            other=0.0,
        )
        v_blk = tl.load(
            v_ptr + b_idx * svb + h_idx * svh + offs_n[:, None] * svn + offs_d[None, :] * svd,
            mask=n_mask[:, None],
            other=0.0,
        )

        qk_scale = inv_scale * 1.4426950408889634
        dk_sem_acc = tl.zeros((BLOCK_N, DH), dtype=tl.float32)
        dk_rope_acc = tl.zeros((BLOCK_N, RD), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, DH), dtype=tl.float32)

        start_m_begin = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
        for start_m in range(start_m_begin, N, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_mask = offs_m < N

            q_sem = tl.load(
                q_sem_ptr + b_idx * sqb + h_idx * sqh + offs_m[:, None] * sqn + offs_d[None, :] * sqd,
                mask=m_mask[:, None],
                other=0.0,
            )
            q_rope = tl.load(
                q_rope_ptr + b_idx * sqrb + h_idx * sqrh + offs_m[:, None] * sqrn + offs_r[None, :] * sqrd,
                mask=m_mask[:, None],
                other=0.0,
            )
            do_blk = tl.load(
                do_ptr + b_idx * sdob + h_idx * sdoh + offs_m[:, None] * sdon + offs_d[None, :] * sdod,
                mask=m_mask[:, None],
                other=0.0,
            )
            lse = tl.load(lse_ptr + pid_bh * N + offs_m, mask=m_mask, other=0.0)
            delta = tl.load(delta_ptr + pid_bh * N + offs_m, mask=m_mask, other=0.0)

            qk = (tl.dot(q_sem, tl.trans(k_sem)) + tl.dot(q_rope, tl.trans(k_rope))) * qk_scale
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_mask[:, None] & n_mask[None, :]
            p = tl.where(causal_mask, tl.exp2(qk - lse[:, None]), 0.0)

            dv_acc += tl.dot(tl.trans(p.to(do_blk.dtype)), do_blk)
            dp = tl.dot(do_blk, tl.trans(v_blk))
            ds = p * (dp - delta[:, None]) * inv_scale
            ds_t = tl.trans(ds.to(q_sem.dtype))
            dk_sem_acc += tl.dot(ds_t, q_sem)
            dk_rope_acc += tl.dot(ds_t, q_rope)

        tl.store(
            dk_sem_ptr + b_idx * (H * N * DH) + h_idx * (N * DH) + offs_n[:, None] * DH + offs_d[None, :],
            dk_sem_acc.to(dk_sem_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dk_rope_h_ptr + b_idx * sdkrb + h_idx * sdkrh + offs_n[:, None] * sdkrn + offs_r[None, :] * sdkrd,
            dk_rope_acc.to(dk_rope_h_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dv_ptr + b_idx * (H * N * DH) + h_idx * (N * DH) + offs_n[:, None] * DH + offs_d[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )

    @triton.jit
    def _flash_mla_bwd_dq_kernel(
        q_sem_ptr,
        q_rope_ptr,
        k_sem_ptr,
        k_rope_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_sem_ptr,
        dq_rope_ptr,
        sqb,
        sqh,
        sqn,
        sqd,
        sqrb,
        sqrh,
        sqrn,
        sqrd,
        skb,
        skh,
        skn,
        skd,
        skrb,
        skrh,
        skrn,
        skrd,
        svb,
        svh,
        svn,
        svd,
        sdob,
        sdoh,
        sdon,
        sdod,
        H,
        N,
        inv_scale,
        DH: tl.constexpr,
        RD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H
        h_idx = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, DH)
        offs_r = tl.arange(0, RD)
        m_mask = offs_m < N

        q_sem = tl.load(
            q_sem_ptr + b_idx * sqb + h_idx * sqh + offs_m[:, None] * sqn + offs_d[None, :] * sqd,
            mask=m_mask[:, None],
            other=0.0,
        )
        q_rope = tl.load(
            q_rope_ptr + b_idx * sqrb + h_idx * sqrh + offs_m[:, None] * sqrn + offs_r[None, :] * sqrd,
            mask=m_mask[:, None],
            other=0.0,
        )
        do_blk = tl.load(
            do_ptr + b_idx * sdob + h_idx * sdoh + offs_m[:, None] * sdon + offs_d[None, :] * sdod,
            mask=m_mask[:, None],
            other=0.0,
        )
        lse = tl.load(lse_ptr + pid_bh * N + offs_m, mask=m_mask, other=0.0)
        delta = tl.load(delta_ptr + pid_bh * N + offs_m, mask=m_mask, other=0.0)

        qk_scale = inv_scale * 1.4426950408889634
        dq_sem_acc = tl.zeros((BLOCK_M, DH), dtype=tl.float32)
        dq_rope_acc = tl.zeros((BLOCK_M, RD), dtype=tl.float32)

        end_n = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < N

            k_sem = tl.load(
                k_sem_ptr + b_idx * skb + h_idx * skh + offs_n[:, None] * skn + offs_d[None, :] * skd,
                mask=n_mask[:, None],
                other=0.0,
            )
            k_rope = tl.load(
                k_rope_ptr + b_idx * skrb + h_idx * skrh + offs_n[:, None] * skrn + offs_r[None, :] * skrd,
                mask=n_mask[:, None],
                other=0.0,
            )
            v_blk = tl.load(
                v_ptr + b_idx * svb + h_idx * svh + offs_n[:, None] * svn + offs_d[None, :] * svd,
                mask=n_mask[:, None],
                other=0.0,
            )

            qk = (tl.dot(q_sem, tl.trans(k_sem)) + tl.dot(q_rope, tl.trans(k_rope))) * qk_scale
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_mask[:, None] & n_mask[None, :]
            p = tl.where(causal_mask, tl.exp2(qk - lse[:, None]), 0.0)

            dp = tl.dot(do_blk, tl.trans(v_blk))
            ds = (p * (dp - delta[:, None]) * inv_scale).to(k_sem.dtype)
            dq_sem_acc += tl.dot(ds, k_sem)
            dq_rope_acc += tl.dot(ds, k_rope)

        tl.store(
            dq_sem_ptr + b_idx * (H * N * DH) + h_idx * (N * DH) + offs_m[:, None] * DH + offs_d[None, :],
            dq_sem_acc.to(dq_sem_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )
        tl.store(
            dq_rope_ptr + b_idx * (H * N * RD) + h_idx * (N * RD) + offs_m[:, None] * RD + offs_r[None, :],
            dq_rope_acc.to(dq_rope_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )

else:  # pragma: no cover
    _flash_mla_fwd_kernel = None  # type: ignore[assignment]
    _flash_mla_bwd_dkdv_kernel = None  # type: ignore[assignment]
    _flash_mla_bwd_dq_kernel = None  # type: ignore[assignment]


def can_use_triton_flash_mla(
    q_sem: torch.Tensor,
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    past_seq_len: int,
    dropout_p: float,
) -> bool:
    """Return True when inputs qualify for the fused BF16/FP16 Triton FlashMLA kernel."""
    if (
        not HAS_TRITON
        or not q_sem.is_cuda
        or q_sem.dtype not in (torch.bfloat16, torch.float16)
        or q_rope is None
        or k_rope is None
        or past_seq_len != 0
        or dropout_p != 0.0
    ):
        return False
    n_query = q_sem.shape[2]
    head_dim = q_sem.shape[3]
    rope_dim = q_rope.shape[3]
    return n_query > 1 and head_dim in _SUPPORTED_DH and rope_dim in _SUPPORTED_RD


class TritonFlashMLAFunction(torch.autograd.Function):
    """Fused decoupled-RoPE causal MLA supporting both 1-head shared and H-head K_rope."""

    @staticmethod
    def forward(
        ctx,
        q_sem: torch.Tensor,
        q_rope: torch.Tensor,
        k_sem: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        B, H, N, Dh = q_sem.shape
        Rd = q_rope.shape[-1]
        dtype = q_sem.dtype
        ctx.q_rope_dtype = q_rope.dtype
        ctx.k_rope_dtype = k_rope.dtype
        ctx.k_rope_ndim = k_rope.ndim

        q_rope_c = q_rope if q_rope.dtype == dtype else q_rope.to(dtype)
        k_rope_4d = k_rope.unsqueeze(1) if k_rope.ndim == 3 else k_rope
        k_rope_c = k_rope_4d if k_rope_4d.dtype == dtype else k_rope_4d.to(dtype)
        ctx.k_rope_shared = k_rope_c.shape[1] == 1 and H > 1

        skrh = 0 if k_rope_c.shape[1] == 1 else k_rope_c.stride(1)
        inv_scale = 1.0 / float(scale)

        out = torch.empty((B, H, N, Dh), device=q_sem.device, dtype=dtype)
        lse = torch.empty((B * H, N), device=q_sem.device, dtype=torch.float32)

        block_m, block_n = 64, 64
        grid = (triton.cdiv(N, block_m), B * H)
        _flash_mla_fwd_kernel[grid](
            q_sem,
            q_rope_c,
            k_sem,
            k_rope_c,
            v,
            out,
            lse,
            q_sem.stride(0),
            q_sem.stride(1),
            q_sem.stride(2),
            q_sem.stride(3),
            q_rope_c.stride(0),
            q_rope_c.stride(1),
            q_rope_c.stride(2),
            q_rope_c.stride(3),
            k_sem.stride(0),
            k_sem.stride(1),
            k_sem.stride(2),
            k_sem.stride(3),
            k_rope_c.stride(0),
            skrh,
            k_rope_c.stride(2),
            k_rope_c.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            H,
            N,
            inv_scale,
            DH=Dh,
            RD=Rd,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        ctx.save_for_backward(q_sem, q_rope_c, k_sem, k_rope_c, v, out, lse)
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        q_sem, q_rope_c, k_sem, k_rope_c, v, out, lse = ctx.saved_tensors
        B, H, N, Dh = q_sem.shape
        Rd = q_rope_c.shape[-1]
        inv_scale = ctx.inv_scale
        do_c = do.to(q_sem.dtype).contiguous()
        skrh = 0 if k_rope_c.shape[1] == 1 else k_rope_c.stride(1)

        delta = (out.float() * do_c.float()).sum(dim=-1).reshape(B * H, N).contiguous()

        dq_sem = torch.empty((B, H, N, Dh), device=q_sem.device, dtype=q_sem.dtype)
        dq_rope = torch.empty((B, H, N, Rd), device=q_sem.device, dtype=q_sem.dtype)
        dk_sem = torch.empty((B, H, N, Dh), device=k_sem.device, dtype=k_sem.dtype)
        dk_rope_h = torch.empty((B, H, N, Rd), device=k_rope_c.device, dtype=torch.float32)
        dv = torch.empty((B, H, N, Dh), device=v.device, dtype=v.dtype)

        block_m, block_n = 32, 32
        _flash_mla_bwd_dkdv_kernel[(triton.cdiv(N, block_n), B * H)](
            q_sem,
            q_rope_c,
            k_sem,
            k_rope_c,
            v,
            do_c,
            lse,
            delta,
            dk_sem,
            dk_rope_h,
            dv,
            q_sem.stride(0),
            q_sem.stride(1),
            q_sem.stride(2),
            q_sem.stride(3),
            q_rope_c.stride(0),
            q_rope_c.stride(1),
            q_rope_c.stride(2),
            q_rope_c.stride(3),
            k_sem.stride(0),
            k_sem.stride(1),
            k_sem.stride(2),
            k_sem.stride(3),
            k_rope_c.stride(0),
            skrh,
            k_rope_c.stride(2),
            k_rope_c.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            dk_rope_h.stride(0),
            dk_rope_h.stride(1),
            dk_rope_h.stride(2),
            dk_rope_h.stride(3),
            H,
            N,
            inv_scale,
            DH=Dh,
            RD=Rd,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        _flash_mla_bwd_dq_kernel[(triton.cdiv(N, block_m), B * H)](
            q_sem,
            q_rope_c,
            k_sem,
            k_rope_c,
            v,
            do_c,
            lse,
            delta,
            dq_sem,
            dq_rope,
            q_sem.stride(0),
            q_sem.stride(1),
            q_sem.stride(2),
            q_sem.stride(3),
            q_rope_c.stride(0),
            q_rope_c.stride(1),
            q_rope_c.stride(2),
            q_rope_c.stride(3),
            k_sem.stride(0),
            k_sem.stride(1),
            k_sem.stride(2),
            k_sem.stride(3),
            k_rope_c.stride(0),
            skrh,
            k_rope_c.stride(2),
            k_rope_c.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            H,
            N,
            inv_scale,
            DH=Dh,
            RD=Rd,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )

        if ctx.k_rope_ndim == 3:
            dk_rope = dk_rope_h.sum(dim=1).to(ctx.k_rope_dtype)
        elif ctx.k_rope_shared:
            dk_rope = dk_rope_h.sum(dim=1, keepdim=True).to(ctx.k_rope_dtype)
        else:
            dk_rope = dk_rope_h.to(ctx.k_rope_dtype)

        return dq_sem, dq_rope.to(ctx.q_rope_dtype), dk_sem, dk_rope, dv, None


_HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")


def _flash_mla_fwd_impl(
    q_sem: torch.Tensor,
    q_rope: torch.Tensor,
    k_sem: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H, N, Dh = q_sem.shape
    Rd = q_rope.shape[-1]
    dtype = q_sem.dtype
    q_rope_c = q_rope if q_rope.dtype == dtype else q_rope.to(dtype)
    k_rope_4d = k_rope.unsqueeze(1) if k_rope.ndim == 3 else k_rope
    k_rope_c = k_rope_4d if k_rope_4d.dtype == dtype else k_rope_4d.to(dtype)

    skrh = 0 if k_rope_c.shape[1] == 1 else k_rope_c.stride(1)
    inv_scale = 1.0 / float(scale)

    out = torch.empty((B, H, N, Dh), device=q_sem.device, dtype=dtype)
    lse = torch.empty((B * H, N), device=q_sem.device, dtype=torch.float32)

    block_m, block_n = 64, 64
    grid = (triton.cdiv(N, block_m), B * H)
    _flash_mla_fwd_kernel[grid](
        q_sem, q_rope_c, k_sem, k_rope_c, v, out, lse,
        q_sem.stride(0), q_sem.stride(1), q_sem.stride(2), q_sem.stride(3),
        q_rope_c.stride(0), q_rope_c.stride(1), q_rope_c.stride(2), q_rope_c.stride(3),
        k_sem.stride(0), k_sem.stride(1), k_sem.stride(2), k_sem.stride(3),
        k_rope_c.stride(0), skrh, k_rope_c.stride(2), k_rope_c.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H, N, inv_scale,
        DH=Dh, RD=Rd, BLOCK_M=block_m, BLOCK_N=block_n,
    )
    return out, lse


def _flash_mla_bwd_impl(
    do: torch.Tensor,
    q_sem: torch.Tensor,
    q_rope: torch.Tensor,
    k_sem: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, N, Dh = q_sem.shape
    Rd = q_rope.shape[-1]
    dtype = q_sem.dtype
    inv_scale = 1.0 / float(scale)
    q_rope_c = q_rope if q_rope.dtype == dtype else q_rope.to(dtype)
    k_rope_4d = k_rope.unsqueeze(1) if k_rope.ndim == 3 else k_rope
    k_rope_c = k_rope_4d if k_rope_4d.dtype == dtype else k_rope_4d.to(dtype)
    k_rope_shared = k_rope_c.shape[1] == 1 and H > 1
    do_c = do.to(dtype).contiguous()
    skrh = 0 if k_rope_c.shape[1] == 1 else k_rope_c.stride(1)

    delta = (out.float() * do_c.float()).sum(dim=-1).reshape(B * H, N).contiguous()
    dq_sem = torch.empty((B, H, N, Dh), device=q_sem.device, dtype=dtype)
    dq_rope = torch.empty((B, H, N, Rd), device=q_sem.device, dtype=dtype)
    dk_sem = torch.empty((B, H, N, Dh), device=k_sem.device, dtype=k_sem.dtype)
    dk_rope_h = torch.empty((B, H, N, Rd), device=k_rope_c.device, dtype=torch.float32)
    dv = torch.empty((B, H, N, Dh), device=v.device, dtype=v.dtype)

    block_m, block_n = 32, 32
    _flash_mla_bwd_dkdv_kernel[(triton.cdiv(N, block_n), B * H)](
        q_sem, q_rope_c, k_sem, k_rope_c, v, do_c, lse, delta, dk_sem, dk_rope_h, dv,
        q_sem.stride(0), q_sem.stride(1), q_sem.stride(2), q_sem.stride(3),
        q_rope_c.stride(0), q_rope_c.stride(1), q_rope_c.stride(2), q_rope_c.stride(3),
        k_sem.stride(0), k_sem.stride(1), k_sem.stride(2), k_sem.stride(3),
        k_rope_c.stride(0), skrh, k_rope_c.stride(2), k_rope_c.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        do_c.stride(0), do_c.stride(1), do_c.stride(2), do_c.stride(3),
        dk_rope_h.stride(0), dk_rope_h.stride(1), dk_rope_h.stride(2), dk_rope_h.stride(3),
        H, N, inv_scale,
        DH=Dh, RD=Rd, BLOCK_M=block_m, BLOCK_N=block_n,
    )
    _flash_mla_bwd_dq_kernel[(triton.cdiv(N, block_m), B * H)](
        q_sem, q_rope_c, k_sem, k_rope_c, v, do_c, lse, delta, dq_sem, dq_rope,
        q_sem.stride(0), q_sem.stride(1), q_sem.stride(2), q_sem.stride(3),
        q_rope_c.stride(0), q_rope_c.stride(1), q_rope_c.stride(2), q_rope_c.stride(3),
        k_sem.stride(0), k_sem.stride(1), k_sem.stride(2), k_sem.stride(3),
        k_rope_c.stride(0), skrh, k_rope_c.stride(2), k_rope_c.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        do_c.stride(0), do_c.stride(1), do_c.stride(2), do_c.stride(3),
        H, N, inv_scale,
        DH=Dh, RD=Rd, BLOCK_M=block_m, BLOCK_N=block_n,
    )

    if k_rope.ndim == 3:
        dk_rope = dk_rope_h.sum(dim=1).to(k_rope.dtype)
    elif k_rope_shared:
        dk_rope = dk_rope_h.sum(dim=1, keepdim=True).to(k_rope.dtype)
    else:
        dk_rope = dk_rope_h.to(k_rope.dtype)
    return dq_sem, dq_rope.to(q_rope.dtype), dk_sem, dk_rope, dv


if _HAS_CUSTOM_OP:

    @torch.library.custom_op("kilat::flash_mla_fwd", mutates_args=())
    def _flash_mla_fwd_op(
        q_sem: torch.Tensor,
        q_rope: torch.Tensor,
        k_sem: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _flash_mla_fwd_impl(q_sem, q_rope, k_sem, k_rope, v, scale)

    @_flash_mla_fwd_op.register_fake
    def _flash_mla_fwd_fake(
        q_sem: torch.Tensor,
        q_rope: torch.Tensor,
        k_sem: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, N, _ = q_sem.shape
        # Real kernel allocates contiguous (B, H, N, Dh); new_empty guarantees contiguous strides
        # even when q_sem is a non-contiguous transpose view (B, N, H, Dh).transpose(1, 2).
        return q_sem.new_empty(q_sem.shape), q_sem.new_empty((B * H, N), dtype=torch.float32)

    @torch.library.custom_op("kilat::flash_mla_bwd", mutates_args=())
    def _flash_mla_bwd_op(
        do: torch.Tensor,
        q_sem: torch.Tensor,
        q_rope: torch.Tensor,
        k_sem: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _flash_mla_bwd_impl(do, q_sem, q_rope, k_sem, k_rope, v, out, lse, scale)

    @_flash_mla_bwd_op.register_fake
    def _flash_mla_bwd_fake(
        do: torch.Tensor,
        q_sem: torch.Tensor,
        q_rope: torch.Tensor,
        k_sem: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            q_sem.new_empty(q_sem.shape),
            q_rope.new_empty(q_rope.shape),
            k_sem.new_empty(k_sem.shape),
            k_rope.new_empty(k_rope.shape),
            v.new_empty(v.shape),
        )

    def _flash_mla_setup_context(ctx, inputs, output):
        q_sem, q_rope, k_sem, k_rope, v, scale = inputs
        out, lse = output
        ctx.save_for_backward(q_sem, q_rope, k_sem, k_rope, v, out, lse)
        ctx.scale = float(scale)

    def _flash_mla_autograd_bwd(ctx, grad_out, _grad_lse):
        q_sem, q_rope, k_sem, k_rope, v, out, lse = ctx.saved_tensors
        dq_sem, dq_rope, dk_sem, dk_rope, dv = _flash_mla_bwd_op(
            grad_out, q_sem, q_rope, k_sem, k_rope, v, out, lse, ctx.scale
        )
        return dq_sem, dq_rope, dk_sem, dk_rope, dv, None

    _flash_mla_fwd_op.register_autograd(_flash_mla_autograd_bwd, setup_context=_flash_mla_setup_context)


def triton_flash_mla(
    q_sem: torch.Tensor,
    k_sem: torch.Tensor,
    v: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Execute fused Triton FlashMLA for decoupled-RoPE causal attention (0-graph-break custom_op)."""
    if _HAS_CUSTOM_OP:
        out, _ = _flash_mla_fwd_op(q_sem, q_rope, k_sem, k_rope, v, float(scale))
        return out
    out_legacy: torch.Tensor = TritonFlashMLAFunction.apply(q_sem, q_rope, k_sem, k_rope, v, scale)
    return out_legacy
