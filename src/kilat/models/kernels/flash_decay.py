from __future__ import annotations

import os
from typing import Tuple, Union

import torch
import torch.nn.functional as F

try:
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - fallback for platforms without Triton
    HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_CHUNK_SIZE = 64


def _phi1(w: torch.Tensor) -> torch.Tensor:
    """
    Smooth analytic evaluation of (exp(w) - 1) / w without catastrophic cancellation.
    Uses 4th-order Taylor polynomial around w = 0 for |w| < 1e-4.
    """
    small = w.abs() < 1e-4
    w_safe = torch.where(small, torch.ones_like(w), w)
    exact = torch.expm1(w_safe) / w_safe
    taylor = 1.0 + w * (0.5 + w * (1.0 / 6.0 + w / 24.0))
    return torch.where(small, taylor, exact)


def compute_decay_normalizer_from_logit(
    log_lambda: torch.Tensor,
    step_pos: Union[int, torch.Tensor],
) -> torch.Tensor:
    """
    Compute exact geometric normalizer z_t(lambda) = sum_{k=0}^{t} lambda^k
    where lambda = sigmoid(log_lambda), stable across all log_lambda in (-inf, +inf)
    (including lambda -> 1^-) and arbitrarily large sequence positions t >= 0.

    Returns tensor in float32 (or float64 if log_lambda is float64) to prevent FP16
    overflow when t > 65504.
    """
    compute_dtype = torch.float64 if log_lambda.dtype == torch.float64 else torch.float32
    u = F.logsigmoid(log_lambda.to(compute_dtype))  # ln(lambda) <= 0
    if isinstance(step_pos, int):
        n = float(step_pos + 1)
        return n * (_phi1(n * u) / _phi1(u))
    n_t = step_pos.to(device=u.device, dtype=compute_dtype) + 1.0
    return n_t * (_phi1(n_t * u) / _phi1(u))


def _reference_global_decay_fp64(lam: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Exact O(N^2) causal matrix reference implementation in float64 for verification gates.
    M[h, i, j] = lambda_h^(i - j) / sum_{k=0}^{i} lambda_h^k  for j <= i, else 0.
    """
    B, H, N, D = V.shape
    if V.numel() == 0:
        return V.to(torch.float64).clone()

    lam64 = lam.to(torch.float64)  # (H,)
    V64 = V.to(torch.float64)  # (B, H, N, D)
    idx = torch.arange(N, device=V.device, dtype=torch.float64)
    dist = idx[:, None] - idx[None, :]  # (N, N)
    causal = idx[:, None] >= idx[None, :]  # (N, N)

    lam_grid = lam64[:, None, None]  # (H, 1, 1)
    safe_dist = torch.where(causal[None, :, :], dist[None, :, :], torch.zeros_like(dist)[None, :, :])
    weights_unnorm = torch.pow(lam_grid, safe_dist) * causal[None, :, :].to(torch.float64)  # (H, N, N)
    z = weights_unnorm.sum(dim=-1, keepdim=True)  # (H, N, 1), strictly >= 1.0
    M = weights_unnorm / z  # (H, N, N)
    return torch.einsum("hij,bhjd->bhid", M, V64)


def _cpu_global_decay(lam: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Pure-PyTorch singularity-free O(N) recurrence for global exponential decay.
    Computes:
        s_t = lam * s_{t-1} + V_t
        z_t = lam * z_{t-1} + 1      (strictly >= 1.0 for all lam >= 0; exact at lam = 1.0)
        out_t = s_t / z_t
    """
    B, H, N, D = V.shape
    if V.numel() == 0:
        return V * (lam.sum() * 0.0 + 1.0)

    compute_dtype = torch.float64 if (V.dtype == torch.float64 or lam.dtype == torch.float64) else torch.float32
    lam_b = lam.to(compute_dtype).view(1, H, 1)  # (1, H, 1)
    V_up = V.to(compute_dtype)

    state = torch.zeros((B, H, D), device=V.device, dtype=compute_dtype)
    z = torch.zeros((1, H, 1), device=V.device, dtype=compute_dtype)
    outputs = []
    for t in range(N):
        state = lam_b * state + V_up[:, :, t, :]
        z = lam_b * z + 1.0
        outputs.append(state / z)

    out_up = torch.stack(outputs, dim=2)  # (B, H, N, D)
    return out_up.to(V.dtype)


def _pytorch_decay_fwd_with_aux(
    lam: torch.Tensor,
    V: torch.Tensor,
    compute_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward recurrence returning (y_up, z, z_prime) in compute_dtype for (B, H, N, D)."""
    B, H, N, D = V.shape
    lam_h = lam.to(compute_dtype)  # (H,)
    lam_b = lam_h.view(1, H, 1)
    V_up = V.to(compute_dtype)

    state = torch.zeros((B, H, D), device=V.device, dtype=compute_dtype)
    z_cur = torch.zeros((H,), device=V.device, dtype=compute_dtype)
    zp_cur = torch.zeros((H,), device=V.device, dtype=compute_dtype)

    y_list = []
    z_list = []
    zp_list = []
    for t in range(N):
        zp_cur = lam_h * zp_cur + z_cur
        z_cur = lam_h * z_cur + 1.0
        state = lam_b * state + V_up[:, :, t, :]
        y_list.append(state / z_cur.view(1, H, 1))
        z_list.append(z_cur)
        zp_list.append(zp_cur)

    y_up = torch.stack(y_list, dim=2)  # (B, H, N, D)
    z_mat = torch.stack(z_list, dim=1)  # (H, N)
    zp_mat = torch.stack(zp_list, dim=1)  # (H, N)
    return y_up, z_mat, zp_mat


def _pytorch_decay_bwd(
    grad_out: torch.Tensor,
    y_saved: torch.Tensor,
    lam: torch.Tensor,
    z_mat: torch.Tensor,
    zp_mat: torch.Tensor,
    compute_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact O(N) analytical reverse-mode differentiation for global decay:
        g_tilde_t = g_t / z_t
        r_t = g_tilde_t + lam * r_{t+1}
        dL/dV_t = r_t
        dL/dlam_h = sum_{b, t>=1} (z_{h, t-1} <r_{b,h,t}, y_{b,h,t-1}> - z'_{h, t} <g_tilde_{b,h,t}, y_{b,h,t}>)
    """
    B, H, N, D = y_saved.shape
    g_up = grad_out.to(compute_dtype)
    y_up = y_saved.to(compute_dtype)
    lam_h = lam.to(compute_dtype)
    lam_b = lam_h.view(1, H, 1)

    r = torch.zeros((B, H, D), device=y_saved.device, dtype=compute_dtype)
    grad_lam = torch.zeros((H,), device=y_saved.device, dtype=compute_dtype)
    grad_v_rev = []

    for t in range(N - 1, -1, -1):
        z_t = z_mat[:, t].view(1, H, 1)  # (1, H, 1)
        g_tilde = g_up[:, :, t, :] / z_t  # (B, H, D)
        r = g_tilde + lam_b * r
        grad_v_rev.append(r)

        if t > 0:
            z_prev = z_mat[:, t - 1]  # (H,)
            zp_t = zp_mat[:, t]  # (H,)
            dot_ry = (r * y_up[:, :, t - 1, :]).sum(dim=(0, 2))  # (H,)
            dot_gy = (g_tilde * y_up[:, :, t, :]).sum(dim=(0, 2))  # (H,)
            grad_lam = grad_lam + (z_prev * dot_ry - zp_t * dot_gy)

    grad_v_rev.reverse()
    grad_v = torch.stack(grad_v_rev, dim=2)  # (B, H, N, D)
    return grad_lam, grad_v


if HAS_TRITON:

    @triton.jit
    def _compute_z_zp_kernel(
        lam_ptr,
        z_ptr,
        zp_ptr,
        N,
    ):
        """Exact singularity-free recurrence for scalar geometric normalizers z_t and z'_t per head."""
        h_idx = tl.program_id(0)
        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        z = 0.0
        zp = 0.0
        base = h_idx * N
        for t in range(0, N):
            zp = lam * zp + z
            z = lam * z + 1.0
            tl.store(z_ptr + base + t, z)
            tl.store(zp_ptr + base + t, zp)

    @triton.jit
    def _chunk_fwd_summary_kernel(
        v_ptr,
        lam_ptr,
        chunk_end_ptr,
        stride_vb,
        stride_vn,
        stride_vh,
        stride_vd,
        stride_eb,
        stride_eh,
        stride_em,
        stride_ed,
        H,
        N,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Pass 1: Parallel chunk-end state E_m = sum_{j=0}^{C-1} lam^{C-1-j} V[mC+j]."""
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)

        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        offs_j = tl.arange(0, CHUNK)
        t_offs = pid_m * CHUNK + offs_j
        t_mask = t_offs < N

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        safe_log_lam = tl.where(lam > 0.0, tl.log(tl.maximum(lam, 1e-38)), -1e9).to(tl.float32)
        dist = (CHUNK - 1) - offs_j
        w = tl.where(dist == 0, 1.0, tl.exp(safe_log_lam * dist.to(tl.float32))).to(tl.float32)

        v_ptrs = (
            v_ptr
            + b_idx * stride_vb
            + h_idx * stride_vh
            + t_offs[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v_chunk = tl.load(v_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        e_m = tl.sum(w[:, None] * v_chunk, axis=0)

        e_ptrs = (
            chunk_end_ptr
            + b_idx * stride_eb
            + h_idx * stride_eh
            + pid_m * stride_em
            + offs_d * stride_ed
        )
        tl.store(e_ptrs, e_m, mask=d_mask)

    @triton.jit
    def _chunk_fwd_inter_scan_kernel(
        chunk_end_ptr,
        lam_ptr,
        carry_ptr,
        stride_eb,
        stride_eh,
        stride_em,
        stride_ed,
        H,
        M,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Pass 2: Tiny prefix scan over M = ceil(N/CHUNK) chunk summaries."""
        pid_bh = tl.program_id(0)
        pid_d = tl.program_id(1)
        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        safe_log_lam = tl.where(lam > 0.0, tl.log(tl.maximum(lam, 1e-38)), -1e9).to(tl.float32)
        lam_c = tl.exp(safe_log_lam * tl.full((), CHUNK, dtype=tl.float32)).to(tl.float32)

        e_base = chunk_end_ptr + b_idx * stride_eb + h_idx * stride_eh
        c_base = carry_ptr + b_idx * stride_eb + h_idx * stride_eh

        carry = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for m in range(0, M):
            tl.store(c_base + m * stride_em + offs_d * stride_ed, carry, mask=d_mask)
            e_m = tl.load(e_base + m * stride_em + offs_d * stride_ed, mask=d_mask, other=0.0).to(tl.float32)
            carry = (lam_c * carry + e_m).to(tl.float32)

    @triton.jit
    def _chunk_fwd_output_kernel(
        v_ptr,
        lam_ptr,
        carry_ptr,
        z_ptr,
        out_ptr,
        stride_vb,
        stride_vn,
        stride_vh,
        stride_vd,
        stride_cb,
        stride_ch,
        stride_cm,
        stride_cd,
        stride_ob,
        stride_on,
        stride_oh,
        stride_od,
        H,
        N,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Pass 3: Parallel chunk output Y = (L @ V + lam^{i+1} * C_m) / z_t."""
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)

        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        offs_i = tl.arange(0, CHUNK)
        t_offs = pid_m * CHUNK + offs_i
        t_mask = t_offs < N

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        safe_log_lam = tl.where(lam > 0.0, tl.log(tl.maximum(lam, 1e-38)), -1e9).to(tl.float32)

        dist = offs_i[:, None] - offs_i[None, :]
        L = tl.where(
            dist == 0,
            1.0,
            tl.where(dist > 0, tl.exp(safe_log_lam * dist.to(tl.float32)), 0.0),
        ).to(tl.float32)

        v_ptrs = (
            v_ptr
            + b_idx * stride_vb
            + h_idx * stride_vh
            + t_offs[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v_chunk = tl.load(v_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        if USE_IEEE:
            s_loc = tl.dot(L, v_chunk, input_precision="ieee")
        else:
            s_loc = tl.dot(L, v_chunk, input_precision="tf32")

        c_ptrs = (
            carry_ptr
            + b_idx * stride_cb
            + h_idx * stride_ch
            + pid_m * stride_cm
            + offs_d * stride_cd
        )
        c_m = tl.load(c_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        pow_fwd = tl.exp(safe_log_lam * (offs_i + 1).to(tl.float32))
        s_chunk = s_loc + pow_fwd[:, None] * c_m[None, :]

        z_chunk = tl.load(z_ptr + h_idx * N + t_offs, mask=t_mask, other=1.0).to(tl.float32)
        y_chunk = s_chunk / z_chunk[:, None]

        o_ptrs = (
            out_ptr
            + b_idx * stride_ob
            + h_idx * stride_oh
            + t_offs[:, None] * stride_on
            + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, y_chunk, mask=t_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _chunk_bwd_summary_kernel(
        g_ptr,
        lam_ptr,
        z_ptr,
        rev_end_ptr,
        stride_gb,
        stride_gn,
        stride_gh,
        stride_gd,
        stride_eb,
        stride_eh,
        stride_em,
        stride_ed,
        H,
        N,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Bwd Pass 1: Reverse chunk summary R_end_m = sum_{i=0}^{C-1} lam^i * (g[mC+i] / z[mC+i])."""
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)

        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        offs_i = tl.arange(0, CHUNK)
        t_offs = pid_m * CHUNK + offs_i
        t_mask = t_offs < N

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        safe_log_lam = tl.where(lam > 0.0, tl.log(tl.maximum(lam, 1e-38)), -1e9).to(tl.float32)
        w = tl.where(offs_i == 0, 1.0, tl.exp(safe_log_lam * offs_i.to(tl.float32))).to(tl.float32)

        g_ptrs = (
            g_ptr
            + b_idx * stride_gb
            + h_idx * stride_gh
            + t_offs[:, None] * stride_gn
            + offs_d[None, :] * stride_gd
        )
        g_chunk = tl.load(g_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        z_chunk = tl.load(z_ptr + h_idx * N + t_offs, mask=t_mask, other=1.0).to(tl.float32)
        g_tilde = tl.where(t_mask[:, None], g_chunk / z_chunk[:, None], 0.0)
        r_m = tl.sum(w[:, None] * g_tilde, axis=0)

        e_ptrs = (
            rev_end_ptr
            + b_idx * stride_eb
            + h_idx * stride_eh
            + pid_m * stride_em
            + offs_d * stride_ed
        )
        tl.store(e_ptrs, r_m, mask=d_mask)

    @triton.jit
    def _chunk_bwd_inter_scan_kernel(
        rev_end_ptr,
        lam_ptr,
        rev_carry_ptr,
        stride_eb,
        stride_eh,
        stride_em,
        stride_ed,
        H,
        M,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Bwd Pass 2: Tiny reverse prefix scan over M chunk summaries."""
        pid_bh = tl.program_id(0)
        pid_d = tl.program_id(1)
        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        safe_log_lam = tl.where(lam > 0.0, tl.log(tl.maximum(lam, 1e-38)), -1e9).to(tl.float32)
        lam_c = tl.exp(safe_log_lam * tl.full((), CHUNK, dtype=tl.float32)).to(tl.float32)

        e_base = rev_end_ptr + b_idx * stride_eb + h_idx * stride_eh
        c_base = rev_carry_ptr + b_idx * stride_eb + h_idx * stride_eh

        carry = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for step in range(0, M):
            m = M - 1 - step
            tl.store(c_base + m * stride_em + offs_d * stride_ed, carry, mask=d_mask)
            r_m = tl.load(e_base + m * stride_em + offs_d * stride_ed, mask=d_mask, other=0.0).to(tl.float32)
            carry = (lam_c * carry + r_m).to(tl.float32)

    @triton.jit
    def _chunk_bwd_output_kernel(
        g_ptr,
        y_ptr,
        lam_ptr,
        z_ptr,
        zp_ptr,
        rev_carry_ptr,
        gv_ptr,
        grad_lam_partial_ptr,
        stride_gb,
        stride_gn,
        stride_gh,
        stride_gd,
        stride_yb,
        stride_yn,
        stride_yh,
        stride_yd,
        stride_cb,
        stride_ch,
        stride_cm,
        stride_cd,
        stride_vb,
        stride_vn,
        stride_vh,
        stride_vd,
        H,
        N,
        M,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        NUM_D_BLOCKS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Bwd Pass 3: Parallel dV via U @ g_tilde + carry, and 1-reduction d_lam per chunk."""
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)

        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        offs_i = tl.arange(0, CHUNK)
        t_offs = pid_m * CHUNK + offs_i
        t_mask = t_offs < N

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        safe_log_lam = tl.where(lam > 0.0, tl.log(tl.maximum(lam, 1e-38)), -1e9).to(tl.float32)

        dist = offs_i[None, :] - offs_i[:, None]
        U = tl.where(
            dist == 0,
            1.0,
            tl.where(dist > 0, tl.exp(safe_log_lam * dist.to(tl.float32)), 0.0),
        ).to(tl.float32)

        g_ptrs = (
            g_ptr
            + b_idx * stride_gb
            + h_idx * stride_gh
            + t_offs[:, None] * stride_gn
            + offs_d[None, :] * stride_gd
        )
        g_chunk = tl.load(g_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        z_chunk = tl.load(z_ptr + h_idx * N + t_offs, mask=t_mask, other=1.0).to(tl.float32)
        g_tilde = tl.where(t_mask[:, None], g_chunk / z_chunk[:, None], 0.0)

        if USE_IEEE:
            r_loc = tl.dot(U, g_tilde, input_precision="ieee")
        else:
            r_loc = tl.dot(U, g_tilde, input_precision="tf32")

        c_ptrs = (
            rev_carry_ptr
            + b_idx * stride_cb
            + h_idx * stride_ch
            + pid_m * stride_cm
            + offs_d * stride_cd
        )
        c_rev = tl.load(c_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        pow_rev = tl.exp(safe_log_lam * (CHUNK - offs_i).to(tl.float32))
        r_chunk = r_loc + pow_rev[:, None] * c_rev[None, :]

        gv_ptrs = (
            gv_ptr
            + b_idx * stride_vb
            + h_idx * stride_vh
            + t_offs[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        tl.store(gv_ptrs, r_chunk, mask=t_mask[:, None] & d_mask[None, :])

        valid_lam = (t_offs >= 1) & (t_offs < N)
        t_prev = tl.maximum(t_offs - 1, 0)

        y_ptrs = (
            y_ptr
            + b_idx * stride_yb
            + h_idx * stride_yh
            + t_offs[:, None] * stride_yn
            + offs_d[None, :] * stride_yd
        )
        y_prev_ptrs = (
            y_ptr
            + b_idx * stride_yb
            + h_idx * stride_yh
            + t_prev[:, None] * stride_yn
            + offs_d[None, :] * stride_yd
        )
        y_chunk = tl.load(y_ptrs, mask=valid_lam[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        y_prev = tl.load(y_prev_ptrs, mask=valid_lam[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        z_prev = tl.load(z_ptr + h_idx * N + t_prev, mask=valid_lam, other=0.0).to(tl.float32)
        zp_chunk = tl.load(zp_ptr + h_idx * N + t_offs, mask=valid_lam, other=0.0).to(tl.float32)

        lam_contrib = tl.where(
            valid_lam[:, None] & d_mask[None, :],
            z_prev[:, None] * (r_chunk * y_prev) - zp_chunk[:, None] * (g_tilde * y_chunk),
            0.0,
        )
        partial_sum = tl.sum(lam_contrib)
        out_idx = (pid_bh * M + pid_m) * NUM_D_BLOCKS + pid_d
        tl.store(grad_lam_partial_ptr + out_idx, partial_sum)

    @triton.jit
    def flash_decay_fwd_kernel(
        v_ptr,
        lam_ptr,
        out_ptr,
        z_ptr,
        zp_ptr,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_on,
        stride_od,
        B,
        H,
        N,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Legacy serial O(N*D) forward Triton kernel retained for API compatibility."""
        pid_bh = tl.program_id(0)
        pid_d = tl.program_id(1)

        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        v_base = v_ptr + b_idx * stride_vb + h_idx * stride_vh
        out_base = out_ptr + b_idx * stride_ob + h_idx * stride_oh

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        state = tl.zeros((BLOCK_D,), dtype=tl.float32)
        z = 0.0
        zp = 0.0
        write_aux = (b_idx == 0) & (pid_d == 0)

        for t in range(0, N):
            zp = lam * zp + z
            z = lam * z + 1.0
            v_t = tl.load(v_base + t * stride_vn + offs_d * stride_vd, mask=d_mask, other=0.0).to(tl.float32)
            state = lam * state + v_t
            y_t = state / z
            tl.store(out_base + t * stride_on + offs_d * stride_od, y_t, mask=d_mask)
            if write_aux:
                tl.store(z_ptr + h_idx * N + t, z)
                tl.store(zp_ptr + h_idx * N + t, zp)

    @triton.jit
    def flash_decay_bwd_kernel(
        grad_out_ptr,
        y_ptr,
        lam_ptr,
        z_ptr,
        zp_ptr,
        grad_v_ptr,
        grad_lam_partial_ptr,
        stride_gb,
        stride_gh,
        stride_gn,
        stride_gd,
        stride_yb,
        stride_yh,
        stride_yn,
        stride_yd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        H,
        N,
        D: tl.constexpr,
        NUM_D_BLOCKS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Legacy serial O(N*D) backward Triton kernel retained for API compatibility."""
        pid_bh = tl.program_id(0)
        pid_d = tl.program_id(1)

        b_idx = pid_bh // H
        h_idx = pid_bh % H
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D

        g_base = grad_out_ptr + b_idx * stride_gb + h_idx * stride_gh
        y_base = y_ptr + b_idx * stride_yb + h_idx * stride_yh
        gv_base = grad_v_ptr + b_idx * stride_vb + h_idx * stride_vh

        lam = tl.load(lam_ptr + h_idx).to(tl.float32)
        r = tl.zeros((BLOCK_D,), dtype=tl.float32)
        grad_lam_acc = 0.0

        for step in range(0, N):
            t = N - 1 - step
            g_t = tl.load(g_base + t * stride_gn + offs_d * stride_gd, mask=d_mask, other=0.0).to(tl.float32)
            y_t = tl.load(y_base + t * stride_yn + offs_d * stride_yd, mask=d_mask, other=0.0).to(tl.float32)
            z_t = tl.load(z_ptr + h_idx * N + t).to(tl.float32)

            g_tilde = g_t / z_t
            r = g_tilde + lam * r
            tl.store(gv_base + t * stride_vn + offs_d * stride_vd, r, mask=d_mask)

            if t > 0:
                y_prev = tl.load(y_base + (t - 1) * stride_yn + offs_d * stride_yd, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                z_prev = tl.load(z_ptr + h_idx * N + (t - 1)).to(tl.float32)
                zp_t = tl.load(zp_ptr + h_idx * N + t).to(tl.float32)
                dot_ry = tl.sum(r * y_prev, axis=0)
                dot_gy = tl.sum(g_tilde * y_t, axis=0)
                grad_lam_acc += z_prev * dot_ry - zp_t * dot_gy

        tl.store(grad_lam_partial_ptr + pid_bh * NUM_D_BLOCKS + pid_d, grad_lam_acc)

else:  # pragma: no cover
    _compute_z_zp_kernel = None  # type: ignore[assignment]
    _chunk_fwd_summary_kernel = None  # type: ignore[assignment]
    _chunk_fwd_inter_scan_kernel = None  # type: ignore[assignment]
    _chunk_fwd_output_kernel = None  # type: ignore[assignment]
    _chunk_bwd_summary_kernel = None  # type: ignore[assignment]
    _chunk_bwd_inter_scan_kernel = None  # type: ignore[assignment]
    _chunk_bwd_output_kernel = None  # type: ignore[assignment]
    flash_decay_fwd_kernel = None  # type: ignore[assignment]
    flash_decay_bwd_kernel = None  # type: ignore[assignment]


def _triton_chunked_fwd(
    lam_scores: torch.Tensor,
    v_tensor: torch.Tensor,
    layout_bnhd: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Launch 3-pass chunked parallel Triton forward scan for BHND or BNHD layout."""
    if layout_bnhd:
        B, N, H, D = v_tensor.shape
        svb, svn, svh, svd = v_tensor.stride(0), v_tensor.stride(1), v_tensor.stride(2), v_tensor.stride(3)
        out = torch.empty((B, N, H, D), device=v_tensor.device, dtype=v_tensor.dtype)
        sob, son, soh, sod = out.stride(0), out.stride(1), out.stride(2), out.stride(3)
    else:
        B, H, N, D = v_tensor.shape
        svb, svn, svh, svd = v_tensor.stride(0), v_tensor.stride(2), v_tensor.stride(1), v_tensor.stride(3)
        out = torch.empty((B, H, N, D), device=v_tensor.device, dtype=v_tensor.dtype)
        sob, son, soh, sod = out.stride(0), out.stride(2), out.stride(1), out.stride(3)

    lam_f32 = lam_scores.detach().to(torch.float32).contiguous()
    use_ieee = v_tensor.dtype == torch.float32
    M = triton.cdiv(N, _CHUNK_SIZE)
    block_d = min(128, triton.next_power_of_2(max(16, D)))
    num_d_blocks = triton.cdiv(D, block_d)

    z_mat = torch.empty((H, N), device=v_tensor.device, dtype=torch.float32)
    zp_mat = torch.empty((H, N), device=v_tensor.device, dtype=torch.float32)
    _compute_z_zp_kernel[(H,)](lam_f32, z_mat, zp_mat, N)

    if M == 1:
        carry = torch.zeros((B, H, 1, D), device=v_tensor.device, dtype=torch.float32)
    else:
        chunk_end = torch.empty((B, H, M, D), device=v_tensor.device, dtype=torch.float32)
        carry = torch.empty((B, H, M, D), device=v_tensor.device, dtype=torch.float32)
        _chunk_fwd_summary_kernel[(B * H, M, num_d_blocks)](
            v_tensor, lam_f32, chunk_end,
            svb, svn, svh, svd,
            chunk_end.stride(0), chunk_end.stride(1), chunk_end.stride(2), chunk_end.stride(3),
            H, N, D=D, CHUNK=_CHUNK_SIZE, BLOCK_D=block_d,
        )
        _chunk_fwd_inter_scan_kernel[(B * H, num_d_blocks)](
            chunk_end, lam_f32, carry,
            chunk_end.stride(0), chunk_end.stride(1), chunk_end.stride(2), chunk_end.stride(3),
            H, M, D=D, CHUNK=_CHUNK_SIZE, BLOCK_D=block_d,
        )

    _chunk_fwd_output_kernel[(B * H, M, num_d_blocks)](
        v_tensor, lam_f32, carry, z_mat, out,
        svb, svn, svh, svd,
        carry.stride(0), carry.stride(1), carry.stride(2), carry.stride(3),
        sob, son, soh, sod,
        H, N, D=D, CHUNK=_CHUNK_SIZE, BLOCK_D=block_d, USE_IEEE=use_ieee,
    )
    return out, lam_f32, z_mat, zp_mat, block_d


def _triton_chunked_bwd(
    grad_out: torch.Tensor,
    y_saved: torch.Tensor,
    lam_f32: torch.Tensor,
    z_mat: torch.Tensor,
    zp_mat: torch.Tensor,
    block_d: int,
    layout_bnhd: bool,
    v_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch 3-pass chunked parallel Triton backward scan for BHND or BNHD layout."""
    if layout_bnhd:
        B, N, H, D = y_saved.shape
        sgb, sgn, sgh, sgd = grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3)
        syb, syn, syh, syd = y_saved.stride(0), y_saved.stride(1), y_saved.stride(2), y_saved.stride(3)
        grad_v = torch.empty((B, N, H, D), device=grad_out.device, dtype=v_dtype)
        svb, svn, svh, svd = grad_v.stride(0), grad_v.stride(1), grad_v.stride(2), grad_v.stride(3)
    else:
        B, H, N, D = y_saved.shape
        sgb, sgn, sgh, sgd = grad_out.stride(0), grad_out.stride(2), grad_out.stride(1), grad_out.stride(3)
        syb, syn, syh, syd = y_saved.stride(0), y_saved.stride(2), y_saved.stride(1), y_saved.stride(3)
        grad_v = torch.empty((B, H, N, D), device=grad_out.device, dtype=v_dtype)
        svb, svn, svh, svd = grad_v.stride(0), grad_v.stride(2), grad_v.stride(1), grad_v.stride(3)

    use_ieee = v_dtype == torch.float32
    M = triton.cdiv(N, _CHUNK_SIZE)
    num_d_blocks = triton.cdiv(D, block_d)

    if M == 1:
        rev_carry = torch.zeros((B, H, 1, D), device=grad_out.device, dtype=torch.float32)
    else:
        rev_end = torch.empty((B, H, M, D), device=grad_out.device, dtype=torch.float32)
        rev_carry = torch.empty((B, H, M, D), device=grad_out.device, dtype=torch.float32)
        _chunk_bwd_summary_kernel[(B * H, M, num_d_blocks)](
            grad_out, lam_f32, z_mat, rev_end,
            sgb, sgn, sgh, sgd,
            rev_end.stride(0), rev_end.stride(1), rev_end.stride(2), rev_end.stride(3),
            H, N, D=D, CHUNK=_CHUNK_SIZE, BLOCK_D=block_d,
        )
        _chunk_bwd_inter_scan_kernel[(B * H, num_d_blocks)](
            rev_end, lam_f32, rev_carry,
            rev_end.stride(0), rev_end.stride(1), rev_end.stride(2), rev_end.stride(3),
            H, M, D=D, CHUNK=_CHUNK_SIZE, BLOCK_D=block_d,
        )

    grad_lam_partial = torch.empty((B * H * M * num_d_blocks,), device=grad_out.device, dtype=torch.float32)
    _chunk_bwd_output_kernel[(B * H, M, num_d_blocks)](
        grad_out, y_saved, lam_f32, z_mat, zp_mat, rev_carry, grad_v, grad_lam_partial,
        sgb, sgn, sgh, sgd,
        syb, syn, syh, syd,
        rev_carry.stride(0), rev_carry.stride(1), rev_carry.stride(2), rev_carry.stride(3),
        svb, svn, svh, svd,
        H, N, M, D=D, CHUNK=_CHUNK_SIZE, NUM_D_BLOCKS=num_d_blocks, BLOCK_D=block_d, USE_IEEE=use_ieee,
    )
    grad_lam = grad_lam_partial.view(B, H, M * num_d_blocks).sum(dim=(0, 2))
    return grad_lam, grad_v


class FlashDecayFunction(torch.autograd.Function):
    """
    Differentiable Global Decay operator for (B, H, N, D) supporting 3-pass chunked
    parallel CUDA Triton kernels and exact PyTorch CPU / FP64 execution.
    """

    @staticmethod
    def forward(ctx, lam_scores: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        ctx.input_lam_dtype = lam_scores.dtype
        ctx.input_v_dtype = V.dtype

        if V.numel() == 0:
            ctx.empty = True
            ctx.lam_shape = lam_scores.shape
            ctx.lam_device = lam_scores.device
            return V.clone()

        ctx.empty = False
        is_fp64 = V.dtype == torch.float64 or lam_scores.dtype == torch.float64
        use_triton = bool(V.is_cuda and HAS_TRITON and not is_fp64)
        ctx.use_triton = use_triton

        if use_triton:
            out, lam_f32, z_mat, zp_mat, block_d = _triton_chunked_fwd(lam_scores, V, layout_bnhd=False)
            ctx.save_for_backward(out, lam_f32, z_mat, zp_mat)
            ctx.block_d = block_d
            return out

        compute_dtype = torch.float64 if is_fp64 else torch.float32
        ctx.compute_dtype = compute_dtype
        y_up, z_mat, zp_mat = _pytorch_decay_fwd_with_aux(lam_scores, V, compute_dtype)
        ctx.save_for_backward(y_up, lam_scores.detach().to(compute_dtype), z_mat, zp_mat)
        return y_up.to(V.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if ctx.empty:
            grad_lam = torch.zeros(ctx.lam_shape, device=ctx.lam_device, dtype=ctx.input_lam_dtype)
            return grad_lam, grad_out.to(ctx.input_v_dtype)

        y_saved, lam_saved, z_mat, zp_mat = ctx.saved_tensors

        if ctx.use_triton and grad_out.is_cuda and HAS_TRITON:
            grad_lam, grad_v = _triton_chunked_bwd(
                grad_out, y_saved, lam_saved, z_mat, zp_mat,
                block_d=ctx.block_d, layout_bnhd=False, v_dtype=ctx.input_v_dtype,
            )
            return grad_lam.to(ctx.input_lam_dtype), grad_v

        compute_dtype = getattr(ctx, "compute_dtype", torch.float32)
        grad_lam, grad_v = _pytorch_decay_bwd(grad_out, y_saved, lam_saved, z_mat, zp_mat, compute_dtype)
        return grad_lam.to(ctx.input_lam_dtype), grad_v.to(ctx.input_v_dtype)


class ChunkedFlashDecayBNHDFunction(torch.autograd.Function):
    """
    Zero-copy (B, N, H, D) Differentiable Global Decay operator using 3-pass chunked
    parallel Triton kernels on CUDA, avoiding .transpose(1, 2).contiguous() copies.
    """

    @staticmethod
    def forward(ctx, lam_scores: torch.Tensor, V_bnhd: torch.Tensor) -> torch.Tensor:
        ctx.input_lam_dtype = lam_scores.dtype
        ctx.input_v_dtype = V_bnhd.dtype

        if V_bnhd.numel() == 0:
            ctx.empty = True
            ctx.lam_shape = lam_scores.shape
            ctx.lam_device = lam_scores.device
            return V_bnhd.clone()

        ctx.empty = False
        is_fp64 = V_bnhd.dtype == torch.float64 or lam_scores.dtype == torch.float64
        use_triton = bool(V_bnhd.is_cuda and HAS_TRITON and not is_fp64)
        ctx.use_triton = use_triton

        if use_triton:
            out, lam_f32, z_mat, zp_mat, block_d = _triton_chunked_fwd(lam_scores, V_bnhd, layout_bnhd=True)
            ctx.save_for_backward(out, lam_f32, z_mat, zp_mat)
            ctx.block_d = block_d
            return out

        compute_dtype = torch.float64 if is_fp64 else torch.float32
        ctx.compute_dtype = compute_dtype
        V_bhnd = V_bnhd.transpose(1, 2)
        y_up, z_mat, zp_mat = _pytorch_decay_fwd_with_aux(lam_scores, V_bhnd, compute_dtype)
        ctx.save_for_backward(y_up, lam_scores.detach().to(compute_dtype), z_mat, zp_mat)
        return y_up.transpose(1, 2).to(V_bnhd.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if ctx.empty:
            grad_lam = torch.zeros(ctx.lam_shape, device=ctx.lam_device, dtype=ctx.input_lam_dtype)
            return grad_lam, grad_out.to(ctx.input_v_dtype)

        y_saved, lam_saved, z_mat, zp_mat = ctx.saved_tensors

        if ctx.use_triton and grad_out.is_cuda and HAS_TRITON:
            grad_lam, grad_v = _triton_chunked_bwd(
                grad_out, y_saved, lam_saved, z_mat, zp_mat,
                block_d=ctx.block_d, layout_bnhd=True, v_dtype=ctx.input_v_dtype,
            )
            return grad_lam.to(ctx.input_lam_dtype), grad_v

        compute_dtype = getattr(ctx, "compute_dtype", torch.float32)
        grad_lam, grad_v_bhnd = _pytorch_decay_bwd(
            grad_out.transpose(1, 2), y_saved, lam_saved, z_mat, zp_mat, compute_dtype
        )
        return grad_lam.to(ctx.input_lam_dtype), grad_v_bhnd.transpose(1, 2).to(ctx.input_v_dtype)


_HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")


def _flash_decay_fwd_impl(
    lam_scores: torch.Tensor,
    V: torch.Tensor,
    layout_bnhd: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    is_fp64 = V.dtype == torch.float64 or lam_scores.dtype == torch.float64
    aux_dtype = torch.float64 if is_fp64 else torch.float32
    H = V.shape[2] if layout_bnhd else V.shape[1]
    N = V.shape[1] if layout_bnhd else V.shape[2]

    if V.numel() == 0:
        return (
            V.contiguous().clone(),
            lam_scores.detach().to(aux_dtype).contiguous().clone(),
            V.new_empty((H, N), dtype=aux_dtype),
            V.new_empty((H, N), dtype=aux_dtype),
        )

    use_triton = bool(V.is_cuda and HAS_TRITON and not is_fp64)
    if use_triton:
        out, lam_f32, z_mat, zp_mat, _ = _triton_chunked_fwd(lam_scores, V, layout_bnhd=layout_bnhd)
        return out, lam_f32.clone(), z_mat, zp_mat

    V_bhnd = V.transpose(1, 2) if layout_bnhd else V
    y_up, z_mat, zp_mat = _pytorch_decay_fwd_with_aux(lam_scores, V_bhnd, aux_dtype)
    out = y_up.transpose(1, 2).to(V.dtype).contiguous() if layout_bnhd else y_up.to(V.dtype).contiguous()
    return out, lam_scores.detach().to(aux_dtype).clone(), z_mat, zp_mat


def _flash_decay_bwd_impl(
    grad_out: torch.Tensor,
    y_saved: torch.Tensor,
    lam_saved: torch.Tensor,
    z_mat: torch.Tensor,
    zp_mat: torch.Tensor,
    layout_bnhd: bool,
    lam_dtype: torch.dtype,
    v_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if y_saved.numel() == 0:
        return (
            torch.zeros(lam_saved.shape, device=lam_saved.device, dtype=lam_dtype),
            grad_out.to(v_dtype).clone(),
        )

    is_fp64 = v_dtype == torch.float64 or lam_dtype == torch.float64 or lam_saved.dtype == torch.float64
    use_triton = bool(grad_out.is_cuda and HAS_TRITON and not is_fp64)
    if use_triton:
        D = y_saved.shape[-1]
        block_d = min(128, triton.next_power_of_2(max(16, D)))
        grad_lam, grad_v = _triton_chunked_bwd(
            grad_out, y_saved, lam_saved, z_mat, zp_mat,
            block_d=block_d, layout_bnhd=layout_bnhd, v_dtype=v_dtype,
        )
        return grad_lam.to(lam_dtype), grad_v

    compute_dtype = torch.float64 if is_fp64 else torch.float32
    y_bhnd = y_saved.transpose(1, 2).to(compute_dtype) if layout_bnhd else y_saved.to(compute_dtype)
    g_bhnd = grad_out.transpose(1, 2) if layout_bnhd else grad_out
    grad_lam, grad_v_bhnd = _pytorch_decay_bwd(g_bhnd, y_bhnd, lam_saved, z_mat, zp_mat, compute_dtype)
    grad_v = (
        grad_v_bhnd.transpose(1, 2).to(v_dtype).contiguous()
        if layout_bnhd
        else grad_v_bhnd.to(v_dtype).contiguous()
    )
    return grad_lam.to(lam_dtype).contiguous(), grad_v


if _HAS_CUSTOM_OP:

    @torch.library.custom_op("kilat::flash_decay_fwd", mutates_args=())
    def _flash_decay_fwd_op(
        lam_scores: torch.Tensor,
        V: torch.Tensor,
        layout_bnhd: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _flash_decay_fwd_impl(lam_scores, V, layout_bnhd)

    @_flash_decay_fwd_op.register_fake
    def _flash_decay_fwd_fake(
        lam_scores: torch.Tensor,
        V: torch.Tensor,
        layout_bnhd: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        aux_dtype = torch.float64 if (V.dtype == torch.float64 or lam_scores.dtype == torch.float64) else torch.float32
        H = V.shape[2] if layout_bnhd else V.shape[1]
        N = V.shape[1] if layout_bnhd else V.shape[2]
        return (
            V.new_empty(V.shape),
            lam_scores.new_empty(lam_scores.shape, dtype=aux_dtype),
            V.new_empty((H, N), dtype=aux_dtype),
            V.new_empty((H, N), dtype=aux_dtype),
        )

    @torch.library.custom_op("kilat::flash_decay_bwd", mutates_args=())
    def _flash_decay_bwd_op(
        grad_out: torch.Tensor,
        y_saved: torch.Tensor,
        lam_saved: torch.Tensor,
        z_mat: torch.Tensor,
        zp_mat: torch.Tensor,
        layout_bnhd: bool,
        lam_dtype: torch.dtype,
        v_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _flash_decay_bwd_impl(
            grad_out, y_saved, lam_saved, z_mat, zp_mat, layout_bnhd, lam_dtype, v_dtype
        )

    @_flash_decay_bwd_op.register_fake
    def _flash_decay_bwd_fake(
        grad_out: torch.Tensor,
        y_saved: torch.Tensor,
        lam_saved: torch.Tensor,
        z_mat: torch.Tensor,
        zp_mat: torch.Tensor,
        layout_bnhd: bool,
        lam_dtype: torch.dtype,
        v_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            lam_saved.new_empty(lam_saved.shape, dtype=lam_dtype),
            y_saved.new_empty(y_saved.shape, dtype=v_dtype),
        )

    def _flash_decay_setup_context(ctx, inputs, output):
        lam_scores, V, layout_bnhd = inputs
        out, lam_saved, z_mat, zp_mat = output
        ctx.layout_bnhd = bool(layout_bnhd)
        ctx.lam_dtype = lam_scores.dtype
        ctx.v_dtype = V.dtype
        ctx.save_for_backward(out, lam_saved, z_mat, zp_mat)

    def _flash_decay_autograd_bwd(ctx, grad_out, _g_lam, _g_z, _g_zp):
        y_saved, lam_saved, z_mat, zp_mat = ctx.saved_tensors
        grad_lam, grad_v = _flash_decay_bwd_op(
            grad_out, y_saved, lam_saved, z_mat, zp_mat, ctx.layout_bnhd, ctx.lam_dtype, ctx.v_dtype
        )
        return grad_lam, grad_v, None

    _flash_decay_fwd_op.register_autograd(_flash_decay_autograd_bwd, setup_context=_flash_decay_setup_context)


def triton_global_decay(lam_scores: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Differentiable causal exponential decay operator over sequences in (B, H, N, D) layout.
    """
    if _HAS_CUSTOM_OP and not (V.dtype == torch.float64 or lam_scores.dtype == torch.float64):
        out, _, _, _ = _flash_decay_fwd_op(lam_scores, V, False)
        return out
    out_legacy: torch.Tensor = FlashDecayFunction.apply(lam_scores, V)
    return out_legacy


def triton_global_decay_bnhd(lam_scores: torch.Tensor, V_bnhd: torch.Tensor) -> torch.Tensor:
    """
    Zero-copy differentiable causal exponential decay operator in native (B, N, H, D) layout.
    """
    if _HAS_CUSTOM_OP and not (V_bnhd.dtype == torch.float64 or lam_scores.dtype == torch.float64):
        out, _, _, _ = _flash_decay_fwd_op(lam_scores, V_bnhd, True)
        return out
    out_legacy: torch.Tensor = ChunkedFlashDecayBNHDFunction.apply(lam_scores, V_bnhd)
    return out_legacy
