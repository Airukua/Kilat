from __future__ import annotations

import math
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kilat.models.kernels.swiglu import triton_silu_mul, triton_silu_mul_fused
from kilat.models.norm import resolve_amp_dtype
from kilat.utils.validators import (
    validate_choice,
    validate_finite_tensor,
    validate_less_equal,
    validate_non_negative_int,
    validate_positive_int,
    validate_probability,
    validate_tensor_last_dim,
    validate_tensor_rank,
)

_EXPERTS_IMPL_KEY = "experts_implementation"
_IMPL_AUTO = "auto"
_IMPL_EAGER = "eager"
_IMPL_GROUPED_MM = "grouped_mm"
_IMPL_BATCHED_MM = "batched_mm"
_VALID_EXPERTS_IMPLS = (_IMPL_AUTO, _IMPL_EAGER, _IMPL_GROUPED_MM, _IMPL_BATCHED_MM)
ExpertsImplementation = Literal["auto", "eager", "grouped_mm", "batched_mm"]

_GROUPED_MM_FN = getattr(F, _IMPL_GROUPED_MM, getattr(torch, "_grouped_mm", None))
_compiler_disable = getattr(getattr(torch, "compiler", None), "disable", lambda fn: fn)


def _is_native_grouped_mm_device(device: torch.device) -> bool:
    """Return True on Hopper (SM 9.0) or datacenter Blackwell (SM 10.0) with native CUTLASS grouped_mm.

    Workstation Blackwell SM 12.0 (GB202 / RTX PRO 6000) lacks TMEM/wgmma and falls back
    to PyTorch's host-loop ``offs.cpu()`` path in PyTorch <= 2.11, where fused-3D eager
    split is faster and lower-VRAM.
    """
    if _GROUPED_MM_FN is None or device.type != "cuda":
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major in (9, 10)
    except Exception:
        return False


class SwiGLU(nn.Module):
    """
    SwiGLU (SiLU-Gated Linear Unit) feed-forward block:
        SwiGLU(x) = down(Dropout(SiLU(gate(x)) * up(x)))
    """

    def __init__(
        self,
        dim: int,
        ff_mult: float = 8 / 3,
        dropout: float = 0.0,
        debug_nan_checks: bool = False,
    ) -> None:
        super().__init__()
        validate_positive_int("dim", dim)
        if ff_mult <= 0:
            raise ValueError(f"ff_mult must be positive, got {ff_mult}")
        validate_probability("dropout", dropout)

        hidden = max(64, ((int(dim * ff_mult) + 63) // 64) * 64)

        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.drop: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.debug_nan_checks = debug_nan_checks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 2:
            raise ValueError(f"x must have rank >= 2, got shape {tuple(x.shape)}")
        validate_tensor_last_dim(x, self.down.out_features, "x")

        out = self.down(self.drop(triton_silu_mul(self.gate(x), self.up(x))))
        if self.debug_nan_checks:
            return validate_finite_tensor(out, "SwiGLU output")
        return out


class RoutedSwiGLUExperts(nn.Module):
    """HF transformers v5-inspired 3D fused SwiGLU experts.

    Stores all routed experts in two contiguous 3D parameters:
      - ``gate_up_proj``: ``(E, 2 * H, D)`` — fuses ``gate`` and ``up`` into 1 GEMM (50% fewer input reads)
      - ``down_proj``: ``(E, D, H)``

    Preserves 100% ``strict=True`` checkpoint backward compatibility with legacy
    ``nn.ModuleList[SwiGLU]`` checkpoints via ``_load_from_state_dict``.
    """

    def __init__(
        self,
        num_experts: int,
        dim: int,
        ff_mult: float = 8 / 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        validate_positive_int("num_experts", num_experts)
        validate_positive_int("dim", dim)
        if ff_mult <= 0:
            raise ValueError(f"ff_mult must be positive, got {ff_mult}")
        validate_probability("dropout", dropout)

        hidden = max(64, ((int(dim * ff_mult) + 63) // 64) * 64)
        self.num_experts = num_experts
        self.dim = dim
        self.hidden_dim = hidden
        self.dropout = float(dropout)
        self.drop: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * hidden, dim))
        self.down_proj = nn.Parameter(torch.empty(num_experts, dim, hidden))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Match nn.Linear default Kaiming-uniform init when instantiated standalone."""
        bound_in = 1.0 / math.sqrt(self.dim)
        bound_h = 1.0 / math.sqrt(self.hidden_dim)
        nn.init.uniform_(self.gate_up_proj, -bound_in, bound_in)
        nn.init.uniform_(self.down_proj, -bound_h, bound_h)

    def __len__(self) -> int:
        return self.num_experts

    def forward_expert(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """Execute a single routed expert ``idx`` using fused ``gate_up`` GEMM."""
        w_gu = self.gate_up_proj[idx]
        w_dn = self.down_proj[idx]
        if w_gu.dtype != x.dtype:
            w_gu = w_gu.to(x.dtype)
            w_dn = w_dn.to(x.dtype)
        act = self.drop(triton_silu_mul_fused(F.linear(x, w_gu)))
        return F.linear(act, w_dn)

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Transparently migrate legacy ``{prefix}{i}.{gate,up,down}.weight`` keys on load."""
        gu_key = f"{prefix}gate_up_proj"
        dn_key = f"{prefix}down_proj"
        legacy_probe = f"{prefix}0.gate.weight"
        if gu_key not in state_dict and legacy_probe in state_dict:
            gates, ups, downs = [], [], []
            complete = True
            for i in range(self.num_experts):
                gk = f"{prefix}{i}.gate.weight"
                uk = f"{prefix}{i}.up.weight"
                dk = f"{prefix}{i}.down.weight"
                if gk in state_dict and uk in state_dict and dk in state_dict:
                    gates.append(state_dict.pop(gk))
                    ups.append(state_dict.pop(uk))
                    downs.append(state_dict.pop(dk))
                else:
                    complete = False
                    break
            if complete:
                state_dict[gu_key] = torch.stack(
                    [torch.cat([g, u], dim=0) for g, u in zip(gates, ups)], dim=0
                )
                state_dict[dn_key] = torch.stack(downs, dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class DeepSeekMoE(nn.Module):
    """
    DeepSeek-V2 / V3 Mixture-of-Experts with optional shared experts, fine-grained
    expert segmentation, 3D fused ``RoutedSwiGLUExperts``, FP32 router computation,
    exact 1/K_eff load-balancing, Top-1 router gradient preservation, and optional
    auxiliary-loss-free bias balancing.
    """

    expert_bias: torch.Tensor

    def __init__(
        self,
        dim: int,
        num_routed_experts: int = 64,
        num_shared_experts: int = 2,
        active_experts: int = 8,
        fine_grained_factor: int = 1,
        ff_mult: float = 8 / 3,
        dropout: float = 0.0,
        aux_loss_coef: float = 0.001,
        device_balance_coef: float = 0.001,
        router_balance_mode: Literal["aux_loss", "bias_free"] = "aux_loss",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        renormalize_topk: bool = kwargs.pop("renormalize_topk", True)
        bias_update_speed: float = kwargs.pop("bias_update_speed", 1e-3)
        experts_implementation: ExpertsImplementation = kwargs.pop(
            _EXPERTS_IMPL_KEY, _IMPL_AUTO
        )
        debug_nan_checks: bool = kwargs.pop("debug_nan_checks", False)
        validate_positive_int("dim", dim)
        validate_positive_int("num_routed_experts", num_routed_experts)
        validate_non_negative_int("num_shared_experts", num_shared_experts)
        validate_positive_int("active_experts", active_experts)
        validate_positive_int("fine_grained_factor", fine_grained_factor)
        validate_less_equal("active_experts", active_experts, num_routed_experts)
        validate_probability("dropout", dropout)
        validate_choice("router_balance_mode", router_balance_mode, ("aux_loss", "bias_free"))
        validate_choice(_EXPERTS_IMPL_KEY, experts_implementation, _VALID_EXPERTS_IMPLS)
        if bias_update_speed < 0.0:
            raise ValueError(f"bias_update_speed must be >= 0.0, got {bias_update_speed}")

        self.dim = dim
        self.num_routed_experts = num_routed_experts
        self.num_shared_experts = num_shared_experts
        self.active_experts = active_experts
        self.fine_grained_factor = fine_grained_factor
        self.total_routed_experts = num_routed_experts * fine_grained_factor
        self.effective_active_experts = active_experts * fine_grained_factor
        self.dropout = float(dropout)
        self.aux_loss_coef = aux_loss_coef
        self.device_balance_coef = device_balance_coef
        self.router_balance_mode = router_balance_mode
        self.bias_update_speed = float(bias_update_speed)
        self.experts_implementation = experts_implementation
        self.renormalize_topk = renormalize_topk
        self.debug_nan_checks = debug_nan_checks

        expert_ff_mult = ff_mult / float(fine_grained_factor)

        self.router = nn.Linear(dim, self.total_routed_experts, bias=False)
        self.register_buffer(
            "expert_bias",
            torch.zeros(self.total_routed_experts, dtype=torch.float32),
            persistent=(router_balance_mode == "bias_free"),
        )

        self.shared_experts = nn.ModuleList(
            [
                SwiGLU(dim, ff_mult=ff_mult, dropout=dropout, debug_nan_checks=debug_nan_checks)
                for _ in range(num_shared_experts)
            ]
        )
        self.routed_experts = RoutedSwiGLUExperts(
            num_experts=self.total_routed_experts,
            dim=dim,
            ff_mult=expert_ff_mult,
            dropout=dropout,
        )

        # Detached async health telemetry read by FlightRecorderCallback only at logging steps
        self._last_router_stats: Optional[Dict[str, torch.Tensor]] = None
        self._accum_expert_counts: Optional[torch.Tensor] = None

    def _naive_reference_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simple reference MoE forward pass for Gate 3 equivalence verification.
        """
        B, S, D = x.shape
        router_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_flat = x.reshape(-1, D)
        T = x_flat.shape[0]
        K_eff = self.effective_active_experts
        N_r = self.total_routed_experts

        shared_out = torch.zeros_like(x)
        for s_exp in self.shared_experts:
            shared_out = shared_out + s_exp(x)

        logits = F.linear(x_flat.to(router_dtype), self.router.weight.to(router_dtype))
        probs = F.softmax(logits, dim=-1)
        selection_scores = probs + self.expert_bias.to(router_dtype) if self.router_balance_mode == "bias_free" else probs
        _, topk_idx = torch.topk(selection_scores, K_eff, dim=-1)
        topk_w = probs.gather(dim=-1, index=topk_idx)
        if K_eff > 1 and self.renormalize_topk:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-12)

        routed_out = torch.zeros_like(x_flat)
        for t in range(T):
            for k in range(K_eff):
                e_id = int(topk_idx[t, k].item())
                w_tk = topk_w[t, k].to(x.dtype)
                routed_out[t : t + 1] = routed_out[t : t + 1] + w_tk * self.routed_experts.forward_expert(
                    e_id, x_flat[t : t + 1]
                )

        counts = torch.bincount(topk_idx.reshape(-1), minlength=N_r)
        expert_fraction = counts.to(router_dtype) / float(max(1, T * K_eff))
        prob_avg = probs.mean(dim=0)
        if self.router_balance_mode == "bias_free":
            total_aux = (probs.sum() * 0.0).to(x.dtype)
        else:
            exp_bal = float(N_r) * (expert_fraction * prob_avg).sum()
            dev_bal = torch.var(expert_fraction, dim=0, unbiased=False) * float(N_r) if N_r > 1 else torch.zeros((), device=x.device, dtype=router_dtype)
            total_aux = (self.aux_loss_coef * exp_bal + self.device_balance_coef * dev_bal).to(x.dtype)

        return (shared_out.reshape(-1, D) + routed_out).reshape(B, S, D), total_aux

    @torch.no_grad()
    def update_expert_bias(self, gamma: Optional[float] = None) -> None:
        """DeepSeek-V3 auxiliary-loss-free dynamic router bias update across accumulated micro-batches."""
        if self.router_balance_mode != "bias_free":
            return
        if self._accum_expert_counts is not None:
            tot = self._accum_expert_counts.to(self.expert_bias.dtype)
            frac = tot / tot.sum().clamp_min(1.0)
            self._accum_expert_counts = None
        elif self._last_router_stats is not None:
            frac = self._last_router_stats["expert_fraction"].to(self.expert_bias.dtype)
        else:
            return
        step_gamma = self.bias_update_speed if gamma is None else float(gamma)
        self.expert_bias.add_(step_gamma * torch.sign(1.0 / float(self.total_routed_experts) - frac))

    def _run_grouped_mm_dispatch(
        self,
        x_routed: torch.Tensor,
        flat_expert_ids: torch.Tensor,
        flat_weights: torch.Tensor,
        counts: torch.Tensor,
        k_eff: int,
    ) -> torch.Tensor:
        """Zero-sync 16-aligned padded grouped GEMM dispatch (Hopper SM90 / B200 SM100, BF16).

        Pads every expert group to a non-zero multiple of ``A = 16`` inside a static
        upper-bound buffer ``M + E * A`` with zero sentinel inputs so empty experts
        never trigger ``Invalid strides/sizes`` crashes or uninitialized gradient leaks.
        """
        T, _ = x_routed.shape
        M = flat_expert_ids.shape[0]
        E = self.total_routed_experts
        A = 16
        dtype = x_routed.dtype
        device = x_routed.device

        sorted_expert_ids, perm = flat_expert_ids.sort()
        sorted_token_ids = torch.div(perm, k_eff, rounding_mode="floor")
        sorted_weights = flat_weights.index_select(0, perm).to(dtype).unsqueeze(-1)

        with torch.no_grad():
            real_ends = counts.cumsum(0)
            real_starts = real_ends - counts
            padded_counts = ((counts + A - 1) // A).clamp_min(1) * A
            offs = padded_counts.cumsum(0, dtype=torch.int32)
            padded_starts = offs.to(torch.int64) - padded_counts
            r = torch.arange(M, device=device, dtype=torch.int64)
            dst_pos = r + (padded_starts - real_starts).index_select(0, sorted_expert_ids)
            padded_token_ids = torch.full((M + E * A,), T, device=device, dtype=torch.int64)
            padded_token_ids.scatter_(0, dst_pos, sorted_token_ids)

        x_with_zero = F.pad(x_routed, (0, 0, 0, 1))
        padded_inputs = x_with_zero.index_select(0, padded_token_ids)

        w_gu_t = self.routed_experts.gate_up_proj.to(dtype).transpose(-2, -1)
        w_dn_t = self.routed_experts.down_proj.to(dtype).transpose(-2, -1)
        gate_up = _GROUPED_MM_FN(padded_inputs, w_gu_t, offs=offs)
        act = triton_silu_mul_fused(gate_up)
        if self.dropout > 0.0 and self.training:
            act = F.dropout(act, p=self.dropout, training=True)
        padded_out = _GROUPED_MM_FN(act.contiguous(), w_dn_t, offs=offs)

        real_out = padded_out.index_select(0, dst_pos) * sorted_weights
        routed_output = torch.zeros_like(x_routed)
        routed_output.index_add_(0, sorted_token_ids, real_out)
        return routed_output

    def _run_batched_mm_dispatch(
        self,
        x_routed: torch.Tensor,
        flat_expert_ids: torch.Tensor,
        flat_weights: torch.Tensor,
        k_eff: int,
    ) -> torch.Tensor:
        """Zero-sync ``torch.bmm`` dispatch for small-token autoregressive decode (T <= 32)."""
        T, D = x_routed.shape
        dtype = x_routed.dtype
        x_exp = x_routed.unsqueeze(1).expand(T, k_eff, D).reshape(-1, 1, D)
        w_gu = self.routed_experts.gate_up_proj.index_select(0, flat_expert_ids).to(dtype).transpose(-2, -1)
        w_dn = self.routed_experts.down_proj.index_select(0, flat_expert_ids).to(dtype).transpose(-2, -1)
        act = triton_silu_mul_fused(torch.bmm(x_exp, w_gu))
        out = torch.bmm(act, w_dn).squeeze(1) * flat_weights.to(dtype).unsqueeze(-1)
        return out.view(T, k_eff, D).sum(dim=1)

    @_compiler_disable
    def _run_sparse_split_dispatch(
        self,
        x_routed: torch.Tensor,
        flat_expert_ids: torch.Tensor,
        flat_weights: torch.Tensor,
        counts: torch.Tensor,
        k_eff: int,
    ) -> torch.Tensor:
        """Token-sorted sparse split dispatch over 3D fused ``gate_up_proj`` / ``down_proj``.

        Cuts GEMMs by 33% (24 -> 16/layer) and halves input HBM reads across all GPUs
        (T4, Ada, Ampere, Blackwell SM 12.0) and CPU/FP64 while skipping 0-token experts.
        """
        routed_output = torch.zeros_like(x_routed)
        _, perm = flat_expert_ids.sort()
        sorted_token_ids = torch.div(perm, k_eff, rounding_mode="floor")
        sorted_weights = flat_weights.index_select(0, perm).to(x_routed.dtype).unsqueeze(-1)
        sorted_inputs = x_routed.index_select(0, sorted_token_ids)

        split_sizes = counts.tolist()
        input_chunks = torch.split(sorted_inputs, split_sizes, dim=0)
        # Unbind once so autograd uses a single UnbindBackward0 stack instead of
        # E separate SelectBackward0 full-(E, 2H, D) zero-tensor allocations!
        w_gu_all = self.routed_experts.gate_up_proj
        w_dn_all = self.routed_experts.down_proj
        if w_gu_all.dtype != x_routed.dtype:
            w_gu_all = w_gu_all.to(x_routed.dtype)
            w_dn_all = w_dn_all.to(x_routed.dtype)
        w_gu_list = w_gu_all.unbind(0)
        w_dn_list = w_dn_all.unbind(0)
        drop_fn = self.routed_experts.drop
        out_chunks = [
            F.linear(drop_fn(triton_silu_mul_fused(F.linear(chunk, w_gu_list[idx]))), w_dn_list[idx])
            for idx, (chunk, cnt) in enumerate(zip(input_chunks, split_sizes))
            if cnt > 0
        ]
        if out_chunks:
            cat_out = torch.cat(out_chunks, dim=0)
            if cat_out.dtype != x_routed.dtype:
                cat_out = cat_out.to(x_routed.dtype)
            sorted_outputs = cat_out * sorted_weights
            routed_output.index_add_(0, sorted_token_ids, sorted_outputs)
        return routed_output

    def _select_dispatch_backend(self, x_routed: torch.Tensor, num_tokens: int) -> str:
        impl = self.experts_implementation
        if impl == _IMPL_GROUPED_MM:
            if _GROUPED_MM_FN is not None and x_routed.is_cuda and x_routed.dtype == torch.bfloat16:
                return _IMPL_GROUPED_MM
            return _IMPL_EAGER
        if impl == _IMPL_BATCHED_MM:
            return _IMPL_BATCHED_MM
        if impl == _IMPL_EAGER:
            return _IMPL_EAGER
        # "auto" selection:
        if not self.training and x_routed.is_cuda and num_tokens <= 32 and self.dropout == 0.0:
            return _IMPL_BATCHED_MM
        if (
            x_routed.dtype == torch.bfloat16
            and num_tokens > 32
            and self.dim % 8 == 0
            and self.routed_experts.hidden_dim % 8 == 0
            and _is_native_grouped_mm_device(x_routed.device)
        ):
            return _IMPL_GROUPED_MM
        return _IMPL_EAGER

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        validate_tensor_rank(x, 3, "x")
        validate_tensor_last_dim(x, self.dim, "x")
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)  # (T, D)
        num_tokens = x_flat.shape[0]
        N_r = self.total_routed_experts
        K_eff = self.effective_active_experts
        compute_dtype = resolve_amp_dtype(x)

        # 1. Shared experts (supports num_shared_experts == 0 cleanly; avoids zero buffer when == 1)
        if self.num_shared_experts == 1:
            shared_output = self.shared_experts[0](x)
        elif self.num_shared_experts > 1:
            shared_output = self.shared_experts[0](x)
            for s_expert in self.shared_experts[1:]:
                shared_output = shared_output + s_expert(x)
        else:
            shared_output = torch.zeros((B, S, D), device=x.device, dtype=compute_dtype)

        # 2. Router computation in FP32 (or FP64 during gradcheck)
        router_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        router_logits = F.linear(x_flat.to(router_dtype), self.router.weight.to(router_dtype))
        router_probs = F.softmax(router_logits, dim=-1)  # (T, N_r)

        if self.router_balance_mode == "bias_free":
            selection_scores = router_probs + self.expert_bias.to(router_dtype)
        else:
            selection_scores = router_probs

        _, topk_indices = torch.topk(selection_scores, K_eff, dim=-1)  # (T, K_eff)
        topk_weights = router_probs.gather(dim=-1, index=topk_indices)  # (T, K_eff)

        # Preserve router gradient when K_eff == 1 (dividing w_1 / w_1 == 1.0 kills gradient!)
        if K_eff > 1 and self.renormalize_topk:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-12)

        # 3. Static-shape expert counts & 3D fused expert dispatch
        flat_expert_ids = topk_indices.reshape(-1)  # (T * K_eff,)
        flat_weights = topk_weights.reshape(-1)  # (T * K_eff,)
        x_routed = x_flat if x_flat.dtype == compute_dtype else x_flat.to(compute_dtype)
        backend = self._select_dispatch_backend(x_routed, num_tokens) if num_tokens > 0 else _IMPL_EAGER

        # Inference fast path: when bias_free (aux_loss == 0 identically) and no gradients are tracked,
        # skip counts/scatter_add/router-entropy telemetry that is only consumed during training.
        skip_eval_stats = (
            not self.training
            and not torch.is_grad_enabled()
            and self.router_balance_mode == "bias_free"
            and backend == _IMPL_BATCHED_MM
        )
        counts: Optional[torch.Tensor] = None
        if not skip_eval_stats:
            counts = torch.zeros(N_r, device=x.device, dtype=torch.int64)
            if flat_expert_ids.numel() > 0:
                counts.scatter_add_(0, flat_expert_ids, torch.ones_like(flat_expert_ids, dtype=torch.int64))

        if num_tokens > 0:
            if backend == _IMPL_GROUPED_MM:
                assert counts is not None
                routed_output = self._run_grouped_mm_dispatch(
                    x_routed, flat_expert_ids, flat_weights, counts, K_eff
                )
            elif backend == _IMPL_BATCHED_MM:
                routed_output = self._run_batched_mm_dispatch(
                    x_routed, flat_expert_ids, flat_weights, K_eff
                )
            else:
                assert counts is not None
                routed_output = self._run_sparse_split_dispatch(
                    x_routed, flat_expert_ids, flat_weights, counts, K_eff
                )
        else:
            routed_output = torch.zeros_like(x_routed)

        shared_flat = shared_output.reshape(-1, D)
        if shared_flat.dtype != compute_dtype:
            shared_flat = shared_flat.to(compute_dtype)
        output = (shared_flat + routed_output).reshape(B, S, D)

        if skip_eval_stats:
            return output, output.new_zeros(())

        assert counts is not None
        # 4. Exact DeepSeek-V2 load-balancing loss (normalized by K_eff so balanced sum == 1.0)
        denom = float(max(1, num_tokens * K_eff))
        expert_fraction = counts.to(router_dtype) / denom  # sums to 1.0!
        router_prob_avg = router_probs.mean(dim=0)  # sums to 1.0!

        with torch.no_grad():
            eps_ent = 1e-12
            norm_denom = math.log(max(2, N_r))
            entropy = -(expert_fraction * (expert_fraction + eps_ent).log()).sum() / norm_denom
            max_load_ratio = expert_fraction.max() * float(N_r)
            self._last_router_stats = {
                "expert_fraction": expert_fraction.detach(),
                "entropy_norm": entropy.detach(),
                "max_load_ratio": max_load_ratio.detach(),
            }
            if self.training and self.router_balance_mode == "bias_free":
                c_det = counts.detach()
                self._accum_expert_counts = c_det if self._accum_expert_counts is None else self._accum_expert_counts + c_det

        if self.router_balance_mode == "bias_free":
            total_aux_loss = (router_probs.sum() * 0.0).to(compute_dtype)
        else:
            expert_balance_loss = float(N_r) * (expert_fraction * router_prob_avg).sum()
            device_balance_loss = torch.var(expert_fraction, dim=0, unbiased=False) * float(N_r) if N_r > 1 else torch.zeros((), device=x.device, dtype=router_dtype)
            total_aux_loss = (self.aux_loss_coef * expert_balance_loss + self.device_balance_coef * device_balance_loss).to(compute_dtype)

        if self.debug_nan_checks:
            validate_finite_tensor(output, "DeepSeekMoE output")
            validate_finite_tensor(total_aux_loss, "DeepSeekMoE aux_loss")

        return output, total_aux_loss


class FeedForward(nn.Module):
    """
    Unified feed-forward block operating as dense SwiGLU or DeepSeekMoE.
    """

    def __init__(
        self,
        dim: Optional[int] = None,
        mode: Literal["dense", "moe", "swiglu"] = "moe",
        ff_mult: float = 8 / 3,
        dropout: float = 0.0,
        num_experts: int = 8,
        num_shared_experts: int = 2,
        active_experts: int = 2,
        fine_grained_factor: int = 1,
        aux_loss_coef: float = 0.01,
        config: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        device_balance_coef: float = kwargs.pop("device_balance_coef", 0.001)
        router_balance_mode: Literal["aux_loss", "bias_free"] = kwargs.pop("router_balance_mode", "aux_loss")
        bias_update_speed: float = kwargs.pop("bias_update_speed", 1e-3)
        experts_implementation: ExpertsImplementation = kwargs.pop(
            _EXPERTS_IMPL_KEY, _IMPL_AUTO
        )
        debug_nan_checks: bool = kwargs.pop("debug_nan_checks", False)
        if config is not None:
            dim = int(config.n_embd)
            mode = config.ffn_mode
            ff_mult = float(getattr(config, "ff_mult", 8 / 3))
            dropout = float(config.ffn_dropout)
            num_experts = int(config.num_experts)
            num_shared_experts = int(getattr(config, "num_shared_experts", 2))
            active_experts = int(config.active_experts)
            fine_grained_factor = int(getattr(config, "fine_grained_factor", 1))
            aux_loss_coef = float(config.aux_loss_coef)
            device_balance_coef = float(getattr(config, "device_balance_coef", 0.0))
            router_balance_mode = getattr(config, "router_balance_mode", "aux_loss")
            bias_update_speed = float(getattr(config, "bias_update_speed", 1e-3))
            experts_implementation = getattr(config, _EXPERTS_IMPL_KEY, _IMPL_AUTO)
            debug_nan_checks = bool(getattr(config, "debug_nan_checks", False))

        if dim is None:
            raise ValueError("FeedForward requires either `dim` or `config`.")

        validate_positive_int("dim", dim)
        validate_choice("mode", mode, ("dense", "moe", "swiglu"))

        self.mode = mode
        self.dim = dim
        self.is_moe = mode == "moe"

        if mode in ("dense", "swiglu"):
            self.layer: nn.Module = SwiGLU(
                dim=dim,
                ff_mult=ff_mult,
                dropout=dropout,
                debug_nan_checks=debug_nan_checks,
            )
            self.num_experts = 1
            self.num_shared_experts = 0
            self.active_experts = 1
            self.fine_grained_factor = 1
            self.total_routed_experts = 1
            self.effective_active_experts = 1
        else:
            self.layer = DeepSeekMoE(
                dim=dim,
                num_routed_experts=num_experts,
                num_shared_experts=num_shared_experts,
                active_experts=active_experts,
                fine_grained_factor=fine_grained_factor,
                ff_mult=ff_mult,
                dropout=dropout,
                aux_loss_coef=aux_loss_coef,
                device_balance_coef=device_balance_coef,
                router_balance_mode=router_balance_mode,
                bias_update_speed=bias_update_speed,
                experts_implementation=experts_implementation,
                debug_nan_checks=debug_nan_checks,
            )
            self.num_experts = num_experts
            self.num_shared_experts = num_shared_experts
            self.active_experts = active_experts
            self.fine_grained_factor = fine_grained_factor
            self.total_routed_experts = num_experts * fine_grained_factor
            self.effective_active_experts = active_experts * fine_grained_factor

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.is_moe:
            return self.layer(x)
        return self.layer(x), None
