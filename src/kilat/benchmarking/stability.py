"""Numerical-stability metrics, each taken from a published protocol (thresholds live in the YAML).

- Spike score (OLMo 2, arXiv 2501.00656): % of steps at least ``n_std`` standard deviations away from the
  rolling mean of the previous ``window`` values; applied to training loss and gradient L2 norm.
- LR sensitivity (Wortsman et al., arXiv 2309.14322, Sec. 2.2): E_eta[min(l(eta), l0)] - min_eta l(eta) over an
  LR sweep; a diverged run counts as the initial loss l0.
- Output-logit divergence (Wortsman et al., Sec. 3.1.2): log Z of the output softmax drifting.
- Massive activations (Sun et al., arXiv 2402.17762, Sec. 2): residual-stream value with |a| > ``massive_abs``
  and >= ``massive_ratio`` x the median |a| of its hidden state. M-Act (Qwen Gated Attention, arXiv 2505.06708):
  mean over layers of the per-layer max |a|.
- Precision drift: relative L2 error of BF16-autocast logits vs FP32 logits of the same trained model.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn

from kilat.benchmarking.benchmark_config import StabilityMetrics


def spike_score(values: Sequence[float], window: int, n_std: float) -> float:
    """OLMo 2 spike score in percent; NaN when the series is not longer than the window."""
    x = torch.as_tensor(values, dtype=torch.float64)
    if x.numel() <= window:
        return float("nan")
    past = x.unfold(0, window, 1)[:-1]  # past[i] = x[i : i + window], compared with x[i + window]
    mean, std = past.mean(1), past.std(1)
    spikes = (x[window:] - mean).abs() >= n_std * std
    return 100.0 * spikes.double().mean().item()


def lr_sensitivity(final_losses: Sequence[float], init_loss: float) -> float:
    """Wortsman LR sensitivity for one (arm, task) sweep; NaN-or-diverged losses count as ``init_loss``."""
    capped = [min(v, init_loss) if v == v else init_loss for v in final_losses]
    return sum(capped) / len(capped) - min(capped)


def _blocks(model: nn.Module) -> nn.ModuleList:
    layers = getattr(model, "layers", None)
    return layers if layers is not None else model.model.layers  # type: ignore[union-attr, return-value]


@torch.no_grad()
def trained_model_stability(model: nn.Module, x: torch.Tensor, cfg: StabilityMetrics) -> Dict[str, Any]:
    """Post-training probes on a fixed batch: output log Z, massive activations, BF16-vs-FP32 logit drift."""
    model.eval()
    hidden: List[torch.Tensor] = []
    hooks = [blk.register_forward_hook(lambda _m, _i, out: hidden.append((out[0] if isinstance(out, tuple) else out)
                                                                         .detach().float()))
             for blk in _blocks(model)]
    try:
        logits = model(x, use_cache=False).logits.float()
    finally:
        for h in hooks:
            h.remove()
    log_z = torch.logsumexp(logits, dim=-1)
    per_layer_max = torch.stack([h.abs().amax() for h in hidden])
    per_layer_ratio = torch.stack([h.abs().amax() / h.abs().median().clamp_min(torch.finfo(torch.float32).tiny)
                                   for h in hidden])
    massive = (per_layer_max > cfg.massive_abs) & (per_layer_ratio >= cfg.massive_ratio)
    out = {"output_logZ_mean": log_z.mean().item(), "output_logZ_max": log_z.amax().item(),
           "output_logit_absmax": logits.abs().amax().item(), "m_act_mean": per_layer_max.mean().item(),
           "max_act": per_layer_max.amax().item(), "max_act_median_ratio": per_layer_ratio.amax().item(),
           "n_massive_layers": int(massive.sum())}
    out["bf16_logit_rel_l2"] = float("nan")  # e.g. Colab T4: no BF16 support
    if x.device.type == "cpu" or torch.cuda.is_bf16_supported():
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            bf16 = model(x, use_cache=False).logits.float()
        out["bf16_logit_rel_l2"] = ((bf16 - logits).norm() / logits.norm().clamp_min(torch.finfo(torch.float32).tiny)).item()
    return out
