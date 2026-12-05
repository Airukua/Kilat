"""Component-level numerical checks (John6666 L4 evaluation, sec. 4), run on the benchmark GPU.

- Global Decay: low-precision recurrence vs an FP64 recurrence on the same (already rounded) inputs, one lambda
  per head: output, value-gradient and decay-parameter-gradient relative L2.
- Kilat attention at recall ratios 0 / 0.5 / 1 (all Decay, within-layer mix, all MLA), in a small full model:
  BF16/FP16 autocast vs FP32 logits and parameter gradients, cached two-chunk forward vs full forward, and an
  exact causal-prefix check (changing tokens after ``prefix_len`` must not change earlier logits).

Small-shape numerical checks, not a long-context quality test. TF32 is disabled for the FP32 references.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import torch
import torch.nn as nn

from kilat.benchmarking.benchmark_config import AttentionNumerics, ComponentNumericsSection, DecayNumerics
from kilat.configs.model_config import KilatConfig
from kilat.models.decay import run_global_decay_recurrence
from kilat.models.transformer import KilatTransformer

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _rel(actual: torch.Tensor, reference: torch.Tensor) -> float:
    actual, reference = actual.double().cpu(), reference.double().cpu()
    return ((actual - reference).norm() / reference.norm().clamp_min(torch.finfo(torch.float64).tiny)).item()


def _supported(precision: str, device: torch.device) -> bool:
    return device.type != "cuda" or precision != "bf16" or torch.cuda.is_bf16_supported()


def _decay_pass(v: torch.Tensor, log_lambda: torch.Tensor, grad_out: torch.Tensor, heads: int, head_dim: int):
    v, log_lambda = v.detach().requires_grad_(), log_lambda.detach().requires_grad_()
    out, _ = run_global_decay_recurrence(v, log_lambda, heads, head_dim)
    (out.float() * grad_out.to(out.device).float()).sum().backward()
    return out.detach(), v.grad, log_lambda.grad


def check_decay(cfg: DecayNumerics, precision: str, seed: int, device: torch.device) -> Dict[str, Any]:
    heads = len(cfg.decays)
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(cfg.batch, cfg.seq_len, heads * cfg.head_dim, generator=gen).to(DTYPES[precision])
    log_lambda = torch.tensor([math.log(d / (1 - d)) for d in cfg.decays])  # lambda = sigmoid(log_lambda)
    grad_out = torch.randn(cfg.batch, cfg.seq_len, heads * cfg.head_dim, generator=gen)
    # Reference: FP64 on CPU over the represented (rounded) inputs, as in the L4 check.
    ref = _decay_pass(v.double(), log_lambda.double(), grad_out.double(), heads, cfg.head_dim)
    low = _decay_pass(v.to(device), log_lambda.to(device), grad_out, heads, cfg.head_dim)
    return {"output_rel_l2": _rel(low[0], ref[0]), "input_grad_rel_l2": _rel(low[1], ref[1]),
            "decay_param_grad_rel_l2": _rel(low[2], ref[2]),
            "finite": bool(all(torch.isfinite(t).all() for t in low))}


def _attention_model(cfg: AttentionNumerics, recall_ratio: float) -> nn.Module:
    return KilatTransformer(KilatConfig(
        vocab_size=cfg.vocab_size, n_embd=cfg.n_embd, n_layer=cfg.n_layer, n_head=cfg.n_head,
        max_position_embeddings=cfg.seq_len, recall_ratio=recall_ratio, recall_pattern="uniform",
        latent_dim=cfg.latent_dim, use_rope=True, rope_head_dim=cfg.rope_head_dim, ffn_mode="dense",
    ))


def _logits_and_grads(model: nn.Module, ids: torch.Tensor, grad_out: torch.Tensor, dtype: Any):
    model.zero_grad(set_to_none=True)
    with torch.autocast(ids.device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        logits = model(ids, use_cache=False).logits
    (logits.float() * grad_out).sum().backward()
    grads = torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.grad is not None])
    return logits.detach().float(), grads


@torch.no_grad()
def _cache_and_prefix(model: nn.Module, ids: torch.Tensor, cfg: AttentionNumerics, dtype: Any, vocab: int):
    with torch.autocast(ids.device.type, dtype=dtype):
        full = model(ids, use_cache=False).logits.float()
        first = model(ids[:, :cfg.cache_split], use_cache=True)
        rest = model(ids[:, cfg.cache_split:], past_key_values=first.past_key_values, use_cache=True)
        changed = ids.clone()
        changed[:, cfg.prefix_len:] = (changed[:, cfg.prefix_len:] + 1) % vocab
        other = model(changed, use_cache=False).logits.float()
    cached = torch.cat([first.logits, rest.logits], dim=1).float()
    prefix_diff = (other[:, :cfg.prefix_len] - full[:, :cfg.prefix_len]).abs().max().item()
    return _rel(cached, full), prefix_diff


def check_attention(cfg: AttentionNumerics, recall_ratio: float, precision: str, seed: int,
                    device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model = _attention_model(cfg, recall_ratio).to(device)
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab_size, (cfg.batch, cfg.seq_len), generator=gen).to(device)
    grad_out = torch.randn(cfg.batch, cfg.seq_len, cfg.vocab_size, generator=gen).to(device)
    ref_logits, ref_grads = _logits_and_grads(model, ids, grad_out, None)
    logits, grads = _logits_and_grads(model, ids, grad_out, DTYPES[precision])
    cache_rel, prefix_diff = _cache_and_prefix(model.eval(), ids, cfg, DTYPES[precision], cfg.vocab_size)
    return {"output_rel_l2": _rel(logits, ref_logits), "param_grad_rel_l2": _rel(grads, ref_grads),
            "cache_vs_full_rel_l2": cache_rel, "prefix_max_abs_diff": prefix_diff, "prefix_unchanged": prefix_diff == 0.0,
            "finite": bool(torch.isfinite(logits).all() and torch.isfinite(grads).all())}


def run_component_numerics(section: ComponentNumericsSection, device: torch.device) -> List[Dict[str, Any]]:
    """One row per (component, recall ratio, precision); unsupported precisions are reported, not skipped."""
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rows: List[Dict[str, Any]] = []
    try:
        for precision in section.precisions:
            cases = [("decay", None)] + [("attention", r) for r in section.attention.recall_ratios]
            for component, ratio in cases:
                row: Dict[str, Any] = {"component": component, "recall_ratio": ratio, "precision": precision,
                                       "status": "ok", "error": ""}
                if not _supported(precision, device):
                    row["status"] = "unsupported"
                else:
                    try:
                        row.update(check_decay(section.decay, precision, section.seed, device) if component == "decay"
                                   else check_attention(section.attention, ratio, precision, section.seed, device))
                    except Exception as e:  # recorded, never silently dropped
                        row["status"], row["error"] = "failed", f"{type(e).__name__}: {e}"[:300]
                rows.append(row)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return rows
