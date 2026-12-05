"""Standard vs chunked cross-entropy: an optimisation separate from the architecture comparison.

For every model in the config: step throughput / peak memory per CE mode, and first-step
agreement of loss, lm_head gradient and the actual AdamW update (a normal loss proves nothing).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from kilat.benchmarking.arms import build_model
from kilat.benchmarking.benchmark_config import CEAblationSection
from kilat.benchmarking.protocol import set_seed
from kilat.models.kernels.chunked_ce import chunked_linear_cross_entropy

CE_MODES = ("standard", "chunked")
GRAD_SCALER_INIT_SCALE = 2.0**16  # torch.amp.GradScaler default
AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def ce_loss(family: str, model: nn.Module, ids: torch.Tensor, mode: str) -> torch.Tensor:
    """Kilat selects its CE path via return_logits; HF models get the same Kilat chunked operator (John6666 sec. 2)."""
    if family == "kilat":
        return model(input_ids=ids, labels=ids, use_cache=False, return_logits=(mode == "standard")).loss
    if mode == "standard":
        return model(input_ids=ids, labels=ids, use_cache=False).loss
    hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state  # type: ignore[operator]
    head = model.get_output_embeddings().weight  # type: ignore[operator, union-attr]
    return chunked_linear_cross_entropy(hidden, head, ids)[0]  # type: ignore[arg-type]


def _setup(section: CEAblationSection, spec: Dict[str, Any], batch: int, seq_len: int, precision: str,
           device: torch.device, init_scale: float = GRAD_SCALER_INIT_SCALE,
           ) -> Tuple[str, nn.Module, torch.Tensor, torch.optim.Optimizer, torch.amp.GradScaler]:
    set_seed(section.model_seed, deterministic=False)
    family, model = spec["family"], build_model(spec).to(device)
    vocab = spec["config"]["vocab_size"]
    ids = torch.randint(0, vocab, (batch, seq_len), generator=torch.Generator().manual_seed(section.data_seed)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=section.lr, weight_decay=section.weight_decay)
    scaler = torch.amp.GradScaler(device.type, init_scale=init_scale, enabled=precision == "fp16")
    return family, model, ids, optimizer, scaler


def _step(family: str, model: nn.Module, ids: torch.Tensor, mode: str, optimizer: torch.optim.Optimizer,
          scaler: torch.amp.GradScaler, precision: str, device: torch.device) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=AMP_DTYPES[precision], enabled=precision != "fp32"):
        loss = ce_loss(family, model, ids, mode)
    scaler.scale(loss).backward()
    return loss


def run_ce_throughput(section: CEAblationSection, models: Dict[str, Dict[str, Any]],
                      device: torch.device) -> List[Dict[str, Any]]:
    """Synchronised forward+backward+optimizer time and peak allocated memory per (model, mode, precision, shape)."""
    rows = []
    for name in section.models:
        spec = models[name]
        for precision in section.precisions:
            for batch, seq_len in section.shapes:
                for mode in CE_MODES:
                    row = {"model": name, "ce_mode": mode, "precision": precision, "batch": batch, "seq_len": seq_len}
                    try:
                        row.update(_measure_throughput(section, spec, batch, seq_len, precision, mode, device))
                    except torch.OutOfMemoryError:  # standard CE running out where chunked fits is the result
                        row["status"] = "oom"
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    rows.append(row)
    return rows


def _measure_throughput(section: CEAblationSection, spec: Dict[str, Any], batch: int, seq_len: int, precision: str,
                        mode: str, device: torch.device) -> Dict[str, Any]:
    family, model, ids, optimizer, scaler = _setup(section, spec, batch, seq_len, precision, device)
    times = []
    for i in range(section.warmup_steps + section.measure_steps):
        if i == section.warmup_steps and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        _step(family, model, ids, mode, optimizer, scaler, precision, device)
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    measured = times[section.warmup_steps:]
    return {"family": family, "ms_step": 1000 * sum(measured) / len(measured),
            "tok_s": batch * seq_len * len(measured) / sum(measured),
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan"),
            "status": "ok"}


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual - reference).norm() / reference.norm().clamp_min(torch.finfo(torch.float32).tiny)).item()


def run_ce_agreement(section: CEAblationSection, models: Dict[str, Dict[str, Any]],
                     device: torch.device) -> List[Dict[str, Any]]:
    """First-step loss / lm_head-gradient / AdamW-update agreement, chunked vs standard, same init and batch."""
    rows = []
    for name in section.models:
        spec = models[name]
        for precision in section.precisions:
            for batch, seq_len in section.shapes:
                try:
                    rows.append(_agreement_row(section, name, spec, batch, seq_len, precision, device))
                except torch.OutOfMemoryError:
                    rows.append({"model": name, "precision": precision, "batch": batch, "seq_len": seq_len,
                                 "status": "oom"})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


def _agreement_mode(section: CEAblationSection, spec: Dict[str, Any], batch: int, seq_len: int, precision: str,
                    device: torch.device, mode: str, scale: float) -> Tuple[float, torch.Tensor, torch.Tensor, int]:
    """One first step: loss, unscaled lm_head grad, lm_head update, number of params with non-finite grads."""
    family, model, ids, optimizer, scaler = _setup(section, spec, batch, seq_len, precision, device, scale)
    head = model.get_output_embeddings().weight  # type: ignore[operator, union-attr]
    before = head.detach().float().clone()
    loss = _step(family, model, ids, mode, optimizer, scaler, precision, device)
    scaler.unscale_(optimizer)
    bad = sum(1 for p in model.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
    grad = head.grad.detach().float().clone()  # type: ignore[union-attr]
    scaler.step(optimizer)  # skipped by GradScaler when bad > 0
    scaler.update()
    out = (loss.item(), grad, head.detach().float() - before, bad)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _agreement_row(section: CEAblationSection, name: str, spec: Dict[str, Any], batch: int, seq_len: int,
                   precision: str, device: torch.device) -> Dict[str, Any]:
    """Both modes at the same loss scale. FP16: halve the scale until both steps are finite (GradScaler's backoff),
    so a skipped step (zero update in both modes) is never reported as agreement."""
    scale, first = GRAD_SCALER_INIT_SCALE, None
    while True:
        result = {mode: _agreement_mode(section, spec, batch, seq_len, precision, device, mode, scale) for mode in CE_MODES}
        bad = max(result[mode][3] for mode in CE_MODES)
        if first is None:  # what overflowed at the initial scale: lm_head only points at CE, many params at the body
            first = {"nonfinite_params_at_init_scale": bad,
                     "head_grad_nonfinite_at_init_scale": any(not torch.isfinite(result[m][1]).all() for m in CE_MODES)}
        if not bad or precision != "fp16" or scale <= 1.0:
            break
        scale /= 2
    (loss_s, grad_s, upd_s, _), (loss_c, grad_c, upd_c, _) = result["standard"], result["chunked"]
    return {"model": name, "precision": precision, "batch": batch, "seq_len": seq_len,
            "status": "nonfinite_grad" if bad else "ok",
            "loss_scale": scale if precision == "fp16" else float("nan"),
            **first,
            "loss_standard": loss_s, "loss_chunked": loss_c, "loss_abs_diff": abs(loss_s - loss_c),
            "head_grad_rel_l2": _relative_l2(grad_c, grad_s),
            "head_grad_zero_frac_chunked": (grad_c == 0).float().mean().item(),
            "update_rel_l2": _relative_l2(upd_c, upd_s)}
