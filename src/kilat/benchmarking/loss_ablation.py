"""Standard vs chunked cross-entropy: an optimisation separate from the architecture comparison.

For every model in the config: step throughput / peak memory per CE mode, and first-step
agreement of loss, lm_head gradient and the actual AdamW update (a normal loss proves nothing).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM, MixtralConfig, MixtralForCausalLM

from kilat.benchmarking.benchmark_config import CEAblationSection
from kilat.benchmarking.protocol import set_seed
from kilat.configs.model_config import KilatConfig
from kilat.models.kernels.chunked_ce import chunked_linear_cross_entropy
from kilat.models.transformer import KilatTransformer

CE_MODES = ("standard", "chunked")
AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def build_ce_model(spec: Dict[str, Any]) -> Tuple[str, nn.Module]:
    """(family, model) from ``{family: kilat|llama|mixtral, config: {...}}``."""
    family, cfg = spec["family"], spec["config"]
    builders = {
        "kilat": lambda: KilatTransformer(KilatConfig(**cfg)),
        "llama": lambda: LlamaForCausalLM(LlamaConfig(**cfg)),
        "mixtral": lambda: MixtralForCausalLM(MixtralConfig(**cfg)),
    }
    return family, builders[family]()


def ce_loss(family: str, model: nn.Module, ids: torch.Tensor, mode: str) -> torch.Tensor:
    """Kilat selects its CE path via return_logits; HF models get the same Kilat chunked operator."""
    if family == "kilat":
        return model(input_ids=ids, labels=ids, use_cache=False, return_logits=(mode == "standard")).loss
    if mode == "standard":
        return model(input_ids=ids, labels=ids, use_cache=False).loss
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state  # type: ignore[union-attr, operator]
    return chunked_linear_cross_entropy(hidden, model.lm_head.weight, ids)[0]  # type: ignore[union-attr, arg-type]


def _setup(section: CEAblationSection, spec: Dict[str, Any], batch: int, seq_len: int, precision: str,
           device: torch.device) -> Tuple[str, nn.Module, torch.Tensor, torch.optim.Optimizer, torch.amp.GradScaler]:
    set_seed(section.model_seed, deterministic=False)
    family, model = build_ce_model(spec)
    model = model.to(device)
    vocab = spec["config"]["vocab_size"]
    ids = torch.randint(0, vocab, (batch, seq_len), generator=torch.Generator().manual_seed(section.data_seed)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=section.lr, weight_decay=section.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    return family, model, ids, optimizer, scaler


def _step(family: str, model: nn.Module, ids: torch.Tensor, mode: str, optimizer: torch.optim.Optimizer,
          scaler: torch.amp.GradScaler, precision: str, device: torch.device) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=AMP_DTYPES[precision], enabled=precision != "fp32"):
        loss = ce_loss(family, model, ids, mode)
    scaler.scale(loss).backward()
    return loss


def run_ce_throughput(section: CEAblationSection, device: torch.device) -> List[Dict[str, Any]]:
    """Synchronised forward+backward+optimizer time and peak allocated memory per (model, mode, precision, shape)."""
    rows = []
    for name, spec in section.models.items():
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


def run_ce_agreement(section: CEAblationSection, device: torch.device) -> List[Dict[str, Any]]:
    """First-step loss / lm_head-gradient / AdamW-update agreement, chunked vs standard, same init and batch."""
    rows = []
    for name, spec in section.models.items():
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


def _agreement_row(section: CEAblationSection, name: str, spec: Dict[str, Any], batch: int, seq_len: int,
                   precision: str, device: torch.device) -> Dict[str, Any]:
    result = {}
    for mode in CE_MODES:
        family, model, ids, optimizer, scaler = _setup(section, spec, batch, seq_len, precision, device)
        head = model.lm_head.weight  # type: ignore[union-attr]
        before = head.detach().float().clone()
        loss = _step(family, model, ids, mode, optimizer, scaler, precision, device)
        scaler.unscale_(optimizer)
        grad = head.grad.detach().float().clone()  # type: ignore[union-attr]
        scaler.step(optimizer)
        scaler.update()
        result[mode] = (loss.item(), grad, head.detach().float() - before)
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (loss_s, grad_s, upd_s), (loss_c, grad_c, upd_c) = result["standard"], result["chunked"]
    return {"model": name, "precision": precision, "batch": batch, "seq_len": seq_len, "status": "ok",
            "loss_standard": loss_s, "loss_chunked": loss_c, "loss_abs_diff": abs(loss_s - loss_c),
            "head_grad_rel_l2": _relative_l2(grad_c, grad_s),
            "head_grad_zero_frac_chunked": (grad_c == 0).float().mean().item(),
            "update_rel_l2": _relative_l2(upd_c, upd_s)}
