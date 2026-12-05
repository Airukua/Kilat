"""Pick the largest micro batch that fits in GPU memory at a fixed effective batch (``training.auto_micro_batch``).

A few real forward/backward passes beat an analytic VRAM formula: MoE routing, Triton kernels and the chunked loss
make formulas drift. Only the micro batch / grad-accumulation split changes, so the optimizer sees the same effective
batch, step count and schedule.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional

import torch
import torch.nn as nn

USABLE_FRAC = 0.90  # allocator cache, fragmentation and torch.compile workspace sit above the measured peak
ADAM_BYTES_PER_PARAM = 8  # AdamW exp_avg + exp_avg_sq (fp32) are allocated at the first optimizer step, after the probe
MAX_GROWTH = 4  # never try more than 4x the configured micro batch


def micro_batch_candidates(effective_batch: int, configured: int) -> List[int]:
    """Divisors of the effective batch from ``MAX_GROWTH * configured`` down to 1, largest first."""
    out, c = [], configured * MAX_GROWTH
    while c >= 1:
        if c <= effective_batch and effective_batch % c == 0:
            out.append(c)
        c //= 2
    return out or [1]


def choose_micro_batch(candidates: List[int], peak_bytes: Callable[[int], int], budget_bytes: float) -> int:
    """First (largest) candidate whose probed peak fits the budget; OOM counts as not fitting."""
    for c in candidates:
        try:
            if peak_bytes(c) <= budget_bytes:
                return c
        except torch.OutOfMemoryError:
            pass
    return candidates[-1]


def probe_peak_bytes(model: nn.Module, micro: int, seq_len: int, vocab: int, device: torch.device,
                     amp_dtype: Optional[torch.dtype]) -> int:
    """Peak allocated bytes of one training forward+backward; leaves weights untouched and grads cleared."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        x = torch.randint(0, vocab, (micro, seq_len), device=device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            loss = model(input_ids=x, labels=x, return_logits=False).loss
        loss.backward()
        torch.cuda.synchronize(device)
        return int(torch.cuda.max_memory_allocated(device))
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def auto_micro_batch(model: nn.Module, *, effective_batch: int, configured: int, seq_len: int, vocab: int,
                     device: torch.device, amp_dtype: Optional[torch.dtype]) -> int:
    """Largest micro batch dividing ``effective_batch`` whose peak + optimizer state fits ``USABLE_FRAC`` of VRAM."""
    total = torch.cuda.get_device_properties(device).total_memory
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    budget = USABLE_FRAC * total - ADAM_BYTES_PER_PARAM * n_params
    was_training = model.training
    model.train()
    try:
        return choose_micro_batch(micro_batch_candidates(effective_batch, configured),
                                  lambda c: probe_peak_bytes(model, c, seq_len, vocab, device, amp_dtype), budget)
    finally:
        model.train(was_training)


def apply_auto_micro_batch(cfg: Any, model: nn.Module, device: torch.device, verbose: bool = True) -> bool:
    """With ``training.auto_micro_batch`` on CUDA, rewrite the config's micro batch / grad accum; True if changed."""
    if not cfg.training.auto_micro_batch or device.type != "cuda":
        return False
    from kilat.engine.optimizer import resolve_amp_dtype

    micro, accum = int(cfg.dataloader.train_batch_size), int(cfg.training.gradient_accumulation_steps)
    new = auto_micro_batch(model, effective_batch=micro * accum, configured=micro,
                           seq_len=int(cfg.dataloader.max_seq_length), vocab=int(cfg.model.vocab_size),
                           device=device, amp_dtype=resolve_amp_dtype(cfg.training.precision))
    if verbose:
        print(f"Auto micro batch: {new} x {micro * accum // new} (was {micro} x {accum})")
    if new == micro:
        return False
    cfg.apply_overrides([f"dataloader.train_batch_size={new}",
                         f"training.gradient_accumulation_steps={micro * accum // new}"])
    return True
