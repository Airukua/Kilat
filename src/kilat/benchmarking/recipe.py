"""Training recipe shared by every benchmark experiment, built from production engine components."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from kilat.benchmarking.benchmark_config import TrainRecipe
from kilat.engine.optimizer import create_optimizer
from kilat.engine.scheduler import get_scheduler


def build_optimizer(model: nn.Module, lr: float, recipe: TrainRecipe) -> Tuple[torch.optim.Optimizer, object]:
    """Production AdamW grouping (no decay on norms, biases, ``log_lambda``) + warmup/cosine-to-floor schedule."""
    optimizer = create_optimizer(model, learning_rate=lr, weight_decay=recipe.weight_decay)
    scheduler = get_scheduler("cosine_with_min_lr", optimizer, num_warmup_steps=recipe.warmup_steps,
                              num_training_steps=recipe.steps, min_lr_ratio=recipe.lr_floor_ratio)
    return optimizer, scheduler


def autocast_setting(device: torch.device) -> Tuple[bool, torch.dtype, str]:
    """BF16 autocast where supported, else FP32. FP16 is never used for capability benchmarks."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, "bf16"
    return False, torch.float32, "fp32"


def optimizer_step(model: nn.Module, loss: torch.Tensor, optimizer: torch.optim.Optimizer, scheduler: object,
                   recipe: TrainRecipe, step: int) -> torch.Tensor:
    """Finite-loss guard, backward, clip, optimizer.step() before scheduler.step() (CLAUDE.md invariant).

    Returns the pre-clip global gradient L2 norm as a device tensor (no host sync).
    """
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss at step {step}")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
    optimizer.step()
    scheduler.step()  # type: ignore[attr-defined]
    return grad_norm
