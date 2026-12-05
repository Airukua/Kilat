"""FineWeb-Edu time-to-quality: validation NLL vs training tokens and elapsed GPU time per arm.

Same tokenizer, data order, held-out split, recipe and standard CE on logits for every arm.
The dataset is downloaded at a pinned revision; a failed download raises (no synthetic fallback).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kilat.benchmarking.arms import build_arm, parameter_counts
from kilat.benchmarking.benchmark_config import TimeToQualitySection
from kilat.benchmarking.protocol import set_seed
from kilat.benchmarking.recipe import autocast_setting, build_optimizer, optimizer_step
from kilat.benchmarking.results import append_rows_csv


def load_fineweb_tokens(section: TimeToQualitySection) -> Tuple[torch.Tensor, torch.Tensor]:
    """Train tokens from consecutive train shards, validation tokens from the val shard."""
    from huggingface_hub import hf_hub_download

    def shard(filename: str) -> np.ndarray:
        path = hf_hub_download(section.dataset_repo, filename, repo_type="dataset", revision=section.dataset_revision)
        return np.memmap(path, dtype=np.uint16, mode="r", offset=section.shard_header_bytes)

    need_train = section.recipe.steps * section.recipe.batch_size * section.seq_len
    need_val = section.n_val_seqs * section.seq_len
    parts, have, index = [], 0, 1
    while have < need_train:
        arr = shard(f"edu_fineweb_train_{index:06d}.bin")
        take = min(len(arr), need_train - have)
        parts.append(torch.from_numpy(np.asarray(arr[:take], dtype=np.int64)))
        have, index = have + take, index + 1
    val = shard("edu_fineweb_val_000000.bin")
    if len(val) < need_val:
        raise ValueError(f"val shard has {len(val)} tokens < {need_val} requested")
    return torch.cat(parts), torch.from_numpy(np.asarray(val[:need_val], dtype=np.int64))


def _next_token_nll(model: nn.Module, x: torch.Tensor, vocab_size: int, reduction: str) -> torch.Tensor:
    logits = model(x, use_cache=False).logits
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, vocab_size), x[:, 1:].reshape(-1), reduction=reduction)


@torch.no_grad()
def validation_nll(model: nn.Module, val: torch.Tensor, section: TimeToQualitySection, device: torch.device) -> float:
    model.eval()
    use_amp, amp_dtype, _ = autocast_setting(device)
    total, count = 0.0, 0
    for i in range(0, val.shape[0], section.recipe.batch_size):
        v = val[i:i + section.recipe.batch_size].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            total += _next_token_nll(model, v, section.vocab_size, "sum").item()
        count += v[:, 1:].numel()
    return total / count


def run_time_to_quality(section: TimeToQualitySection, tokens: Tuple[torch.Tensor, torch.Tensor], out_csv: Path,
                        env: Dict[str, Any], device: torch.device) -> List[Dict[str, Any]]:
    """Train every (arm, seed); log val NLL at identical token budgets. Failures become status='failed' rows."""
    recipe, L, B = section.recipe, section.seq_len, section.recipe.batch_size
    use_amp, amp_dtype, precision = autocast_setting(device)
    train_tok, val_tok = tokens
    val = val_tok.view(section.n_val_seqs, L)
    rows: List[Dict[str, Any]] = []
    for arm in section.arms:
        for seed in section.seeds:
            base = {"experiment": "time_to_quality", "arm": arm, "seed": seed, "seq_len": L, "lr": section.lr,
                    **asdict(recipe), **asdict(section.shape), "precision": precision,
                    "loss_impl": "standard_ce_on_logits", "dataset_revision": section.dataset_revision}
            try:
                set_seed(seed, deterministic=False)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                model = build_arm(arm, section.shape, section.vocab_size, L).to(device)
                counts = parameter_counts(model)
                optimizer, scheduler = build_optimizer(model, section.lr, recipe)
                gpu_seconds = 0.0
                for step in range(1, recipe.steps + 1):
                    offset = (step - 1) * B * L  # identical data order for every arm and seed
                    x = train_tok[offset:offset + B * L].view(B, L).to(device)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        loss = _next_token_nll(model, x, section.vocab_size, "mean")
                    optimizer_step(model, loss, optimizer, scheduler, recipe, step)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    gpu_seconds += time.perf_counter() - start
                    if step % section.eval_every == 0 or step == recipe.steps:
                        nll = validation_nll(model, val, section, device)
                        row = {**base, **counts, "status": "ok", "step": step, "optimizer_updates": step,
                               "train_tokens": step * B * L, "supervised_tokens": step * B * (L - 1),
                               "gpu_time_s": gpu_seconds, "throughput_tok_s": step * B * L / gpu_seconds,
                               "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan"),
                               "train_loss": loss.item(), "val_nll": nll, "val_ppl": math.exp(nll)}
                        rows.append(row)
                        append_rows_csv([row], out_csv, env)
                        print(f"[ttq] {arm} seed={seed} step={step} tokens={row['train_tokens']:,} val_nll={nll:.4f}")
            except Exception as e:  # recorded, never silently dropped
                row = {**base, "status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
                rows.append(row)
                append_rows_csv([row], out_csv, env)
                print(f"[ttq] {arm} seed={seed} FAILED: {row['error']}")
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows
