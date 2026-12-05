"""FineWeb-Edu time-to-quality (John6666 sec. 6): held-out NLL vs training tokens and elapsed GPU time.

Kilat and public baselines share one tokenizer (the GPT-2 token shards), data order, recipe and standard CE on
logits. Each model gets an LR sweep (one seed) scored on the first half of the val shard; seeds then run at that
model's best LR and are reported on the second half, so LR selection never sees the reporting tokens.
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

from kilat.benchmarking.arms import build_model, parameter_counts
from kilat.benchmarking.benchmark_config import TimeToQualitySection
from kilat.benchmarking.protocol import set_seed
from kilat.benchmarking.recipe import autocast_setting, build_optimizer, optimizer_step
from kilat.benchmarking.results import append_rows_csv

Tokens = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # train, val (LR selection), test (reporting)


def load_fineweb_tokens(section: TimeToQualitySection) -> Tokens:
    """Train tokens from consecutive train shards; the val shard split into a selection half and a reporting half."""
    from huggingface_hub import hf_hub_download

    def shard(filename: str) -> np.ndarray:
        path = hf_hub_download(section.dataset_repo, filename, repo_type="dataset", revision=section.dataset_revision)
        return np.memmap(path, dtype=np.uint16, mode="r", offset=section.shard_header_bytes)

    need_train = section.recipe.steps * section.recipe.batch_size * section.seq_len
    need_val = 2 * section.n_val_seqs * section.seq_len
    parts, have, index = [], 0, 1
    while have < need_train:
        arr = shard(f"edu_fineweb_train_{index:06d}.bin")
        take = min(len(arr), need_train - have)
        parts.append(torch.from_numpy(np.asarray(arr[:take], dtype=np.int64)))
        have, index = have + take, index + 1
    val = shard("edu_fineweb_val_000000.bin")
    if len(val) < need_val:
        raise ValueError(f"val shard has {len(val)} tokens < {need_val} requested")
    held_out = torch.from_numpy(np.asarray(val[:need_val], dtype=np.int64))
    return torch.cat(parts), held_out[:need_val // 2], held_out[need_val // 2:]


def next_token_nll(model: nn.Module, x: torch.Tensor, vocab_size: int, reduction: str) -> torch.Tensor:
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
            total += next_token_nll(model, v, section.vocab_size, "sum").item()
        count += v[:, 1:].numel()
    return total / count


def _train_one(name: str, spec: Dict[str, Any], section: TimeToQualitySection, tokens: Tokens, lr: float,
               seed: int, run_type: str, out_csv: Path, env: Dict[str, Any], device: torch.device) -> List[Dict[str, Any]]:
    """Train one (model, LR, seed); log held-out NLL at identical token budgets. A failure becomes a status row."""
    recipe, L, B = section.recipe, section.seq_len, section.recipe.batch_size
    use_amp, amp_dtype, precision = autocast_setting(device)
    eval_split = "val" if run_type == "sweep" else "test"
    held_out = (tokens[1] if eval_split == "val" else tokens[2]).view(section.n_val_seqs, L)
    base = {"experiment": "time_to_quality", "arm": name, "family": spec["family"], "seed": seed, "lr": lr,
            "run_type": run_type, "eval_split": eval_split, "seq_len": L, **asdict(recipe), "precision": precision,
            "loss_impl": "standard_ce_on_logits", "dataset_revision": section.dataset_revision}
    rows: List[Dict[str, Any]] = []
    try:
        set_seed(seed, deterministic=False)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = build_model(spec).to(device)
        counts = parameter_counts(model)
        optimizer, scheduler = build_optimizer(model, lr, recipe)
        gpu_seconds = 0.0
        for step in range(1, recipe.steps + 1):
            offset = (step - 1) * B * L  # identical data order for every model and seed
            x = tokens[0][offset:offset + B * L].view(B, L).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = next_token_nll(model, x, section.vocab_size, "mean")
            optimizer_step(model, loss, optimizer, scheduler, recipe, step)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gpu_seconds += time.perf_counter() - start
            if step % section.eval_every == 0 or step == recipe.steps:
                nll = validation_nll(model, held_out, section, device)
                row = {**base, **counts, "status": "ok", "error": "", "step": step, "optimizer_updates": step,
                       "train_tokens": step * B * L, "supervised_tokens": step * B * (L - 1),
                       "gpu_time_s": gpu_seconds, "throughput_tok_s": step * B * L / gpu_seconds,
                       "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan"),
                       "train_loss": loss.item(), "eval_nll": nll, "eval_ppl": math.exp(nll)}
                rows.append(row)
                append_rows_csv([row], out_csv, env)
                print(f"[ttq {run_type}] {name} lr={lr:g} seed={seed} step={step} {eval_split}_nll={nll:.4f}")
    except Exception as e:  # recorded, never silently dropped
        row = {**base, "status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
        rows.append(row)
        append_rows_csv([row], out_csv, env)
        print(f"[ttq {run_type}] {name} lr={lr:g} seed={seed} FAILED: {row['error']}")
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def run_time_to_quality(section: TimeToQualitySection, models: Dict[str, Dict[str, Any]], tokens: Tokens,
                        out_csv: Path, env: Dict[str, Any], device: torch.device) -> List[Dict[str, Any]]:
    """Per model: LR sweep (val half) -> best LR by final val NLL -> seeds (test half). Returns every row."""
    rows: List[Dict[str, Any]] = []
    for name in section.models:
        finals = {}
        for lr in section.sweep_lrs:
            run = _train_one(name, models[name], section, tokens, lr, section.sweep_seed, "sweep", out_csv, env, device)
            rows += run
            if run and run[-1]["status"] == "ok" and run[-1]["step"] == section.recipe.steps:
                finals[lr] = run[-1]["eval_nll"]
        if not finals:
            row = {"experiment": "time_to_quality", "arm": name, "run_type": "seed", "status": "failed",
                   "error": "no LR finished in sweep"}
            rows.append(row)
            append_rows_csv([row], out_csv, env)
            continue
        best = min(finals, key=finals.__getitem__)
        for seed in section.seeds:
            rows += _train_one(name, models[name], section, tokens, best, seed, "seed", out_csv, env, device)
    return rows
