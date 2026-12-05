"""Controlled MQAR comparison of benchmark arms (Zoology task, fixed splits, per-arm LR sweep).

Data is identical for every arm and model seed; the val split only selects learning rates and the
test split only reports results. Splits are validated before any training.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kilat.benchmarking.arms import arm_topology, build_arm, inference_state_bytes, parameter_counts
from kilat.benchmarking.benchmark_config import MQARSection
from kilat.benchmarking.protocol import set_seed
from kilat.benchmarking.recipe import autocast_setting, build_optimizer, optimizer_step
from kilat.benchmarking.results import append_rows_csv
from kilat.benchmarking.stability import spike_score, trained_model_stability
from kilat.benchmarking.tasks import mqar

Batch = Tuple[torch.Tensor, torch.Tensor]
BestLR = Dict[Tuple[str, int, int], float]
ORACLE_CHUNK_ROWS = 32  # memory bound for the oracle check only (32 x 1024 x 8192 fp32 = 1 GiB); not an experiment value


@dataclass
class MQARSplits:
    seq_len: int
    num_kv_pairs: int
    train: Batch
    val: Batch   # learning-rate selection only
    test: Batch  # reporting only


def make_mqar_splits(section: MQARSection, seq_len: int, num_kv_pairs: int) -> MQARSplits:
    """Build and validate train/val/test for one (seq_len, kv_pairs) config."""
    task = mqar.MQARConfig(seq_len=seq_len, vocab_size=section.vocab_size, num_kv_pairs=num_kv_pairs,
                           power_a=section.power_a, random_non_queries=section.random_non_queries)
    seed = section.data_seed + 1_000 * seq_len + num_kv_pairs  # distinct, reproducible stream per config
    sizes = (section.n_train, section.n_val, section.n_test)
    splits = MQARSplits(seq_len, num_kv_pairs, *(mqar.generate_dataset(task, n, seed + i) for i, n in enumerate(sizes, 1)))
    validate_mqar_splits(splits, section.vocab_size)
    return splits


def query_distances(x: torch.Tensor, y: torch.Tensor, kv: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(row, position, key->query distance in tokens) for every supervised query."""
    rows, pos = (y != -100).nonzero(as_tuple=True)
    slot = (x[:, 0:2 * kv:2][rows] == x[rows, pos].unsqueeze(1)).float().argmax(1)
    return rows, pos, pos - 2 * slot


def validate_mqar_splits(splits: MQARSplits, vocab_size: int) -> None:
    """Known-answer checks; raises instead of letting a misaligned or leaky benchmark run."""
    x, y = splits.test
    kv = splits.num_kv_pairs
    rows, pos, dist = query_distances(x, y, kv)
    key_slot = (pos - dist) // 2
    if not torch.equal(x[:, 1:2 * kv:2][rows, key_slot], y[rows, pos]):
        raise ValueError("MQAR label is not the value of the key at its position (misaligned or double-shifted)")
    per_row = (y != -100).sum(1)
    if int(per_row.min()) != kv or int(per_row.max()) != kv:
        raise ValueError("MQAR query count per example differs from num_kv_pairs")
    oracle = mqar.MQARAnalyticalOracle(vocab_size, kv)
    for i in range(0, x.shape[0], ORACLE_CHUNK_ROWS):  # the oracle builds rows x seq_len x vocab logits
        if mqar.compute_causal_accuracy(oracle(x[i:i + ORACLE_CHUNK_ROWS]), y[i:i + ORACLE_CHUNK_ROWS]) != 1.0:
            raise ValueError("MQAR analytical oracle is not 100% accurate")
    train_rows = {r.numpy().tobytes() for r in splits.train[0]}
    for name, (xs, _) in (("val", splits.val), ("test", splits.test)):
        leaked = sum(r.numpy().tobytes() in train_rows for r in xs)
        if leaked:
            raise ValueError(f"{leaked} {name} examples also appear in train")


def mqar_difficulty(splits: MQARSplits, distance_bins: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Key->query distance and query density of the test split (difficulty changes with seq_len)."""
    d = query_distances(*splits.test, splits.num_kv_pairs)[2].float()
    row: Dict[str, Any] = {"seq_len": splits.seq_len, "kv_pairs": splits.num_kv_pairs,
                           "dist_mean": d.mean().item(), "dist_median": d.median().item(),
                           "query_density": splits.num_kv_pairs / (splits.seq_len - 2 * splits.num_kv_pairs)}
    for lo, hi in distance_bins:
        row[f"frac_dist_{lo}_{hi}"] = ((d >= lo) & (d <= hi)).float().mean().item()
    return row


@torch.no_grad()
def evaluate_mqar(model: nn.Module, data: Batch, kv: int, section: MQARSection, device: torch.device) -> Dict[str, float]:
    """Query-only loss and accuracy, overall and per key->query distance bin."""
    model.eval()
    use_amp, amp_dtype, _ = autocast_setting(device)
    nll, hits, total = 0.0, 0, 0
    bins = {(lo, hi): [0, 0] for lo, hi in section.distance_bins}
    for i in range(0, data[0].shape[0], section.eval_chunk):
        x, y = data[0][i:i + section.eval_chunk].to(device), data[1][i:i + section.eval_chunk].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x, use_cache=False).logits
        mask = y != -100
        nll += F.cross_entropy(logits.float()[mask], y[mask], reduction="sum").item()
        hit = logits.argmax(-1)[mask] == y[mask]
        hits, total = hits + int(hit.sum()), total + int(mask.sum())
        dist = query_distances(x, y, kv)[2]
        for (lo, hi), counts in bins.items():
            sel = (dist >= lo) & (dist <= hi)
            counts[0] += int(hit[sel].sum())
            counts[1] += int(sel.sum())
    out = {"loss": nll / max(total, 1), "acc": hits / max(total, 1)}
    out.update({f"acc_dist_{lo}_{hi}": (c / t if t else float("nan")) for (lo, hi), (c, t) in bins.items()})
    return out


def train_mqar_arm(arm: str, splits: MQARSplits, section: MQARSection, seed: int, lr: float, eval_split: str,
                   device: torch.device) -> Dict[str, Any]:
    """Train and evaluate one arm. Never raises: a failure is returned as a status='failed' row."""
    recipe, (L, kv) = section.recipe, (splits.seq_len, splits.num_kv_pairs)
    use_amp, amp_dtype, precision = autocast_setting(device)
    losses: List[torch.Tensor] = []
    row: Dict[str, Any] = {"experiment": "mqar", "arm": arm, "topology": None, "seed": seed, "seq_len": L,
                           "kv_pairs": kv, "lr": lr, **asdict(recipe), **asdict(section.shape), "steps_done": 0,
                           "precision": precision, "loss_impl": "standard_ce_on_logits", "eval_split": eval_split,
                           "status": "failed", "error": ""}
    try:
        row["topology"] = arm_topology(arm, section.shape.n_layer)
        set_seed(seed, deterministic=False)
        model = build_arm(arm, section.shape, section.vocab_size, L).to(device)
        row.update(parameter_counts(model))
        row["latent_dim"] = getattr(getattr(model, "config", None), "latent_dim", None)  # actual, incl. @latent= overrides
        optimizer, scheduler = build_optimizer(model, lr, recipe)
        st, probe = section.stability, getattr(splits, eval_split)
        probe = (probe[0][:st.probe_rows], probe[1][:st.probe_rows])
        row["init_loss"] = evaluate_mqar(model, probe, kv, section, device)["loss"]  # Wortsman l0
        losses, grad_norms = [], []
        x_train, y_train = splits.train
        order = torch.randperm(x_train.shape[0], generator=torch.Generator().manual_seed(seed))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(recipe.steps):
            idx = order[(step * recipe.batch_size + torch.arange(recipe.batch_size)) % order.numel()]
            x, y = x_train[idx].to(device), y_train[idx].to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = mqar.compute_causal_loss(model(x, use_cache=False).logits, y)  # labels pre-aligned: no shift
            grad_norms.append(optimizer_step(model, loss, optimizer, scheduler, recipe, step))
            losses.append(loss.detach())  # kept on device: no extra host sync per step
            row["steps_done"] = step + 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        tokens = recipe.steps * recipe.batch_size * L
        row.update({
            "train_tokens": tokens, "supervised_tokens": recipe.steps * recipe.batch_size * kv,
            "epochs_over_train": recipe.steps * recipe.batch_size / x_train.shape[0],
            "gpu_time_s": seconds, "throughput_tok_s": tokens / seconds,
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan"),
        })
        metrics = evaluate_mqar(model, getattr(splits, eval_split), kv, section, device)
        row[f"{eval_split}_loss"], row[f"{eval_split}_acc"] = metrics.pop("loss"), metrics.pop("acc")
        row.update(metrics)
        row["inference_state_bytes_at_L"] = inference_state_bytes(model, L, section.vocab_size, device)
        row.update(trained_model_stability(model, probe[0].to(device), st))
        row["status"] = "ok"
    except Exception as e:  # recorded in the results, never silently dropped
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        if losses:  # also for diverged runs: the spikes before the failure are the evidence
            loss_hist, norm_hist = torch.stack(losses).float().cpu(), torch.stack(grad_norms).float().cpu()
            row.update({"loss_spike_score": spike_score(loss_hist.tolist(), st.spike_window, st.spike_n_std),
                        "grad_spike_score": spike_score(norm_hist.tolist(), st.spike_window, st.spike_n_std),
                        "grad_norm_max": norm_hist.max().item(), "grad_norm_final": norm_hist[-1].item(),
                        "train_loss_final": loss_hist[-1].item()})
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


Task = Tuple[str, MQARSplits, MQARSection, int, float, str, torch.device]


def _train_task(task: Task) -> Dict[str, Any]:
    return train_mqar_arm(*task)


def run_tasks(tasks: List[Task], parallel_runs: int) -> Iterator[Dict[str, Any]]:
    """Yield one result row per task, in task order, running up to ``parallel_runs`` at once on the same GPU.

    Each run seeds itself (``set_seed``) in its own process, so rows equal a sequential run. Small models leave
    most of a large GPU idle; concurrent runs fill it without changing batch size, steps or any other recipe value.
    """
    if parallel_runs == 1 or len(tasks) <= 1:
        yield from map(_train_task, tasks)
        return
    for sp in {id(t[1]): t[1] for t in tasks}.values():  # one shared-memory copy, not one pickle per task
        for tensor in (*sp.train, *sp.val, *sp.test):
            tensor.share_memory_()
    with torch.multiprocessing.get_context("spawn").Pool(parallel_runs) as pool:
        yield from pool.imap(_train_task, tasks)


def sweep_learning_rates(section: MQARSection, splits: Sequence[MQARSplits], out_csv: Path, env: Dict[str, Any],
                         device: torch.device) -> BestLR:
    """Best LR per (arm, seq_len, kv_pairs) on the val split: max accuracy, tie -> lower loss."""
    # LR-major order: runs that execute together are different arms, so their memory peaks differ.
    tasks: List[Task] = [(arm, sp, section, section.sweep_seed, lr, "val", device)
                         for sp in splits for lr in section.sweep_lrs for arm in section.arms]
    by_cell: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for row in run_tasks(tasks, section.parallel_runs):
        append_rows_csv([row], out_csv, env)
        by_cell.setdefault((row["arm"], row["seq_len"], row["kv_pairs"]), []).append(row)
        print(f"[sweep] {row['arm']} L={row['seq_len']} KV={row['kv_pairs']} lr={row['lr']:g}: "
              f"acc={row.get('val_acc', float('nan')):.3f} {row['status']} {row['error']}")
    best: BestLR = {}
    for cell, rows in by_cell.items():
        ok = [r for r in rows if r["status"] == "ok"]
        if ok:
            best[cell] = max(ok, key=lambda r: (r["val_acc"], -r["val_loss"]))["lr"]
    return best


def run_mqar_grid(section: MQARSection, splits: Sequence[MQARSplits], best_lr: BestLR, out_csv: Path,
                  env: Dict[str, Any], device: torch.device) -> List[Dict[str, Any]]:
    """Final runs on the test split; an arm whose sweep fully failed is recorded as failed, not skipped."""
    rows, tasks = [], []
    for sp in splits:
        for seed in section.seeds:
            for arm in section.arms:
                lr = best_lr.get((arm, sp.seq_len, sp.num_kv_pairs))
                if lr is not None:
                    tasks.append((arm, sp, section, seed, lr, "test", device))
                else:
                    rows.append({"experiment": "mqar", "arm": arm, "seed": seed, "seq_len": sp.seq_len,
                                 "kv_pairs": sp.num_kv_pairs, "status": "failed", "error": "no successful LR in sweep"})
    append_rows_csv(rows, out_csv, env)
    for row in run_tasks(tasks, section.parallel_runs):
        append_rows_csv([row], out_csv, env)
        rows.append(row)
        print(f"[grid] {row['arm']} L={row['seq_len']} KV={row['kv_pairs']} seed={row['seed']}: "
              f"acc={row.get('test_acc', float('nan')):.4f} {row['status']} {row['error']}")
    return rows


def fixed_lr(section: MQARSection, lr: float) -> BestLR:
    """Same LR for every arm and config (quick exploratory runs that skip the sweep)."""
    return {(arm, L, kv): lr for arm in section.arms for L, kv in section.grid}
