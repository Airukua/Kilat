"""Controlled, reproducible Macro-Synergy benchmark (see MACRO_SYNERGY_PROTOCOL.md).

Isolated from ``kilat_benchmarks.py`` (left unchanged). Fixes the audit findings in
MACRO_SYNERGY_AUDIT.md: one optimizer grouping rule for every arm (no decay on norms,
biases or ``log_lambda``), >=100k fresh MQAR training examples, per-arch LR sweep on a
tuning split, held-out test split, distance-binned accuracy, pinned FineWeb revision with
no silent fallback, and the exact environment recorded with every result.

Architectures are named arms or per-layer topology strings:
    D = all-Decay layer, M = all-MLA layer, U = within-layer 50/50 Decay/MLA heads.
    e.g. "DMDM" (= native macro_synergy at n_layer=4), "MDMD", "DDMM", "UUUU".
"""
from __future__ import annotations

import csv
import math
import os
import json
import platform
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from kilat.benchmarking.tasks import mqar
from kilat.configs.model_config import KilatConfig
from kilat.engine.optimizer import create_optimizer
from kilat.models.transformer import KilatTransformer

CANONICAL_ARMS = ("all_decay", "all_mla", "uniform_mixed", "macro_synergy", "llama_mha")
DISTANCE_BINS = ((1, 32), (33, 64), (65, 128), (129, 256))
FINEWEB_REPO = "karpathy/fineweb-edu-100B-gpt2-token-shards"
FINEWEB_REVISION = "a33f75d78c7f74236fb03754ec1eb3cc77507d64"  # pinned (CLAUDE.md: Hub downloads pin revision)
LAYER_RATIO = {"D": 0.0, "M": 1.0, "U": 0.5}


@dataclass
class ModelSpec:
    n_embd: int = 128
    n_layer: int = 4
    n_head: int = 4
    ff_mult: float = 2.0


# ---------------------------------------------------------------------------
# Environment & models
# ---------------------------------------------------------------------------

def env_record() -> Dict[str, Any]:
    """Exact software/hardware record stored alongside every result file."""
    import transformers

    try:
        import kilat

        kilat_version = getattr(kilat, "__version__", "?")
    except Exception:  # pragma: no cover - kilat is a hard dependency above
        kilat_version = "?"
    commit = os.environ.get("KILAT_COMMIT") or "unknown (set KILAT_COMMIT)"  # notebooks resolve it via resolve_commit()
    return {
        "kilat_commit": commit,
        "kilat_version": kilat_version,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "cpu",
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fineweb_revision": FINEWEB_REVISION,
    }


def resolve_commit(ref: str = "main", repo: str = "Airukua/Kilat") -> str:
    """Exact commit SHA for a branch/tag/SHA via the public GitHub API (recorded as KILAT_COMMIT)."""
    if len(ref) == 40:
        return ref
    with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/commits/{ref}", timeout=30) as r:  # noqa: S310 - fixed https host
        return json.load(r)["sha"]


def topology_of(arch: str, n_layer: int) -> str:
    named = {"all_decay": "D" * n_layer, "all_mla": "M" * n_layer, "uniform_mixed": "U" * n_layer,
             "macro_synergy": "".join("DM"[i % 2] for i in range(n_layer)), "llama_mha": "-"}
    topo = named.get(arch, arch)
    if topo != "-" and (len(topo) != n_layer or set(topo) - set(LAYER_RATIO)):
        raise ValueError(f"arch {arch!r}: expected a canonical arm or a {n_layer}-char D/M/U topology")
    return topo


def build_model(arch: str, vocab_size: int, max_len: int, spec: ModelSpec) -> torch.nn.Module:
    """Same width/depth/heads/FFN/vocab for every arm; only sequence mixing differs."""
    if arch == "llama_mha":
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=vocab_size, hidden_size=spec.n_embd, intermediate_size=int(spec.n_embd * spec.ff_mult),
            num_hidden_layers=spec.n_layer, num_attention_heads=spec.n_head, num_key_value_heads=spec.n_head,
            max_position_embeddings=max_len, tie_word_embeddings=False, use_cache=False,
        ))
    topo = topology_of(arch, spec.n_layer)
    pattern: Dict[str, Any] = (
        {"recall_pattern": "macro_synergy", "recall_ratio": 0.5} if arch == "macro_synergy"
        else {"recall_pattern": "custom", "recall_ratios": [LAYER_RATIO[c] for c in topo]}
    )
    return KilatTransformer(KilatConfig(
        vocab_size=vocab_size, n_embd=spec.n_embd, n_layer=spec.n_layer, n_head=spec.n_head,
        max_position_embeddings=max_len, latent_dim=spec.n_embd // 4, use_rope=True,
        rope_head_dim=spec.n_embd // spec.n_head // 2, ffn_mode="dense", ff_mult=spec.ff_mult,
        init_scheme="width_scaled", tie_word_embeddings=False,  # width_scaled requires untied (config validation)
        use_cache=False, **pattern,
    ))


def param_counts(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if any(k in n for k in ("embed", "wte", "lm_head")))
    return {"total_params": total, "active_params": total, "non_embedding_params": total - emb}  # dense: active == total


def _state_bytes(obj: Any, seen: Optional[set] = None) -> int:
    """Bytes of every distinct tensor reachable from a cache object (KV, latent KV, recurrent state)."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        key = (obj.data_ptr(), obj.numel())
        if key in seen:
            return 0
        seen.add(key)
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_state_bytes(o, seen) for o in obj)
    if isinstance(obj, dict):
        return sum(_state_bytes(o, seen) for o in obj.values())
    if hasattr(obj, "__dict__"):
        return sum(_state_bytes(o, seen) for o in vars(obj).values())
    return 0


@torch.no_grad()
def inference_state_bytes(model: torch.nn.Module, seq_len: int, vocab_size: int, device: torch.device) -> int:
    """Measured (not analytical) cache + recurrent-state bytes after a B=1 prefill of ``seq_len`` tokens."""
    model.eval()
    ids = torch.randint(0, vocab_size, (1, seq_len), device=device)
    out = model(ids, use_cache=True)
    return _state_bytes(out.past_key_values)


# ---------------------------------------------------------------------------
# MQAR data & metrics
# ---------------------------------------------------------------------------

@dataclass
class MQARSplits:
    seq_len: int
    num_kv_pairs: int
    train: Tuple[torch.Tensor, torch.Tensor]
    val: Tuple[torch.Tensor, torch.Tensor]   # LR tuning
    test: Tuple[torch.Tensor, torch.Tensor]  # final reporting only


def make_mqar_splits(seq_len: int, num_kv_pairs: int, n_train: int = 100_000, n_val: int = 2_000,
                     n_test: int = 4_000, base_seed: int = 0) -> MQARSplits:
    """Identical data for every arm & model seed; independent generator seeds per split."""
    cfg = mqar.MQARConfig(seq_len=seq_len, vocab_size=256, num_kv_pairs=num_kv_pairs)
    s = base_seed + 1_000 * seq_len + num_kv_pairs
    splits = MQARSplits(seq_len, num_kv_pairs,
                        mqar.generate_dataset(cfg, n_train, s + 1),
                        mqar.generate_dataset(cfg, n_val, s + 2),
                        mqar.generate_dataset(cfg, n_test, s + 3))
    validate_mqar_splits(splits)
    return splits


def validate_mqar_splits(sp: MQARSplits) -> None:
    """Known-answer checks; raises instead of letting a misaligned benchmark run."""
    x, y = sp.test
    kv = sp.num_kv_pairs
    # 1. every label is the value paired with the key at that input position (no double shift)
    ctx_k, ctx_v = x[:, 0:2 * kv:2], x[:, 1:2 * kv:2]
    b, p = (y != -100).nonzero(as_tuple=True)
    idx = (ctx_k[b] == x[b, p].unsqueeze(1)).float().argmax(1)
    if not torch.equal(ctx_v[b, idx], y[b, p]):
        raise ValueError("MQAR label/prediction misalignment")
    if not int((y != -100).sum(1).min()) == kv == int((y != -100).sum(1).max()):
        raise ValueError("query count per example varies")
    # 2. analytical oracle solves it -> metric & masking are right
    oracle = mqar.MQARAnalyticalOracle(256)
    if mqar.compute_causal_accuracy(oracle(x[:64]), y[:64]) != 1.0:
        raise ValueError("oracle accuracy != 100%")
    # 3. held-out: no test/val example also appears in train
    train_rows = {r.numpy().tobytes() for r in sp.train[0]}
    for name, (xs, _) in (("val", sp.val), ("test", sp.test)):
        dup = sum(r.numpy().tobytes() in train_rows for r in xs)
        if dup:
            raise ValueError(f"{dup} {name} examples duplicated in train")


def query_distances(x: torch.Tensor, y: torch.Tensor, kv: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(batch_idx, pos, key->query distance in tokens) for every supervised query."""
    b, p = (y != -100).nonzero(as_tuple=True)
    idx = (x[:, 0:2 * kv:2][b] == x[b, p].unsqueeze(1)).float().argmax(1)
    return b, p, p - 2 * idx


def mqar_difficulty(sp: MQARSplits) -> Dict[str, Any]:
    x, y = sp.test
    _, _, d = query_distances(x, y, sp.num_kv_pairs)
    d = d.float()
    row: Dict[str, Any] = {"seq_len": sp.seq_len, "kv_pairs": sp.num_kv_pairs,
                           "dist_mean": round(d.mean().item(), 1), "dist_median": d.median().item(),
                           "query_density": round(sp.num_kv_pairs / (sp.seq_len - 2 * sp.num_kv_pairs), 4)}
    for lo, hi in DISTANCE_BINS:
        row[f"frac_dist_{lo}_{hi}"] = round(((d >= lo) & (d <= hi)).float().mean().item(), 4)
    return row


def _amp(device: torch.device) -> Tuple[bool, torch.dtype, str]:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, "bf16"
    return False, torch.float32, "fp32"  # FP16 deliberately not used (see FP16 chunked-CE regression)


@torch.no_grad()
def evaluate_mqar(model: torch.nn.Module, data: Tuple[torch.Tensor, torch.Tensor], kv: int,
                  device: torch.device, chunk: int = 512) -> Dict[str, Any]:
    model.eval()
    use_amp, amp_dtype, _ = _amp(device)
    x_all, y_all = data
    nll_sum, correct, n = 0.0, 0, 0
    bin_hits = {bin_: [0, 0] for bin_ in DISTANCE_BINS}
    for i in range(0, x_all.shape[0], chunk):
        x, y = x_all[i:i + chunk].to(device), y_all[i:i + chunk].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x, use_cache=False).logits
        mask = y != -100
        nll_sum += F.cross_entropy(logits.float()[mask], y[mask], reduction="sum").item()
        hit = logits.argmax(-1)[mask] == y[mask]
        correct += int(hit.sum())
        n += int(mask.sum())
        _, _, d = query_distances(x, y, kv)
        for lo, hi in DISTANCE_BINS:
            sel = (d >= lo) & (d <= hi)
            bin_hits[(lo, hi)][0] += int(hit[sel].sum())
            bin_hits[(lo, hi)][1] += int(sel.sum())
    row: Dict[str, Any] = {"loss": nll_sum / max(n, 1), "acc": correct / max(n, 1)}
    for (lo, hi), (c, t) in bin_hits.items():
        row[f"acc_dist_{lo}_{hi}"] = (c / t) if t else float("nan")
    return row


def train_mqar(arch: str, splits: MQARSplits, seed: int, lr: float, steps: int = 2000, batch_size: int = 32,
               spec: ModelSpec = ModelSpec(), weight_decay: float = 0.01, eval_split: str = "test",
               device: Optional[torch.device] = None) -> Dict[str, Any]:
    """One MQAR run. Never raises: failures come back as status='failed' rows so they are reported, not hidden."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, precision = _amp(device)
    L, kv = splits.seq_len, splits.num_kv_pairs
    row: Dict[str, Any] = {"experiment": "mqar", "arch": arch, "topology": None, "seed": seed, "seq_len": L,
                           "kv_pairs": kv, "lr": lr, "batch_size": batch_size, "steps_planned": steps,
                           "steps_done": 0, "precision": precision, "loss_impl": "standard_ce_on_logits",
                           "eval_split": eval_split, **asdict(spec), "status": "failed", "error": ""}
    try:
        row["topology"] = topology_of(arch, spec.n_layer)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = build_model(arch, 256, L, spec).to(device)
        row.update(param_counts(model))
        opt = create_optimizer(model, learning_rate=lr, weight_decay=weight_decay)  # same grouping rule for all arms
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        use_amp, amp_dtype, _ = _amp(device)
        x_tr, y_tr = splits.train
        order = torch.randperm(x_tr.shape[0], generator=torch.Generator().manual_seed(seed))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(steps):
            idx = order[(step * batch_size + torch.arange(batch_size)) % order.numel()]
            x, y = x_tr[idx].to(device, non_blocking=True), y_tr[idx].to(device, non_blocking=True)
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = mqar.compute_causal_loss(model(x, use_cache=False).logits, y)  # labels pre-aligned: no shift
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            row["steps_done"] = step + 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_s = time.perf_counter() - t0
        row.update({
            "train_tokens": steps * batch_size * L,
            "supervised_tokens": steps * batch_size * kv,
            "epochs_over_train": round(steps * batch_size / x_tr.shape[0], 3),
            "gpu_time_s": round(gpu_s, 3),
            "throughput_tok_s": round(steps * batch_size * L / gpu_s, 1),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4) if device.type == "cuda" else float("nan"),
        })
        ev = evaluate_mqar(model, getattr(splits, eval_split), kv, device)
        row.update({"val_loss" if eval_split == "val" else "test_loss": ev.pop("loss"),
                    "val_acc" if eval_split == "val" else "test_acc": ev.pop("acc"), **ev})
        row["inference_state_bytes_at_L"] = inference_state_bytes(model, L, 256, device)
        row["status"] = "ok"
    except Exception as e:  # recorded, never silently dropped
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


# ---------------------------------------------------------------------------
# Grids, LR sweep, statistics
# ---------------------------------------------------------------------------

def append_csv(rows: Iterable[Dict[str, Any]], path: Path, env: Dict[str, Any]) -> None:
    """Append rows (with env columns) so a crashed long run keeps everything finished so far."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**r, **env} for r in rows]
    if not rows:
        return
    fields = list(rows[0].keys())
    exists = path.exists()
    if exists:
        with path.open() as f:
            fields = next(csv.reader(f))
        rows_fields = {k for r in rows for k in r}
        if rows_fields - set(fields):
            raise ValueError(f"{path}: new columns {rows_fields - set(fields)}; write to a new file")
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def lr_sweep(archs: Sequence[str], splits: Sequence[MQARSplits], lrs: Sequence[float], seed: int,
             out_csv: Path, **train_kw: Any) -> Dict[Tuple[str, int, int], float]:
    """Pick each arm's LR per config on the *val* split (test split untouched)."""
    env = env_record()
    best: Dict[Tuple[str, int, int], float] = {}
    for sp in splits:
        for arch in archs:
            rows = [train_mqar(arch, sp, seed, lr, eval_split="val", **train_kw) for lr in lrs]
            append_csv(rows, out_csv, env)
            ok = [r for r in rows if r["status"] == "ok"]
            if ok:
                top = max(ok, key=lambda r: (r["val_acc"], -r["val_loss"]))
                best[(arch, sp.seq_len, sp.num_kv_pairs)] = top["lr"]
            print(f"[sweep] {arch:14s} L={sp.seq_len} KV={sp.num_kv_pairs} -> "
                  + ", ".join(f"lr={r['lr']:g}:{r.get('val_acc', float('nan')):.3f}({r['status']})" for r in rows))
    return best


def run_grid(archs: Sequence[str], splits: Sequence[MQARSplits], seeds: Sequence[int],
             lr_for: Dict[Tuple[str, int, int], float] | float, out_csv: Path, **train_kw: Any) -> List[Dict[str, Any]]:
    env = env_record()
    rows = []
    for sp in splits:
        for arch in archs:
            lr = lr_for if isinstance(lr_for, float) else lr_for.get((arch, sp.seq_len, sp.num_kv_pairs))
            for seed in seeds:
                if lr is None:  # every sweep LR failed: record, don't skip silently
                    r = {"experiment": "mqar", "arch": arch, "seed": seed, "seq_len": sp.seq_len,
                         "kv_pairs": sp.num_kv_pairs, "status": "failed", "error": "no successful LR in sweep"}
                else:
                    r = train_mqar(arch, sp, seed, lr, eval_split="test", **train_kw)
                append_csv([r], out_csv, env)
                rows.append(r)
                print(f"[grid] {arch:14s} L={sp.seq_len} KV={sp.num_kv_pairs} seed={seed} "
                      f"acc={r.get('test_acc', float('nan')):.4f} {r['status']} {r.get('error', '')}")
    return rows


def summarize(df: Any, metric: str = "test_acc", reference: str = "macro_synergy",
              keys: Sequence[str] = ("seq_len", "kv_pairs"), higher_is_better: Optional[bool] = None) -> Any:
    """Mean/std/n over seeds + difference vs ``reference``; 'inconclusive' when |diff| <= larger seed std."""
    import pandas as pd

    df = df.copy()
    ok = df[df["status"] == "ok"]
    g = ok.groupby([*keys, "arch"])[metric]
    s = g.agg(["mean", "std", "count"]).reset_index().rename(columns={"count": "n_ok"})
    fails = df[df["status"] != "ok"].groupby([*keys, "arch"]).size().rename("n_failed").reset_index()
    s = s.merge(fails, on=[*keys, "arch"], how="left").fillna({"n_failed": 0})
    seeds = ok.groupby([*keys, "arch"])[metric].apply(lambda v: ", ".join(f"{x:.4f}" for x in v)).rename("per_seed")
    s = s.merge(seeds.reset_index(), on=[*keys, "arch"], how="left")
    ref = s[s["arch"] == reference][[*keys, "mean", "std"]].rename(columns={"mean": "ref_mean", "std": "ref_std"})
    s = s.merge(ref, on=list(keys), how="left")
    s[f"diff_vs_{reference}"] = s["mean"] - s["ref_mean"]
    noise = pd.concat([s["std"], s["ref_std"]], axis=1).max(axis=1)
    hib = ("acc" in metric) if higher_is_better is None else higher_is_better  # loss/NLL: lower is better
    s["verdict"] = [
        "reference" if a == reference else ("insufficient seeds" if n < 3 else
        ("inconclusive" if abs(d) <= z else (f"{a} better" if (d > 0) == hib else f"{reference} better")))
        for a, n, d, z in zip(s["arch"], s["n_ok"], s[f"diff_vs_{reference}"], noise)
    ]
    return s.drop(columns=["ref_mean", "ref_std"])


# ---------------------------------------------------------------------------
# Phase E: FineWeb-Edu time-to-quality
# ---------------------------------------------------------------------------

def load_fineweb_tokens(n_train_tokens: int, n_val_tokens: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """GPT-2 token shards at a pinned revision. Train from train shards, val from the val shard. Raises on failure."""
    from huggingface_hub import hf_hub_download

    def shard(name: str) -> np.ndarray:
        path = hf_hub_download(FINEWEB_REPO, name, repo_type="dataset", revision=FINEWEB_REVISION)
        return np.memmap(path, dtype=np.uint16, mode="r", offset=1024)  # 256 x int32 header

    parts, have, i = [], 0, 1
    while have < n_train_tokens:
        arr = shard(f"edu_fineweb_train_{i:06d}.bin")
        take = min(len(arr), n_train_tokens - have)
        parts.append(torch.from_numpy(np.asarray(arr[:take], dtype=np.int64)))
        have += take
        i += 1
    val = shard("edu_fineweb_val_000000.bin")
    if len(val) < n_val_tokens:
        raise ValueError(f"val shard has {len(val)} tokens < requested {n_val_tokens}")
    return torch.cat(parts), torch.from_numpy(np.asarray(val[:n_val_tokens], dtype=np.int64))


def run_time_to_quality(archs: Sequence[str], seeds: Sequence[int], spec: ModelSpec, steps: int, batch_size: int,
                        seq_len: int, lr: float, eval_every: int, n_val_seqs: int, out_csv: Path,
                        weight_decay: float = 0.1, warmup: int = 100,
                        tokens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> List[Dict[str, Any]]:
    """Validation NLL vs training tokens and GPU time. Same data order, split, recipe and CE for every arm."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, precision = _amp(device)
    vocab = 50257
    train_tok, val_tok = tokens or load_fineweb_tokens(steps * batch_size * seq_len + 1, n_val_seqs * seq_len)
    val = val_tok[: n_val_seqs * seq_len].view(n_val_seqs, seq_len)
    env = env_record()
    rows: List[Dict[str, Any]] = []

    @torch.no_grad()
    def val_nll(model: torch.nn.Module) -> float:
        model.eval()
        tot, n = 0.0, 0
        for i in range(0, n_val_seqs, batch_size):
            v = val[i:i + batch_size].to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(v, use_cache=False).logits
            tot += F.cross_entropy(logits[:, :-1].float().reshape(-1, vocab), v[:, 1:].reshape(-1), reduction="sum").item()
            n += v[:, 1:].numel()
        return tot / n

    for arch in archs:
        for seed in seeds:
            base = {"experiment": "time_to_quality", "arch": arch, "seed": seed, "seq_len": seq_len, "lr": lr,
                    "batch_size": batch_size, "precision": precision, "loss_impl": "standard_ce_on_logits", **asdict(spec)}
            try:
                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
                    torch.cuda.reset_peak_memory_stats()
                model = build_model(arch, vocab, seq_len, spec).to(device)
                counts = param_counts(model)
                opt = create_optimizer(model, learning_rate=lr, weight_decay=weight_decay)
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * (
                    0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
                gpu_s = 0.0
                for step in range(1, steps + 1):
                    off = (step - 1) * batch_size * seq_len  # identical data order for every arm & seed
                    x = train_tok[off: off + batch_size * seq_len].view(batch_size, seq_len).to(device)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        logits = model(x, use_cache=False).logits
                    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, vocab), x[:, 1:].reshape(-1))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at step {step}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    gpu_s += time.perf_counter() - t0
                    if step % eval_every == 0 or step == steps:
                        nll = val_nll(model)
                        r = {**base, **counts, "status": "ok", "step": step, "optimizer_updates": step,
                             "train_tokens": step * batch_size * seq_len,
                             "supervised_tokens": step * batch_size * (seq_len - 1),
                             "gpu_time_s": round(gpu_s, 3), "throughput_tok_s": round(step * batch_size * seq_len / gpu_s, 1),
                             "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4) if device.type == "cuda" else float("nan"),
                             "val_nll": nll, "val_ppl": math.exp(nll), "train_loss": loss.item()}
                        rows.append(r)
                        append_csv([r], out_csv, env)
                        print(f"[ttq] {arch:14s} seed={seed} step={step} tokens={r['train_tokens']/1e6:.1f}M val_nll={nll:.4f}")
            except Exception as e:
                r = {**base, "status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
                rows.append(r)
                append_csv([r], out_csv, env)
                print(f"[ttq] {arch} seed={seed} FAILED: {r['error']}")
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# Phase F: loss / gradient / update agreement, standard vs chunked CE
# ---------------------------------------------------------------------------

def run_loss_agreement(dtype_str: str = "bf16", batch_size: int = 1, seq_len: int = 1024) -> List[Dict[str, Any]]:
    """One identical first step per CE mode; compares loss, lm_head grad and the actual AdamW update.

    Uses the 4-cell Dense/MoE builders from kilat_benchmarks.py (throughput/memory: run_4cell_benchmark).
    """
    import kilat_benchmarks as kb

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_str]
    amp_on = device.type == "cuda" and dtype_str != "fp32"
    ids = torch.randint(0, 50257, (batch_size, seq_len), generator=torch.Generator().manual_seed(271)).to(device)
    rows = []
    for name, (family, builder) in kb._build_4cell_models().items():
        res = {}
        for mode in ("standard", "chunked"):
            torch.manual_seed(83)
            model = builder().to(device)
            head = model.lm_head.weight
            w0 = head.detach().float().clone()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
            scaler = torch.amp.GradScaler(device.type, enabled=dtype_str == "fp16")
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_on):
                loss = kb._step_loss(family, model, ids, mode)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = head.grad.detach().float().clone()
            scaler.step(opt)
            scaler.update()
            res[mode] = (loss.item(), grad, head.detach().float() - w0)
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
        (ls, gs, us), (lc, gc, uc) = res["standard"], res["chunked"]

        def rel(a: torch.Tensor, b: torch.Tensor) -> float:
            return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()

        rows.append({"model": name, "precision": dtype_str, "shape": f"{batch_size}x{seq_len}",
                     "loss_standard": ls, "loss_chunked": lc, "loss_abs_diff": abs(ls - lc),
                     "head_grad_rel_l2": rel(gc, gs), "head_grad_zero_frac_chunked": (gc == 0).float().mean().item(),
                     "update_rel_l2": rel(uc, us)})
    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_mqar(df: Any, outdir: Path, metric: str = "test_acc") -> List[Path]:
    """Accuracy by arch / seq len / KV pairs / distance bin, with every seed shown and mean ± std."""
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    ok = df[df["status"] == "ok"]
    archs = list(dict.fromkeys(ok["arch"]))
    paths = []

    def errorbars(ax: Any, by: str, title: str) -> None:
        xs = sorted(ok[by].unique())
        for j, a in enumerate(archs):
            sub = ok[ok["arch"] == a]
            m = [sub[sub[by] == x][metric].mean() for x in xs]
            s = [sub[sub[by] == x][metric].std() for x in xs]
            pos = np.arange(len(xs)) + (j - len(archs) / 2) * 0.12
            ax.errorbar(pos, m, yerr=s, fmt="o", capsize=3, label=f"{a} (n={sub['seed'].nunique()} seeds)")
            for k, x in enumerate(xs):
                v = sub[sub[by] == x][metric]
                ax.scatter([pos[k]] * len(v), v, s=8, alpha=0.4, color=ax.lines[-1].get_color())
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_xlabel(by)
        ax.set_ylabel(f"{metric} (fraction of queries)")
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)

    for by, fname, title in (("arch", "mqar_acc_by_arch.png", "MQAR accuracy by architecture (mean ± std, dots = seeds)"),
                             ("seq_len", "mqar_acc_by_seq_len.png", "MQAR accuracy by sequence length"),
                             ("kv_pairs", "mqar_acc_by_kv_pairs.png", "MQAR accuracy by KV pairs")):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        if by == "arch":
            for j, ((L, kv), sub) in enumerate(ok.groupby(["seq_len", "kv_pairs"])):
                m = sub.groupby("arch")[metric].agg(["mean", "std"]).reindex(archs)
                pos = np.arange(len(archs)) + (j - 1.5) * 0.18
                ax.errorbar(pos, m["mean"], yerr=m["std"], fmt="o", capsize=3, label=f"L={L}, KV={kv}")
            ax.set_xticks(range(len(archs)), archs, rotation=20)
            ax.set_ylabel(f"{metric} (fraction of queries)")
            ax.set_title(title)
            ax.set_ylim(-0.02, 1.02)
        else:
            errorbars(ax, by, title)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=150)
        plt.close(fig)
        paths.append(outdir / fname)

    bins = [c for c in ok.columns if c.startswith("acc_dist_")]
    if bins:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for a in archs:
            m = ok[ok["arch"] == a][bins].mean()
            ax.plot(range(len(bins)), m.values, marker="o", label=a)
        ax.set_xticks(range(len(bins)), [b.replace("acc_dist_", "").replace("_", "-") for b in bins])
        ax.set_xlabel("key→query distance (tokens)")
        ax.set_ylabel("accuracy (mean over configs & seeds)")
        ax.set_title("MQAR accuracy by key-query distance")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(outdir / "mqar_acc_by_distance.png", dpi=150)
        plt.close(fig)
        paths.append(outdir / "mqar_acc_by_distance.png")
    return paths


def plot_efficiency(df: Any, outdir: Path, x: str = "arch") -> List[Path]:
    """Throughput and peak allocated memory (mean ± std over seeds)."""
    import matplotlib.pyplot as plt

    ok = df[df["status"] == "ok"]
    paths = []
    for col, unit, fname in (("throughput_tok_s", "tokens / s", "throughput.png"),
                             ("peak_alloc_gib", "peak allocated GiB", "peak_memory.png")):
        if col not in ok:
            continue
        m = ok.groupby(x)[col].agg(["mean", "std"])
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(m.index.astype(str), m["mean"], yerr=m["std"], capsize=3)
        ax.set_ylabel(unit)
        ax.set_title(f"{col} by {x} (mean ± std over seeds and configs)")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=150)
        plt.close(fig)
        paths.append(outdir / fname)
    return paths


def plot_ttq(df: Any, outdir: Path) -> List[Path]:
    """Validation NLL vs training tokens and vs elapsed GPU time, one line per (arch, seed)."""
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    ok = df[df["status"] == "ok"]
    paths = []
    for xcol, xlabel, fname in (("train_tokens", "training tokens", "nll_vs_tokens.png"),
                                ("gpu_time_s", "elapsed GPU time (s)", "nll_vs_gpu_time.png")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for (a, s), sub in ok.groupby(["arch", "seed"]):
            ax.plot(sub[xcol], sub["val_nll"], marker=".", label=f"{a} seed={s}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("validation NLL (nats/token, GPT-2 tokenizer)")
        ax.set_title(f"Validation NLL vs {xlabel}")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=150)
        plt.close(fig)
        paths.append(outdir / fname)
    return paths
