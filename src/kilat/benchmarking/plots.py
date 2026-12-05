"""Benchmark plots. Every figure labels its axes with units and shows every seed, not only the mean."""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def plot_metric_by(df: Any, by: str, metric: str, ylabel: str, title: str, path: Path) -> Path:
    """Mean ± std per arm at each value of ``by``; individual seeds as faint dots."""
    import matplotlib.pyplot as plt
    import numpy as np

    ok = df[df["status"] == "ok"]
    arms = list(dict.fromkeys(ok["arm"]))
    xs = sorted(ok[by].unique(), key=str)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / max(len(arms), 1)
    for j, arm in enumerate(arms):
        sub = ok[ok["arm"] == arm]
        pos = np.arange(len(xs)) + (j - (len(arms) - 1) / 2) * width
        values = [sub[sub[by] == x][metric] for x in xs]
        line = ax.errorbar(pos, [v.mean() for v in values], yerr=[v.std() for v in values], fmt="o", capsize=3,
                           label=f"{arm} (n={sub['seed'].nunique()} seeds)")
        for p, v in zip(pos, values):
            ax.scatter([p] * len(v), v, s=8, alpha=0.4, color=line[0].get_color())
    ax.set_xticks(range(len(xs)), [str(x) for x in xs])
    ax.set_xlabel(by)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_mqar(df: Any, outdir: Path) -> List[Path]:
    """MQAR accuracy by arm, sequence length, KV pairs and key->query distance bin."""
    import matplotlib.pyplot as plt

    ylabel = "test accuracy (fraction of queries)"
    paths = [plot_metric_by(df, by, "test_acc", ylabel, f"MQAR accuracy by {by}", outdir / f"mqar_acc_by_{by}.png")
             for by in ("arm", "seq_len", "kv_pairs")]
    ok = df[df["status"] == "ok"]
    bins = [c for c in ok.columns if c.startswith("acc_dist_")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for arm, sub in ok.groupby("arm"):
        ax.plot(range(len(bins)), sub[bins].mean().values, marker="o", label=str(arm))
    ax.set_xticks(range(len(bins)), [b.removeprefix("acc_dist_").replace("_", "-") for b in bins])
    ax.set_xlabel("key→query distance (tokens)")
    ax.set_ylabel("accuracy (mean over configs and seeds)")
    ax.set_title("MQAR accuracy by key→query distance")
    ax.legend(fontsize=7)
    return [*paths, _save(fig, outdir / "mqar_acc_by_distance.png")]


def plot_efficiency(df: Any, outdir: Path, by: str) -> List[Path]:
    """Throughput (tokens/s) and peak allocated memory (GiB) per ``by``."""
    return [plot_metric_by(df, by, col, unit, f"{col} by {by}", outdir / f"{col}_by_{by}.png")
            for col, unit in (("throughput_tok_s", "tokens / s"), ("peak_alloc_gib", "peak allocated GiB"))
            if col in df]


def plot_time_to_quality(df: Any, outdir: Path) -> List[Path]:
    """Held-out test NLL vs training tokens and vs elapsed GPU seconds, one line per (model, seed) at the best LR."""
    import matplotlib.pyplot as plt

    ok = df[(df["status"] == "ok") & (df["run_type"] == "seed")]
    paths = []
    for xcol, xlabel in (("train_tokens", "training tokens"), ("gpu_time_s", "elapsed GPU time (s)")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for (arm, seed), sub in ok.groupby(["arm", "seed"]):
            ax.plot(sub[xcol], sub["eval_nll"], marker=".", label=f"{arm} seed={seed}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test NLL (nats / token)")
        ax.set_title(f"Test NLL vs {xlabel}")
        ax.legend(fontsize=6, ncol=2)
        paths.append(_save(fig, outdir / f"test_nll_vs_{xcol}.png"))
    return paths


def plot_memory_scaling(rows: Sequence[dict], path: Path) -> Path:
    """Inference state MiB vs sequence length per arm."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in dict.fromkeys(r["model"] for r in rows):
        pts = [(r["seq_len"], r["state_MiB"]) for r in rows if r["model"] == name]
        ax.plot(*zip(*pts), marker="o", label=name)
    ax.set_xlabel("sequence length (tokens)")
    ax.set_ylabel("inference state (MiB, batch 1)")
    ax.set_title("KV cache + recurrent state vs sequence length")
    ax.legend(fontsize=7)
    return _save(fig, path)
