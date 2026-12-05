"""One call per benchmark phase, so notebooks only load a config and call these functions.

Each phase writes its CSVs and plots under ``config.output.directory`` and returns DataFrames.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from kilat.benchmarking import arms, loss_ablation, mqar_benchmark, plots
from kilat.benchmarking.benchmark_config import BenchmarkConfig, fetch_benchmark_config, load_benchmark_config
from kilat.benchmarking.results import append_rows_csv, compare_to_reference, environment_record, resolve_commit
from kilat.benchmarking.time_to_quality import load_fineweb_tokens, run_time_to_quality


@dataclass
class BenchmarkRun:
    config: BenchmarkConfig
    env: Dict[str, Any]
    out: Path
    device: torch.device


def installed_commit() -> Optional[str]:
    """Commit of the installed kilat package when installed from git (pip's direct_url.json), else None."""
    try:
        info = json.loads(metadata.distribution("kilat").read_text("direct_url.json") or "{}")
    except metadata.PackageNotFoundError:
        return None
    return info.get("vcs_info", {}).get("commit_id")


def start_run(config_name: str, ref: str, repo: str) -> BenchmarkRun:
    """Pin the commit (installed package first, else ``ref``), fetch that commit's config, record the environment."""
    commit = installed_commit() or resolve_commit(ref, repo)
    os.environ["KILAT_COMMIT"] = commit
    local = Path("configs/benchmark") / f"{config_name}.yaml"
    # Repo checkout: use the local file. Colab/molab (pip install from git): fetch the file at the installed commit.
    source = local if local.exists() else fetch_benchmark_config(config_name, commit, repo, "configs_fetched")
    config = load_benchmark_config(source)
    out = Path(config.output.directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return BenchmarkRun(config, environment_record(config.name), out, device)


def run_mqar_phase(run: BenchmarkRun, sweep: bool) -> Dict[str, Any]:
    """Splits (validated) -> LR sweep on val (or the single configured LR) -> seeds on test -> summary + plots."""
    import pandas as pd

    section = run.config.mqar
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no mqar section")
    splits = [mqar_benchmark.make_mqar_splits(section, L, kv) for L, kv in section.grid]
    difficulty = pd.DataFrame([mqar_benchmark.mqar_difficulty(s, section.distance_bins) for s in splits])
    if sweep:
        best_lr = mqar_benchmark.sweep_learning_rates(section, splits, run.out / "mqar_lr_sweep.csv", run.env, run.device)
    else:
        if len(section.sweep_lrs) != 1:
            raise ValueError("sweep=False needs exactly one value in mqar.sweep_lrs")
        best_lr = mqar_benchmark.fixed_lr(section, section.sweep_lrs[0])
    mqar_benchmark.run_mqar_grid(section, splits, best_lr, run.out / "mqar_results.csv", run.env, run.device)
    results = pd.read_csv(run.out / "mqar_results.csv")
    summary = compare_to_reference(results, "test_acc", run.config.verdict, ("seq_len", "kv_pairs"), higher_is_better=True)
    summary.to_csv(run.out / "mqar_summary.csv", index=False)
    figures = plots.plot_mqar(results, run.out / "plots") + plots.plot_efficiency(results, run.out / "plots", by="arm")
    return {"difficulty": difficulty, "best_lr": best_lr, "results": results, "summary": summary,
            "groups": arm_group_ranking(results, section.arm_groups), "figures": figures}


def arm_group_ranking(results: Any, groups: Dict[str, List[str]]) -> Dict[str, Any]:
    """Per named group: arms ranked by mean test accuracy (mean over configs per seed, then over seeds)."""
    ok = results[results["status"] == "ok"]
    per_seed = ok.groupby(["arm", "seed"])["test_acc"].mean().reset_index()
    ranking = per_seed.groupby("arm")["test_acc"].agg(["mean", "std", "count"]).rename(columns={"count": "n_seeds"})
    return {g: ranking.reindex(members).sort_values("mean", ascending=False) for g, members in groups.items()}


def run_time_to_quality_phase(run: BenchmarkRun) -> Dict[str, Any]:
    import pandas as pd

    section = run.config.time_to_quality
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no time_to_quality section")
    run_time_to_quality(section, load_fineweb_tokens(section), run.out / "ttq_results.csv", run.env, run.device)
    results = pd.read_csv(run.out / "ttq_results.csv")
    final = results[results["status"] == "ok"].sort_values("step").groupby(["arm", "seed"]).tail(1)
    summary = compare_to_reference(final, "val_nll", run.config.verdict, ("seq_len",), higher_is_better=False)
    return {"results": results, "final": final, "summary": summary,
            "figures": plots.plot_time_to_quality(results, run.out / "plots")}


def run_ce_phase(run: BenchmarkRun) -> Dict[str, Any]:
    import pandas as pd

    section = run.config.ce_ablation
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no ce_ablation section")
    agreement = loss_ablation.run_ce_agreement(section, run.device)
    append_rows_csv(agreement, run.out / "ce_agreement.csv", run.env)
    throughput = loss_ablation.run_ce_throughput(section, run.device)
    append_rows_csv(throughput, run.out / "ce_throughput.csv", run.env)
    return {"agreement": pd.DataFrame(agreement), "throughput": pd.DataFrame(throughput)}


def run_memory_phase(run: BenchmarkRun) -> Dict[str, Any]:
    import pandas as pd

    section = run.config.memory_scaling
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no memory_scaling section")
    rows = arms.inference_memory_scaling(section, run.device)
    append_rows_csv(rows, run.out / "memory_scaling.csv", run.env)
    return {"results": pd.DataFrame(rows),
            "figures": [plots.plot_memory_scaling(rows, run.out / "plots" / "memory_scaling.png")]}
