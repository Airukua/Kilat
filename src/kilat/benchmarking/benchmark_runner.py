"""One call per benchmark phase, so notebooks only load a config and call these functions.

Each phase writes its CSVs and plots under ``config.output.directory`` and returns DataFrames.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

try:
    import torchvision  # noqa: F401
except Exception:
    # Molab's uv venv can pair a new torch with an older system torchvision (operator torchvision::nms error).
    import transformers.utils.import_utils as _tf_import_utils

    for _mod in [k for k in sys.modules if k == "torchvision" or k.startswith("torchvision.")]:
        sys.modules.pop(_mod, None)
    _tf_import_utils._torchvision_available = False

from kilat.benchmarking import arms, component_numerics, eval_suite, loss_ablation, mqar_benchmark, plots, stability
from kilat.benchmarking.benchmark_config import BenchmarkConfig, fetch_benchmark_config, load_benchmark_config
from kilat.benchmarking.results import append_rows_csv, compare_to_reference, environment_record, resolve_commit
from kilat.benchmarking.recipe import autocast_setting, build_optimizer, optimizer_step
from kilat.benchmarking.time_to_quality import load_fineweb_tokens, next_token_nll, run_time_to_quality

FIT_CHECK_STEPS = 3  # 1 warm-up + 2 timed: enough for a wall-time estimate, cheap next to any phase
FIT_CHECK_USABLE_FRAC = 0.85  # share of device memory planned for concurrent runs (rest: allocator cache, contexts)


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
    out = {"difficulty": difficulty, "best_lr": best_lr, "results": results, "summary": summary,
           "groups": arm_group_ranking(results, section.arm_groups), "figures": figures,
           "stability": stability_summary(results)}
    if sweep:
        out["lr_sensitivity"] = lr_sensitivity_table(pd.read_csv(run.out / "mqar_lr_sweep.csv"))
        out["lr_sensitivity"].to_csv(run.out / "mqar_lr_sensitivity.csv", index=False)
    out["stability"].to_csv(run.out / "mqar_stability.csv", index=False)
    return out


STABILITY_COLUMNS = ("loss_spike_score", "grad_spike_score", "grad_norm_max", "output_logZ_mean", "output_logit_absmax",
                     "m_act_mean", "max_act", "max_act_median_ratio", "n_massive_layers", "bf16_logit_rel_l2")


def stability_summary(results: Any) -> Any:
    """Per arm: mean and std over configs and seeds of each stability metric, plus how many runs diverged."""
    cols = [c for c in STABILITY_COLUMNS if c in results.columns]
    table = results.groupby("arm")[cols].agg(["mean", "std"])
    table.columns = [f"{c}_{s}" for c, s in table.columns]
    table["n_failed"] = results.assign(failed=results["status"] != "ok").groupby("arm")["failed"].sum()
    return table.reset_index()


def lr_sensitivity_table(sweep: Any) -> Any:
    """Wortsman LR sensitivity per (arm, seq_len, kv_pairs) from the sweep rows (diverged runs count as l0)."""
    import pandas as pd

    rows = []
    for (arm, L, kv), g in sweep.groupby(["arm", "seq_len", "kv_pairs"]):
        init = g["init_loss"].dropna()
        if init.empty:
            continue
        final = [v if s == "ok" else float("nan") for v, s in zip(g["val_loss"], g["status"])]
        best = g[g["status"] == "ok"].sort_values("val_loss").head(1)
        rows.append({"arm": arm, "seq_len": L, "kv_pairs": kv, "lr_sensitivity": stability.lr_sensitivity(final, init.mean()),
                     "n_lrs": len(g), "n_diverged": int((g["status"] != "ok").sum()),
                     "best_lr": best["lr"].item() if len(best) else float("nan")})
    return pd.DataFrame(rows)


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
    run_time_to_quality(section, run.config.models, load_fineweb_tokens(section), run.out / "ttq_results.csv",
                        run.env, run.device)
    results = pd.read_csv(run.out / "ttq_results.csv")
    seeds = results[(results["status"] == "ok") & (results["run_type"] == "seed")]
    final = seeds.sort_values("step").groupby(["arm", "seed"]).tail(1)
    summary = compare_to_reference(final, "eval_nll", run.config.verdict, ("seq_len",), higher_is_better=False)
    return {"results": results, "final": final, "summary": summary,
            "figures": plots.plot_time_to_quality(results, run.out / "plots")}


def run_ce_phase(run: BenchmarkRun) -> Dict[str, Any]:
    import pandas as pd

    section = run.config.ce_ablation
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no ce_ablation section")
    agreement = loss_ablation.run_ce_agreement(section, run.config.models, run.device)
    append_rows_csv(agreement, run.out / "ce_agreement.csv", run.env)
    throughput = loss_ablation.run_ce_throughput(section, run.config.models, run.device)
    append_rows_csv(throughput, run.out / "ce_throughput.csv", run.env)
    return {"agreement": pd.DataFrame(agreement), "throughput": pd.DataFrame(throughput)}


def run_memory_phase(run: BenchmarkRun) -> Dict[str, Any]:
    import pandas as pd

    section = run.config.memory_scaling
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no memory_scaling section")
    rows = arms.inference_memory_scaling(section, run.config.models, run.device)
    append_rows_csv(rows, run.out / "memory_scaling.csv", run.env)
    return {"results": pd.DataFrame(rows),
            "figures": [plots.plot_memory_scaling(rows, run.out / "plots" / "memory_scaling.png")]}


def run_component_numerics_phase(run: BenchmarkRun) -> Any:
    """John6666 L4 sec. 4: Decay vs FP64, Kilat attention BF16/FP16 vs FP32, cache parity, causal prefix."""
    import pandas as pd

    section = run.config.component_numerics
    if section is None:
        raise ValueError(f"config {run.config.name!r} has no component_numerics section")
    rows = component_numerics.run_component_numerics(section, run.device)
    append_rows_csv(rows, run.out / "component_numerics.csv", run.env)
    return pd.DataFrame(rows)


def vram_fit_check(run: BenchmarkRun) -> Any:
    """A few optimizer steps per arm at each phase's largest shape, before the long runs.

    Reports peak GiB vs device total and an upper-bound wall time for all of that arm's runs in the phase
    (every run timed at the largest shape). An arm that does not fit is reported with status='oom'.
    """
    import pandas as pd

    cfg, rows = run.config, []
    phases: List[Any] = []  # (phase, [(arm, builder)], recipe, vocab, seq_len, n_runs per arm, parallel runs)
    if cfg.mqar is not None:
        m = cfg.mqar
        L = max(L for L, _ in m.grid)
        builders = [(a, lambda a=a: arms.build_arm(a, m.shape, m.vocab_size, L)) for a in m.arms]
        phases.append(("mqar", builders, m.recipe, m.vocab_size, L,
                       len(m.grid) * (len(m.sweep_lrs) + len(m.seeds)), m.parallel_runs))
    if cfg.time_to_quality is not None:
        t = cfg.time_to_quality
        builders = [(n, lambda n=n: arms.build_model(cfg.models[n])) for n in t.models]
        phases.append(("time_to_quality", builders, t.recipe, t.vocab_size, t.seq_len,
                       len(t.sweep_lrs) + len(t.seeds), 1))
    cuda = run.device.type == "cuda"
    total = torch.cuda.get_device_properties(run.device).total_memory / 2**30 if cuda else float("nan")
    use_amp, amp_dtype, _ = autocast_setting(run.device)
    for phase, builders, recipe, vocab, seq_len, n_runs, parallel in phases:
        for arm, build in builders:
            row: Dict[str, Any] = {"phase": phase, "arm": arm, "batch_size": recipe.batch_size, "seq_len": seq_len,
                                   "peak_gib": float("nan"), "device_gib": total, "s_per_step": float("nan"),
                                   "est_hours_upper": float("nan"), "status": "ok"}
            model = None
            try:
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                model = build().to(run.device)
                optimizer, scheduler = build_optimizer(model, 1e-4, recipe)  # LR irrelevant: memory only
                x = torch.randint(0, vocab, (recipe.batch_size, seq_len), device=run.device)
                times = []
                for step in range(FIT_CHECK_STEPS):  # step 0 is warm-up (allocation, kernel compilation)
                    if cuda:
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.autocast(run.device.type, dtype=amp_dtype, enabled=use_amp):
                        loss = next_token_nll(model, x, vocab, "mean")
                    optimizer_step(model, loss, optimizer, scheduler, recipe, step)
                    if cuda:
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - start)
                row["s_per_step"] = sum(times[1:]) / len(times[1:])
                row["est_hours_upper"] = hours = row["s_per_step"] * recipe.steps * n_runs / 3600
                if cuda:
                    row["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            except torch.OutOfMemoryError:
                row["status"] = "oom"
            finally:
                del model
                if cuda:
                    torch.cuda.empty_cache()
            row["used_frac"] = row["peak_gib"] / total
            # Allocator cache and fragmentation sit above max_memory_allocated: keep a margin per GPU.
            row["fits_parallel"] = int(FIT_CHECK_USABLE_FRAC * total // row["peak_gib"]) if cuda else 1
            row["parallel_runs"] = parallel
            hours = row["est_hours_upper"]
            row["est_hours_parallel"] = hours / parallel  # optimistic: perfect overlap
            rows.append(row)
            print(f"[fit] {phase} {arm} B={recipe.batch_size} L={seq_len}: {row['peak_gib']:.1f} / {total:.1f} GiB "
                  f"(fits {row['fits_parallel']} at once), {n_runs} runs: <= {hours:.1f} h sequential, "
                  f"~{row['est_hours_parallel']:.1f} h with parallel_runs={parallel}, {row['status']}")
    return pd.DataFrame(rows)


@dataclass
class EvalRun:
    config: eval_suite.EvalSuiteConfig
    env: Dict[str, Any]
    out: Path
    device: torch.device


def start_eval_run(config_name: str, ref: str, repo: str) -> EvalRun:
    """Initialize a Base vs Instruct evaluation run (pinning commit and loading config)."""
    commit = installed_commit() or resolve_commit(ref, repo)
    os.environ["KILAT_COMMIT"] = commit
    local = Path("configs/eval") / f"{config_name}.yaml"
    source = local if local.exists() else eval_suite.fetch_eval_config(config_name, commit, repo, "configs_fetched")
    config = eval_suite.load_eval_suite_config(source)
    out = Path(config.output.directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return EvalRun(config, environment_record(config.name), out, device)


def run_base_eval_phase(
    run: EvalRun,
    quick: bool = False,
    model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate Base checkpoint separately: Validation PPL + shared capability tasks."""
    import pandas as pd

    target_model = model_id or run.config.models.base_model_id
    limit = run.config.lm_eval.quick_limit if quick else run.config.lm_eval.full_limit
    ppl_row = None
    if run.config.perplexity.eval_base:
        ppl_row = eval_suite.evaluate_perplexity_on_dataset(target_model, run.config, run.device)
        append_rows_csv([{"stage": "base", **ppl_row}], run.out / "base_ppl.csv", run.env)
    scores = eval_suite.run_lm_eval_stage(
        "base", target_model, run.config.lm_eval.shared_tasks, run.config, run.env,
        run.device, run.out / "base_eval_results.csv", limit, use_chat_template=False,
    )
    return {"model_id": target_model, "ppl": pd.DataFrame([ppl_row]) if ppl_row else None, "scores": scores}


def run_instruct_eval_phase(
    run: EvalRun,
    quick: bool = False,
    model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate SFT/Instruct checkpoint separately: shared tasks + IFEval + instruction probes."""
    import pandas as pd

    target_model = model_id or run.config.models.instruct_model_id
    limit = run.config.lm_eval.quick_limit if quick else run.config.lm_eval.full_limit
    ppl_row = None
    if run.config.perplexity.eval_instruct:
        ppl_row = eval_suite.evaluate_perplexity_on_dataset(target_model, run.config, run.device)
        append_rows_csv([{"stage": "instruct", **ppl_row}], run.out / "instruct_ppl.csv", run.env)
    tasks = list(run.config.lm_eval.shared_tasks) + list(run.config.lm_eval.instruct_only_tasks)
    scores = eval_suite.run_lm_eval_stage(
        "instruct", target_model, tasks, run.config, run.env,
        run.device, run.out / "instruct_eval_results.csv", limit, use_chat_template=True,
    )
    probes = eval_suite.run_instruction_probes(target_model, run.config, run.env, run.device, run.out / "instruct_probes.csv")
    return {
        "model_id": target_model,
        "ppl": pd.DataFrame([ppl_row]) if ppl_row else None,
        "scores": scores,
        "probes": probes,
    }


def compare_base_vs_instruct(run: EvalRun, base_scores: Any, instruct_scores: Any) -> Any:
    """Build side-by-side Base vs Instruct delta table (never merges into one score)."""
    return eval_suite.build_base_instruct_comparison(
        base_scores, instruct_scores, run.out / "base_vs_instruct_comparison.csv"
    )
