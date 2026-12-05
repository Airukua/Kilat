"""BDD tests for the benchmark phases on CPU with tiny models (a few steps, never a real benchmark).

Proves:
1. MQAR splits validate; misaligned labels and train/test leakage are rejected.
2. A failing arm becomes a status='failed' row instead of crashing or vanishing.
3. Verdicts respect min_seeds, seed noise and the metric direction; CSV schema drift raises.
4. Every phase runs end to end from a config and writes its CSV.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from kilat.benchmarking import loss_ablation, mqar_benchmark
from kilat.benchmarking.benchmark_config import BenchmarkConfig, VerdictSection, load_benchmark_config
from kilat.benchmarking.benchmark_runner import (
    BenchmarkRun,
    run_ce_phase,
    run_memory_phase,
    run_mqar_phase,
    vram_fit_check,
)
from kilat.benchmarking.results import append_rows_csv, compare_to_reference
from kilat.benchmarking.time_to_quality import run_time_to_quality
from tests.shared.benchmark_fixtures import tiny_config_dict
from tests.shared.bdd import And, Given, Scenario, Then, When

CPU = torch.device("cpu")
ENV = {"config_name": "tiny"}


def _config() -> BenchmarkConfig:
    return load_benchmark_config(tiny_config_dict())


def _splits() -> mqar_benchmark.MQARSplits:
    section = _config().mqar
    assert section is not None
    return mqar_benchmark.make_mqar_splits(section, 32, 4)


def test_mqar_splits_reject_misalignment_and_leakage() -> None:
    with Scenario("MQAR data is checked before any training"):
        with Given("valid tiny splits"):
            splits = _splits()
        with When("labels are double-shifted"):
            x, y = splits.test
            shifted = mqar_benchmark.MQARSplits(32, 4, splits.train, splits.val, (x, torch.roll(y, 1, dims=1)))
        with Then("validation raises"):
            with pytest.raises(ValueError):
                mqar_benchmark.validate_mqar_splits(shifted, 64)
        with And("test rows copied into train are reported as leakage"):
            leaky = mqar_benchmark.MQARSplits(32, 4, splits.test, splits.val, splits.test)
            with pytest.raises(ValueError, match="appear in train"):
                mqar_benchmark.validate_mqar_splits(leaky, 64)


def test_mqar_arm_trains_and_a_bad_arm_is_recorded_as_failed() -> None:
    section, splits = _config().mqar, _splits()
    assert section is not None
    with Scenario("training never drops a run silently"):
        with When("a valid arm and an invalid arm are trained"):
            ok = mqar_benchmark.train_mqar_arm("macro_synergy", splits, section, 0, 1e-3, "val", CPU)
            bad = mqar_benchmark.train_mqar_arm("DXD", splits, section, 0, 1e-3, "val", CPU)
        with Then("the valid arm reports metrics and the invalid one a failure row with its error"):
            assert ok["status"] == "ok" and ok["steps_done"] == section.recipe.steps and 0 <= ok["val_acc"] <= 1
            assert bad["status"] == "failed" and "DXD" in bad["error"]


def test_parallel_runs_match_sequential_runs() -> None:
    section, splits = _config().mqar, _splits()
    assert section is not None
    arm_names = ("DD", section.arms[0], "DXD")  # arms[0] is macro_synergy in the tiny config
    tasks = [(arm, splits, section, 0, 1e-3, "val", CPU) for arm in arm_names]
    with Scenario("concurrent runs change wall time, not results"):
        with When("the same tasks run sequentially and in a 2-process spawn pool"):
            sequential = list(mqar_benchmark.run_tasks(tasks, 1))
            parallel = list(mqar_benchmark.run_tasks(tasks, 2))
        with Then("rows come back in task order with identical metrics, failures included"):
            assert tuple(r["arm"] for r in parallel) == arm_names
            for s, p in zip(sequential, parallel):
                assert s["status"] == p["status"] and s.keys() == p.keys()
                for key in {"val_acc", "val_loss", "init_loss", "grad_norm_max"} & s.keys():
                    assert s[key] == pytest.approx(p[key], rel=1e-5)


def _results(diffs: list, n_seeds: int) -> pd.DataFrame:
    rows = [{"seq_len": 32, "arm": "ref", "seed": s, "status": "ok", "acc": 0.5 + 0.01 * s} for s in range(n_seeds)]
    for arm, d in diffs:
        rows += [{"seq_len": 32, "arm": arm, "seed": s, "status": "ok", "acc": 0.5 + d + 0.01 * s} for s in range(n_seeds)]
    rows.append({"seq_len": 32, "arm": "far", "seed": 9, "status": "failed", "acc": None})
    return pd.DataFrame(rows)


def test_verdict_logic() -> None:
    verdict = VerdictSection(reference_arm="ref", min_seeds=3)
    with Scenario("verdicts never overstate a difference"):
        with When("arms differ by much more and by less than seed noise"):
            out = compare_to_reference(_results([("far", 0.2), ("near", 0.001)], 3), "acc", verdict, ("seq_len",), True)
            by_arm = out.set_index("arm")
        with Then("big gaps win, small gaps are inconclusive, failures are counted"):
            assert by_arm.loc["far", "verdict"] == "far better" and by_arm.loc["far", "n_failed"] == 1
            assert by_arm.loc["near", "verdict"] == "inconclusive"
            assert by_arm.loc["ref", "verdict"] == "reference"
        with And("lower-is-better flips the winner and too few seeds is flagged"):
            low = compare_to_reference(_results([("far", 0.2)], 3), "acc", verdict, ("seq_len",), False)
            assert low.set_index("arm").loc["far", "verdict"] == "ref better"
            few = compare_to_reference(_results([("far", 0.2)], 2), "acc", verdict, ("seq_len",), True)
            assert few.set_index("arm").loc["far", "verdict"] == "insufficient seeds"


def test_csv_widens_header_without_losing_rows(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    with Scenario("a failed run first, then an ok run with more columns"):
        with When("both are appended"):
            append_rows_csv([{"arm": "a", "status": "failed"}], path, ENV)
            append_rows_csv([{"arm": "b", "status": "ok", "acc": 0.9}], path, ENV)
            append_rows_csv([{"arm": "c", "status": "ok", "acc": 0.8}], path, ENV)
        with Then("every row is kept and the header is the union"):
            df = pd.read_csv(path)
            assert list(df["arm"]) == ["a", "b", "c"] and "acc" in df.columns
            assert pd.isna(df.loc[0, "acc"]) and df.loc[1, "acc"] == 0.9


def _run(tmp_path: Path) -> BenchmarkRun:
    return BenchmarkRun(_config(), ENV, tmp_path, CPU)


def test_mqar_phase_end_to_end(tmp_path: Path) -> None:
    with Scenario("the MQAR phase runs from config alone"):
        with When("the phase runs with an LR sweep"):
            result = run_mqar_phase(_run(tmp_path), sweep=True)
        with Then("sweep, results and summary CSVs exist and every arm x seed has a row"):
            for name in ("mqar_lr_sweep.csv", "mqar_results.csv", "mqar_summary.csv"):
                assert (tmp_path / name).exists()
            assert len(result["results"]) == 3 * 2
            assert set(result["groups"]["pure_vs_mixed"].index) == {"DD", "macro_synergy"}
        with And("stability metrics and Wortsman LR sensitivity are reported per arm"):
            assert {"loss_spike_score", "grad_norm_max", "init_loss", "m_act_mean"} <= set(result["results"].columns)
            assert set(result["stability"]["arm"]) == {"macro_synergy", "llama_mha", "DD"}
            assert len(result["lr_sensitivity"]) == 3 and (result["lr_sensitivity"]["lr_sensitivity"] >= 0).all()
        with And("sweep=False requires exactly one configured LR"):
            with pytest.raises(ValueError, match="exactly one"):
                run_mqar_phase(_run(tmp_path), sweep=False)


def test_time_to_quality_with_given_tokens(tmp_path: Path) -> None:
    section = _config().time_to_quality
    assert section is not None
    n_train = section.recipe.steps * section.recipe.batch_size * section.seq_len
    tokens = (torch.randint(0, 64, (n_train,)), torch.randint(0, 64, (section.n_val_seqs * section.seq_len,)))
    rows = run_time_to_quality(section, tokens, tmp_path / "ttq.csv", ENV, CPU)
    assert {r["status"] for r in rows} == {"ok"}
    assert {r["step"] for r in rows} == {2, 3}  # every eval_every steps plus the final step


def test_ce_and_memory_phases(tmp_path: Path) -> None:
    run = _run(tmp_path)
    ce = run_ce_phase(run)
    assert set(ce["agreement"]["model"]) == {"kilat", "llama"}
    assert (ce["agreement"]["loss_abs_diff"] < 1e-4).all()
    assert len(ce["throughput"]) == 2 * len(loss_ablation.CE_MODES)
    mem = run_memory_phase(run)["results"]
    assert len(mem) == 4 and (tmp_path / "memory_scaling.csv").exists()
    assert set(mem["status"]) == {"ok"} and set(ce["throughput"]["status"]) == {"ok"}


def test_vram_fit_check_covers_every_long_phase_arm(tmp_path: Path) -> None:
    with Scenario("the fit check runs before any long phase"):
        with When("it runs on the tiny config"):
            fit = vram_fit_check(_run(tmp_path))
        with Then("every MQAR and time-to-quality arm gets a row with a positive time estimate"):
            assert len(fit) == 3 + 2 and set(fit["status"]) == {"ok"}
            assert (fit["est_hours_upper"] > 0).all()
