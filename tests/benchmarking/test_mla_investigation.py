"""BDD tests for the MLA investigation reports: convergence labels, fixed verdict rules, report files (CPU)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

from kilat.benchmarking import mla_investigation as mi
from kilat.benchmarking.benchmark_config import load_benchmark_config
from tests.shared.benchmark_fixtures import tiny_config_dict
from tests.shared.bdd import And, Given, Scenario, Then, When

LRS = [1e-4, 1e-3, 3e-3]


def _best(acc: Dict[str, float], best_lr: float = 1e-3) -> pd.DataFrame:
    return pd.DataFrame({"arm": list(acc), "val_acc": list(acc.values()), "lr": [best_lr] * len(acc)})


def _ok(train_loss_final: float, val_acc: float) -> dict:
    return {"status": "ok", "init_loss": 9.0, "train_loss_final": train_loss_final, "val_acc": val_acc}


@pytest.mark.parametrize("row,label", [
    ({"status": "failed", "error": "FloatingPointError: non-finite loss at step 3"}, "diverged"),
    ({"status": "failed", "error": "RuntimeError: x"}, "failed"),
    (_ok(8.9, 0.0), "not_learning"),
    (_ok(1.0, 0.5), "learning"),
    (_ok(0.01, 0.995), "solved"),
])
def test_convergence_status(row: dict, label: str) -> None:
    assert mi.convergence_status(row, "val_acc") == label


@pytest.mark.parametrize("acc,lr,expected", [
    ({"llama_mha": 0.99, "MMMMMMMM": 0.98}, 1e-3, "no MLA gap"),
    ({"llama_mha": 0.20, "MMMMMMMM": 0.01}, 1e-3, "training issue"),
    ({"llama_mha": 0.99, "MMMMMMMM": 0.10, "MMMMMMMM@latent=128": 0.97}, 1e-3, "capacity limitation"),
    ({"llama_mha": 0.99, "MMMMMMMM": 0.10, "MMMMMMMM@latent=128": 0.30}, 1e-3, "not explained by latent capacity"),
    ({"llama_mha": 0.99, "MMMMMMMM": 0.10}, 1e-3, "inconclusive: MLA"),
    ({"llama_mha": 0.99, "MMMMMMMM": 0.10}, 3e-3, "upper edge"),
    ({"llama_mha": 0.99}, 1e-3, "no successful run"),
])
def test_cell_verdict_rules(acc: Dict[str, float], lr: float, expected: str) -> None:
    with Scenario(f"per-arm best accuracies {acc} at LR {lr:g} give the pre-registered verdict"):
        with Then(f"the verdict says '{expected}'"):
            assert expected in mi.cell_verdict(_best(acc, lr), LRS)


def test_write_reports_produces_the_three_files(tmp_path: Path) -> None:
    shape = load_benchmark_config(tiny_config_dict()).mqar.shape  # type: ignore[union-attr]
    with Given("a sweep CSV with an MHA reference, a failing MLA arm and a full-latent MLA arm, plus test rows"):
        rows: List[dict] = []
        for arm, acc in (("llama_mha", 0.99), ("MMMMMMMM", 0.05), ("MMMMMMMM@latent=128", 0.98)):
            for lr in LRS:
                rows.append({"arm": arm, "seq_len": 256, "kv_pairs": 64, "lr": lr,
                             "val_loss": 1.0, **_ok(1.0, 0.0), "val_acc": acc if lr < 3e-3 else 0.0,
                             "grad_norm_max": 2.0, "error": ""})
        rows.append({**rows[0], "lr": 1e-2, "status": "failed", "error": "FloatingPointError: non-finite loss"})
        pd.DataFrame(rows).to_csv(tmp_path / "sweep.csv", index=False)
        pd.DataFrame([{"arm": "MMMMMMMM", "seq_len": 256, "kv_pairs": 64, "seed": s, "test_acc": 0.05, **_ok(1.0, 0.05),
                       "error": ""} for s in range(3)]).to_csv(
            tmp_path / "test.csv", index=False)
        with When("the reports are written"):
            verdicts = mi.write_reports({"run": tmp_path / "sweep.csv"}, tmp_path / "test.csv", shape, 64, 32, tmp_path)
            with Then("the verdict is capacity limitation and all three files exist"):
                assert "capacity limitation" in verdicts["run L=256 KV=64"]
                for name in ("combined_results.csv", "learning_rate_analysis.md", "mla_capacity_analysis.md"):
                    assert (tmp_path / name).exists()
            with And("the combined CSV keeps val and test rows with a convergence label, diverged runs included"):
                combined = pd.read_csv(tmp_path / "combined_results.csv")
                assert set(combined.source) == {"run", "test"} and "diverged" in set(combined.convergence)
            with And("the capacity report contains the measured K/V dimensions and the seed summary"):
                text = (tmp_path / "mla_capacity_analysis.md").read_text()
                assert "kv_b_proj" in text and "kv_content_rank_bound" in text and "mean, std, n" in text
