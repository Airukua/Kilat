"""CPU unit tests for Base vs SFT/Instruct evaluation suite."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import torch
import torch.nn as nn

from kilat.benchmarking.benchmark_runner import (
    EvalRun,
    compare_base_vs_instruct,
    run_base_eval_phase,
    run_instruct_eval_phase,
)
from kilat.benchmarking.eval_suite import (
    build_base_instruct_comparison,
    compute_sliding_perplexity,
    load_eval_suite_config,
)


class _DummyLM(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(1, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        batch, seq = input_ids.shape
        logits = torch.zeros((batch, seq, self.proj.out_features), dtype=torch.float32)
        return SimpleNamespace(logits=logits)


def test_load_eval_suite_config_validates_yaml() -> None:
    cfg = load_eval_suite_config(Path("configs/eval/base_instruct.yaml"))
    assert cfg.models.batch_size == 1
    assert "/" in cfg.perplexity.dataset_name
    assert "hellaswag" in cfg.lm_eval.shared_tasks
    assert "ifeval" in cfg.lm_eval.instruct_only_tasks

    bad = cfg.to_dict()
    bad["perplexity"]["stride"] = bad["perplexity"]["seq_len"] + 1
    with pytest.raises(ValueError, match="stride"):
        load_eval_suite_config(bad)


def test_compute_sliding_perplexity_uniform_logits() -> None:
    vocab = 16
    model = _DummyLM(vocab)
    ids = torch.arange(10, dtype=torch.long) % vocab
    loss, ppl, n_tokens = compute_sliding_perplexity(model, ids, seq_len=6, stride=4, device=torch.device("cpu"))
    assert n_tokens == 9
    assert loss == pytest.approx(torch.log(torch.tensor(float(vocab))).item(), rel=1e-4)
    assert ppl == pytest.approx(float(vocab), rel=1e-4)


def test_base_and_instruct_phases_stay_separated(tmp_path: Path) -> None:
    cfg = load_eval_suite_config(Path("configs/eval/base_instruct.yaml"))
    run = EvalRun(cfg, {"commit": "test", "config": "eval_base_instruct"}, tmp_path, torch.device("cpu"))

    base_df = pd.DataFrame([
        {"stage": "base", "model_id": "base", "task": "hellaswag", "metric": "acc_norm,none", "value": 0.35},
    ])
    inst_df = pd.DataFrame([
        {"stage": "instruct", "model_id": "inst", "task": "hellaswag", "metric": "acc_norm,none", "value": 0.42},
        {"stage": "instruct", "model_id": "inst", "task": "ifeval", "metric": "prompt_level_strict_acc,none", "value": 0.28},
    ])
    fake_ppl = {"model_id": "base", "dataset": "wikitext", "val_loss": 3.0, "perplexity": 20.09, "tokens_evaluated": 100, "dtype": "float32"}

    with (
        patch("kilat.benchmarking.eval_suite.evaluate_perplexity_on_dataset", return_value=fake_ppl),
        patch("kilat.benchmarking.eval_suite.run_lm_eval_stage", side_effect=[base_df, inst_df]),
        patch("kilat.benchmarking.eval_suite.run_instruction_probes", return_value=pd.DataFrame([{"id": "p1"}])),
    ):
        b_out = run_base_eval_phase(run, quick=True)
        i_out = run_instruct_eval_phase(run, quick=True)

    cmp_df = compare_base_vs_instruct(run, b_out["scores"], i_out["scores"])
    assert set(cmp_df["scope"]) == {"shared", "instruct_only"}
    shared = cmp_df[cmp_df["task"] == "hellaswag"].iloc[0]
    assert shared["delta_instruct_minus_base"] == pytest.approx(0.07)
    ifeval = cmp_df[cmp_df["task"] == "ifeval"].iloc[0]
    assert pd.isna(ifeval["base_score"])
    assert (tmp_path / "base_vs_instruct_comparison.csv").exists()


def test_build_base_instruct_comparison_handles_base_only(tmp_path: Path) -> None:
    b = pd.DataFrame([{"task": "piqa", "metric": "acc,none", "value": 0.60}])
    i = pd.DataFrame([{"task": "ifeval", "metric": "acc,none", "value": 0.25}])
    out = build_base_instruct_comparison(b, i, tmp_path / "cmp.csv")
    assert set(out["scope"]) == {"base_only", "instruct_only"}
