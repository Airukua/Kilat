"""CPU unit & numerical invariance tests for the pure lm-eval Base vs Instruct suite."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd
import pytest
import torch

from kilat.benchmarking.benchmark_runner import (
    EvalRun,
    compare_base_vs_instruct,
    run_base_eval_phase,
    run_instruct_eval_phase,
)
from kilat.benchmarking.eval_suite import (
    build_base_instruct_comparison,
    group_task_specs,
    load_eval_suite_config,
)
from kilat.configs import KilatConfig
from kilat.models.transformer import KilatTransformer

_FEWSHOT = "num_fewshot"
_MC_BS = "mc_batch_size"
_BS = "batch_size"


def _fake_lm_eval_modules(hflm_cls: Any, eval_fn: Any) -> Dict[str, Any]:
    lm_mod = types.ModuleType("lm_eval")
    lm_mod.simple_evaluate = eval_fn  # type: ignore[attr-defined]
    models_mod = types.ModuleType("lm_eval.models")
    hf_mod = types.ModuleType("lm_eval.models.huggingface")
    hf_mod.HFLM = hflm_cls  # type: ignore[attr-defined]
    return {"lm_eval": lm_mod, "lm_eval.models": models_mod, "lm_eval.models.huggingface": hf_mod}


def test_load_eval_suite_config_covers_serious_benchmarks() -> None:
    cfg = load_eval_suite_config(Path("configs/eval/base_instruct.yaml"))
    assert cfg.models.mc_batch_size == "auto"
    assert cfg.models.max_batch_size >= 1
    assert cfg.models.gen_batch_size == 1
    assert cfg.lm_eval.full_limit is None

    base_only = {t["task"] for t in cfg.lm_eval.base_only_tasks}
    shared = {t["task"]: t for t in cfg.lm_eval.shared_tasks}
    inst_only = {t["task"] for t in cfg.lm_eval.instruct_only_tasks}

    assert {"wikitext", "lambada_openai"} <= base_only
    assert {"mmlu", "hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande", "boolq", "gsm8k", "belebele_ind_Latn"} <= set(shared)
    assert shared["mmlu"][_FEWSHOT] == 5
    assert shared["mmlu"]["kind"] == "mc"
    assert shared["gsm8k"]["kind"] == "gen"
    assert {"ifeval", "truthfulqa_mc2"} <= inst_only

    bad = cfg.to_dict()
    bad["lm_eval"]["shared_tasks"][0]["kind"] = "invalid"
    with pytest.raises(ValueError, match="kind"):
        load_eval_suite_config(bad)

    bad_bs = cfg.to_dict()
    bad_bs["models"][_MC_BS] = 0
    with pytest.raises(ValueError, match=_MC_BS):
        load_eval_suite_config(bad_bs)


def test_right_padded_batching_is_mathematically_invariant_on_kilat() -> None:
    """Proves lm_eval's right-padded batch_size='auto' matches batch_size=1 on KilatTransformer."""
    torch.manual_seed(0)
    model = KilatTransformer(
        KilatConfig(vocab_size=64, n_embd=32, n_layer=2, n_head=2, max_position_embeddings=32, ffn_mode="dense")
    )
    model.eval()
    seq_a = torch.tensor([[3, 7, 11, 2, 19, 5, 13]], dtype=torch.long)
    seq_b = torch.tensor([[1, 4, 9, 12, 6, 8, 10, 14, 15, 16, 17, 18]], dtype=torch.long)
    seq_a_padded = torch.cat([seq_a, torch.zeros((1, 5), dtype=torch.long)], dim=1)
    batched = torch.cat([seq_a_padded, seq_b], dim=0)

    with torch.no_grad():
        logits_single = model(seq_a).logits
        logits_batched = model(batched).logits

    assert torch.allclose(logits_batched[0, : seq_a.size(1)], logits_single[0], atol=1e-5)


def test_group_task_specs_separates_mc_and_gen_by_fewshot() -> None:
    groups = group_task_specs([
        {"task": "piqa", _FEWSHOT: 0, "kind": "mc"},
        {"task": "boolq", _FEWSHOT: 0, "kind": "mc"},
        {"task": "mmlu", _FEWSHOT: 5, "kind": "mc"},
        {"task": "gsm8k", _FEWSHOT: 5, "kind": "gen"},
    ])
    assert ("mc", 0, ["piqa", "boolq"]) in groups
    assert ("mc", 5, ["mmlu"]) in groups
    assert ("gen", 5, ["gsm8k"]) in groups


def test_single_hflm_per_stage_and_separated_base_vs_instruct(tmp_path: Path) -> None:
    cfg = load_eval_suite_config({
        "name": "tiny_eval",
        "output": {"directory": str(tmp_path), "github_repo": "Airukua/Kilat"},
        "models": {
            "base_model_id": "fake/base",
            "instruct_model_id": "fake/instruct",
            "trust_remote_code": True,
            _MC_BS: "auto",
            "max_batch_size": 32,
            "gen_batch_size": 1,
        },
        "lm_eval": {
            "base_only_tasks": [{"task": "wikitext", _FEWSHOT: 0, "kind": "mc"}],
            "shared_tasks": [
                {"task": "mmlu", _FEWSHOT: 5, "kind": "mc"},
                {"task": "gsm8k", _FEWSHOT: 5, "kind": "gen"},
            ],
            "instruct_only_tasks": [{"task": "ifeval", _FEWSHOT: 0, "kind": "gen"}],
            "full_limit": None,
        },
    })
    run = EvalRun(cfg, {"commit": "test", "config_name": "tiny_eval"}, tmp_path, torch.device("cpu"))

    hflm_inits: List[Dict[str, Any]] = []
    eval_calls: List[Dict[str, Any]] = []

    class _FakeHFLM:
        def __init__(self, **kwargs: Any) -> None:
            hflm_inits.append(kwargs)
            self._batch_size = kwargs[_BS]
            self.batch_size_per_gpu = kwargs[_BS]
            self.tokenizer = types.SimpleNamespace(chat_template="{% for m in messages %}{% endfor %}")

    def _fake_simple_evaluate(**kwargs: Any) -> Dict[str, Any]:
        eval_calls.append(kwargs)
        is_inst = kwargs["apply_chat_template"]
        res: Dict[str, Dict[str, Any]] = {}
        for t in kwargs["tasks"]:
            if t == "mmlu":
                res["mmlu"] = {"acc,none": 0.42 if is_inst else 0.35, "acc_stderr,none": 0.01}
                res["mmlu_abstract_algebra"] = {"acc,none": 0.30, "acc_stderr,none": 0.05}
            elif t == "wikitext":
                res["wikitext"] = {"word_perplexity,none": 28.4}
            elif t == "gsm8k":
                res["gsm8k"] = {"exact_match,strict-match": 0.18 if is_inst else 0.08}
            elif t == "ifeval":
                res["ifeval"] = {"prompt_level_strict_acc,none": 0.31}
        return {"results": res}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return types.SimpleNamespace(to=lambda d: types.SimpleNamespace(eval=lambda: None))

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return types.SimpleNamespace(chat_template="{% for m in messages %}{% endfor %}")

    with (
        patch.dict(sys.modules, _fake_lm_eval_modules(_FakeHFLM, _fake_simple_evaluate)),
        patch("transformers.AutoModelForCausalLM", _FakeAutoModel),
        patch("transformers.AutoTokenizer", _FakeAutoTok),
    ):
        base_out = run_base_eval_phase(run)
        inst_out = run_instruct_eval_phase(run)

    # Model loaded ONCE per stage (2 total: 1 Base + 1 Instruct), never reloaded per task group.
    assert len(hflm_inits) == 2
    # MC groups use 'auto'; gen groups use 1.
    bs_by_task = {t: c[_BS] for c in eval_calls for t in c["tasks"]}
    assert bs_by_task["mmlu"] == "auto"
    assert bs_by_task["gsm8k"] == 1
    assert bs_by_task["ifeval"] == 1
    # Subtask tagged properly and excluded from top-level comparison.
    assert bool(base_out["scores"].loc[base_out["scores"]["task"] == "mmlu_abstract_algebra", "is_subtask"].iloc[0])

    cmp_df = compare_base_vs_instruct(run, base_out["scores"], inst_out["scores"])
    assert "mmlu_abstract_algebra" not in set(cmp_df["task"])
    assert set(cmp_df["scope"]) == {"base_only", "shared", "instruct_only"}
    mmlu_row = cmp_df[cmp_df["task"] == "mmlu"].iloc[0]
    assert mmlu_row["delta_instruct_minus_base"] == pytest.approx(0.07)
    assert (tmp_path / "base_vs_instruct_comparison.csv").exists()


def test_build_base_instruct_comparison_handles_base_only(tmp_path: Path) -> None:
    b = pd.DataFrame([{"task": "piqa", "metric": "acc,none", "value": 0.60, "is_subtask": False}])
    i = pd.DataFrame([{"task": "ifeval", "metric": "acc,none", "value": 0.25, "is_subtask": False}])
    out = build_base_instruct_comparison(b, i, tmp_path / "cmp.csv")
    assert set(out["scope"]) == {"base_only", "instruct_only"}


def test_single_task_failure_records_error_and_continues(tmp_path: Path) -> None:
    cfg = load_eval_suite_config({
        "name": "fault_eval",
        "output": {"directory": str(tmp_path), "github_repo": "Airukua/Kilat"},
        "models": {
            "base_model_id": "fake/base", "instruct_model_id": "fake/inst", "trust_remote_code": True,
            _MC_BS: "auto", "max_batch_size": 16, "gen_batch_size": 1,
        },
        "lm_eval": {
            "base_only_tasks": [],
            "shared_tasks": [
                {"task": "piqa", _FEWSHOT: 0, "kind": "mc"},
                {"task": "boolq", _FEWSHOT: 0, "kind": "mc"},
            ],
            "instruct_only_tasks": [],
            "full_limit": None,
        },
    })
    run = EvalRun(cfg, {"commit": "test", "config_name": "fault_eval"}, tmp_path, torch.device("cpu"))

    class _FakeHFLM:
        def __init__(self, **kwargs: Any) -> None:
            self._batch_size = kwargs[_BS]
            self.tokenizer = types.SimpleNamespace(chat_template=None)

    def _flaky_eval(**kwargs: Any) -> Dict[str, Any]:
        if kwargs["tasks"] == ["piqa"]:
            raise RuntimeError("Dataset scripts are no longer supported, but found piqa.py")
        return {"results": {"boolq": {"acc,none": 0.61}}}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return types.SimpleNamespace(to=lambda d: types.SimpleNamespace(eval=lambda: None))

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return types.SimpleNamespace(chat_template=None)

    with (
        patch.dict(sys.modules, _fake_lm_eval_modules(_FakeHFLM, _flaky_eval)),
        patch("transformers.AutoModelForCausalLM", _FakeAutoModel),
        patch("transformers.AutoTokenizer", _FakeAutoTok),
    ):
        out = run_base_eval_phase(run)

    df = out["scores"]
    assert set(df["task"]) == {"piqa", "boolq"}
    assert "piqa.py" in str(df.loc[df["task"] == "piqa", "error"].iloc[0])
    assert df.loc[df["task"] == "boolq", "value"].iloc[0] == pytest.approx(0.61)
