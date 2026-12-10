"""Serious Base vs SFT/Instruct evaluation via EleutherAI lm-evaluation-harness.

Zero custom Kilat quality evaluators and zero self-written prompts.
Base and Instruct are always evaluated and reported separately (never merged).
"""
from __future__ import annotations

import gc
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import yaml

from kilat.benchmarking.benchmark_config import OutputSection, _build, _require
from kilat.benchmarking.results import append_rows_csv

VALID_TASK_KINDS = ("mc", "gen")
_SUBTASK_COL = "is_subtask"


@dataclass
class EvalModelsSection:
    base_model_id: str
    instruct_model_id: str
    trust_remote_code: bool
    mc_batch_size: Union[int, str]
    max_batch_size: int
    gen_batch_size: int


@dataclass
class TaskSpec:
    task: str
    num_fewshot: int
    kind: str


@dataclass
class LmEvalSection:
    base_only_tasks: List[Dict[str, Any]]
    shared_tasks: List[Dict[str, Any]]
    instruct_only_tasks: List[Dict[str, Any]]
    full_limit: Optional[int]


@dataclass
class EvalSuiteConfig:
    name: str
    output: OutputSection
    models: EvalModelsSection
    lm_eval: LmEvalSection

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def fetch_eval_config(name: str, commit: str, repo: str, dest: Union[str, Path]) -> Path:
    """Download ``configs/eval/<name>.yaml`` at an exact commit (for Colab/molab)."""
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/configs/eval/{name}.yaml"
    path = Path(dest) / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310 - fixed https host
        path.write_bytes(r.read())
    return path


def _parse_task_specs(raw_tasks: Sequence[Dict[str, Any]], where: str) -> List[TaskSpec]:
    specs: List[TaskSpec] = []
    for idx, item in enumerate(raw_tasks):
        spec = _build(TaskSpec, item, f"{where}[{idx}]")
        _require(bool(spec.task.strip()), f"{where}[{idx}].task must be non-empty")
        _require(spec.num_fewshot >= 0, f"{where}[{idx}].num_fewshot must be >= 0")
        _require(spec.kind in VALID_TASK_KINDS, f"{where}[{idx}].kind must be in {VALID_TASK_KINDS}")
        specs.append(spec)
    return specs


def load_eval_suite_config(source: Union[str, Path, Dict[str, Any]]) -> EvalSuiteConfig:
    """Load and strictly validate a pure lm-eval Base vs Instruct config."""
    if isinstance(source, dict):
        data = source
    else:
        with open(source, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    cfg = _build(EvalSuiteConfig, data, "eval_config")
    mc_bs = cfg.models.mc_batch_size
    valid_mc_bs = (isinstance(mc_bs, str) and mc_bs.startswith("auto")) or (isinstance(mc_bs, int) and mc_bs >= 1)
    _require(valid_mc_bs, "models.mc_batch_size must be 'auto' (or 'auto:N') or integer >= 1")
    _require(cfg.models.max_batch_size >= 1, "models.max_batch_size must be >= 1")
    _require(cfg.models.gen_batch_size >= 1, "models.gen_batch_size must be >= 1")
    _parse_task_specs(cfg.lm_eval.base_only_tasks, "lm_eval.base_only_tasks")
    shared = _parse_task_specs(cfg.lm_eval.shared_tasks, "lm_eval.shared_tasks")
    _parse_task_specs(cfg.lm_eval.instruct_only_tasks, "lm_eval.instruct_only_tasks")
    _require(len(shared) >= 1, "lm_eval.shared_tasks must be non-empty")
    return cfg


def select_eval_dtype(device: torch.device) -> torch.dtype:
    """Choose BF16 on Ampere+, FP16 on older CUDA (e.g. T4), FP32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _dtype_name(dtype: torch.dtype) -> str:
    return {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32"}.get(dtype, "float32")


def group_task_specs(raw_tasks: Sequence[Dict[str, Any]]) -> List[Tuple[str, int, List[str]]]:
    """Group tasks by (kind, num_fewshot) so each group runs with optimal batching."""
    buckets: Dict[Tuple[str, int], List[str]] = defaultdict(list)
    for item in raw_tasks:
        buckets[(str(item["kind"]), int(item["num_fewshot"]))].append(str(item["task"]))
    return [(kind, shots, tasks) for (kind, shots), tasks in buckets.items()]


def _extract_lm_eval_rows(
    raw: Dict[str, Any],
    stage: str,
    model_id: str,
    requested_tasks: Sequence[str],
    num_fewshot: int,
    batch_size: Union[int, str],
    limit: Optional[int],
    peak_vram_gib: float,
) -> List[Dict[str, Any]]:
    requested = set(requested_tasks)
    combined: Dict[str, Dict[str, Any]] = {}
    for bucket_key in ("results", "groups"):
        for task, metrics in raw.get(bucket_key, {}).items():
            combined.setdefault(task, metrics)

    rows: List[Dict[str, Any]] = []
    for task, metrics in sorted(combined.items()):
        for key, val in sorted(metrics.items()):
            if key == "alias" or key.endswith("_stderr") or "_stderr," in key:
                continue
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                continue
            metric_name, _, filt = key.partition(",")
            stderr_key = f"{metric_name}_stderr,{filt}" if filt else f"{metric_name}_stderr"
            stderr_val = metrics.get(stderr_key)
            rows.append({
                "stage": stage,
                "model_id": model_id,
                "task": task,
                _SUBTASK_COL: task not in requested,
                "num_fewshot": num_fewshot,
                "batch_size": str(batch_size),
                "metric": key,
                "value": float(val),
                "stderr": float(stderr_val) if isinstance(stderr_val, (int, float)) else None,
                "limit": limit,
                "peak_vram_gib": round(peak_vram_gib, 3),
            })
    return rows


def _release_vram(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_lm_eval_stage(
    stage: str,
    model_id: str,
    raw_tasks: Sequence[Dict[str, Any]],
    cfg: EvalSuiteConfig,
    env: Dict[str, Any],
    device: torch.device,
    out_csv: Path,
    limit: Optional[int],
    use_chat_template: bool,
) -> Any:
    """Load model once in HFLM, run all grouped lm_eval tasks, record peak VRAM, and free GPU."""
    import lm_eval
    import pandas as pd
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = select_eval_dtype(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=cfg.models.trust_remote_code)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=cfg.models.trust_remote_code,
        dtype=dtype,
    ).to(device)
    hf_model.eval()

    lm = HFLM(
        pretrained=hf_model,
        tokenizer=tokenizer,
        device=str(device),
        batch_size=cfg.models.mc_batch_size,
        max_batch_size=cfg.models.max_batch_size,
    )
    apply_chat = bool(use_chat_template and getattr(lm.tokenizer, "chat_template", None))

    all_rows: List[Dict[str, Any]] = []
    try:
        for kind, num_fewshot, tasks in group_task_specs(raw_tasks):
            group_bs: Union[int, str] = cfg.models.mc_batch_size if kind == "mc" else cfg.models.gen_batch_size
            lm._batch_size = group_bs
            if hasattr(lm, "batch_size_per_gpu"):
                lm.batch_size_per_gpu = group_bs
            for task_name in tasks:
                try:
                    raw = lm_eval.simple_evaluate(
                        model=lm,
                        tasks=[task_name],
                        num_fewshot=num_fewshot,
                        batch_size=group_bs,
                        max_batch_size=cfg.models.max_batch_size,
                        limit=limit,
                        apply_chat_template=apply_chat,
                    )
                    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                    rows = _extract_lm_eval_rows(
                        raw, stage, model_id, [task_name], num_fewshot, group_bs, limit, peak_gib
                    )
                except Exception as exc:
                    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                    rows = [{
                        "stage": stage, "model_id": model_id, "task": task_name, _SUBTASK_COL: False,
                        "num_fewshot": num_fewshot, "batch_size": str(group_bs), "metric": "error",
                        "value": float("nan"), "stderr": None, "limit": limit,
                        "peak_vram_gib": round(peak_gib, 3), "error": f"{type(exc).__name__}: {exc}",
                    }]
                append_rows_csv(rows, out_csv, env)
                all_rows.extend(rows)
    finally:
        del lm, hf_model
        _release_vram(device)
    return pd.DataFrame(all_rows)


def _row_scope(row: Any, base_col: str) -> str:
    import pandas as pd

    if pd.notna(row[base_col]) and pd.notna(row["instruct_score"]):
        return "shared"
    return "instruct_only" if pd.isna(row[base_col]) else "base_only"


def build_base_instruct_comparison(base_df: Any, instruct_df: Any, out_csv: Path) -> Any:
    """Side-by-side Base vs Instruct table on top-level benchmarks (never merges into one score)."""
    import pandas as pd

    base_top = base_df[~base_df[_SUBTASK_COL]] if _SUBTASK_COL in base_df.columns else base_df
    inst_top = instruct_df[~instruct_df[_SUBTASK_COL]] if _SUBTASK_COL in instruct_df.columns else instruct_df
    base_col = "base_score"
    base_sub = base_top[["task", "metric", "value"]].rename(columns={"value": base_col})
    inst_sub = inst_top[["task", "metric", "value"]].rename(columns={"value": "instruct_score"})
    merged = pd.merge(base_sub, inst_sub, on=["task", "metric"], how="outer")
    merged["delta_instruct_minus_base"] = merged["instruct_score"] - merged[base_col]
    merged["scope"] = merged.apply(lambda r: _row_scope(r, base_col), axis=1)
    merged = merged.sort_values(["scope", "task", "metric"]).reset_index(drop=True)
    merged.to_csv(out_csv, index=False)
    return merged
