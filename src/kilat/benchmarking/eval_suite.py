"""Base vs SFT/Instruct evaluation suite (never mixes Base and Instruct into one score)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import yaml

from kilat.benchmarking.benchmark_config import OutputSection, _build, _require
from kilat.benchmarking.results import append_rows_csv


@dataclass
class EvalModelsSection:
    base_model_id: str
    instruct_model_id: str
    trust_remote_code: bool
    batch_size: int


@dataclass
class PerplexitySection:
    eval_base: bool
    eval_instruct: bool
    dataset_name: str
    dataset_config: str
    split: str
    seq_len: int
    stride: int
    max_tokens: int


@dataclass
class LmEvalSection:
    shared_tasks: List[str]
    instruct_only_tasks: List[str]
    num_fewshot: int
    quick_limit: Optional[int]
    full_limit: Optional[int]


@dataclass
class InstructionProbesSection:
    max_new_tokens: int
    temperature: float
    do_sample: bool
    prompts: List[Dict[str, str]]


@dataclass
class EvalSuiteConfig:
    name: str
    output: OutputSection
    models: EvalModelsSection
    perplexity: PerplexitySection
    lm_eval: LmEvalSection
    instruction_probes: InstructionProbesSection

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def fetch_eval_config(name: str, commit: str, repo: str, dest: Union[str, Path]) -> Path:
    """Download ``configs/eval/<name>.yaml`` at an exact commit (for Colab/molab)."""
    import urllib.request

    url = f"https://raw.githubusercontent.com/{repo}/{commit}/configs/eval/{name}.yaml"
    path = Path(dest) / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310 - fixed https host
        path.write_bytes(r.read())
    return path


def load_eval_suite_config(source: Union[str, Path, Dict[str, Any]]) -> EvalSuiteConfig:
    """Load and validate an eval suite config from a YAML path or mapping."""
    if isinstance(source, dict):
        data = source
    else:
        with open(source, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    cfg = _build(EvalSuiteConfig, data, "eval_config")
    _require(cfg.models.batch_size >= 1, "models.batch_size must be >= 1")
    _require(0 < cfg.perplexity.stride <= cfg.perplexity.seq_len, "perplexity.stride must be in (0, seq_len]")
    _require(cfg.perplexity.max_tokens >= cfg.perplexity.seq_len, "perplexity.max_tokens must be >= seq_len")
    _require(cfg.lm_eval.num_fewshot >= 0, "lm_eval.num_fewshot must be >= 0")
    _require(len(cfg.lm_eval.shared_tasks) >= 1, "lm_eval.shared_tasks must be non-empty")
    _require(cfg.instruction_probes.max_new_tokens > 0, "instruction_probes.max_new_tokens must be > 0")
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


def compute_sliding_perplexity(
    model: Any,
    input_ids: torch.Tensor,
    seq_len: int,
    stride: int,
    device: torch.device,
) -> Tuple[float, float, int]:
    """Sliding-window NLL and perplexity over a 1D token tensor [N]."""
    if input_ids.ndim != 1:
        raise ValueError(f"Expected 1D token tensor, got shape {tuple(input_ids.shape)}")
    total_len = int(input_ids.size(0))
    if total_len < 2:
        raise ValueError("Need at least 2 tokens to compute perplexity")

    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0
    model.eval()
    with torch.no_grad():
        for begin in range(0, total_len, stride):
            end = min(begin + seq_len, total_len)
            trg_len = end - prev_end
            chunk = input_ids[begin:end].unsqueeze(0).to(device)
            outputs = model(chunk)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            # Causal shift: logits[t] predicts chunk[t + 1]; only score the last trg_len tokens.
            shift_logits = logits[:, :-1, :].float()
            shift_labels = chunk[:, 1:]
            score_tokens = min(trg_len, int(shift_labels.size(1)))
            if score_tokens > 0:
                loss = F.cross_entropy(
                    shift_logits[:, -score_tokens:, :].reshape(-1, shift_logits.size(-1)),
                    shift_labels[:, -score_tokens:].reshape(-1),
                    reduction="sum",
                )
                nll_sum += float(loss.item())
                n_tokens += score_tokens
            prev_end = end
            if end == total_len:
                break
    val_loss = nll_sum / max(n_tokens, 1)
    return val_loss, math.exp(min(val_loss, 20.0)), n_tokens


def load_hf_causal_lm(model_id: str, trust_remote_code: bool, device: torch.device) -> Tuple[Any, Any, torch.dtype]:
    """Load an HF AutoModelForCausalLM and AutoTokenizer cleanly."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = select_eval_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    return model, tokenizer, dtype


def evaluate_perplexity_on_dataset(
    model_id: str,
    cfg: EvalSuiteConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Load dataset text, tokenize up to max_tokens, and compute sliding-window PPL."""
    from datasets import load_dataset

    model, tokenizer, dtype = load_hf_causal_lm(model_id, cfg.models.trust_remote_code, device)
    ds = load_dataset(cfg.perplexity.dataset_name, cfg.perplexity.dataset_config, split=cfg.perplexity.split)
    text = "\n\n".join(row["text"] for row in ds if row.get("text", "").strip())
    enc = tokenizer(text, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0][: cfg.perplexity.max_tokens]
    val_loss, ppl, n_tokens = compute_sliding_perplexity(
        model, ids, cfg.perplexity.seq_len, cfg.perplexity.stride, device
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "dataset": f"{cfg.perplexity.dataset_name}/{cfg.perplexity.dataset_config}:{cfg.perplexity.split}",
        "val_loss": round(val_loss, 4),
        "perplexity": round(ppl, 4),
        "tokens_evaluated": n_tokens,
        "dtype": _dtype_name(dtype),
    }


def _extract_lm_eval_rows(
    results: Dict[str, Any],
    stage: str,
    model_id: str,
    limit: Optional[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for task, metrics in sorted(results.get("results", {}).items()):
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
                "metric": key,
                "value": float(val),
                "stderr": float(stderr_val) if isinstance(stderr_val, (int, float)) else None,
                "limit": limit,
            })
    return rows


def run_lm_eval_stage(
    stage: str,
    model_id: str,
    tasks: Sequence[str],
    cfg: EvalSuiteConfig,
    env: Dict[str, Any],
    device: torch.device,
    out_csv: Path,
    limit: Optional[int],
    use_chat_template: bool,
) -> Any:
    """Run EleutherAI lm_eval on a single model stage (never mixed) and write CSV."""
    import lm_eval
    import pandas as pd
    from transformers import AutoTokenizer

    dtype = select_eval_dtype(device)
    apply_chat = False
    if use_chat_template:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=cfg.models.trust_remote_code)
        apply_chat = bool(getattr(tok, "chat_template", None))

    model_args = (
        f"pretrained={model_id},trust_remote_code={cfg.models.trust_remote_code},"
        f"dtype={_dtype_name(dtype)}"
    )
    raw = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=list(tasks),
        num_fewshot=cfg.lm_eval.num_fewshot,
        batch_size=cfg.models.batch_size,
        device=str(device),
        limit=limit,
        apply_chat_template=apply_chat,
    )
    rows = _extract_lm_eval_rows(raw, stage, model_id, limit)
    append_rows_csv(rows, out_csv, env)
    return pd.DataFrame(rows)


def run_instruction_probes(
    model_id: str,
    cfg: EvalSuiteConfig,
    env: Dict[str, Any],
    device: torch.device,
    out_csv: Path,
) -> Any:
    """Generate responses on qualitative instruction-following & Indonesian probes."""
    import pandas as pd

    model, tokenizer, _ = load_hf_causal_lm(model_id, cfg.models.trust_remote_code, device)
    has_chat = bool(getattr(tokenizer, "chat_template", None))
    rows: List[Dict[str, Any]] = []
    for item in cfg.instruction_probes.prompts:
        prompt_text = item["prompt"]
        if has_chat:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted = prompt_text
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = int(inputs["input_ids"].size(1))
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=cfg.instruction_probes.max_new_tokens,
                do_sample=cfg.instruction_probes.do_sample,
                temperature=cfg.instruction_probes.temperature if cfg.instruction_probes.do_sample else None,
                use_cache=True,
            )
        response = tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True).strip()
        rows.append({
            "model_id": model_id,
            "id": item["id"],
            "category": item["category"],
            "prompt": prompt_text,
            "response": response,
        })
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    append_rows_csv(rows, out_csv, env)
    return pd.DataFrame(rows)


def _row_scope(row: Any, base_col: str) -> str:
    import pandas as pd

    if pd.notna(row[base_col]) and pd.notna(row["instruct_score"]):
        return "shared"
    return "instruct_only" if pd.isna(row[base_col]) else "base_only"


def build_base_instruct_comparison(base_df: Any, instruct_df: Any, out_csv: Path) -> Any:
    """Side-by-side Base vs Instruct table with Delta (never averages Base + Instruct)."""
    import pandas as pd

    base_col = "base_score"
    base_sub = base_df[["task", "metric", "value"]].rename(columns={"value": base_col})
    inst_sub = instruct_df[["task", "metric", "value"]].rename(columns={"value": "instruct_score"})
    merged = pd.merge(base_sub, inst_sub, on=["task", "metric"], how="outer")
    merged["delta_instruct_minus_base"] = merged["instruct_score"] - merged[base_col]
    merged["scope"] = merged.apply(lambda r: _row_scope(r, base_col), axis=1)
    merged = merged.sort_values(["scope", "task", "metric"]).reset_index(drop=True)
    merged.to_csv(out_csv, index=False)
    return merged
