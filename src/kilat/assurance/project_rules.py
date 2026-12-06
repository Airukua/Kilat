"""Kilat project rules enforced by ``make check`` (ratchets: existing debt may shrink, never grow).

- KLT-LOC: a Python file over ``MAX_FILE_LINES`` lines fails, unless it is listed in ``KNOWN_LONG_FILES``
  and has not grown past its recorded size.
- KLT-HARDCODE: numeric literals as function/dataclass defaults in ``benchmarking`` code fail. Experiment
  numbers belong in ``configs/benchmark/*.yaml`` (training-configuration skill). Existing modules are capped
  at their recorded count in ``KNOWN_HARDCODED_DEFAULTS``.

When you shrink a listed file, lower (or delete) its entry in the same change.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List

MAX_FILE_LINES = 400

KNOWN_LONG_FILES: Dict[str, int] = {
    "src/kilat/assurance/chaos/hf_scenarios.py": 438,
    "src/kilat/assurance/chaos/scenarios.py": 443,
    "src/kilat/cli.py": 782,
    "src/kilat/configs/main_config.py": 855,
    "src/kilat/configs/model_config.py": 579,
    "src/kilat/configs/tokenizer_config.py": 726,
    "src/kilat/configs/training_config.py": 473,
    "src/kilat/data/dataloader.py": 508,
    "src/kilat/data/dataset.py": 1210,
    "src/kilat/data/preprocess.py": 620,
    "src/kilat/data/tokenizer.py": 677,
    "src/kilat/engine/callbacks.py": 550,
    "src/kilat/engine/checkpoint.py": 1049,
    "src/kilat/engine/integrations.py": 1089,
    "src/kilat/engine/scheduler.py": 931,
    "src/kilat/engine/trainer.py": 1395,
    "src/kilat/inference/beam_search.py": 599,
    "src/kilat/inference/export_hf.py": 814,
    "src/kilat/inference/generation_mixin.py": 687,
    "src/kilat/inference/generator.py": 470,
    "src/kilat/inference/logit_processor.py": 869,
    "src/kilat/inference/sampler.py": 1032,
    "src/kilat/inference/stopping_criteria.py": 900,
    "src/kilat/inference/templates/modeling_kilat_hub.py": 1491,
    "src/kilat/models/attention.py": 592,
    "src/kilat/models/base.py": 1165,
    "src/kilat/models/ffn.py": 677,
    "src/kilat/models/kernels/chunked_ce.py": 550,
    "src/kilat/models/kernels/flash_decay.py": 1121,
    "src/kilat/models/kernels/flash_mla.py": 799,
    "src/kilat/models/rope.py": 493,
    "src/kilat/models/transformer.py": 892,
    "src/kilat/utils/validators.py": 451,
    "tests/unit/configs/test_configs.py": 492,
    "tests/unit/engine/test_trainer_utils.py": 459,
    "tests/unit/models/test_opt_kernels_and_compat.py": 546,
}

KNOWN_HARDCODED_DEFAULTS: Dict[str, int] = {
    "src/kilat/benchmarking/pillars/p1_correctness.py": 10,
    "src/kilat/benchmarking/pillars/p2_capability.py": 6,
    "src/kilat/benchmarking/pillars/p3_scaling.py": 14,
    "src/kilat/benchmarking/pillars/p4_efficiency.py": 5,
    "src/kilat/benchmarking/pillars/p5_diagnostics.py": 8,
    "src/kilat/benchmarking/registry.py": 30,
    "src/kilat/benchmarking/reporter.py": 1,
    "src/kilat/benchmarking/tasks/induction_heads.py": 5,
    "src/kilat/benchmarking/tasks/mqar.py": 6,
    "src/kilat/benchmarking/tasks/selective_copying.py": 4,
}

def _repo_relative(filename: str) -> str:
    path = Path(filename)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            pass
    return path.as_posix()


def _numeric_defaults(tree: ast.AST) -> List[int]:
    """Line numbers of int/float literals used as argument or dataclass-field defaults."""
    lines = []
    for node in ast.walk(tree):
        values: List[ast.expr] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            values = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
        elif isinstance(node, ast.ClassDef):
            values = [s.value for s in node.body if isinstance(s, ast.AnnAssign) and s.value is not None]
        for value in values:
            inner = value.operand if isinstance(value, ast.UnaryOp) else value
            if isinstance(inner, ast.Constant) and type(inner.value) in (int, float):
                lines.append(value.lineno)
    return sorted(lines)


def audit_project_rules(code: str, tree: ast.AST, filename: str) -> List[tuple]:
    """(rule, lineno, detail) for every KLT rule violated by this file."""
    rel = _repo_relative(filename)
    out = []
    n_lines = len(code.splitlines())
    ceiling = KNOWN_LONG_FILES.get(rel, MAX_FILE_LINES)
    if n_lines > ceiling:
        what = "grew past its recorded size" if rel in KNOWN_LONG_FILES else "is too long"
        out.append(("KLT-LOC", 1, f"{n_lines} lines > {ceiling}: file {what}; split it by responsibility"))
    if "benchmarking" in Path(rel).parts and not rel.startswith("tests/"):
        lines = _numeric_defaults(tree)
        allowed = KNOWN_HARDCODED_DEFAULTS.get(rel, 0)
        if len(lines) > allowed:
            out.append(("KLT-HARDCODE", lines[allowed], f"{len(lines)} numeric literal defaults > {allowed} allowed; "
                        "move experiment numbers to configs/benchmark/*.yaml"))
    return out
