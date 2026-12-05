"""Result bookkeeping: environment record, append-only CSV, comparison against a reference arm."""
from __future__ import annotations

import csv
import json
import os
import platform
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import torch

from kilat.benchmarking.benchmark_config import VerdictSection


def resolve_commit(ref: str, repo: str) -> str:
    """Exact commit SHA of a branch/tag via the public GitHub API; a 40-char SHA is returned unchanged."""
    if len(ref) == 40:
        return ref
    with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/commits/{ref}", timeout=30) as r:  # noqa: S310 - fixed https host
        return json.load(r)["sha"]


def environment_record(config_name: str) -> Dict[str, Any]:
    """Software/hardware record written into every result row. ``KILAT_COMMIT`` is set by the notebook."""
    import transformers

    return {
        "config_name": config_name,
        "kilat_commit": os.environ.get("KILAT_COMMIT") or "unknown (use benchmark_runner.start_run)",
        "kilat_version": metadata.version("kilat"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "cpu",
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def append_rows_csv(rows: Iterable[Dict[str, Any]], path: Path, env: Dict[str, Any]) -> None:
    """Append rows (plus env columns) so a long run that crashes keeps everything finished so far.

    A row with columns the file lacks (e.g. the first ok run after a failed one) widens the header: the file is
    rewritten atomically (temp file + rename) with the union of columns, earlier rows keep empty cells.
    """
    rows = [{**r, **env} for r in rows]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            header, old_rows = list(reader.fieldnames or []), list(reader)
        if set(fields) - set(header):
            union = header + [k for k in fields if k not in header]
            tmp = path.with_suffix(path.suffix + ".tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=union, restval="")
                writer.writeheader()
                writer.writerows(old_rows + rows)
            os.replace(tmp, path)
            return
        fields = header
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def compare_to_reference(df: Any, metric: str, verdict_cfg: VerdictSection, keys: Sequence[str],
                         higher_is_better: bool) -> Any:
    """Per (keys, arm): mean, std, every seed value, ok/failed counts and a verdict vs the reference arm.

    Verdict: 'insufficient seeds' if n_ok < min_seeds; 'inconclusive' if |diff| <= the larger seed std;
    otherwise which arm is better. Failed runs are counted, never dropped.
    """
    import pandas as pd

    keys, reference = list(keys), verdict_cfg.reference_arm
    ok = df[df["status"] == "ok"]
    grouped = ok.groupby([*keys, "arm"])[metric]
    out = grouped.agg(["mean", "std", "count"]).rename(columns={"count": "n_ok"})
    out["per_seed"] = grouped.apply(lambda v: ", ".join(f"{x:.4f}" for x in v))
    out = out.reset_index()
    failed = df[df["status"] != "ok"].groupby([*keys, "arm"]).size().rename("n_failed").reset_index()
    out = out.merge(failed, on=[*keys, "arm"], how="left").fillna({"n_failed": 0})
    ref = out[out["arm"] == reference][[*keys, "mean", "std"]].rename(columns={"mean": "ref_mean", "std": "ref_std"})
    out = out.merge(ref, on=keys, how="left")
    out["diff_vs_reference"] = out["mean"] - out["ref_mean"]
    noise = pd.concat([out["std"], out["ref_std"]], axis=1).max(axis=1)

    def verdict(arm: str, n_ok: int, diff: float, std: float) -> str:
        if arm == reference:
            return "reference"
        if n_ok < verdict_cfg.min_seeds:
            return "insufficient seeds"
        if abs(diff) <= std:
            return "inconclusive"
        return f"{arm} better" if (diff > 0) == higher_is_better else f"{reference} better"

    out["verdict"] = [verdict(*row) for row in zip(out["arm"], out["n_ok"], out["diff_vs_reference"], noise)]
    return out.drop(columns=["ref_mean", "ref_std"])
