"""Reports for the MQAR MLA investigation: learning rate, convergence and MLA latent capacity.

Reads the CSVs written by ``run_mqar_phase`` (``mqar_lr_sweep.csv`` on val, ``mqar_results.csv`` on test) and
writes ``combined_results.csv``, ``learning_rate_analysis.md`` and ``mla_capacity_analysis.md``. The decision rules
are fixed here, before the runs, so the verdict cannot be tuned to the result.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch.nn as nn

from kilat.benchmarking.arms import LATENT_SUFFIX, LLAMA_ARM, build_arm
from kilat.benchmarking.benchmark_config import ArmShape

MLA_ARM = "MMMMMMMM"
NO_LEARNING_RATIO = 0.95   # heuristic: final train loss >= 95 % of the initial loss = the run did not learn
SOLVED_ACC = 0.99          # heuristic: MQAR query accuracy counted as solved
REFERENCE_LEARNED = 0.5    # heuristic: below this the attention reference itself failed -> recipe/training issue
GAP_MARGIN = 0.05          # accuracy gap to llama_mha that counts as a real difference (single sweep seed)


def convergence_status(row: Dict[str, Any], acc_col: str) -> str:
    """failed | diverged | not_learning | learning | solved for one run row."""
    if row.get("status") != "ok":
        return "diverged" if "non-finite" in str(row.get("error", "")) else "failed"
    if row["train_loss_final"] >= NO_LEARNING_RATIO * row["init_loss"]:
        return "not_learning"
    return "solved" if row[acc_col] >= SOLVED_ACC else "learning"


def _attn_dims(model: nn.Module) -> Dict[str, Any]:
    a = model.layers[0].attn if hasattr(model, "layers") else model.model.layers[0].self_attn
    shape = lambda m: "x".join(map(str, m.weight.shape))  # noqa: E731  (out x in, as nn.Linear stores it)
    n_params = sum(p.numel() for p in a.parameters())
    if hasattr(a, "kv_a_proj"):
        latent, rd, dh, h = a.latent_dim, a.rope_head_dim, a.head_dim, a.n_recall_heads
        return {"kv_a_proj": shape(a.kv_a_proj), "kv_b_proj": shape(a.kv_b_proj), "k_rope_proj": shape(a.k_rope_proj),
                "q_rope_proj": shape(a.q_rope_proj), "shared_latent": latent, "heads": h, "per_head_k_sem": dh,
                "per_head_v": dh, "rope_q_per_head": rd, "rope_k_shared_heads": rd,
                "kv_content_rank_bound": min(latent, a.n_embd), "cache_per_token_per_layer": latent + rd,
                "attn_params_per_layer": n_params}
    h, dh = a.config.num_attention_heads, a.head_dim
    return {"kv_a_proj": "-", "kv_b_proj": "-", "k_proj": shape(a.k_proj), "v_proj": shape(a.v_proj),
            "shared_latent": "-", "heads": h, "per_head_k_sem": dh, "per_head_v": dh, "rope_q_per_head": dh,
            "rope_k_shared_heads": "- (per head)", "kv_content_rank_bound": a.k_proj.in_features,
            "cache_per_token_per_layer": a.k_proj.out_features + a.v_proj.out_features, "attn_params_per_layer": n_params}


def kv_dimensions(shape: ArmShape, latent_dims: Sequence[int], vocab_size: int, max_len: int) -> List[Dict[str, Any]]:
    """Exact K/V dimensions read from the built modules (not from the config), one row per arm."""
    base = "M" * shape.n_layer
    arms = [base if d == int(shape.n_embd * shape.latent_ratio) else f"{base}{LATENT_SUFFIX}{d}" for d in latent_dims]
    return [{"arm": arm, **_attn_dims(build_arm(arm, shape, vocab_size, max_len))} for arm in [*arms, LLAMA_ARM]]


def _md_table(df: Any, floatfmt: str = ".4g") -> str:
    cells = [[f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in row] for row in df.itertuples(index=False)]
    head = [str(c) for c in df.columns]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in cells)])


def _best(sweep: Any) -> Any:
    ok = sweep[sweep.status == "ok"].sort_values(["val_acc", "val_loss"], ascending=[False, True])
    return ok.groupby(["arm", "seq_len", "kv_pairs"], as_index=False).first()


def cell_verdict(best: Any, lrs: Sequence[float]) -> str:
    """Fixed decision rule for one (seq_len, kv_pairs) cell from per-arm best-LR val accuracy."""
    acc = dict(zip(best.arm, best.val_acc))
    at_edge = [a for a, lr in zip(best.arm, best.lr) if lr == max(lrs) and a in (LLAMA_ARM, MLA_ARM)]
    full = next((a for a in acc if a.startswith(f"{MLA_ARM}{LATENT_SUFFIX}") and a.endswith("=128")), None)
    if LLAMA_ARM not in acc or MLA_ARM not in acc:
        return "inconclusive: llama_mha or MMMMMMMM has no successful run"
    if at_edge:
        return f"inconclusive: best LR at the grid's upper edge ({max(lrs):g}) for {at_edge}; extend the grid"
    mha, mla = acc[LLAMA_ARM], acc[MLA_ARM]
    if mha < REFERENCE_LEARNED:
        return f"training issue: the attention reference itself reaches only {mha:.3f} under this recipe"
    if mla >= mha - GAP_MARGIN:
        return f"no MLA gap at the best LR (MLA {mla:.3f} vs MHA {mha:.3f}): the low earlier number was an LR effect"
    if full is None:
        return f"inconclusive: MLA {mla:.3f} < MHA {mha:.3f} but no latent=128 arm to separate capacity"
    if acc[full] >= mha - GAP_MARGIN:
        return f"capacity limitation: latent 32 {mla:.3f}, latent 128 {acc[full]:.3f}, MHA {mha:.3f}"
    return (f"MLA gap not explained by latent capacity (latent 128 {acc[full]:.3f} vs MHA {mha:.3f}): check the "
            "remaining non-equivalences (decoupled shared RoPE key, latent RMSNorm, init) and the numerical audit")


def write_reports(sweep_csvs: Dict[str, Path], results_csv: Optional[Path], shape: ArmShape, vocab_size: int,
                  max_len: int, out_dir: Path) -> Dict[str, Any]:
    """Write the three result files; ``sweep_csvs`` maps a source label (e.g. 'ablation') to its sweep CSV."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    sweep = pd.concat([pd.read_csv(p).assign(source=s) for s, p in sweep_csvs.items()], ignore_index=True)
    sweep["convergence"] = [convergence_status(r, "val_acc") for r in sweep.to_dict("records")]
    frames = [sweep]
    test = None
    if results_csv is not None and results_csv.exists():
        test = pd.read_csv(results_csv).assign(source="test")
        test["convergence"] = [convergence_status(r, "test_acc") for r in test.to_dict("records")]
        frames.append(test)
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "combined_results.csv", index=False)

    lr_md, verdicts = ["# Learning-rate analysis (MQAR, val split, sweep seed)\n"], {}
    latents = {int(shape.n_embd * shape.latent_ratio)} | {int(a.split(LATENT_SUFFIX)[1]) for a in sweep.arm.unique()
                                                           if LATENT_SUFFIX in a}
    cap_md = ["# MLA latent capacity analysis\n", "## Exact K/V dimensions (read from the built modules, layer 0)\n",
              _md_table(pd.DataFrame(kv_dimensions(shape, sorted(latents), vocab_size, max_len)).set_index("arm")
                        .T.fillna("-").rename_axis("dimension").reset_index()),
              "\n" + FULL_CAPACITY_NOTE]
    for (src, L, kv), g in sweep.groupby(["source", "seq_len", "kv_pairs"]):
        lrs = sorted(g.lr.unique())
        pivot = g.pivot_table(index="arm", columns="lr", values="val_acc", aggfunc="max").reset_index()
        pivot.columns = ["arm", *(f"lr={c:g}" for c in pivot.columns[1:])]
        shared = g[g.status == "ok"].groupby("lr").val_acc.mean()
        best = _best(g)
        lr_md += [f"## {src}: L={L}, KV={kv}\n", "### Accuracy by architecture and LR\n", _md_table(pivot),
                  f"\nShared LR (highest mean accuracy over arms): **{shared.idxmax():g}**\n" if len(shared) else "",
                  "### Per-arm best LR\n", _md_table(best[["arm", "lr", "val_acc", "val_loss"]]),
                  "\n### Loss and convergence per run\n",
                  _md_table(g[["arm", "lr", "init_loss", "train_loss_final", "val_loss", "grad_norm_max",
                               "convergence"]].sort_values(["arm", "lr"])), ""]
        verdicts[f"{src} L={L} KV={kv}"] = verdict = cell_verdict(best, lrs)
        cap_md += [f"\n## {src}: L={L}, KV={kv}\n", _md_table(best[best.arm.str.startswith(MLA_ARM) |
                                                                   (best.arm == LLAMA_ARM)][["arm", "lr", "val_acc"]]),
                   f"\n**Verdict:** {verdict}\n"]
    if test is not None and "test_acc" in test:
        ok = test[test.status == "ok"]
        summary = ok.groupby(["arm", "seq_len", "kv_pairs"]).test_acc.agg(["mean", "std", "count"]).reset_index()
        cap_md += ["\n## Test split, seeds at each arm's best LR (mean, std, n)\n", _md_table(summary)]
    rules = (f"\n## Fixed rules\nnot_learning: final train loss >= {NO_LEARNING_RATIO} x initial loss; solved: acc >= "
             f"{SOLVED_ACC}; MHA reference learned: acc >= {REFERENCE_LEARNED}; real gap: > {GAP_MARGIN} accuracy "
             "(single sweep seed). Heuristic thresholds, not published values.\n")
    (out_dir / "learning_rate_analysis.md").write_text("\n".join(lr_md) + rules)
    (out_dir / "mla_capacity_analysis.md").write_text("\n".join(cap_md) + rules)
    return verdicts


FULL_CAPACITY_NOTE = """### Is latent 128 (latent_ratio 1.0) the full-capacity control?
For the **content** K/V path, yes: K_sem and V of all heads are `kv_b_proj(RMSNorm(kv_a_proj(x)))`, a map of rank
<= latent. At latent 128 = n_embd the bound equals MHA's (`k_proj`/`v_proj` read the same 128-dim x). It is **not** an
MHA-equivalent control; these differences remain at every latent size:
- positional key: one 16-dim RoPE key shared by all heads (`k_rope_proj`), K_sem carries no position; MHA rotates all
  32 dims of every head's own key;
- RMSNorm on the latent before `kv_b_proj` (DeepSeek-V2), absent in MHA;
- initialisation: Kilat arms use `width_scaled`, `llama_mha` uses the Hugging Face default (normal, std 0.02);
- parameter count grows with the latent (see `attn_params_per_layer`), so latent 128 also has more parameters.
"""
