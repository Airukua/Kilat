# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "transformers>=4.45.0",
#     "numpy>=1.24.0",
#     "pandas>=2.0",
#     "matplotlib>=3.7",
# ]
# ///
"""Macro-Synergy topology ablation on molab (Phase D of MACRO_SYNERGY_PROTOCOL.md).

Separates three explanations for any Macro-Synergy advantage:
  H1 presence  — is having both Decay and MLA what matters?
  H2 ratio     — is it the Decay:MLA proportion?
  H3 placement — is it the alternating layer order?
plus micro (within-layer, ``U``) vs macro (between-layer) mixing, and free-form topologies
for searching better arrangements. No architecture code changes: every topology is a
per-layer ``recall_ratios`` list (D=0.0, M=1.0, U=0.5) through ``recall_pattern="custom"``.
"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # 🔬 Kilat Macro-Synergy Topology Ablation (molab)

        Each layer is one letter: **D** = all Global-Decay heads, **M** = all Latent-MLA heads,
        **U** = 50/50 within the layer ("micro" synergy). Macro-Synergy at 8 layers = `DMDMDMDM`.

        | Hypothesis | Compare | If true |
        |---|---|---|
        | **H1 presence** | `DDDDDDDD`, `MMMMMMMM` vs any mixed | every mixed topology beats both pure ones |
        | **H2 ratio** | 0 / 25 / 50 / 75 / 100 % M layers, evenly spread | accuracy changes with the ratio |
        | **H3 placement** | same 50 % ratio, different order | `DMDMDMDM` beats other 50 % orders beyond seed noise |
        | **Micro vs macro** | `UUUUUUUU` vs `DMDMDMDM` (same 50 % head budget) | one wins beyond seed noise |

        Same data, LR-sweep rule, seeds, steps, width, FFN, init and optimizer grouping for every topology.
        Llama MHA is kept as the attention reference. Proceed to conclusions only when every cell has 3 `ok` seeds.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import json
    import os
    import sys
    import urllib.request
    from pathlib import Path

    KILAT_REF = "main"  # branch, tag or 40-char commit; resolved to an exact SHA below
    if len(KILAT_REF) == 40:
        _sha = KILAT_REF
    else:
        with urllib.request.urlopen(f"https://api.github.com/repos/Airukua/Kilat/commits/{KILAT_REF}", timeout=30) as _r:  # noqa: S310
            _sha = json.load(_r)["sha"]
    os.environ["KILAT_COMMIT"] = _sha
    _here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for _f in ("macro_synergy_bench.py",):
        if not (_here / _f).exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/Airukua/Kilat/{_sha}/benchmarking/{_f}", _here / _f)
    sys.path.insert(0, str(_here))

    import pandas as pd

    import macro_synergy_bench as msb

    OUT = Path("results/macro_synergy_ablation")
    OUT.mkdir(parents=True, exist_ok=True)
    env = msb.env_record()
    mo.md("**Environment:**\n\n" + "\n".join(f"- `{k}`: `{v}`" for k, v in env.items()))
    return OUT, env, msb, pd


@app.cell
def _(mo):
    groups_ui = mo.ui.multiselect(
        options=["H1 presence", "H2 ratio", "H3 placement", "Micro vs macro"],
        value=["H1 presence", "H2 ratio", "H3 placement", "Micro vs macro"],
        label="hypothesis groups",
    )
    custom_ui = mo.ui.text_area(value="", label="extra topologies to test (one per line, 8 letters of D/M/U)")
    layers_ui = mo.ui.number(start=4, stop=24, step=2, value=8, label="n_layer (preset groups assume 8)")
    width_ui = mo.ui.number(start=64, stop=1024, step=64, value=128, label="n_embd")
    heads_ui = mo.ui.number(start=2, stop=16, step=2, value=4, label="n_head")
    steps_ui = mo.ui.number(start=100, stop=50_000, step=100, value=3_000, label="training steps")
    batch_ui = mo.ui.number(start=8, stop=1024, step=8, value=64, label="batch size")
    n_train_ui = mo.ui.number(start=10_000, stop=1_000_000, step=10_000, value=200_000, label="train examples / config")
    lrs_ui = mo.ui.text(value="3e-4, 1e-3, 3e-3", label="LR sweep values")
    seeds_ui = mo.ui.text(value="0, 1, 2", label="final seeds")
    mo.vstack([groups_ui, custom_ui, mo.hstack([layers_ui, width_ui, heads_ui]),
               mo.hstack([steps_ui, batch_ui, n_train_ui]), mo.hstack([lrs_ui, seeds_ui])])
    return batch_ui, custom_ui, groups_ui, heads_ui, layers_ui, lrs_ui, n_train_ui, seeds_ui, steps_ui, width_ui


@app.cell
def _(batch_ui, custom_ui, groups_ui, heads_ui, layers_ui, lrs_ui, mo, msb, n_train_ui, pd, seeds_ui, steps_ui, width_ui):
    PRESETS = {
        "H1 presence": ["DDDDDDDD", "MMMMMMMM", "DMDMDMDM"],
        "H2 ratio": ["DDDDDDDD", "DDDMDDDM", "DMDMDMDM", "DMMMDMMM", "MMMMMMMM"],
        "H3 placement": ["DMDMDMDM", "MDMDMDMD", "DDDDMMMM", "MMMMDDDD", "DDMMDDMM", "MMDDMMDD", "DMMDDMMD"],
        "Micro vs macro": ["UUUUUUUU", "DMDMDMDM"],
    }
    _n = int(layers_ui.value)
    _topos = [t for g in groups_ui.value for t in PRESETS[g] if len(t) == _n]
    _topos += [line.strip().upper() for line in custom_ui.value.splitlines() if line.strip()]
    TOPOLOGIES = list(dict.fromkeys(_topos)) + ["llama_mha"]  # de-duplicated, attention reference last
    SPEC = msb.ModelSpec(n_embd=int(width_ui.value), n_layer=_n, n_head=int(heads_ui.value))
    for _t in TOPOLOGIES:
        msb.topology_of(_t, _n)  # raises on a malformed topology before any compute is spent
    TRAIN_KW = {"steps": int(steps_ui.value), "batch_size": int(batch_ui.value), "spec": SPEC}
    LRS = [float(v) for v in lrs_ui.value.split(",")]
    SEEDS = [int(v) for v in seeds_ui.value.split(",")]
    N_TRAIN = int(n_train_ui.value)
    _counts = []
    for _t in TOPOLOGIES:
        _m = msb.build_model(_t, 256, 256, SPEC)
        _counts.append({"topology": _t, "M_layer_fraction": None if _t == "llama_mha" else
                        sum(msb.LAYER_RATIO[c] for c in _t) / _n, **msb.param_counts(_m)})
        del _m
    mo.vstack([mo.md(f"### {len(TOPOLOGIES)} arms × 4 MQAR configs × ({len(LRS)} sweep LRs + {len(SEEDS)} seeds)"
                     f" = **{len(TOPOLOGIES) * 4 * (len(LRS) + len(SEEDS))} runs**. Parameter counts differ by mechanism — reported, not forced equal:"),
               pd.DataFrame(_counts)])
    return LRS, N_TRAIN, SEEDS, TOPOLOGIES, TRAIN_KW


@app.cell
def _(N_TRAIN, mo, msb, pd):
    CONFIGS = [(128, 8), (256, 8), (128, 16), (256, 16)]
    splits = [msb.make_mqar_splits(L, kv, n_train=N_TRAIN) for L, kv in CONFIGS]
    mo.vstack([mo.md("### Data validation passed ✅ (alignment, oracle 100 %, zero train/test overlap)"),
               pd.DataFrame([msb.mqar_difficulty(s) for s in splits])])
    return (splits,)


@app.cell
def _(mo):
    sweep_btn = mo.ui.run_button(label="▶ 1. LR sweep per topology (val split)")
    sweep_btn
    return (sweep_btn,)


@app.cell
def _(LRS, OUT, TOPOLOGIES, TRAIN_KW, mo, msb, pd, splits, sweep_btn):
    mo.stop(not sweep_btn.value, mo.md("Press **1** to run the LR sweep."))
    best_lr = msb.lr_sweep(TOPOLOGIES, splits, LRS, seed=0, out_csv=OUT / "ablation_lr_sweep.csv", **TRAIN_KW)
    pd.DataFrame([{"topology": a, "seq_len": L, "kv_pairs": kv, "best_lr": lr} for (a, L, kv), lr in best_lr.items()])
    return (best_lr,)


@app.cell
def _(mo):
    grid_btn = mo.ui.run_button(label="▶ 2. Final ablation grid (test split, all seeds)")
    grid_btn
    return (grid_btn,)


@app.cell
def _(OUT, SEEDS, TOPOLOGIES, TRAIN_KW, best_lr, grid_btn, mo, msb, pd, splits):
    mo.stop(not grid_btn.value, mo.md("Press **2** after the sweep."))
    msb.run_grid(TOPOLOGIES, splits, SEEDS, best_lr, OUT / "ablation_results.csv", **TRAIN_KW)
    df_abl = pd.read_csv(OUT / "ablation_results.csv")
    df_abl
    return (df_abl,)


@app.cell
def _(OUT, df_abl, mo, msb, pd):
    _ref = "DMDMDMDM" if "DMDMDMDM" in set(df_abl["arch"]) else df_abl["arch"].iloc[0]
    _summary = msb.summarize(df_abl, reference=_ref)
    _summary.to_csv(OUT / "ablation_summary.csv", index=False)
    _ok = df_abl[df_abl["status"] == "ok"]
    _overall = (_ok.groupby(["arch", "seed"])["test_acc"].mean().groupby("arch").agg(["mean", "std", "count"])
                .rename(columns={"count": "n_seeds"}).sort_values("mean", ascending=False))
    _bins = [c for c in _ok.columns if c.startswith("acc_dist_")]
    _plots = msb.plot_mqar(df_abl, OUT / "plots") + msb.plot_efficiency(df_abl, OUT / "plots")
    mo.vstack([
        mo.md(f"### Ranking (mean over the 4 configs per seed, then mean ± std over seeds). Reference: `{_ref}`"),
        _overall,
        mo.md("### Per config vs reference (`inconclusive` = |Δ| ≤ larger seed std)"),
        _summary,
        mo.md("### Accuracy by key→query distance (does placement help long-range recall?)"),
        _ok.groupby("arch")[_bins].mean(),
        *[mo.image(src=str(p)) for p in _plots],
    ])
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Reading the result
        - **H1** is supported only if every mixed topology beats *both* `DDDDDDDD` and `MMMMMMMM` beyond seed noise.
        - **H2**: look at the 0→100 % M series; a monotone curve means the proportion, not the pattern, drives it.
        - **H3**: within the 50 % group, `DMDMDMDM` must beat the other orders beyond seed noise to claim placement matters.
          If `DMMDDMMD` or `MDMDMDMD` tie with it, alternation per se is not the cause.
        - **Micro vs macro**: `UUUUUUUU` and `DMDMDMDM` use the same head budget; compare cost too (throughput, state bytes).
        - A topology that wins only on one config or one seed is **preliminary**, not a finding.
        """
    )
    return


@app.cell
def _(mo):
    dl_btn = mo.ui.run_button(label="⟳ List result files for download")
    dl_btn
    return (dl_btn,)


@app.cell
def _(OUT, dl_btn, mo):
    mo.stop(not dl_btn.value)
    _files = sorted(p for p in OUT.rglob("*") if p.is_file())
    mo.vstack([mo.md("## Downloads")] + [mo.download(data=p.read_bytes(), filename=p.name, label=str(p.relative_to(OUT))) for p in _files])
    return


if __name__ == "__main__":
    app.run()
