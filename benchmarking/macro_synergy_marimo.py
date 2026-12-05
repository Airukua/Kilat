# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "transformers>=4.45.0",
#     "huggingface_hub>=0.23.0",
#     "numpy>=1.24.0",
#     "pandas>=2.0",
#     "matplotlib>=3.7",
# ]
# ///
"""Macro-Synergy controlled benchmark — full protocol on molab (96 GB VRAM).

Phases (MACRO_SYNERGY_PROTOCOL.md): C = MQAR (LR sweep -> 3 seeds x 4 configs x 5 arms),
E = FineWeb-Edu time-to-quality, F = standard vs chunked CE agreement & throughput.
Every result is appended to CSV as it finishes, with the exact Kilat commit and environment.
"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # ⚡ Kilat Macro-Synergy — Controlled Benchmark (molab)

        **Question:** does Macro-Synergy (`DMDM…`: alternating all-Decay / all-MLA layers) beat
        All Decay, All MLA and Uniform Mixed (50/50 heads in every layer) under identical conditions?
        **Llama MHA** is the standard-attention reference (Zoology convention: attention is the bar).

        Same width / depth / heads / FFN / vocab / init / optimizer grouping / data / precision / loss for
        every arm. Results are **not** final until 3 seeds per cell have `status=ok`.
        See `MACRO_SYNERGY_PROTOCOL.md` and `MACRO_SYNERGY_AUDIT.md`.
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
    for _f in ("macro_synergy_bench.py", "kilat_benchmarks.py"):
        if not (_here / _f).exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/Airukua/Kilat/{_sha}/benchmarking/{_f}", _here / _f)
    sys.path.insert(0, str(_here))

    import pandas as pd
    import torch

    import macro_synergy_bench as msb

    OUT = Path("results/macro_synergy")
    OUT.mkdir(parents=True, exist_ok=True)
    env = msb.env_record()
    mo.md("**Environment (stored in every CSV row):**\n\n" + "\n".join(f"- `{k}`: `{v}`" for k, v in env.items()))
    return OUT, env, msb, pd, torch


@app.cell
def _(mo):
    mo.md("## Phase C — MQAR settings")
    return


@app.cell
def _(mo):
    n_train_ui = mo.ui.number(start=10_000, stop=1_000_000, step=10_000, value=100_000, label="train examples / config")
    steps_ui = mo.ui.number(start=100, stop=50_000, step=100, value=2_000, label="training steps")
    batch_ui = mo.ui.number(start=8, stop=1024, step=8, value=32, label="batch size")
    width_ui = mo.ui.number(start=64, stop=1024, step=64, value=128, label="n_embd")
    layers_ui = mo.ui.number(start=2, stop=24, step=2, value=4, label="n_layer")
    heads_ui = mo.ui.number(start=2, stop=16, step=2, value=4, label="n_head")
    lrs_ui = mo.ui.text(value="3e-4, 1e-3, 3e-3", label="LR sweep values")
    seeds_ui = mo.ui.text(value="0, 1, 2", label="final seeds (>=3 for final evidence)")
    mo.vstack([mo.hstack([n_train_ui, steps_ui, batch_ui]), mo.hstack([width_ui, layers_ui, heads_ui]),
               mo.hstack([lrs_ui, seeds_ui])])
    return batch_ui, heads_ui, layers_ui, lrs_ui, n_train_ui, seeds_ui, steps_ui, width_ui


@app.cell
def _(batch_ui, heads_ui, layers_ui, lrs_ui, msb, n_train_ui, seeds_ui, steps_ui, width_ui):
    CONFIGS = [(128, 8), (256, 8), (128, 16), (256, 16)]  # length and KV pairs varied independently
    ARCHS = list(msb.CANONICAL_ARMS)
    SPEC = msb.ModelSpec(n_embd=int(width_ui.value), n_layer=int(layers_ui.value), n_head=int(heads_ui.value))
    TRAIN_KW = {"steps": int(steps_ui.value), "batch_size": int(batch_ui.value), "spec": SPEC}
    LRS = [float(v) for v in lrs_ui.value.split(",")]
    SEEDS = [int(v) for v in seeds_ui.value.split(",")]
    N_TRAIN = int(n_train_ui.value)
    return ARCHS, CONFIGS, LRS, N_TRAIN, SEEDS, SPEC, TRAIN_KW


@app.cell
def _(CONFIGS, N_TRAIN, mo, msb, pd):
    # Validation runs inside make_mqar_splits: label alignment, oracle = 100%, zero train/test overlap.
    splits = [msb.make_mqar_splits(L, kv, n_train=N_TRAIN) for L, kv in CONFIGS]
    mo.vstack([
        mo.md("### Data validation passed ✅ — difficulty per config (test split)\n"
              "Longer sequences also lengthen key→query distance; compare the `acc_dist_*` columns, not only overall accuracy."),
        pd.DataFrame([msb.mqar_difficulty(s) for s in splits]),
    ])
    return (splits,)


@app.cell
def _(mo):
    sweep_btn = mo.ui.run_button(label="▶ C1. LR sweep (val split, seed 0)")
    sweep_btn
    return (sweep_btn,)


@app.cell
def _(ARCHS, LRS, OUT, TRAIN_KW, mo, msb, pd, splits, sweep_btn):
    mo.stop(not sweep_btn.value, mo.md("Press **C1** to run the LR sweep."))
    best_lr = msb.lr_sweep(ARCHS, splits, LRS, seed=0, out_csv=OUT / "mqar_lr_sweep.csv", **TRAIN_KW)
    pd.DataFrame([{"arch": a, "seq_len": L, "kv_pairs": kv, "best_lr": lr} for (a, L, kv), lr in best_lr.items()])
    return (best_lr,)


@app.cell
def _(mo):
    grid_btn = mo.ui.run_button(label="▶ C2. Final MQAR grid (test split, all seeds)")
    grid_btn
    return (grid_btn,)


@app.cell
def _(ARCHS, OUT, SEEDS, TRAIN_KW, best_lr, grid_btn, mo, msb, pd, splits):
    mo.stop(not grid_btn.value, mo.md("Press **C2** after the sweep."))
    msb.run_grid(ARCHS, splits, SEEDS, best_lr, OUT / "mqar_results.csv", **TRAIN_KW)
    df_mqar = pd.read_csv(OUT / "mqar_results.csv")
    df_mqar
    return (df_mqar,)


@app.cell
def _(OUT, df_mqar, mo, msb):
    _summary = msb.summarize(df_mqar)
    _summary.to_csv(OUT / "mqar_summary.csv", index=False)
    _plots = msb.plot_mqar(df_mqar, OUT / "plots") + msb.plot_efficiency(df_mqar, OUT / "plots")
    mo.vstack([
        mo.md("### MQAR summary (verdict = `inconclusive` when |Δ| ≤ larger seed std; `insufficient seeds` when n<3)"),
        _summary,
        *[mo.image(src=str(p)) for p in _plots],
    ])
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Phase E — FineWeb-Edu time-to-quality

        GPT-2 token shards at a **pinned revision**; train shards for training, the val shard for validation.
        Identical data order, recipe and standard CE on logits for every arm. Download failure **stops**
        the run (no random-token fallback).
        """
    )
    return


@app.cell
def _(mo):
    ttq_width = mo.ui.number(start=128, stop=2048, step=64, value=512, label="n_embd")
    ttq_layers = mo.ui.number(start=2, stop=32, step=2, value=8, label="n_layer")
    ttq_heads = mo.ui.number(start=2, stop=32, step=2, value=8, label="n_head")
    ttq_steps = mo.ui.number(start=100, stop=200_000, step=100, value=4_000, label="steps")
    ttq_batch = mo.ui.number(start=1, stop=512, step=1, value=32, label="batch")
    ttq_seq = mo.ui.number(start=256, stop=4096, step=256, value=1024, label="seq_len")
    ttq_lr = mo.ui.number(start=1e-5, stop=1e-2, step=1e-5, value=1e-3, label="peak LR")
    ttq_seeds = mo.ui.text(value="0, 1, 2", label="seeds")
    ttq_btn = mo.ui.run_button(label="▶ E. Run time-to-quality")
    mo.vstack([mo.hstack([ttq_width, ttq_layers, ttq_heads]), mo.hstack([ttq_steps, ttq_batch, ttq_seq]),
               mo.hstack([ttq_lr, ttq_seeds]), ttq_btn])
    return ttq_batch, ttq_btn, ttq_heads, ttq_layers, ttq_lr, ttq_seeds, ttq_seq, ttq_steps, ttq_width


@app.cell
def _(ARCHS, OUT, mo, msb, pd, ttq_batch, ttq_btn, ttq_heads, ttq_layers, ttq_lr, ttq_seeds, ttq_seq, ttq_steps, ttq_width):
    mo.stop(not ttq_btn.value, mo.md("Press **E** to run (≈ steps × batch × seq_len training tokens per arm and seed)."))
    msb.run_time_to_quality(
        ARCHS, [int(s) for s in ttq_seeds.value.split(",")],
        msb.ModelSpec(n_embd=int(ttq_width.value), n_layer=int(ttq_layers.value), n_head=int(ttq_heads.value), ff_mult=8 / 3),
        steps=int(ttq_steps.value), batch_size=int(ttq_batch.value), seq_len=int(ttq_seq.value), lr=float(ttq_lr.value),
        eval_every=max(1, int(ttq_steps.value) // 20), n_val_seqs=256, out_csv=OUT / "ttq_results.csv",
    )
    df_ttq = pd.read_csv(OUT / "ttq_results.csv")
    _plots = msb.plot_ttq(df_ttq, OUT / "plots")
    _final = df_ttq[df_ttq["status"] == "ok"].sort_values("step").groupby(["arch", "seed"]).tail(1)
    mo.vstack([mo.md("### Final checkpoint per arch/seed (identical token budget)"),
               _final[["arch", "seed", "train_tokens", "gpu_time_s", "val_nll", "val_ppl", "throughput_tok_s", "peak_alloc_gib"]],
               msb.summarize(_final, metric="val_nll", keys=("seq_len",)),
               *[mo.image(src=str(p)) for p in _plots]])
    return (df_ttq,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Phase F — Chunked CE is a separate optimisation

        Loss / lm_head-gradient / **actual AdamW update** agreement (standard vs chunked, same init and batch),
        then step throughput & peak memory. FP16 is included to check the FP32 loss-region fix (commit `fe649a6`).
        """
    )
    return


@app.cell
def _(mo):
    ce_btn = mo.ui.run_button(label="▶ F. Run CE agreement + throughput")
    ce_btn
    return (ce_btn,)


@app.cell
def _(OUT, ce_btn, env, mo, msb, pd, torch):
    mo.stop(not ce_btn.value, mo.md("Press **F** to run."))
    import kilat_benchmarks as kb

    _agree = []
    for _dt in ("bf16", "fp16"):
        for _n in (512, 1024, 2048):
            _agree += msb.run_loss_agreement(_dt, batch_size=1, seq_len=_n)
    df_agree = pd.DataFrame(_agree)
    _thr = []
    for _b, _n in ((1, 512), (1, 1024), (1, 2048), (16, 2048)):
        _thr += [{**r, "batch": _b, "seq_len": _n} for r in kb.run_4cell_benchmark(batch_size=_b, seq_len=_n, dtype_str="bf16")]
        torch.cuda.empty_cache()
    df_thr = pd.DataFrame(_thr)
    msb.append_csv(df_agree.to_dict("records"), OUT / "ce_agreement.csv", env)
    msb.append_csv(df_thr.to_dict("records"), OUT / "ce_throughput.csv", env)
    mo.vstack([mo.md("### Agreement (update_rel_l2 is the one that matters; loss alone proves nothing)"), df_agree,
               mo.md("### Throughput / peak memory (bf16)"), df_thr])
    return df_agree, df_thr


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
