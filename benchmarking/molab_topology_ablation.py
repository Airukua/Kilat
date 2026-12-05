# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat[benchmark] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""Kilat topology ablation on molab. Arms and hypothesis groups come from configs/benchmark/ablation.yaml."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from kilat.benchmarking.benchmark_runner import run_mqar_phase, start_run, vram_fit_check

    run = start_run("ablation", "main", "Airukua/Kilat")
    mo.md(
        "# Kilat topology ablation (molab)\n\n"
        "One letter per layer: **D** all Decay, **M** all MLA, **U** 50/50 heads in the layer (micro mixing). "
        "Groups separate *presence* (H1), *ratio* (H2) and *placement* (H3) of the two mechanisms. "
        "Add new topologies to `mqar.arms` in `configs/benchmark/ablation.yaml`.\n\n"
        + "\n".join(f"- `{k}`: `{v}`" for k, v in run.env.items())
    )
    return mo, run, run_mqar_phase, vram_fit_check


@app.cell
def _(mo):
    fit_btn = mo.ui.run_button(label="▶ 1. VRAM fit check (minutes): peak GiB and estimated hours per arm")
    fit_btn
    return (fit_btn,)


@app.cell
def _(fit_btn, mo, run, vram_fit_check):
    mo.stop(not fit_btn.value)
    _fit = vram_fit_check(run)
    mo.vstack([mo.md("## VRAM fit check (`fits_parallel` = runs that fit at once; set `mqar.parallel_runs` up to the smallest value)"),
               _fit, mo.md(f"**Upper bound for the whole ablation: {_fit['est_hours_upper'].sum():.1f} h sequential, ~{_fit['est_hours_parallel'].sum():.1f} h with parallel_runs (optimistic)**")])
    return


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="▶ 2. Run ablation: LR sweep (val) then seeds (test)")
    run_btn
    return (run_btn,)


@app.cell
def _(mo, run, run_btn, run_mqar_phase):
    mo.stop(not run_btn.value)
    result = run_mqar_phase(run, sweep=True)
    mo.vstack([mo.md("## Ranking per hypothesis group (mean over configs per seed, then mean ± std over seeds)"),
               *[mo.vstack([mo.md(f"### {g}"), table]) for g, table in result["groups"].items()],
               mo.md("## Per config vs reference"), result["summary"],
               mo.md("## Numerical stability per topology (OLMo 2 spike score, Wortsman log Z, Sun et al. massive "
                     "activations, BF16 drift)"), result["stability"],
               mo.md("## LR sensitivity (Wortsman et al.: lower = more robust; diverged LRs count as initial loss)"),
               result["lr_sensitivity"],
               *[mo.image(src=str(p)) for p in result["figures"]]])
    return (result,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Reading the result
        - **H1 presence** holds only if the mixed topology beats *both* pure ones beyond seed noise.
        - **H2 ratio**: a monotone 0 → 100 % M curve means proportion, not pattern, drives the result.
        - **H3 placement**: `DMDMDMDM` must beat the other 50 % orders beyond seed noise to claim placement matters.
        - **Micro vs macro**: `UUUUUUUU` and `DMDMDMDM` spend the same head budget; compare cost columns too.
        - **Stability**: a topology that recalls better but has higher spike scores, LR sensitivity or massive
          activations trades robustness for accuracy; report both.
        - A topology that wins on one config or one seed only is preliminary, not a finding.
        """
    )
    return


if __name__ == "__main__":
    app.run()
