# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat[benchmark] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""MQAR length scaling and MLA ratio vs Llama on molab. Arms and groups come from configs/benchmark/length_scaling.yaml."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from kilat.benchmarking.benchmark_runner import run_mqar_phase, start_run, vram_fit_check

    run = start_run("length_scaling", "main", "Airukua/Kilat")
    mo.md(
        "# MQAR length scaling and MLA ratio vs Llama (molab)\n\n"
        "Follow-up to the topology ablation: LRs narrowed to 3e-4/1e-3/3e-3, length L = 128 to 1024 with KV = L/4. "
        "One letter per layer: **D** all Decay, **M** all MLA, **U** 50/50 heads in the layer. "
        "Every arm is compared with `llama_mha` (the reference arm). Arms: `configs/benchmark/length_scaling.yaml`.\n\n"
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
               _fit, mo.md(f"**Upper bound for the whole run: {_fit['est_hours_upper'].sum():.1f} h sequential, ~{_fit['est_hours_parallel'].sum():.1f} h with parallel_runs (optimistic)**")])
    return


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="▶ 2. Run length scaling: LR sweep (val) then seeds (test)")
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
        - **Length**: per config vs `llama_mha`. An arm counts as matching Llama at a length only if its mean
          test accuracy is within seed noise of Llama's; the length where an arm drops off is the finding.
        - **ratio_vs_llama**: the smallest share of M layers that still matches Llama at the longest L is
          the cheapest usable layout (fewer MLA layers = smaller KV cache, see the cost columns).
        - **best_layouts_vs_llama**: same 50 % budget laid out differently; compare accuracy and cost together.
        - Only 3 LRs are swept: an arm whose best LR is 3e-4 or 3e-3 (grid edge) may be under-tuned at that L.
        - A topology that wins on one config or one seed only is preliminary, not a finding.
        """
    )
    return


if __name__ == "__main__":
    app.run()
