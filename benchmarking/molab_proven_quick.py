# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat[benchmark] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""Quick check of the proven layouts (DDDDMMMM, UUUUUUUU) and MLA ratio: MQAR + FineWeb-Edu TTQ. Config: proven_quick.yaml."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from kilat.benchmarking.benchmark_runner import run_mqar_phase, run_time_to_quality_phase, start_run

    run = start_run("proven_quick", "main", "Airukua/Kilat")
    mo.md(
        "# Quick check: proven layouts and MLA ratio (molab)\n\n"
        "Only `DDDDMMMM` and `UUUUUUUU` were stable across LRs in the ablation. This varies the macro layout's MLA "
        "share (25/50/75 %) and compares with `UUUUUUUU`, on MQAR (L=256 KV=64, LRs 3e-4/1e-3/3e-3) and a short "
        "FineWeb-Edu time-to-quality run. Reference arm: `DDDDMMMM`. One seed each: a screen, not a finding.\n\n"
        + "\n".join(f"- `{k}`: `{v}`" for k, v in run.env.items())
    )
    return mo, run, run_mqar_phase, run_time_to_quality_phase


@app.cell
def _(mo):
    mqar_btn = mo.ui.run_button(label="▶ MQAR (16 runs)")
    ttq_btn = mo.ui.run_button(label="▶ FineWeb-Edu TTQ (8 runs, 33M tokens each)")
    mo.hstack([mqar_btn, ttq_btn])
    return mqar_btn, ttq_btn


@app.cell
def _(mo, mqar_btn, run, run_mqar_phase):
    mo.stop(not mqar_btn.value)
    _r = run_mqar_phase(run, sweep=True)
    mo.vstack([mo.md("## MQAR vs DDDDMMMM"), _r["summary"],
               *[mo.vstack([mo.md(f"### {g}"), t]) for g, t in _r["groups"].items()],
               mo.md("## LR sensitivity (lower = more robust)"), _r["lr_sensitivity"],
               *[mo.image(src=str(p)) for p in _r["figures"]]])
    return


@app.cell
def _(mo, run, run_time_to_quality_phase, ttq_btn):
    mo.stop(not ttq_btn.value)
    _r = run_time_to_quality_phase(run)
    mo.vstack([mo.md("## FineWeb-Edu final test NLL vs DDDDMMMM (lower is better)"), _r["final"], _r["summary"],
               *[mo.image(src=str(p)) for p in _r["figures"]]])
    return


if __name__ == "__main__":
    app.run()
