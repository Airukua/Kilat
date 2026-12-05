# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat[benchmark] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""Kilat full benchmark on molab. Every number comes from configs/benchmark/full.yaml."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from kilat.benchmarking.benchmark_runner import (
        run_ce_phase,
        run_memory_phase,
        run_mqar_phase,
        run_time_to_quality_phase,
        start_run,
        vram_fit_check,
    )

    run = start_run("full", "main", "Airukua/Kilat")
    mo.md(
        "# Kilat full benchmark (molab)\n\n"
        "Does Macro-Synergy beat All Decay, All MLA and Uniform Mixed under identical conditions? "
        "Llama MHA is the attention reference. Config: `configs/benchmark/full.yaml`.\n\n"
        + "\n".join(f"- `{k}`: `{v}`" for k, v in run.env.items())
    )
    return mo, run, run_ce_phase, run_memory_phase, run_mqar_phase, run_time_to_quality_phase, vram_fit_check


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
               _fit, mo.md(f"**Upper bound, MQAR + time-to-quality: {_fit['est_hours_upper'].sum():.1f} h sequential, ~{_fit['est_hours_parallel'].sum():.1f} h with parallel_runs (optimistic)**")])
    return


@app.cell
def _(mo):
    mqar_btn = mo.ui.run_button(label="▶ MQAR: LR sweep (val) then seeds (test)")
    ttq_btn = mo.ui.run_button(label="▶ FineWeb-Edu time-to-quality")
    ce_btn = mo.ui.run_button(label="▶ Chunked vs standard CE")
    mem_btn = mo.ui.run_button(label="▶ Inference memory scaling")
    mo.hstack([mqar_btn, ttq_btn, ce_btn, mem_btn])
    return ce_btn, mem_btn, mqar_btn, ttq_btn


@app.cell
def _(mo, mqar_btn, run, run_mqar_phase):
    mo.stop(not mqar_btn.value)
    _r = run_mqar_phase(run, sweep=True)
    mo.vstack([mo.md("## MQAR difficulty per config"), _r["difficulty"],
               mo.md("## MQAR vs reference (`inconclusive` = difference within seed noise)"), _r["summary"],
               mo.md("## Numerical stability per arm"), _r["stability"],
               mo.md("## LR sensitivity (Wortsman et al.)"), _r["lr_sensitivity"],
               *[mo.image(src=str(p)) for p in _r["figures"]]])
    return


@app.cell
def _(mo, run, run_time_to_quality_phase, ttq_btn):
    mo.stop(not ttq_btn.value)
    _r = run_time_to_quality_phase(run)
    mo.vstack([mo.md("## Final checkpoint per arm and seed (same token budget)"), _r["final"], _r["summary"],
               *[mo.image(src=str(p)) for p in _r["figures"]]])
    return


@app.cell
def _(ce_btn, mo, run, run_ce_phase):
    mo.stop(not ce_btn.value)
    _r = run_ce_phase(run)
    mo.vstack([mo.md("## CE agreement (`update_rel_l2` is what matters)"), _r["agreement"],
               mo.md("## CE throughput and peak memory"), _r["throughput"]])
    return


@app.cell
def _(mem_btn, mo, run, run_memory_phase):
    mo.stop(not mem_btn.value)
    _r = run_memory_phase(run)
    mo.vstack([_r["results"], *[mo.image(src=str(p)) for p in _r["figures"]]])
    return


@app.cell
def _(mo, run):
    _files = sorted(p for p in run.out.rglob("*") if p.is_file())
    mo.vstack([mo.md(f"## Results in `{run.out}`")]
              + [mo.download(data=p.read_bytes(), filename=p.name, label=str(p.relative_to(run.out))) for p in _files])
    return


if __name__ == "__main__":
    app.run()
