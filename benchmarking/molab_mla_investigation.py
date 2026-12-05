# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat[benchmark] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""MQAR MLA investigation on molab: learning rate, convergence and latent capacity (configs/benchmark/mla_investigation.yaml)."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo

    from kilat.benchmarking.benchmark_runner import run_mqar_phase, start_run, vram_fit_check
    from kilat.benchmarking.mla_investigation import write_reports

    run = start_run("mla_investigation", "main", "Airukua/Kilat")
    section = run.config.mqar
    max_len = max(L for L, _ in section.grid)
    mo.md(
        "# MQAR MLA investigation (molab)\n\n"
        "Is the low all-MLA accuracy caused by the learning rate, by convergence, or by the 32-dim MLA latent? "
        "Phase 1 reads an existing sweep CSV (no training). Phases 2-3 train the arms in "
        "`configs/benchmark/mla_investigation.yaml` (only LR, or only the latent dim, varies). "
        "Phase 4 is the CPU/GPU test file `tests/unit/models/test_mqar_mla_numerics.py`.\n\n"
        + "\n".join(f"- `{k}`: `{v}`" for k, v in run.env.items())
    )
    return Path, max_len, mo, run, run_mqar_phase, section, vram_fit_check, write_reports


@app.cell
def _(mo):
    prev_csv = mo.ui.text(value="results/ablation/mqar_lr_sweep.csv", label="Existing sweep CSV (Phase 1)", full_width=True)
    p1_btn = mo.ui.run_button(label="▶ Phase 1: analyze the existing sweep (no training)")
    mo.vstack([prev_csv, p1_btn])
    return p1_btn, prev_csv


@app.cell
def _(Path, max_len, mo, p1_btn, prev_csv, run, section, write_reports):
    mo.stop(not p1_btn.value)
    _out = run.out / "phase1"
    _v = write_reports({"ablation": Path(prev_csv.value)}, None, section.shape, section.vocab_size, max_len, _out)
    mo.vstack([mo.md("\n".join(f"- **{k}**: {v}" for k, v in _v.items())),
               mo.md((_out / "learning_rate_analysis.md").read_text())])
    return


@app.cell
def _(mo):
    fit_btn = mo.ui.run_button(label="▶ VRAM fit check (minutes)")
    run_btn = mo.ui.run_button(label="▶ Phases 2-3: LR sweep (val) then seeds at each arm's best LR (test)")
    mo.vstack([fit_btn, run_btn])
    return fit_btn, run_btn


@app.cell
def _(fit_btn, mo, run, vram_fit_check):
    mo.stop(not fit_btn.value)
    vram_fit_check(run)
    return


@app.cell
def _(Path, max_len, mo, prev_csv, run, run_btn, run_mqar_phase, section, write_reports):
    mo.stop(not run_btn.value)
    run_mqar_phase(run, sweep=True)
    _sweeps = {"mla_investigation": run.out / "mqar_lr_sweep.csv"}
    if Path(prev_csv.value).exists():
        _sweeps["ablation"] = Path(prev_csv.value)
    _v = write_reports(_sweeps, run.out / "mqar_results.csv", section.shape, section.vocab_size, max_len, run.out)
    mo.vstack([mo.md("## Verdict per config (fixed rules in `kilat.benchmarking.mla_investigation`)"),
               mo.md("\n".join(f"- **{k}**: {v}" for k, v in _v.items())),
               mo.md((run.out / "mla_capacity_analysis.md").read_text()),
               mo.md((run.out / "learning_rate_analysis.md").read_text())])
    return


if __name__ == "__main__":
    app.run()
