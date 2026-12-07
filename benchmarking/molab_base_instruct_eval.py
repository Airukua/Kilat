# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "torchvision",
#     "kilat[benchmark,eval] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""Kilat Base vs SFT/Instruct Evaluation on molab. Config: configs/eval/base_instruct.yaml."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from kilat.benchmarking.benchmark_runner import (
        compare_base_vs_instruct,
        run_base_eval_phase,
        run_instruct_eval_phase,
        start_eval_run,
    )

    run = start_eval_run("base_instruct", "main", "Airukua/Kilat")
    mo.md(
        "# Kilat Base vs SFT/Instruct Evaluation (molab)\n\n"
        "Evaluates **Base** and **SFT / Instruct** checkpoints **separately** (never mixed into one score), "
        "then computes `Delta = Instruct - Base` on shared benchmarks.\n\n"
        f"- **Base**: `{run.config.models.base_model_id}` (PPL + {', '.join(run.config.lm_eval.shared_tasks)})\n"
        f"- **Instruct**: `{run.config.models.instruct_model_id}` (Shared + {', '.join(run.config.lm_eval.instruct_only_tasks)} + Probes)\n\n"
        + "\n".join(f"- `{k}`: `{v}`" for k, v in run.env.items())
    )
    return compare_base_vs_instruct, mo, run, run_base_eval_phase, run_instruct_eval_phase


@app.cell
def _(mo, run):
    quick_toggle = mo.ui.checkbox(value=False, label="Quick smoke mode (limit=50/task; uncheck for full eval)")
    base_input = mo.ui.text(value=run.config.models.base_model_id, label="Base model ID / path", full_width=True)
    instruct_input = mo.ui.text(value=run.config.models.instruct_model_id, label="Instruct model ID / path", full_width=True)
    run_btn = mo.ui.run_button(label="▶ Run Base & Instruct Evaluation")
    mo.vstack([quick_toggle, base_input, instruct_input, run_btn])
    return base_input, instruct_input, quick_toggle, run_btn


@app.cell
def _(
    base_input,
    compare_base_vs_instruct,
    instruct_input,
    mo,
    quick_toggle,
    run,
    run_base_eval_phase,
    run_btn,
    run_instruct_eval_phase,
):
    mo.stop(not run_btn.value)
    _base = run_base_eval_phase(run, quick=quick_toggle.value, model_id=base_input.value.strip() or None)
    _inst = run_instruct_eval_phase(run, quick=quick_toggle.value, model_id=instruct_input.value.strip() or None)
    _cmp = compare_base_vs_instruct(run, _base["scores"], _inst["scores"])
    _blocks = [mo.md("## 1. Base Evaluation (Validation PPL + Shared Tasks)")]
    if _base["ppl"] is not None:
        _blocks.append(_base["ppl"])
    _blocks.extend([
        _base["scores"],
        mo.md("## 2. SFT / Instruct Evaluation (Shared Tasks + IFEval)"),
        _inst["scores"],
        mo.md("## 3. Qualitative Instruction & Indonesian Probes"),
        _inst["probes"],
        mo.md("## 4. Side-by-Side Comparison (Base vs Instruct, Never Merged)"),
        _cmp,
    ])
    mo.vstack(_blocks)
    return


@app.cell
def _(mo, run):
    _files = sorted(p for p in run.out.rglob("*") if p.is_file())
    mo.vstack(
        [mo.md(f"## Results in `{run.out}`")]
        + [mo.download(data=p.read_bytes(), filename=p.name, label=str(p.relative_to(run.out))) for p in _files]
    )
    return


if __name__ == "__main__":
    app.run()
