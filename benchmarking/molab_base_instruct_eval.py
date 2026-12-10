# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "torchvision",
#     "accelerate>=0.26.0",
#     "datasets>=2.18.0,<4.0.0",
#     "kilat[benchmark,eval] @ git+https://github.com/Airukua/Kilat.git@main",
# ]
# ///
"""Kilat Base vs SFT/Instruct Evaluation on molab (100% lm-evaluation-harness)."""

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
    _base_names = [t["task"] for t in run.config.lm_eval.base_only_tasks + run.config.lm_eval.shared_tasks]
    _inst_names = [t["task"] for t in run.config.lm_eval.shared_tasks + run.config.lm_eval.instruct_only_tasks]
    mo.md(
        "# Kilat Base vs SFT/Instruct Evaluation (molab)\n\n"
        "100% **EleutherAI `lm-evaluation-harness`** (no custom Kilat quality evaluators, no self-written prompts). "
        "**Base** and **SFT / Instruct** are evaluated separately (never merged into one score), using "
        f"`mc_batch_size={run.config.models.mc_batch_size}` (cap `{run.config.models.max_batch_size}`) and "
        f"`gen_batch_size={run.config.models.gen_batch_size}`.\n\n"
        f"- **Base** (`{run.config.models.base_model_id}`): {', '.join(_base_names)}\n"
        f"- **Instruct** (`{run.config.models.instruct_model_id}`): {', '.join(_inst_names)}\n\n"
        + "\n".join(f"- `{k}`: `{v}`" for k, v in run.env.items())
    )
    return compare_base_vs_instruct, mo, run, run_base_eval_phase, run_instruct_eval_phase


@app.cell
def _(mo, run):
    base_input = mo.ui.text(value=run.config.models.base_model_id, label="Base model ID / path", full_width=True)
    instruct_input = mo.ui.text(value=run.config.models.instruct_model_id, label="Instruct model ID / path", full_width=True)
    run_btn = mo.ui.run_button(label="▶ Run Full Base & Instruct Evaluation (lm-eval)")
    mo.vstack([base_input, instruct_input, run_btn])
    return base_input, instruct_input, run_btn


@app.cell
def _(
    base_input,
    compare_base_vs_instruct,
    instruct_input,
    mo,
    run,
    run_base_eval_phase,
    run_btn,
    run_instruct_eval_phase,
):
    mo.stop(not run_btn.value)
    _base = run_base_eval_phase(run, limit=None, model_id=base_input.value.strip() or None)
    _inst = run_instruct_eval_phase(run, limit=None, model_id=instruct_input.value.strip() or None)
    _cmp = compare_base_vs_instruct(run, _base["scores"], _inst["scores"])
    mo.vstack([
        mo.md("## 1. Base Evaluation (Top-Level Benchmarks)"),
        _base["scores"][~_base["scores"]["is_subtask"]],
        mo.md("## 2. SFT / Instruct Evaluation (Top-Level Benchmarks)"),
        _inst["scores"][~_inst["scores"]["is_subtask"]],
        mo.md("## 3. Side-by-Side Comparison (Base vs Instruct, Never Merged)"),
        _cmp,
    ])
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
