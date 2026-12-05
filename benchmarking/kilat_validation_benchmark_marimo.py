# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "transformers>=4.45.0",
#     "huggingface_hub>=0.23.0",
#     "numpy>=1.24.0",
# ]
# ///

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # ⚡ Kilat Validation Benchmarks (Molab / GPU)

        Reproducible benchmark suite addressing independent community review:
        1. **4-Cell Benchmark:** `Kilat (Dense / MoE)` vs `HF (Llama / Mixtral)` × (`Standard CE` vs `Chunked CE`)
        2. **Macro-Synergy & MQAR Ablation:** `All-Decay`, `All-MLA`, `Uniform Mixed`, `Macro-Synergy` across `(L=128/256, KV=8/16)`
        3. **Time-to-Quality Curve:** Validation NLL vs Tokens & Elapsed GPU Seconds on matched FineWeb-Edu stream
        """
    )
    return (mo,)


@app.cell
def _(mo):
    from pathlib import Path
    import sys
    import urllib.request
    import torch

    bench_file = Path("kilat_benchmarks.py")
    if not bench_file.exists():
        alt = Path("benchmarking/kilat_benchmarks.py")
        if alt.exists():
            bench_file = alt
        else:
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/Airukua/Kilat/main/benchmarking/kilat_benchmarks.py",
                bench_file,
            )
    if str(bench_file.parent.resolve()) not in sys.path:
        sys.path.insert(0, str(bench_file.parent.resolve()))

    from kilat_benchmarks import run_4cell_benchmark, run_mqar_ablation, run_time_to_quality

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    mo.md(f"**Device:** `{gpu_name}` | **PyTorch:** `{torch.__version__}`")
    return run_4cell_benchmark, run_mqar_ablation, run_time_to_quality, torch


@app.cell
def _(mo):
    batch_ui = mo.ui.dropdown(options={"B=1": 1, "B=2": 2, "B=4": 4, "B=8": 8}, value="B=1", label="4-Cell Batch")
    seq_ui = mo.ui.dropdown(options={"N=512": 512, "N=1024": 1024, "N=2048": 2048}, value="N=2048", label="4-Cell SeqLen")
    dtype_ui = mo.ui.dropdown(options=["bf16", "fp16"], value="bf16", label="AMP Dtype")
    compile_ui = mo.ui.checkbox(value=False, label="torch.compile")
    run_4cell_btn = mo.ui.run_button(label="▶ Run 4-Cell Benchmark")

    mqar_steps_ui = mo.ui.number(value=300, start=50, stop=2000, step=50, label="MQAR Steps")
    run_mqar_btn = mo.ui.run_button(label="▶ Run MQAR Ablation")

    ttq_steps_ui = mo.ui.number(value=200, start=50, stop=2000, step=50, label="Time-to-Quality Steps")
    run_ttq_btn = mo.ui.run_button(label="▶ Run Time-to-Quality")

    mo.vstack(
        [
            mo.hstack([batch_ui, seq_ui, dtype_ui, compile_ui, run_4cell_btn], justify="start"),
            mo.hstack([mqar_steps_ui, run_mqar_btn], justify="start"),
            mo.hstack([ttq_steps_ui, run_ttq_btn], justify="start"),
        ]
    )
    return (
        batch_ui,
        compile_ui,
        dtype_ui,
        mqar_steps_ui,
        run_4cell_btn,
        run_mqar_btn,
        run_ttq_btn,
        seq_ui,
        ttq_steps_ui,
    )


@app.cell
def _(batch_ui, compile_ui, dtype_ui, mo, run_4cell_benchmark, run_4cell_btn, seq_ui):
    mo.stop(not run_4cell_btn.value, mo.md("*Click **▶ Run 4-Cell Benchmark** to run.*"))
    _rows = run_4cell_benchmark(
        batch_size=int(batch_ui.value),
        seq_len=int(seq_ui.value),
        dtype_str=str(dtype_ui.value),
        use_compile=bool(compile_ui.value),
    )
    mo.ui.table(_rows, label="1. 4-Cell Benchmark Results")
    return


@app.cell
def _(mo, mqar_steps_ui, run_mqar_ablation, run_mqar_btn):
    mo.stop(not run_mqar_btn.value, mo.md("*Click **▶ Run MQAR Ablation** to run.*"))
    _rows = run_mqar_ablation(steps=int(mqar_steps_ui.value))
    mo.ui.table(_rows, label="2. Macro-Synergy & MQAR Ablation Results")
    return


@app.cell
def _(mo, run_time_to_quality, run_ttq_btn, ttq_steps_ui):
    mo.stop(not run_ttq_btn.value, mo.md("*Click **▶ Run Time-to-Quality** to run.*"))
    _rows = run_time_to_quality(steps=int(ttq_steps_ui.value))
    mo.ui.table(_rows, label="3. Time-to-Quality Curve (FineWeb-Edu)")
    return


if __name__ == "__main__":
    app.run()
