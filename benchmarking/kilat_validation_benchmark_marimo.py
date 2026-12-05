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
        # ⚡ Kilat Deep Validation Benchmarks (Molab / GPU)

        1. **4-Cell Benchmark:** `Kilat (Dense / MoE)` vs `HF (Llama / Mixtral)` × (`Standard CE` vs `Chunked CE`)
        2. **Multi-Task Capability Suite (vs Standard Transformer `HF Llama`):** `MQAR (L=128/256)`, `Induction Heads`, `Selective Copying` trained to convergence (`steps=2000`, Cosine LR) + `kv_B_per_tok`
        3. **KV-Cache Scaling:** Measured inference cache MiB across `L=512..4096` (`Kilat Dense` vs `HF Llama GQA-4` vs `MHA-12`)
        4. **Time-to-Quality Curve:** Validation NLL vs Tokens & Elapsed GPU Seconds (`Kilat Dense/MoE` vs `HF Llama/Mixtral`)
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

    from kilat_benchmarks import (
        run_4cell_benchmark,
        run_capability_suite,
        run_kv_cache_scaling,
        run_time_to_quality,
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    mo.md(f"**Device:** `{gpu_name}` | **PyTorch:** `{torch.__version__}`")
    return (
        run_4cell_benchmark,
        run_capability_suite,
        run_kv_cache_scaling,
        run_time_to_quality,
        torch,
    )


@app.cell
def _(mo):
    batch_ui = mo.ui.dropdown(options={"B=1": 1, "B=2": 2, "B=4": 4, "B=8": 8}, value="B=1", label="4-Cell Batch")
    seq_ui = mo.ui.dropdown(options={"N=512": 512, "N=1024": 1024, "N=2048": 2048}, value="N=2048", label="4-Cell SeqLen")
    dtype_ui = mo.ui.dropdown(options=["bf16", "fp16"], value="bf16", label="AMP Dtype")
    compile_ui = mo.ui.checkbox(value=False, label="torch.compile")
    run_4cell_btn = mo.ui.run_button(label="▶ 1. Run 4-Cell Benchmark")

    cap_steps_ui = mo.ui.number(value=2000, start=500, stop=5000, step=250, label="Capability Steps (Cosine LR)")
    run_cap_btn = mo.ui.run_button(label="▶ 2. Run Capability Suite (vs Llama)")
    run_kv_btn = mo.ui.run_button(label="▶ 3. Run KV-Cache Scaling")

    ttq_steps_ui = mo.ui.number(value=400, start=100, stop=2000, step=100, label="Time-to-Quality Steps")
    run_ttq_btn = mo.ui.run_button(label="▶ 4. Run Time-to-Quality")

    mo.vstack(
        [
            mo.hstack([batch_ui, seq_ui, dtype_ui, compile_ui, run_4cell_btn], justify="start"),
            mo.hstack([cap_steps_ui, run_cap_btn, run_kv_btn], justify="start"),
            mo.hstack([ttq_steps_ui, run_ttq_btn], justify="start"),
        ]
    )
    return (
        batch_ui,
        cap_steps_ui,
        compile_ui,
        dtype_ui,
        run_4cell_btn,
        run_cap_btn,
        run_kv_btn,
        run_ttq_btn,
        seq_ui,
        ttq_steps_ui,
    )


@app.cell
def _(batch_ui, compile_ui, dtype_ui, mo, run_4cell_benchmark, run_4cell_btn, seq_ui):
    mo.stop(not run_4cell_btn.value, mo.md("*Click **▶ 1. Run 4-Cell Benchmark** to run.*"))
    _rows = run_4cell_benchmark(
        batch_size=int(batch_ui.value),
        seq_len=int(seq_ui.value),
        dtype_str=str(dtype_ui.value),
        use_compile=bool(compile_ui.value),
    )
    mo.ui.table(_rows, label="1. 4-Cell Benchmark Results")
    return


@app.cell
def _(cap_steps_ui, mo, run_cap_btn, run_capability_suite):
    mo.stop(not run_cap_btn.value, mo.md("*Click **▶ 2. Run Capability Suite (vs Llama)** to run.*"))
    _rows = run_capability_suite(steps=int(cap_steps_ui.value))
    mo.ui.table(_rows, label="2. Multi-Task Capability Suite (MQAR, Induction Heads, Selective Copying)")
    return


@app.cell
def _(mo, run_kv_btn, run_kv_cache_scaling):
    mo.stop(not run_kv_btn.value, mo.md("*Click **▶ 3. Run KV-Cache Scaling** to run.*"))
    _rows = run_kv_cache_scaling()
    mo.ui.table(_rows, label="3. Inference KV-Cache & State Scaling (MiB, B=1, BF16)")
    return


@app.cell
def _(mo, run_time_to_quality, run_ttq_btn, ttq_steps_ui):
    mo.stop(not run_ttq_btn.value, mo.md("*Click **▶ 4. Run Time-to-Quality** to run.*"))
    _rows = run_time_to_quality(steps=int(ttq_steps_ui.value))
    mo.ui.table(_rows, label="4. Time-to-Quality Curve (FineWeb-Edu)")
    return


if __name__ == "__main__":
    app.run()
