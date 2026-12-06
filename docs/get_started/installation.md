# Installation

Kilat is tested on **Python 3.10+** and **PyTorch 2.0+** (Linux with CUDA enables the Triton kernels for chunked Global Decay and fused MoE).

## Install with `pip` or `uv`

```bash
pip install kilat
```

Or with `uv`:

```bash
uv add kilat
```

## Optional Extras

Install only the optional groups you need:

| Extra | Command | Included Packages |
| :--- | :--- | :--- |
| **Serving** | `pip install "kilat[serving]"` | `fastapi`, `uvicorn`, `httpx`, `pydantic` |
| **Integrations** | `pip install "kilat[integrations]"` | `peft`, `trl`, plus serving stack |
| **Benchmarking** | `pip install "kilat[benchmark]"` | `pandas`, `matplotlib`, `huggingface_hub` |
| **Reporting** | `pip install "kilat[reporting]"` | `wandb`, `tensorboard`, `mlflow`, `comet_ml` |
| **Development** | `pip install "kilat[dev]"` | `ruff`, `mypy`, `pytest`, `hypothesis`, `modelscan`, `pip-audit`, `pre-commit` |

## Editable Install from Source

```bash
git clone https://github.com/Airukua/Kilat.git
cd Kilat
pip install -e ".[dev]"
```

## Verify Your Installation

Run the CPU verification suite to confirm PyTorch, configuration loading, and all security/mathematical gates work in your environment:

```bash
kilat verify --config configs/debug_cpu.yaml
```
