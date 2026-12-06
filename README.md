<p align="center">
  <img src="https://raw.githubusercontent.com/Airukua/Kilat/main/images/illustration.png" alt="Kilat architecture overview" width="720" />
</p>

<h1 align="center">Kilat</h1>

<p align="center">
  <b>A PyTorch framework for training sub-quadratic hybrid LLMs from scratch with maximum VRAM efficiency.</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/kilat/"><img src="https://img.shields.io/pypi/v/kilat?style=flat-square&color=blue" alt="PyPI" /></a>
  <a href="https://huggingface.co/AiRukua/Kilat2.0-150M-MoE-Base"><img src="https://img.shields.io/badge/HuggingFace-Kilat2.0--150M--MoE--Base-FFD21E?style=flat-square" alt="Hugging Face" /></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square" alt="Python 3.10+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.0+" /></a>
  <a href="https://github.com/Airukua/Kilat/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square" alt="License: Apache 2.0" /></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> |
  <a href="#train-from-scratch">Train From Scratch</a> |
  <a href="#architecture">Architecture</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#pretrained-model">Pretrained Model</a> |
  <a href="https://github.com/Airukua/Kilat/tree/main/docs">Docs</a>
</p>

Kilat is built for **training language models from scratch with maximum VRAM efficiency**—from single GPUs to multi-GPU DDP clusters. It combines linear-time **Global Exponential Decay** layers with **Latent Multi-Head Attention (MLA)** and optional **DeepSeekMoE** feed-forward blocks, cutting KV-cache size and peak training VRAM without sacrificing throughput.

## Installation

Kilat is tested on Python 3.10+ and PyTorch 2.0+ (CUDA enables the Triton kernels):

```bash
pip install kilat
# or with uv
uv add kilat
```

For local development from source:

```bash
git clone https://github.com/Airukua/Kilat.git
cd Kilat
pip install -e ".[dev]"
```

Optional extras: `kilat[integrations]` (PEFT, TRL, FastAPI serving), `kilat[benchmark]`, `kilat[reporting]`.

## Train From Scratch

Verify your environment on CPU, profile GPU VRAM, and launch a pre-training run from a YAML preset (any field can be overridden via `--set`):

```bash
# 1. Verify mathematical & security invariants on CPU (< 5s)
kilat verify --config configs/debug_cpu.yaml --full

# 2. Profile VRAM and select optimal micro-batch + selective recomputation
kilat profile --config configs/small_moe.yaml --optimize

# 3. Pre-train a hybrid MoE model from scratch
kilat train --config configs/small_moe.yaml \
  --set training.max_steps=10000 \
  --set training.output_dir=./checkpoints/my_moe_model
```

Or define and train a model directly in Python using [`KilatConfig`](https://github.com/Airukua/Kilat/blob/main/docs/model_doc/kilat.md) and `KilatTransformer`:

```python
import torch
from kilat import KilatConfig, KilatTransformer

config = KilatConfig(
    vocab_size=32000,
    n_embd=384,
    n_layer=12,
    n_head=6,
    recall_pattern="macro_synergy",
    ffn_mode="moe",
    num_experts=8,
    active_experts=2,
    num_shared_experts=1,
    use_rope=True,
    rope_head_dim=32,
)
model = KilatTransformer(config)
input_ids = torch.randint(0, config.vocab_size, (2, 128))
outputs = model(input_ids=input_ids, labels=input_ids)
outputs.loss.backward()
```

## Pretrained Model

[**`AiRukua/Kilat2.0-150M-MoE-Base`**](https://huggingface.co/AiRukua/Kilat2.0-150M-MoE-Base) is a 151.5M-parameter (66.5M active per token) hybrid MoE base model trained from scratch on 10B tokens of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) at 2,048-token context (Apache 2.0).

It can be loaded directly with `transformers` without installing `kilat`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "AiRukua/Kilat2.0-150M-MoE-Base"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

inputs = tokenizer("Photosynthesis is the process by which green plants", return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=60,
    do_sample=True,
    temperature=0.75,
    top_p=0.92,
    top_k=50,
    repetition_penalty=1.18,
    no_repeat_ngram_size=3,
    use_cache=True,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

> **Note:** This is a base completion model, not an instruction-tuned assistant; `repetition_penalty` and `no_repeat_ngram_size` prevent small-model looping.

## Architecture

Each transformer block routes attention heads between two mechanisms controlled by `recall_ratio` and `recall_pattern`:

| Component | Mechanism | Inference State |
| :--- | :--- | :--- |
| **Global Exponential Decay** | Linear-time recurrent scan | Constant per layer, independent of sequence length |
| **Latent MLA** (decoupled RoPE) | Exact attention over compressed joint K/V latent (`latent_dim=96`, `rope_head_dim=32`) | Scales with length (~6× smaller per layer than MHA) |
| **DeepSeekMoE** (optional) | 8 routed experts (top-2) + 1 shared, auxiliary-loss-free bias balancing | 151.5M total capacity, 66.5M active per token |

Layer layouts include `macro_synergy` (alternating Decay and MLA layers, used in the released 150M model), `uniform` (50/50 split within each layer), and `custom`. Layout trade-offs are tracked in [`benchmarking/`](https://github.com/Airukua/Kilat/tree/main/benchmarking).

| 150M Config (`L=12, D=384, H=6`, BF16, batch 1) | Standard MHA | Kilat (`macro_synergy`) |
| :--- | :---: | :---: |
| KV cache at 2,048 tokens | 36.00 MB | **3.01 MB** (12× smaller) |
| KV cache at 8,192 tokens | 144.00 MB | **12.01 MB** (12× smaller; 4× vs 3:1 GQA) |
| Associative recall (MQAR, micro suite) | High | **99.76%** |

## Benchmarks

End-to-end training step (forward, backward, fused AdamW) on an NVIDIA RTX PRO 6000 Blackwell (96 GB), BF16, `N=2048, B=16`:

| Model | Total / Active Params | Throughput | MFU (BF16 dense) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| HF Llama-3 (SDPA) | 114.1M / 114.1M | ~113k tok/s | ~15.4% | ~41.0 GB |
| HF Qwen2 (SDPA) | 114.1M / 114.1M | ~112k tok/s | ~15.2% | ~41.0 GB |
| HF Mistral (SWA) | 114.1M / 114.1M | ~91k tok/s | ~12.4% | ~43.5 GB |
| HF GPT-2 | 126.8M / 126.8M | ~86k tok/s | ~13.0% | ~51.0 GB |
| HF Mixtral (2/8 MoE) | 137.3M / 52.4M | ~130k tok/s | ~8.1% | ~44.6 GB |
| **Kilat Dense** (`macro_synergy`, chunked CE) | **114.0M / 114.0M** | **~255k tok/s** | **~34.6%** | **~12.5 GB** |
| **Kilat MoE** (2/8 + 1 shared) | **151.5M / 66.5M** | **~291k tok/s** | **~23.1%** | **~14.8 GB** |

<p align="center">
  <img src="https://raw.githubusercontent.com/Airukua/Kilat/main/images/kilat_vs_hf_blackwell_suite1.png" alt="Kilat vs Hugging Face throughput and VRAM on RTX PRO 6000 Blackwell (BF16)" width="820" />
</p>

At `N=4096, B=8`, Kilat MoE sustains ~275k tok/s in ~15 GB, compared to HF Mixtral (~127k tok/s, ~45 GB) and HF Llama-3 (~108k tok/s, ~41 GB). Memory efficiency comes from single-pass chunked linear cross-entropy, Triton chunked decay scan, compressed MLA cache, and fused 3D MoE dispatch without gradient checkpointing.

<p align="center">
  <img src="https://raw.githubusercontent.com/Airukua/Kilat/main/images/kilat_vs_hf_blackwell_suite3.jpg" alt="Kilat vs Hugging Face context scaling on RTX PRO 6000 Blackwell (BF16)" width="820" />
</p>

> **Methodology.** `MFU = 6 × active_params × tok/s ÷ 503.8 TFLOPS` (Blackwell dense BF16 peak, FP32 accumulate; tied `lm_head` counted once, quadratic attention FLOPs excluded). Values marked `~` are read from the benchmark plots as of commit [`8cb9ce1`](https://github.com/Airukua/Kilat/blob/8cb9ce1eb1cac0fbb881235f92216191b46a9ca6/notebooks/kilat_vs_hf_benchmark_marimo.py). Config-driven benchmarks (FineWeb-Edu time-to-quality with a shared tokenizer, CE precision agreement, memory scaling) live in [`benchmarking/`](https://github.com/Airukua/Kilat/tree/main/benchmarking).

## CLI & Training

```bash
# Run pre-flight verification on CPU (synthetic data, small model)
kilat verify --config configs/debug_cpu.yaml --full

# Profile VRAM and select optimal micro-batch + selective recomputation for your GPU
kilat profile --config configs/small_moe.yaml --optimize

# Pre-train from a YAML preset (any field can be overridden via --set)
kilat train --config configs/small_moe.yaml \
  --set training.max_steps=10000 \
  --set training.output_dir=./checkpoints/my_moe_model

# Fine-tune on instruction data (Alpaca, ChatML, or JSONL)
kilat sft --model ./checkpoints/my_moe_model/checkpoint-best \
  --data ./my_instructions.jsonl \
  --output-dir ./checkpoints/my_sft_model \
  --epochs 3 --batch-size 4 --lr 3e-5

# Export checkpoint to Hugging Face format (safetensors + modeling code)
kilat export-hf \
  --checkpoint ./checkpoints/my_moe_model/checkpoint-best \
  --output ./checkpoints/my_moe_model_hf
```

### Notebooks

| Notebook | Purpose | Environment |
| :--- | :--- | :--- |
| **General Pre-training** | Train Dense or MoE models from scratch with assurance gates | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/pretraining/general_pretraining.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/pretraining/general_pretraining.py) |
| **Dense Pre-training** | Tier 1 single-GPU Dense (SwiGLU) pre-training | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/pretraining/dense_pretraining.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/pretraining/dense_pretraining.py) |
| **Supervised Fine-Tuning** | Prompt-masked instruction tuning (`KilatSFTTrainer`) | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/post_training/supervised_fine_tuning.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/post_training/supervised_fine_tuning.py) |
| **PEFT LoRA** | LoRA training with `peft` and `merge_and_unload()` | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/post_training/peft_lora_fine_tuning.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/post_training/peft_lora_fine_tuning.py) |
| **Sample: 150M MoE Relay** | Resume 100B-token FineWeb-Edu runs across 12 h sessions | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/moe_150m_relay.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/samples/moe_150m_relay.py) |
| **Sample: 500M MoE Relay** | 500M MoE on 30B/60B FineWeb-Edu tokens | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/moe_500m_relay.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/samples/moe_500m_relay.py) |
| **Sample: 150M SFT + RPO-DPO** | Post-train the 150M base checkpoint into an instruct model | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/instruct_150m_sft_dpo.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/samples/instruct_150m_sft_dpo.py) |
| **Sample: 150M Inference** | Run `Kilat2.0-150M-MoE-Base` / `Instruct` via `transformers` | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/inference_150m_pretrained.ipynb) / [Marimo](https://github.com/Airukua/Kilat/blob/main/notebooks/marimo/samples/inference_150m_pretrained.py) |

See [`configs/README.md`](https://github.com/Airukua/Kilat/blob/main/configs/README.md) and [`notebooks/README.md`](https://github.com/Airukua/Kilat/blob/main/notebooks/README.md) for preset details.

## Assurance & Security

Kilat includes pre-flight mathematical gates and an active fault-injection suite (`kilat chaos`) to catch silent training failures (detached gradients, causal leaks, FP16 underflow/overflow, MoE router collapse, corrupt checkpoint resumes):

```bash
kilat verify --config configs/small_moe.yaml
kilat chaos -s all
kilat chaos -s hf
```

Checkpoints are written atomically with a SHA-256 manifest and full RNG state, and serialized artifacts are loaded with `torch.load(..., weights_only=True)`. CI enforces Ruff SAST, Semgrep custom rules, CodeQL, Gitleaks, `pip-audit`, license compliance, ModelScan, CycloneDX SBOMs, and PyPI distribution artifact audits (see [`SECURITY.md`](https://github.com/Airukua/Kilat/blob/main/SECURITY.md)).

## Project Status & Structure

| Item | Status |
| :--- | :--- |
| 150M base model (10B tokens) | Released on Hugging Face |
| 150M MoE (100B tokens, FineWeb-Edu) | Pre-training in progress (relay) |
| 500M MoE (60B tokens, FineWeb-Edu) | Pre-training in progress (relay) |
| 150M instruct ([`Kilat2.0-150M-MoE-Instruct`](https://huggingface.co/AiRukua/Kilat2.0-150M-MoE-Instruct)) | SFT + RPO-DPO (`notebooks/marimo/samples/instruct_150m_sft_dpo.py`) |
| Layer layout study (macro vs micro, MLA ratio) | Ongoing in `benchmarking/` |
| INT8 / INT4 quantization | Not implemented |

```text
Kilat/
├── src/kilat/
│   ├── cli.py            # kilat prepare-data | verify | profile | train | sft | generate | export-hf | chaos
│   ├── models/           # KilatTransformer, Global Decay, Latent MLA, DeepSeekMoE, Triton kernels
│   ├── engine/           # Trainer, SFT trainer, VRAM optimizer, atomic checkpoints, relay
│   ├── data/             # Datasets, collator, tokenizer, memmap / llm.c .bin loaders
│   ├── inference/        # Generation, hybrid cache, Hugging Face Hub export templates
│   ├── integrations/     # Hugging Face AutoModel, PEFT LoRA, TRL, OpenAI-compatible serving
│   ├── assurance/        # Pre-flight gates (G0-G6) and chaos saboteur (C-01..C-08, HFC-01..HFC-08)
│   ├── benchmarking/     # Config-driven benchmark and ablation runners
│   └── distillation/     # Knowledge distillation losses
├── configs/              # Model/training presets, benchmark and certification configs
├── notebooks/            # Jupyter/Colab and Marimo notebooks (pretraining, post-training, samples)
├── benchmarking/         # Molab and Colab benchmark entrypoints
├── security/             # Custom Semgrep rules for Kilat security contracts
├── tests/                # Unit, invariant, integration, fuzz, and chaos tests
└── docs/                 # User guides, model reference, and CLI documentation
```

## Contributing & License

Pull requests and issue reports are welcome. Please review [`CONTRIBUTING.md`](https://github.com/Airukua/Kilat/blob/main/CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](https://github.com/Airukua/Kilat/blob/main/CODE_OF_CONDUCT.md) before submitting changes.

Licensed under the [Apache 2.0 License](https://github.com/Airukua/Kilat/blob/main/LICENSE).

## Citation

If you use Kilat in your research or applications, please cite it using the BibTeX entry below:

```bibtex
@misc{rukua2026kilat,
  author       = {Rukua, Abdul Wahid},
  title        = {Kilat: Kernelized Lightweight Attention Transformer with Hybrid Macro-Synergy and Sparse MoE},
  year         = {2026},
  version      = {2.0.2},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  url          = {https://github.com/Airukua/Kilat},
  howpublished = {\url{https://github.com/Airukua/Kilat}},
  license      = {Apache-2.0}
}
```

**Author:** Abdul Wahid Rukua — [Hugging Face](https://huggingface.co/AiRukua) · [GitHub](https://github.com/Airukua) · [LinkedIn](https://www.linkedin.com/in/abdul-wahid-rukua/)
