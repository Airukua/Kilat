<div align="center">

# ⚡ Kilat

**A lightweight framework for training sub-quadratic language models on a single GPU**

*Kilat* (Indonesian: *lightning*) pre-trains, fine-tunes and exports small hybrid LLMs that mix
linear-time decay layers with compressed attention, so long context and training fit on one GPU or a free Colab.

[![Hugging Face: 150M-Kilat-SMALL-10B](https://img.shields.io/badge/🤗%20HuggingFace-150M--Kilat--SMALL--10B-FFD21E?style=flat-square)](https://huggingface.co/AiRukua/150M-Kilat-SMALL-10B)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Assurance & Chaos](https://img.shields.io/badge/Assurance-16%20Chaos%20Gates%20Passed-brightgreen?style=flat-square)](#-how-kilat-catches-silent-training-bugs)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)

<p align="center">
  <img src="https://raw.githubusercontent.com/Airukua/Kilat/main/images/illustration.png" alt="Kilat illustration" width="720" />
</p>

</div>

---

## Contents

1. [Kilat in one minute](#-kilat-in-one-minute)
2. [Install](#-install)
3. [Try the released model](#-try-the-released-model)
4. [How the architecture saves memory](#-how-the-architecture-saves-memory)
5. [Measured results](#-measured-results)
6. [Train your own](#-train-your-own)
7. [How Kilat catches silent training bugs](#-how-kilat-catches-silent-training-bugs)
8. [Project status](#-project-status)
9. [Repository map](#-repository-map)

---

## ⚡ Kilat in one minute

- **What it is**: a PyTorch library + CLI (`kilat train`, `kilat sft`, `kilat export-hf`, `kilat verify`) for
  small language models built from three parts: **Global Exponential Decay** layers (constant-size state,
  no KV cache growth), **Latent MLA** attention (compressed KV cache) and optional **DeepSeekMoE** feed-forward.
- **Why you might care**: the 150M model trains at roughly 2.5× the throughput of an equally sized HF Llama-3
  with about a third of the peak VRAM on the same GPU (see [Measured results](#-measured-results)), and its
  inference cache is about 12× smaller than a standard MHA transformer.
- **What exists today**: a released 150M base model trained on 10B tokens, notebooks to train your own, export
  to Hugging Face `AutoModelForCausalLM`, and a test/assurance suite that guards against silent training bugs.

---

## 📦 Install

Install the `kilat` package first to use the Python API (`kilat.models`, `kilat.engine`) and CLI (`kilat train`, `kilat profile`, `kilat sft`, `kilat export-hf`, `kilat verify`):

```bash
pip install git+https://github.com/Airukua/Kilat.git
```

Or for local development (Python 3.10+, PyTorch 2.0+; CUDA enables the Triton kernels):

```bash
git clone https://github.com/Airukua/Kilat.git
cd Kilat
pip install -e ".[dev]"
```

---

## 💻 Try the released model

[**`AiRukua/150M-Kilat-SMALL-10B`**](https://huggingface.co/AiRukua/150M-Kilat-SMALL-10B): 151.5M parameters
(66.5M active per token), 12 layers, width 384, 8 routed experts (top-2) + 1 shared, trained from scratch on
10B tokens of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), 2,048-token context,
Apache 2.0.

To run inference directly from Hugging Face without installing `kilat` (model code is bundled in the Hub repo):

```bash
pip install torch transformers accelerate huggingface_hub
```

> ⚠️ This is a **base model**, not a chat assistant: it continues factual, educational text. Small base models
> loop without repetition control, so use the sampling settings below.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "AiRukua/150M-Kilat-SMALL-10B"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

inputs = tokenizer("Photosynthesis is the process by which green plants", return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs, max_new_tokens=60, do_sample=True, temperature=0.75, top_p=0.92, top_k=50,
    repetition_penalty=1.18, no_repeat_ngram_size=3, use_cache=True,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Example output:
> *"Photosynthesis is the process by which green plants convert sunlight into energy. The plant can use this
> energy to produce food, especially carbohydrates, as well as photosynthesis. However, while there are many
> other methods for converting light energy into chemical energy..."*

`trust_remote_code=True` runs the Kilat model code shipped in the Hub repository; read it there first if your
environment requires that.

---

## 🧠 How the architecture saves memory

Each attention layer splits its heads between two mechanisms (`model.recall_ratio` = share of MLA heads):

| Part | What it does | Memory at inference |
| :--- | :--- | :--- |
| **Global Exponential Decay** | Linear-time recurrent scan over the sequence | Constant state per layer, independent of length |
| **Latent MLA** (decoupled RoPE) | Exact attention over a low-rank joint K/V latent (`latent_dim=96`, `rope_head_dim=32`) | Grows with length, ~6× smaller per layer than MHA |
| **DeepSeekMoE** (optional) | 8 routed experts (top-2) + 1 shared, loss-free bias balancing | 151.5M capacity, ~66.5M parameters computed per token |

How heads are placed across layers is the **recall pattern**: `macro_synergy` alternates whole Decay and MLA
layers (the released model), `uniform` splits every layer 50/50, `custom` sets a ratio per layer. Which layout
is best is an open question under study in [`benchmarking/`](benchmarking/README.md).

| 150M config (`L=12, D=384, H=6`, BF16, batch 1) | Standard MHA | Kilat (macro_synergy) |
| :--- | :---: | :---: |
| KV cache at 2,048 tokens | 36.00 MB | **3.01 MB** (9 KB decay + 3.00 MB MLA), 12× smaller |
| KV cache at 8,192 tokens | 144.00 MB | **12.01 MB**, 12× smaller (4× vs 3:1 GQA) |
| Associative recall (MQAR, micro certification) | high | **99.76%**, where pure decay stagnates |

---

## 📊 Measured results

End-to-end training step (forward + backward + fused AdamW), NVIDIA RTX PRO 6000 Blackwell 96 GB, BF16,
`N=2048, B=16`:

| Model | Total / active params | Throughput | MFU (BF16 dense) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| HF Llama-3 (SDPA) | 114.1M / 114.1M | ~113k tok/s | ~15.4% | ~41.0 GB |
| HF Qwen2 (SDPA) | 114.1M / 114.1M | ~112k tok/s | ~15.2% | ~41.0 GB |
| HF Mistral (SWA) | 114.1M / 114.1M | ~91k tok/s | ~12.4% | ~43.5 GB |
| HF GPT-2 | 126.8M / 126.8M | ~86k tok/s | ~13.0% | ~51.0 GB |
| HF Mixtral (2/8 MoE) | 137.3M / 52.4M | ~130k tok/s | ~8.1% | ~44.6 GB |
| **Kilat Dense** (macro_synergy, chunked CE) | **114.0M / 114.0M** | **~255k tok/s** | **~34.6%** | **~12.5 GB** |
| **Kilat MoE** (2/8 + 1 shared) | **151.5M / 66.5M** | **~291k tok/s** | **~23.1%** | **~14.8 GB** |

<p align="center">
  <img src="https://raw.githubusercontent.com/Airukua/Kilat/main/images/kilat_vs_hf_blackwell_suite1.png" alt="Kilat vs Hugging Face, Suite 1 on RTX PRO 6000 Blackwell (BF16)" width="820" />
</p>

At `N=4096, B=8`, Kilat MoE runs at ~275k tok/s in ~15 GB, against HF Mixtral ~127k tok/s in ~45 GB and HF
Llama-3 ~108k tok/s in ~41 GB.

<p align="center">
  <img src="https://raw.githubusercontent.com/Airukua/Kilat/main/images/kilat_vs_hf_blackwell_suite3.jpg" alt="Kilat vs Hugging Face, context scaling on RTX PRO 6000 Blackwell (BF16)" width="820" />
</p>

Where the savings come from: single-pass chunked linear cross-entropy (no full logits tensor), the Triton
chunked decay scan, the compressed MLA cache and fused 3D MoE experts. No gradient checkpointing is used.

> **Method and source.** MFU = 6 × active params × tok/s ÷ 503.8 TFLOPS (Blackwell dense BF16 peak, FP32
> accumulate; tied `lm_head` counted once, quadratic attention FLOPs excluded). `~` values are read from the
> charts. These numbers come from the benchmark notebook as of commit `8cb9ce1`
> ([Marimo](https://github.com/Airukua/Kilat/blob/8cb9ce1eb1cac0fbb881235f92216191b46a9ca6/notebooks/kilat_vs_hf_benchmark_marimo.py),
> [Colab](https://github.com/Airukua/Kilat/blob/8cb9ce1eb1cac0fbb881235f92216191b46a9ca6/notebooks/kilat_vs_hf_benchmark_colab.ipynb)).
> The current, config-driven benchmark against GPT-2, Llama 3 and Mixtral (time-to-quality on FineWeb-Edu
> with a shared tokenizer, CE agreement, memory scaling) lives in [`benchmarking/`](benchmarking/README.md).

---

## 🏋️ Train your own

### Notebooks (no local GPU needed)

| Notebook | What you get | Open |
| :--- | :--- | :---: |
| **150M MoE relay pre-training** | 150M MoE on FineWeb-Edu 100B, 12 h molab sessions resumed from a private HF checkpoint repo | [Marimo / molab](notebooks/pretraining/kilat_moe_150m_relay_marimo.py) |
| **500M MoE relay pre-training** | Same scheme, 500M MoE on 30B/60B tokens | [Marimo / molab](notebooks/kilat_moe_500m_relay_marimo.py) |
| **General pre-training** | Small dense or hybrid model from scratch, assurance gates, Hub export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/pretraining/kilat_general_pretraining_colab.ipynb) |
| **SFT** | Instruction tuning with prompt-masked loss | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/post_training/kilat_sft_colab.ipynb) |
| **PEFT LoRA** | LoRA adapters with `peft`, merged back with `merge_and_unload()` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/post_training/kilat_peft_lora_example.ipynb) |
| **150M SFT + DPO** | Turns the 150M base model into the instruct model | [Marimo / molab](notebooks/kilat_150m_sft_dpo_marimo.py) |

More detail per notebook: [`notebooks/README.md`](notebooks/README.md).

### CLI quickstart

```bash
# Check the setup on CPU in seconds (synthetic data, tiny model)
kilat verify --config configs/debug_cpu.yaml --full

# Profile VRAM and auto-pick the fastest micro-batch + selective recompute on your GPU
kilat profile --config configs/small_moe.yaml --optimize

# Pre-train from a preset; any config field can be overridden with --set
kilat train --config configs/small_moe.yaml \
  --set training.max_steps=10000 \
  --set training.output_dir=./checkpoints/my_moe_model

# Instruction-tune (Alpaca, ChatML or JSONL)
kilat sft --model ./checkpoints/my_moe_model/checkpoint-best --data ./my_instructions.jsonl \
  --output-dir ./checkpoints/my_sft_model --epochs 3 --batch-size 4 --lr 3e-5

# Export to Hugging Face format (model.safetensors + remote code + generation_config.json)
kilat export-hf --checkpoint ./checkpoints/my_moe_model/checkpoint-best --output ./checkpoints/my_moe_model_hf
```

Presets and the meaning of each config field: [`configs/README.md`](configs/README.md).

---

## 🛡️ How Kilat catches silent training bugs

A training run can finish without errors and still be wrong: detached gradients, future-token leaks, lost
optimizer state, broken RNG on resume. Kilat ships checks for these:

```bash
kilat verify --config configs/small_moe.yaml   # pre-flight gates: theory, gradients, equivalence, resumption
kilat chaos -s all                             # inject training faults C-01..C-08 and confirm they are caught
kilat chaos -s hf                              # Hugging Face integration faults HFC-01..HFC-08
```

- **C-01..C-08**: silent autograd detachment, causal future leak, cross-batch reshape, FP16 overflow storm,
  decay horizon singularity, MoE router collapse, poisoned batch, preemption during checkpoint save.
- **HFC-01..HFC-08**: foreign `DynamicCache` injection, config schema drift, adversarial sampling parameters,
  asymmetric left padding, PEFT LoRA gradient isolation, streaming cancellation across threads.

Checkpoints are written atomically with a SHA-256 manifest and full RNG state; untrusted artefacts are loaded
with `torch.load(weights_only=True)` only (see [`SECURITY.md`](SECURITY.md)).

---

## 🧭 Project status

| Item | Status |
| :--- | :--- |
| 150M base model, 10B tokens | Released on the Hub |
| 150M instruct model (SFT + DPO) | Recipe in `notebooks/kilat_150m_sft_dpo_marimo.py` |
| 500M MoE, 60B tokens | Pre-training in progress (relay) |
| 150M MoE, 100B tokens | Notebook and config ready |
| Layer layout study (macro vs micro mixing, MLA share) | Ongoing, [`benchmarking/`](benchmarking/README.md) |
| INT8 / INT4 quantization | Not implemented |

---

## 📁 Repository map

```text
Kilat/
├── src/kilat/
│   ├── cli.py            # kilat train | sft | generate | export-hf | verify | chaos
│   ├── models/           # KilatTransformer: Global Decay, Latent MLA, DeepSeekMoE, Triton kernels
│   ├── engine/           # Trainer, SFT trainer, optimizer, atomic checkpoints, relay sessions
│   ├── data/             # Datasets, collator, tokenizer, memmap / llm.c .bin loaders
│   ├── inference/        # Generation, hybrid cache, Hugging Face export and Hub templates
│   ├── integrations/     # Hugging Face AutoModel, PEFT LoRA, TRL, OpenAI-compatible serving
│   ├── assurance/        # Pre-flight gates and chaos saboteur
│   ├── benchmarking/     # Benchmark phases used by benchmarking/ notebooks
│   └── distillation/     # Knowledge distillation losses
├── configs/              # Training presets; benchmark/ and certification/ configs
├── notebooks/            # pretraining/, post_training/ (see notebooks/README.md)
├── benchmarking/         # Benchmark and ablation notebooks (molab, Colab)
├── tests/                # ~380 unit, invariant, integration and chaos tests
├── docs/                 # Math spec, architecture and assurance plans, model cards
└── tools/                # Maintenance scripts
```

---

## 🤝 Contributing & Community

Contributions are very welcome! Whether you are implementing new attention kernels, optimizing memory efficiency, improving documentation, or adding chaos scenarios:

- Please read our [**Contributing Guide**](CONTRIBUTING.md) to understand our 5 Golden Invariants, code standards, and verification workflow.
- All participants must adhere to our [**Code of Conduct**](CODE_OF_CONDUCT.md).

---

## 📄 License & Citation

Kilat is licensed under the **Apache 2.0 License**. See [LICENSE](LICENSE) for details.

> Kilat is built to be shared. Anyone is welcome to use, study, modify, and build upon it, including for commercial purposes. You don't owe me payment for using my work, but please respect the effort behind it. Preserve the original attribution, acknowledge the project, and never claim someone else's work as your own.

```bibtex
@misc{kilat2026,
  author = {Abdul Wahid Rukua},
  title  = {Kilat: Kernelized Lightweight Attention Transformer with Hybrid Macro-Synergy and Sparse MoE},
  year   = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Airukua/Kilat}}
}
```

---

## 👤 Author & Community

**Abdul Wahid Rukua** — AI/ML Engineer  
*Focus: Efficient Sequence Modeling, Lightweight LLMs, and Sub-Quadratic Architectures.*

[![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-AiRukua-FFD21E?style=flat-square)](https://huggingface.co/AiRukua)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-abdul--wahid--rukua-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/abdul-wahid-rukua/)
[![GitHub](https://img.shields.io/badge/GitHub-Airukua-181717?style=flat-square&logo=github)](https://github.com/Airukua)
