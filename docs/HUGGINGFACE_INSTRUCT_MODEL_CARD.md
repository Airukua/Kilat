---
license: apache-2.0
language:
  - en
base_model: AiRukua/kilat-small-150M
tags:
  - kilat
  - instruct
  - chat
  - sft
  - dpo
  - moe
  - deepseek-moe
  - mixture-of-experts
  - mla
  - latent-attention
  - global-decay
  - sub-quadratic
  - linear-attention
  - text-generation
datasets:
  - HuggingFaceFW/fineweb-edu
  - HuggingFaceTB/smol-smoltalk
  - HuggingFaceH4/ultrafeedback_binarized
pipeline_tag: text-generation
library_name: transformers
inference: true
widget:
  - text: "### User:\nExplain what gravity is in three simple sentences.\n\n### Assistant:\n"
    example_title: "Physics: Gravity"
  - text: "### User:\nWhat is the difference between RAM and storage in a computer?\n\n### Assistant:\n"
    example_title: "CS: RAM vs Storage"
  - text: "### User:\nGive three practical tips to stay focused while studying.\n\n### Assistant:\n"
    example_title: "Tips: Focus"
---

# ⚡ Kilat Small 150M Instruct (SFT + DPO)

<div align="center">

**A 151.5M-Parameter Sub-Quadratic Hybrid Instruct Model (`66.5M` Active / Token)**  
*Full SFT on Smol-SmolTalk + Full DPO on UltraFeedback Binarized*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Base Model: Kilat-150M](https://img.shields.io/badge/Base%20Model-AiRukua%2Fkilat--small--150M-blue.svg)](https://huggingface.co/AiRukua/kilat-small-150M)
[![Parameters: 151.5M Total / 66.5M Active](https://img.shields.io/badge/Parameters-151.5M%20Total%20%7C%2066.5M%20Active-purple.svg)](#architecture--efficiency)
[![Post-Training: Full SFT + DPO](https://img.shields.io/badge/Alignment-Full%20SFT%20%2B%20DPO-green.svg)](#post-training-pipeline--metrics)

</div>

---

## 📌 Overview

**Kilat Small 150M Instruct** (`AiRukua/kilat-small-150M-instruct`) is the instruction-tuned and preference-aligned version of [`AiRukua/kilat-small-150M`](https://huggingface.co/AiRukua/kilat-small-150M) (pre-trained from scratch on 10B tokens of FineWeb-Edu).

Built on the **Kilat v2.0 Macro-Synergy** architecture (**50% $O(1)$ Global Exponential Decay** + **50% Latent MLA** + **DeepSeekMoE Top-2/8 + 1 Shared**), this model weighs only **~303 MB in BF16**, runs inference with **66.5M active parameters per token**, and uses **12.0× smaller KV-cache** than standard MHA (`3.01 MB` at `N=2048`, `B=1` BF16).

Both `config.json` and `generation_config.json` are aligned to GPT-2 EOT (`eos_token_id = 50256`), so responses terminate cleanly without rambling or topic drift.

---

## 💬 Prompt Format (Required)

Always format prompts using the exact `### User:` / `### Assistant:` template used during SFT and DPO:

```text
### User:
Explain what gravity is in three simple sentences.

### Assistant:
```

Optional system prompt and multi-turn history format:

```text
### System:
You are a concise, helpful assistant.

### User:
What is photosynthesis?

### Assistant:
Photosynthesis is the process plants use to convert sunlight, water, and carbon dioxide into chemical energy and oxygen.<|endoftext|>### User:
Where does it happen inside a plant cell?

### Assistant:
```

---

## 🚀 Quickstart & Inference

Install `transformers >= 4.45.0` and PyTorch:

```bash
pip install --upgrade transformers torch accelerate
```

### 1. Single-Turn Instruction Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "AiRukua/kilat-small-150M-instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=dtype,
).to(device).eval()

prompt = "Explain what gravity is in three simple sentences."
formatted = f"### User:\n{prompt}\n\n### Assistant:\n"
inputs = tokenizer(formatted, return_tensors="pt").to(device)

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.15,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

reply = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(reply)
```

### 2. Multi-Turn Chat Loop

```python
history = ""
while True:
    user_msg = input("User: ").strip()
    if not user_msg or user_msg.lower() in {"exit", "quit"}:
        break

    history += f"### User:\n{user_msg}\n\n### Assistant:\n"
    inputs = tokenizer(history, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"Assistant: {reply}\n")
    history += f"{reply}{tokenizer.eos_token}"
```

### 3. Recommended Decoding Parameters

| Parameter | Recommended Value | Notes |
| :--- | :---: | :--- |
| `use_cache` | `True` | Enables $O(1)$ Global Decay state + compressed Latent MLA KV-cache |
| `temperature` | `0.6 – 0.75` | Lower (`0.5–0.6`) for factual QA; `0.7` for general explanations |
| `top_p` | `0.90` | Clips erratic long-tail tokens |
| `top_k` | `50` | Prevents low-probability drift |
| `repetition_penalty` | `1.12 – 1.18` | Prevents phrase loops without hurting fluency |
| `eos_token_id` | `50256` (`<\|endoftext\|>`) | Pre-configured in `config.json` & `generation_config.json` |

### 4. Sample Generation Output

- **Prompt:** `Explain what gravity is in three simple sentences.`
- **Output (`kilat-small-150M-instruct`):**
  > In Three Simple Sentences, Gravity is a fundamental concept that captures the essence of gravity and provides a tangible way to describe how objects behave under different conditions. This principle has far-reaching implications for our understanding of physics and the world around us.

*(Terminated cleanly at `<|endoftext|>` without topic drift.)*

---

## 📊 Post-Training Pipeline & Metrics

Post-training was executed on **1× NVIDIA RTX PRO 6000 Blackwell Server Edition** using FP32 master weights with AMP-BF16 autocast (preventing BF16 ULP underflow at low post-training learning rates), `weight_decay=0.0` on all 1D parameters (`log_lambda`, RMSNorm), and active `bias_free` MoE router updates.

| Stage | Dataset | Samples | Steps | Schedule / LR | Wall Time | Final Verified Metrics |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-Training** *(Base)* | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 10B tokens | 16,954 | WSD (`4e-4`) | ~8.7 h | Eval Loss `~3.0`, **PPL `~20–21`** |
| **Stage 1 — Full SFT** | [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | 39,510 examples (2 epochs, prompt masked `-100`) | 1,234 | Cosine (`3e-5`, 5% warmup) | 10m 48s | **Loss `1.6090` (`PPL 5.00`)** |
| **Stage 2 — Full DPO** | [`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | 14,534 preference pairs (1 epoch, $\beta=0.1$) | 454 | Cosine (`5e-6`, 10% warmup, frozen BF16 ref) | 4m 34s | **DPO Loss `0.6299`**, **Margin `+0.361`**, **Acc `68.8%`** |

Reproducible Marimo notebook: [`notebooks/kilat_150m_sft_dpo_marimo.py`](https://github.com/Airukua/Kilat/blob/main/notebooks/kilat_150m_sft_dpo_marimo.py)

---

## 🏛️ Architecture & Efficiency

| Specification | Value |
| :--- | :--- |
| **Architecture** | Kilat v2.0 Macro-Synergy (50% Global Decay + 50% Latent MLA + DeepSeekMoE) |
| **Total Parameters** | **151,466,340 (~151.5M)** (~303 MB in BF16 `safetensors`) |
| **Active Parameters / Token** | **66,531,684 (~66.5M)** (`56.1%` FFN sparsity) |
| **Layers / Hidden / Heads** | `n_layer=12`, `n_embd=384`, `n_head=6` (`head_dim=64`), `latent_dim=96`, `rope_head_dim=32` |
| **MoE Topology** | `8` routed experts (`Top-2` active) + `1` shared expert (`bias_free` routing) |
| **Context Window** | `2,048` tokens (SFT/DPO trained up to `1,024` tokens) |
| **KV-Cache Footprint (`B=1`, BF16)** | **`3.01 MB`** @ `N=2048` (`9 KB` constant decay + `1.5 KB/tok` MLA — **12.0× smaller vs MHA**) |
| **Tokenizer** | GPT-2 Byte-Level BPE (`vocab_size=50,257`, `eos_token_id=50256`) |

---

## ⚠️ Limitations & Responsible Use

- **Compact 150M Capacity (`66.5M` active):** Intended for lightweight edge experimentation, educational research, and fast local prototyping — not complex multi-step reasoning, math proofs, or production coding tasks.
- **English Primary:** Pre-trained and post-trained primarily on English educational and instructional corpora.
- **Factual Hallucination:** Small models can confidently generate inaccurate statements; always verify factual claims for critical use cases.
- **Safety Alignment:** Aligned only via lightweight DPO on UltraFeedback; do not deploy in high-stakes or unmoderated user-facing environments without additional guardrails.

---

## 📜 License & Citation

Released under the **Apache 2.0 License**.

```bibtex
@misc{kilat2026small150minstruct,
  title  = {Kilat Small 150M Instruct: Sub-Quadratic Hybrid Global Decay + Latent MLA + DeepSeekMoE},
  author = {Airukua},
  year   = {2026},
  url    = {https://huggingface.co/AiRukua/kilat-small-150M-instruct}
}
```
