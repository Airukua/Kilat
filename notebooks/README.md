# Kilat Notebooks

Interactive notebooks for **training Kilat LLMs from scratch** and adapting checkpoints through **post-training**. Both **JupyterLab / Google Colab** (`jupyter/`) and **Marimo / Molab** (`marimo/`) provide full 1:1 parity across **general templates** (`pretraining/`, `post_training/`) and **concrete samples** (`samples/`):

```text
notebooks/
├── jupyter/
│   ├── pretraining/
│   │   ├── general_pretraining.ipynb          # General Dense or MoE pre-training
│   │   └── dense_pretraining.ipynb            # Tier 1 Dense (SwiGLU) pre-training
│   ├── post_training/
│   │   ├── supervised_fine_tuning.ipynb       # Instruction tuning (KilatSFTTrainer)
│   │   └── peft_lora_fine_tuning.ipynb        # LoRA fine-tuning (PEFT)
│   └── samples/
│       ├── moe_150m_relay.ipynb               # Sample: 150M MoE 100B FineWeb-Edu relay
│       ├── moe_500m_relay.ipynb               # Sample: 500M MoE 60B FineWeb-Edu relay
│       ├── instruct_150m_sft_dpo.ipynb        # Sample: 150M SFT + RPO-DPO pipeline
│       └── inference_150m_pretrained.ipynb    # Sample: 150M Base / Instruct inference
└── marimo/
    ├── pretraining/
    │   ├── general_pretraining.py             # General Dense or MoE pre-training
    │   └── dense_pretraining.py               # Tier 1 Dense (SwiGLU) pre-training
    ├── post_training/
    │   ├── supervised_fine_tuning.py          # Instruction tuning (KilatSFTTrainer)
    │   └── peft_lora_fine_tuning.py           # LoRA fine-tuning (PEFT)
    └── samples/
        ├── moe_150m_relay.py                  # Sample: 150M MoE 100B FineWeb-Edu relay
        ├── moe_500m_relay.py                  # Sample: 500M MoE 60B FineWeb-Edu relay
        ├── instruct_150m_sft_dpo.py           # Sample: 150M SFT + RPO-DPO pipeline
        └── inference_150m_pretrained.py       # Sample: 150M Base / Instruct inference
```

## 1. General Templates (`pretraining/` & `post_training/`)

| Stage | Topic | Jupyter / Colab | Marimo / Molab |
| :--- | :--- | :--- | :--- |
| **Pretraining** | General Dense or MoE from scratch | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/pretraining/general_pretraining.ipynb) | [`general_pretraining.py`](./marimo/pretraining/general_pretraining.py) |
| **Pretraining** | Tier 1 Dense (`configs/small_dense.yaml`) | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/pretraining/dense_pretraining.ipynb) | [`dense_pretraining.py`](./marimo/pretraining/dense_pretraining.py) |
| **Post-training** | Supervised Fine-Tuning (`KilatSFTTrainer`) | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/post_training/supervised_fine_tuning.ipynb) | [`supervised_fine_tuning.py`](./marimo/post_training/supervised_fine_tuning.py) |
| **Post-training** | PEFT LoRA (`merge_and_unload()`) | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/post_training/peft_lora_fine_tuning.ipynb) | [`peft_lora_fine_tuning.py`](./marimo/post_training/peft_lora_fine_tuning.py) |

## 2. Concrete Samples (`samples/`)

| Sample | What It Demonstrates | Jupyter / Colab | Marimo / Molab |
| :--- | :--- | :--- | :--- |
| **150M MoE Relay** | 100B-token FineWeb-Edu relay pre-training | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/moe_150m_relay.ipynb) | [`moe_150m_relay.py`](./marimo/samples/moe_150m_relay.py) |
| **500M MoE Relay** | 60B-token FineWeb-Edu relay pre-training | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/moe_500m_relay.ipynb) | [`moe_500m_relay.py`](./marimo/samples/moe_500m_relay.py) |
| **150M SFT + RPO-DPO** | Post-train `150M-Base` into `150M-Instruct` | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/instruct_150m_sft_dpo.ipynb) | [`instruct_150m_sft_dpo.py`](./marimo/samples/instruct_150m_sft_dpo.py) |
| **150M Inference** | Run `Kilat2.0-150M-MoE-Base` / `Instruct` | [Colab](https://colab.research.google.com/github/Airukua/Kilat/blob/main/notebooks/jupyter/samples/inference_150m_pretrained.ipynb) | [`inference_150m_pretrained.py`](./marimo/samples/inference_150m_pretrained.py) |

## 3. Tiered Progression (CPU → Dense → MoE → Multi-GPU)

| Tier | Preset | Architecture | Target Hardware |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Smoke Test** | `configs/debug_cpu.yaml` | Tiny hybrid model + synthetic tokens | CPU (< 5s verification) |
| **Tier 1 — Dense** | `configs/small_dense.yaml` | Global Decay + Latent MLA + SwiGLU Dense | Single GPU (8–16 GB VRAM) |
| **Tier 2 — Sparse MoE** | `configs/small_moe.yaml` | Global Decay + Latent MLA + DeepSeekMoE | Single GPU (12–24 GB VRAM) |
| **Tier 3 — Multi-GPU** | `configs/standard_moe.yaml` | 64-expert DeepSeekMoE with DDP (`torchrun`) | Multi-GPU node |

## 4. How to Run

### JupyterLab & Google Colab (`notebooks/jupyter/`)

```bash
pip install kilat jupyterlab
jupyter lab notebooks/jupyter/
```

On **Google Colab**, click any **Colab** link in the tables above and select **Runtime → Change runtime type → T4 / L4 / A100 GPU**.

### Marimo & Molab (`notebooks/marimo/`)

```bash
pip install kilat marimo

# Interactive editor mode
marimo edit notebooks/marimo/pretraining/general_pretraining.py

# Read-only app mode
marimo run notebooks/marimo/samples/moe_150m_relay.py
```

For relay notebooks that sync checkpoints to a private Hugging Face repository, export your token in the environment (never hardcode it in a notebook):

```bash
export HF_TOKEN="hf_..."
```
