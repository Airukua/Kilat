# Kilat Documentation

Welcome to the **Kilat** documentation—a PyTorch framework for training, verifying, and serving sub-quadratic hybrid language models (Global Exponential Decay + Latent MLA + DeepSeekMoE) from scratch with maximum VRAM efficiency, from single GPUs to multi-GPU DDP clusters.

## Get Started

| Guide | Description |
| :--- | :--- |
| [**Quick Tour**](./get_started/quicktour.md) | Prepare tokenized data, verify invariants, pre-train from scratch, export to Hugging Face, or load `AiRukua/Kilat2.0-150M-MoE-Base`. |
| [**Installation**](./get_started/installation.md) | Python/PyTorch/CUDA requirements, optional extras (`serving`, `integrations`, `benchmark`, `reporting`, `dev`), and install verification. |

## Guides & API Reference

| Document | Scope |
| :--- | :--- |
| [**Kilat Model (`KilatTransformer`)**](./model_doc/kilat.md) | Hybrid architecture overview (`macro_synergy`, `uniform`, `custom`), `KilatConfig`, and `KilatTransformer.forward` API reference. |
| [**Training & SFT**](./guides/training_and_sft.md) | Pre-training (`KilatTrainer`), instruction tuning (`KilatSFTTrainer`), `TrainingArguments`, DDP, atomic checkpointing, and PEFT/LoRA. |
| [**Inference, Export & Serving**](./guides/inference_and_serving.md) | `TextGenerator`, `GenerationConfig`, Hugging Face Hub export (`kilat export-hf`), and OpenAI-compatible FastAPI serving (`create_app`). |
| [**CLI Reference**](./guides/cli_reference.md) | Complete flag reference for `kilat verify`, `prepare-data`, `train`, `profile`, `sft`, `generate`, `export-hf`, `chaos`, and `certify`. |
| [**PEFT LoRA Guide**](./integrations/peft_guide.md) | Fine-tuning Kilat models with Hugging Face `peft` and `merge_and_unload()`. |
| [**Configuration Presets**](../configs/README.md) | Tiered YAML presets (`debug_cpu.yaml`, `small_dense.yaml`, `small_moe.yaml`, `pretrain_moe_150m.yaml`, `standard_moe.yaml`) and `--set` overrides. |

## Security

| Document | Scope |
| :--- | :--- |
| [**Security Policy (`SECURITY.md`)**](../SECURITY.md) | Threat model, `weights_only=True` & `safetensors`, `safe_join`, `KILAT_CORS_ORIGINS`, Semgrep, CodeQL, Gitleaks, ModelScan, and SBOMs. |
