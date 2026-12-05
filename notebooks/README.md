# Kilat notebooks

Notebooks only drive the library: training logic lives in `kilat` (e.g. `kilat.engine.relay`), model and run
settings live in `configs/`. Benchmarks are separate, in [`../benchmarking/`](../benchmarking/README.md).

| Notebook | Stage | Runs on | What it does |
|---|---|---|---|
| [`pretraining/kilat_moe_150m_relay_marimo.py`](pretraining/kilat_moe_150m_relay_marimo.py) | Pre-training | molab (12 h sessions) | 150M MoE on FineWeb-Edu 100B (`configs/pretrain_moe_150m_100b.yaml`), multi-session with a private HF checkpoint repo |
| [`kilat_moe_500m_relay_marimo.py`](kilat_moe_500m_relay_marimo.py) | Pre-training | molab (12 h sessions) | 500M MoE on FineWeb-Edu 30B/60B (`configs/pretrain_moe_500m.yaml`), same relay scheme |
| [`pretraining/kilat_general_pretraining_colab.ipynb`](pretraining/kilat_general_pretraining_colab.ipynb) | Pre-training | Colab (free T4) | Small dense / hybrid model from scratch, assurance gates, Hub export |
| [`post_training/kilat_sft_colab.ipynb`](post_training/kilat_sft_colab.ipynb) | Post-training | Colab | Supervised fine-tuning with prompt-masked loss |
| [`post_training/kilat_peft_lora_example.ipynb`](post_training/kilat_peft_lora_example.ipynb) | Post-training | Colab | LoRA with `peft`, merge back into the base model |
| [`kilat_150m_sft_dpo_marimo.py`](kilat_150m_sft_dpo_marimo.py) | Post-training | molab | SFT + DPO of the 150M base model into the instruct model |

Two notebooks stay at this level on purpose: the 500M relay is mid-run and fetches its config from this
repository every session, and the Hugging Face model card links the SFT/DPO notebook by path. They move into
`pretraining/` and `post_training/` once those links no longer need the old paths.

## Relay sessions

**150M** (`pretraining/kilat_moe_150m_relay_marimo.py`): fully automatic.

1. Add `HF_TOKEN` (write access) to molab Secrets.
2. Every session: open the notebook and press run. Nothing else to set.
   - It pulls `checkpoint-latest` from your private repo, reads the step and data block stored in it, downloads
     that block of shards and resumes at the exact batch, then moves on to the next block until the time budget.
   - The micro batch is picked from free VRAM at start-up (same effective batch, so same steps and schedule).
   - After each upload, superseded checkpoint files are deleted from the repo, so it stays at one checkpoint.
   - If a session is cut early, the next one resumes from the last saved checkpoint (every 1000 steps).

**500M** (`kilat_moe_500m_relay_marimo.py`): mid-run, keeps its original scheme. Session 1: leave
**session number = 1** and press run. Next session: set **session number + 1** and press run.
