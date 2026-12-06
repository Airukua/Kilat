# Quick Tour

This guide walks through the full workflow for **training an LLM from scratch** with Kilat—preparing tokenized memmap data, running pre-flight verification, pre-training on CPU or GPU, and exporting or loading a checkpoint.

## 1. Prepare a Tokenized Dataset (`kilat prepare-data`)

Kilat trains on zero-copy binary memmap shards (`.bin` / `.npy`) paired with a `.meta.json` SHA-256 manifest. Convert a `.jsonl`, `.parquet`, or `.txt` corpus into a memmap shard:

```bash
kilat prepare-data \
  --input ./data/corpus.jsonl \
  --output ./data/train.bin \
  --tokenizer byte \
  --text-key text \
  --dtype uint16 \
  --append-eos
```

Use `--tokenizer <hf-name-or-path>` for a Hugging Face or SentencePiece tokenizer, or `--tokenizer byte` for offline byte-level testing. For quick smoke tests without any local dataset, `configs/debug_cpu.yaml` uses `dataset_format: synthetic`.

## 2. Verify Invariants Before Training (`kilat verify`)

Run Gate 0 (security) and Gates 1–6 (initial loss unbiasedness, analytical gradient flow, causal isolation, data integrity, stability) before spending GPU hours:

```bash
kilat verify --config configs/debug_cpu.yaml --full
```

## 3. Profile VRAM and Pre-Train From Scratch (`kilat profile` & `kilat train`)

Profile activation memory on your GPU and find the best `(micro_batch, gradient_accumulation_steps)` pair, then launch training from a YAML preset in [`configs/`](../../configs/README.md):

```bash
# Optional: estimate VRAM breakdown and optimize micro-batch size
kilat profile --config configs/small_moe.yaml --optimize

# Pre-train from scratch (any YAML field can be overridden via --set or --override)
kilat train --config configs/small_moe.yaml \
  --set dataloader.train_data_path=./data/train.bin \
  --set training.max_steps=1000 \
  --set training.output_dir=./checkpoints/quickstart_moe
```

By default, `kilat train` runs a fast Gate 1 preflight check before training and attaches `FlightRecorderCallback` for runtime telemetry. Pass `--skip-preflight` to bypass the preflight probe.

## 4. Build and Train `KilatTransformer` in Python

```python
import torch
from kilat import (
    KilatConfig,
    KilatTrainer,
    KilatTransformer,
    MainConfig,
    build_dataloaders_from_config,
)

# Load a YAML preset (or construct KilatConfig directly)
cfg = MainConfig.from_yaml("configs/debug_cpu.yaml")
model = KilatTransformer(cfg.model)
train_loader, eval_loader = build_dataloaders_from_config(cfg)

trainer = KilatTrainer(
    model=model,
    args=cfg.to_training_arguments(),
    train_dataloader=train_loader,
    eval_dataloader=eval_loader,
)
state = trainer.train()
print(f"Finished at global step {state.global_step}")
```

## 5. Generate & Export to Hugging Face Format

```bash
# Run local autoregressive generation from a checkpoint
kilat generate \
  --checkpoint ./checkpoints/quickstart_moe/checkpoint-best \
  --prompt "Photosynthesis is the process by which" \
  --max-new-tokens 64 \
  --do-sample --temperature 0.75 --top-p 0.92

# Export to standalone Hugging Face layout (model.safetensors + config.json + modeling code)
kilat export-hf \
  --checkpoint ./checkpoints/quickstart_moe/checkpoint-best \
  --output ./checkpoints/quickstart_moe_hf
```

## 6. Load the Pretrained 150M Checkpoint with `transformers`

To try a checkpoint already trained with Kilat ([`AiRukua/Kilat2.0-150M-MoE-Base`](https://huggingface.co/AiRukua/Kilat2.0-150M-MoE-Base), 10B FineWeb-Edu tokens) directly in `transformers`:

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

inputs = tokenizer(
    "Photosynthesis is the process by which green plants",
    return_tensors="pt",
).to(model.device)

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

> [!NOTE]
> `AiRukua/Kilat2.0-150M-MoE-Base` is a base completion model, not an instruction-tuned assistant. Setting `repetition_penalty` and `no_repeat_ngram_size` prevents small-model looping.

## Next Steps

- [Installation](./installation.md) — Optional extras (`serving`, `integrations`, `benchmark`, `reporting`, `dev`) and CUDA/Triton setup.
- [Kilat Model Reference](../model_doc/kilat.md) — `KilatConfig`, `KilatTransformer`, saving/loading, and architecture options.
- [Training & SFT Guide](../guides/training_and_sft.md) — `KilatTrainer`, `KilatSFTTrainer`, `TrainingArguments`, DDP, and checkpointing.
- [Inference & Serving](../guides/inference_and_serving.md) — `TextGenerator`, `GenerationConfig`, HF export, and OpenAI-compatible FastAPI serving.
- [CLI Reference](../guides/cli_reference.md) — Complete flag reference for all 9 `kilat` subcommands.
