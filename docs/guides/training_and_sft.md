# Training & Supervised Fine-Tuning

Kilat provides two training engines—`KilatTrainer` for causal pre-training and `KilatSFTTrainer` for instruction tuning—along with CLI workflows for data preparation, VRAM profiling, distributed training (DDP), and deterministic checkpointing.

## YAML Presets & CLI Pre-Training

Available YAML presets in [`configs/`](../../configs/README.md):

| Preset | Purpose |
| :--- | :--- |
| `configs/debug_cpu.yaml` | Offline CPU smoke training & Gate 0–6 verification (`dataset_format: synthetic`) |
| `configs/small_dense.yaml` | Single-GPU dense hybrid model (Global Decay + Latent MLA + SwiGLU) |
| `configs/small_moe.yaml` | Single-GPU sparse MoE hybrid model |
| `configs/pretrain_moe_150m.yaml` | 150M MoE pre-training configuration (`macro_synergy`) |
| `configs/pretrain_moe_150m_100b.yaml` | 150M MoE 100B-token FineWeb-Edu relay preset |
| `configs/pretrain_moe_500m.yaml` | 500M MoE pre-training configuration |
| `configs/standard_moe.yaml` | Multi-GPU DDP 64-expert DeepSeekMoE preset |

Launch pre-training with dot-notation overrides (`--set` or `--override`, repeatable):

```bash
kilat train --config configs/small_moe.yaml \
  --set dataloader.train_data_path=./data/train.bin \
  --set training.max_steps=10000 \
  --set training.output_dir=./checkpoints/my_moe_model
```

Multi-GPU DistributedDataParallel (DDP):

```bash
torchrun --nproc_per_node=4 -m kilat.cli train --config configs/standard_moe.yaml
```

## Programmatic Pre-Training (`KilatTrainer`)

`MainConfig.from_yaml(...)` loads the full configuration (`model`, `dataloader`, `tokenizer`, `training`) and converts training settings via `cfg.to_training_arguments()`:

```python
from kilat import (
    KilatTrainer,
    KilatTransformer,
    MainConfig,
    build_dataloaders_from_config,
)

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
```

### Key `TrainingArguments` Options

`class kilat.engine.args.TrainingArguments(...)` validates all parameters at construction time:

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `output_dir` | `str` | Directory for checkpoints and `training_state.pt`. |
| `training_mode` | `Literal["steps", "epochs"]` | `"steps"` stops at `max_steps`; `"epochs"` stops at `num_train_epochs`. |
| `learning_rate` | `float` | Peak learning rate for decoupled AdamW. |
| `per_device_train_batch_size` | `int` | Micro-batch size per GPU/CPU process. |
| `gradient_accumulation_steps` | `int` | Micro-batches accumulated per optimizer step. |
| `precision` | `Literal["fp32", "fp16", "bf16"]` | `"fp16"` enables `GradScaler`; `"bf16"` uses `torch.autocast` without a scaler. |
| `scheduler_type` | `str` | `"cosine"` (default), `"linear"`, `"cosine_with_restarts"`, `"cosine_with_min_lr"`, `"polynomial"`, `"constant"`, `"constant_with_warmup"`, `"inverse_sqrt"`, `"wsdlr"`, or `"rex"`. |
| `warmup_steps` | `int` | Linear warmup steps. |
| `weight_decay` | `float` | Decoupled weight decay (automatically excluded from 1D biases, norms, and `log_lambda` decay parameters). |
| `max_grad_norm` | `float` | Global L2 gradient clipping ceiling. |
| `resume_from_checkpoint` | `Optional[str]` | Checkpoint directory path to resume model, optimizer, scheduler, scaler, and RNG states. |
| `save_total_limit` | `Optional[int]` | Max periodic numbered checkpoints to retain (`best`, `final`, and `epoch-N` are preserved). |
| `report_to` | `str \| list[str]` | `"none"`, `"all"`, `"wandb"`, `"tensorboard"`, `"mlflow"`, or `"comet_ml"`. |

## Supervised Fine-Tuning (`kilat sft` & `KilatSFTTrainer`)

`KilatSFTTrainer` extends `KilatTrainer` and automatically wraps raw JSONL files, lists of dictionaries, or `Dataset` objects with `SFTDataCollator` (masking prompt tokens with `-100` so loss is computed only on assistant/response tokens).

### CLI

```bash
kilat sft \
  --model ./checkpoints/my_moe_model/checkpoint-best \
  --data ./my_instructions.jsonl \
  --output-dir ./checkpoints/my_sft_model \
  --epochs 3 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --max-seq-length 512 \
  --lr 3e-5 \
  --precision auto
```

### Python API

> [!IMPORTANT]
> `KilatSFTTrainer` requires a non-`None` `tokenizer` argument (matching the model vocabulary); passing `tokenizer=None` raises `ValueError`.

```python
from kilat import KilatSFTTrainer, KilatTransformer, TrainingArguments
from kilat.data.tokenizer import AutoTokenizer

model = KilatTransformer.from_pretrained("./checkpoints/my_moe_model/checkpoint-best")
tokenizer = AutoTokenizer.from_pretrained("./checkpoints/my_moe_model/checkpoint-best")

args = TrainingArguments(
    output_dir="./checkpoints/my_sft_model",
    training_mode="epochs",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=3e-5,
    precision="bf16",
)

trainer = KilatSFTTrainer(
    model=model,
    args=args,
    train_dataset="./my_instructions.jsonl",
    tokenizer=tokenizer,
    max_seq_length=512,
)
trainer.train()
```

## Checkpointing & Reproducibility

- **Atomic Writes (`atomic_checkpoint=True`)**: Checkpoints are written to a temporary directory and atomically renamed on POSIX filesystems to prevent corrupt files on preemption.
- **Resumption Parity**: Saves model weights (`safetensors` preferred), optimizer states, LR scheduler, AMP `GradScaler`, step counters, callback states, and Python/NumPy/PyTorch/CUDA RNG states in `training_state.pt`.
- **Security**: Writes `checkpoint_manifest.json` with SHA-256 hashes; all checkpoint loads enforce `torch.load(..., weights_only=True)` and `safe_join` on shard weight maps.

## PEFT / LoRA Integration

For LoRA fine-tuning with Hugging Face `peft` and `merge_and_unload()`, see [`docs/integrations/peft_guide.md`](../integrations/peft_guide.md) and [`notebooks/jupyter/post_training/peft_lora_fine_tuning.ipynb`](../../notebooks/jupyter/post_training/peft_lora_fine_tuning.ipynb).
