# CLI Reference

All Kilat commands are invoked via `kilat <command> [options]` (or `python -m kilat.cli <command> [options]`).

## `kilat verify`

Run Gate 0 (security & supply chain) and Gates 1–6 pre-training verification, writing `assurance_report.json` and `assurance_report.md`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c`, `--config` | `configs/debug_cpu.yaml` | Path to `MainConfig` YAML file. |
| `-o`, `--output-dir` | `verify_signoff` | Output directory for assurance reports. |
| `--full` | `False` | Also run Stage 7 WSD/muP scaling checks and Stage 8 sign-off. |
| `--keep-going` | `False` | Continue running later gates even if an earlier gate fails. |
| `--memmap-path` | `None` | Optional `.bin`/`.npy` memmap path for Gate 4 on-disk integrity check. |
| `--memmap-dtype` | `uint16` | NumPy dtype of `--memmap-path`. |
| `--allow-train-val-overlap` | `False` | Permit 13-gram overlap between train and validation splits. |
| `--set`, `--override` | `[]` | Repeatable dot-notation override (e.g. `--set training.learning_rate=1e-4`). |
| `-q`, `--quiet` / `--json` | `False` | Suppress banner/progress or emit JSON report to stdout. |

## `kilat prepare-data`

Convert `.parquet`, `.jsonl`, or `.txt` corpora into binary memmap shards (`.bin` / `.npy`) with a `.meta.json` SHA-256 manifest.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--input` | *(required)* | Input file or Parquet directory. |
| `-o`, `--output` | *(required)* | Output `.bin` or `.npy` file path. |
| `--tokenizer` | `byte` | Tokenizer name/path or `byte` for offline `ByteLevelDebugTokenizer`. |
| `--key-name` | `input_ids` | Pre-tokenized integer list column/key name. |
| `--text-key` | `text` | Raw text column/key name. |
| `--dtype` | `uint16` | Storage dtype (`uint16`, `int32`, `int64`). |
| `--append-eos` | `False` | Append tokenizer EOS token ID after each document. |
| `--force` | `False` | Overwrite existing output file. |
| `-q`, `--quiet` / `--json` | `False` | Suppress banner/progress or emit metadata JSON to stdout. |

## `kilat train`

Run deterministic pre-training from a `MainConfig` YAML file with Gate 1 preflight and `FlightRecorderCallback`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c`, `--config` | *(required)* | Path to `MainConfig` YAML file. |
| `--set`, `--override` | `[]` | Repeatable dot-notation config override (e.g. `--set training.max_steps=10000`). |
| `--skip-preflight` | `False` | Skip the fast Gate 1 preflight check before training. |
| `-q`, `--quiet` | `False` | Suppress CLI banner. |

## `kilat profile`

Run 3-level VRAM breakdown, steady-state throughput profiler, and micro-batch optimizer.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c`, `--config` | *(required)* | Path to YAML config file. |
| `--set` | `[]` | Repeatable `key=value` config override. |
| `--optimize` | `False` | Search best `(micro_batch, grad_accum)` for throughput. |
| `--snapshot-out` | `None` | Optional path to dump PyTorch CUDA memory snapshot (`.pickle`). |
| `--json` | `False` | Emit JSON summary to stdout. |

## `kilat sft`

Run Supervised Fine-Tuning (instruction tuning) with automatic prompt loss masking (`-100`).

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m`, `--model` | *(required)* | Base model checkpoint directory. |
| `-d`, `--data` | *(required)* | Instruction dataset file (`.jsonl` / `.json`). |
| `-o`, `--output-dir` | `./checkpoints_sft` | Directory for SFT checkpoints. |
| `--lr` | `3e-5` | Learning rate. |
| `--epochs` | `3` | Number of training epochs. |
| `--max-steps` | `0` | Max optimizer steps (`0` uses epoch mode). |
| `--batch-size` | `4` | Per-device batch size. |
| `--gradient-accumulation-steps` | `4` | Gradient accumulation steps. |
| `--max-seq-length` | `512` | Maximum sequence length. |
| `--warmup-steps` | `20` | Warmup steps. |
| `--weight-decay` | `0.01` | Weight decay. |
| `--precision` | `auto` | `auto`, `bf16`, `fp16`, or `fp32`. |
| `--logging-steps` / `--save-steps` | `10` / `100` | Logging and checkpoint save intervals. |
| `--save-total-limit` | `2` | Maximum periodic checkpoints to keep. |
| `--seed` / `--device` | `42` / `auto` | RNG seed and execution device (`auto`, `cpu`, `cuda`). |

## `kilat generate`

Run autoregressive HybridCache text generation from a local checkpoint directory.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c`, `--checkpoint` | *(required)* | Checkpoint directory. |
| `-p`, `--prompt` | *(required)* | Input text prompt. |
| `--max-new-tokens` | `128` | Maximum tokens to generate. |
| `--temperature` | `1.0` | Sampling temperature. |
| `--top-k` / `--top-p` | `50` / `1.0` | Top-k and nucleus sampling filters. |
| `--repetition-penalty` | `1.0` | Repetition penalty (`1.0` = disabled). |
| `--do-sample` | `False` | Enable stochastic sampling (otherwise greedy). |
| `--device` | `auto` | Execution device (`auto`, `cpu`, `cuda`). |

## `kilat export-hf`

Export a Kilat checkpoint to standalone Hugging Face `AutoModelForCausalLM` layout.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c`, `--checkpoint` | *(required)* | Source Kilat checkpoint directory. |
| `-o`, `--output` | *(required)* | Destination Hugging Face directory. |
| `--config` | `None` | Optional explicit config YAML. |
| `--no-safetensors` | `False` | Write `pytorch_model.bin` instead of `model.safetensors`. |
| `--device` | `cpu` | Export/validation device (`cpu`, `cuda`). |
| `--strict` | `False` | Require strict `state_dict` key matching. |
| `--skip-validation` / `--skip-tokenizer` | `False` | Skip forward parity check or tokenizer export. |

## `kilat chaos` & `kilat certify`

- **`kilat chaos`**: `-s/--scenarios` (`all`, `hf`, or comma-separated IDs `C-01..C-08`), `--seed` (default `42`), `-q/--quiet`, `--json`.
- **`kilat certify`**: `--models` (default `kilat-macro-synergy`), `--pillar` (`all`, `p1`..`p5`), `-c/--config` (default `configs/certification/smoke_test.yaml`), `-o/--output-dir` (default `verify_signoff`), `--device`, `--list-models`, `-q/--quiet`, `--json`.
