# Macro-Synergy Benchmark Protocol

Goal: decide, under fair and reproducible conditions, whether Macro-Synergy beats All Decay, All MLA and
Uniform Mixed. The goal is not to make Macro-Synergy win. Audit: `MACRO_SYNERGY_AUDIT.md`.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `macro_synergy_bench.py` | (library) | Models, MQAR splits + validation, training, LR sweep, grids, statistics, plots, Phase E/F |
| `macro_synergy_colab.ipynb` | Colab (free T4 OK) | Quick exploratory check: 5 arms × 4 configs × 1 seed, fixed LR, CE agreement incl. FP16 |
| `macro_synergy_marimo.py` | molab (96 GB) | Full protocol: Phase C (sweep + 3 seeds), E (FineWeb), F (CE) |
| `macro_synergy_ablation_marimo.py` | molab (96 GB) | Phase D topology ablation: presence / ratio / placement / micro vs macro, free-form topologies |

## Arms

| Arm | Topology (4 layers) | Note |
|---|---|---|
| `all_decay` | `DDDD` | Global Decay only |
| `all_mla` | `MMMM` | Latent MLA only (not MHA: compressed KV) |
| `uniform_mixed` | `UUUU` | 50/50 heads inside every layer ("micro") |
| `macro_synergy` | `DMDM` | native `recall_pattern="macro_synergy"` |
| `llama_mha` | — | HF Llama, MHA (`num_key_value_heads = n_head`): attention reference |

## Held constant

Width, depth, heads, FFN (`ff_mult` × width, SwiGLU in both families), vocab, init within Kilat
(`width_scaled`, untied), optimizer grouping (`create_optimizer`), AdamW β = (0.9, 0.95), weight decay,
cosine schedule to 5 %, grad-clip 1.0, steps, batch, data (identical splits for all arms and seeds),
batch order per seed, precision (BF16 autocast if supported, else FP32; never FP16), loss
(standard CE on logits).

## Phase C — MQAR

- Configs: (L, KV) ∈ {(128,8), (256,8), (128,16), (256,16)}, vocab 256, power-law gaps (Zoology defaults).
- Splits per config: train 100k, val 2k (LR tuning), test 4k (reporting). Built once and validated:
  label/value alignment, oracle 100 %, zero val/test rows in train.
- LR sweep {3e-4, 1e-3, 3e-3} per arm per config on val, seed 0; pick max val accuracy (tie → lower loss).
- Final: chosen LR, seeds {0, 1, 2}, evaluated on test. Metrics: accuracy, loss, accuracy per
  key→query distance bin, params, measured inference state bytes, GPU time, throughput, peak memory.

## Phase D — Topology ablation (8 layers)

H1 presence (`DDDDDDDD`, `MMMMMMMM`, `DMDMDMDM`), H2 ratio (0/25/50/75/100 % M), H3 placement (7 orders at
50 %), micro vs macro (`UUUUUUUU` vs `DMDMDMDM`), plus user topologies. Same sweep + 3-seed rule.

## Phase E — FineWeb-Edu time-to-quality

`karpathy/fineweb-edu-100B-gpt2-token-shards` at revision `a33f75d78c7f74236fb03754ec1eb3cc77507d64`.
Train from train shards in fixed order, validate on the first 256 × L tokens of the val shard. Defaults:
n_embd 512, 8 layers, 8 heads, L = 1024, batch 32, 4,000 steps (131M tokens), peak LR 1e-3, warmup 100,
cosine to 10 %, weight decay 0.1, 3 seeds, 20 evaluations at identical token budgets. Records updates,
tokens, supervised tokens, GPU time, throughput, peak memory, val NLL and PPL (same tokenizer for all arms).
One shared LR for all arms: a known limitation, see "Not covered".

## Phase F — Chunked CE (separate from architecture)

`run_loss_agreement` (Dense / MoE × Kilat / HF, BF16 and FP16, L ∈ {512, 1024, 2048}): loss difference,
lm_head gradient rel-L2, zero-gradient fraction, **actual AdamW update** rel-L2. Throughput and peak
memory through the existing `run_4cell_benchmark`.

## Statistics and reporting

- Per cell: mean, std, every seed value, `n_ok`, `n_failed`. Failed runs are written to the CSV with the
  error, never dropped.
- Verdict vs reference: `insufficient seeds` if n < 3; `inconclusive` if |Δmean| ≤ the larger seed std;
  otherwise the better arm. Accuracy: higher is better; loss/NLL: lower is better.
- Each conclusion in the final report is labelled: supported / preliminary / inconclusive / not tested.
  One synthetic task or one short run never supports "universally better".

## Outputs

`results/macro_synergy/`: `mqar_lr_sweep.csv`, `mqar_results.csv`, `mqar_summary.csv`, `ttq_results.csv`,
`ce_agreement.csv`, `ce_throughput.csv`, `plots/` (accuracy by arch / seq len / KV pairs / distance,
throughput, peak memory, NLL vs tokens, NLL vs GPU time). Ablation: `results/macro_synergy_ablation/`.
Every CSV row carries `kilat_commit`, versions, GPU and the FineWeb revision. `benchmark_summary.md`
is written from these files after the runs; nothing is filled in beforehand.

## Reproduce

1. Push the commit that contains these files; note its SHA.
2. Colab: open `benchmarking/macro_synergy_colab.ipynb`, set `KILAT_REF` to the SHA, run all.
3. molab: open `benchmarking/macro_synergy_marimo.py` (and `macro_synergy_ablation_marimo.py`), set
   `KILAT_REF`, press the run buttons in order (C1 → C2 → E → F). Ablation: 1 → 2.
4. Local alternative: `uvx marimo edit benchmarking/macro_synergy_marimo.py`.

## Run budget

| Phase | Runs | Note |
|---|---|---|
| C sweep | 5 arms × 4 configs × 3 LRs = 60 | |
| C final | 5 × 4 × 3 seeds = 60 | |
| D | (#topologies + 1) × 4 × (3 + 3); default 15 arms → 360 | the notebook prints the exact count |
| E | 5 × 3 seeds = 15 | each 131M tokens at defaults |

Wall-clock on molab has not been measured yet. On an RTX 4050 laptop, Phase C models ran at 13–26 ms per
step (≈0.4–0.9 min per 2,000-step run); molab should be faster.

## Not covered (known limitations)

- Parameter-budget-matched comparison (A7) is not implemented.
- Phase E uses one LR for all arms; a per-arm LR sweep at this scale is not budgeted.
- External efficient baselines (Mamba2, Gated-DeltaNet hybrids) are not included.
- The FP16 chunked-CE workaround is only checked through update agreement, not long training.
