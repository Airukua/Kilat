# Kilat benchmarks

Notebooks only. All logic lives in `kilat.benchmarking` and every experiment number lives in
`configs/benchmark/*.yaml`. Goal: decide under fair, reproducible conditions whether Macro-Synergy beats
All Decay, All MLA and Uniform Mixed — not to make it win.

| Notebook | Runs on | Config | Phases |
|---|---|---|---|
| `colab_quick_benchmark.ipynb` | Colab (free T4) | `quick.yaml` | MQAR (1 seed, fixed LR), CE agreement in FP16. Exploratory only. |
| `molab_full_benchmark.py` | molab (96 GB) | `full.yaml` | MQAR (LR sweep + 3 seeds), FineWeb-Edu time-to-quality, CE ablation, memory scaling |
| `molab_topology_ablation.py` | molab (96 GB) | `ablation.yaml` | 8-layer topologies: presence / ratio / placement / micro vs macro |

On molab, press **VRAM fit check** first: a few steps per arm at the largest shape report peak GiB, the share
of the 96 GB used and an upper-bound wall time per phase. `full.yaml` and `ablation.yaml` are sized for 96 GB;
an `oom` row there means lower `batch_size` in the YAML. In CE and memory-scaling phases `oom` rows are results.

Set `KILAT_REF` (Colab) or the git ref in the notebook header (molab). The exact installed commit, the config
and the environment are written into every CSV row and `config.json`. To change an experiment, edit the YAML.

## Arms

`all_decay` (`DDDD`), `all_mla` (`MMMM`), `uniform_mixed` (`UUUU`, 50/50 heads in each layer),
`macro_synergy` (`DMDM`, native `recall_pattern="macro_synergy"`), `llama_mha` (HF Llama, MHA: the attention
reference). Any D/M/U string of `n_layer` letters is also an arm.

## What is held constant

Shape (`ArmShape`), production optimizer grouping (`create_optimizer`: no decay on norms, biases, `log_lambda`),
`cosine_with_min_lr` schedule, grad clip, steps, batch, identical data for every arm and seed, BF16 autocast
(FP32 where BF16 is unsupported; never FP16), standard CE on logits.

## Validation before any training (`make_mqar_splits` raises)

Label equals the value of the key at its position (no double shift); query count per example equals
`kv_pairs`; analytical oracle is 100 % accurate; zero val/test examples also appear in train.

## Reporting rules

Failed runs are written with their error, never dropped. Verdict vs `verdict.reference_arm`:
`insufficient seeds` if fewer than `verdict.min_seeds` ok runs; `inconclusive` if |Δmean| ≤ the larger seed std;
otherwise the better arm (accuracy: higher; NLL: lower). Each conclusion is labelled supported / preliminary /
inconclusive / not tested. One synthetic task or one short run never supports "universally better".

## Audit of the previous benchmark (`kilat_benchmarks.py`, removed)

| # | Finding | Fix |
|---|---|---|
| A1 | `AdamW(model.parameters())` decayed `log_lambda` (λ = sigmoid, 0.9 → 0.5): penalised only Decay arms | production `create_optimizer` for every arm |
| A2 | 2,048 MQAR train examples, 31 epochs: memorisation | `n_train` ≥ 100k, `epochs_over_train` recorded |
| A3 | one seed, one LR for all families | LR sweep on val split, ≥ 3 seeds on test split |
| A4 | 2 of 4 MQAR configs: length and KV count confounded | full 2 × 2 grid |
| A5 | key→query distance grows with length (37.7 → 74.0 tokens) | accuracy per distance bin + difficulty table |
| A6 | Llama init / RoPE differ from Kilat | documented; Llama is a reference, not a controlled arm |
| A7 | parameter counts differ by mechanism (up to 25 % non-embedding) | reported per run, not forced equal |
| A8 | time-to-quality fell back to random tokens on download failure, unpinned revision | pinned revision, raises on failure |
| A9 | analytical KV bytes hard-coded `n_head=4`, ignored recurrent state | measured bytes of the returned cache |

## Not covered

Parameter-budget-matched arms; per-arm LR sweep for time-to-quality; external efficient baselines (Mamba2,
Gated-DeltaNet hybrids); `pillars/p2_capability.py` still has its own MQAR loop (A1-style weight decay,
`num_kv` tied to `seq_len`) and is not used here.
