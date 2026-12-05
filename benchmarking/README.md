# Kilat benchmarks

Notebooks only. All logic lives in `kilat.benchmarking` and every experiment number lives in
`configs/benchmark/*.yaml`. Two questions, kept apart:

- **Full benchmark (public):** how does Kilat compare with architectures people actually use — GPT-2/3
  ("Transformer"), Llama 3 ("Transformer++": RoPE θ=500k, SwiGLU, RMSNorm, GQA 4:1) and Mixtral (sparse MoE)?
  It runs the tests from the John6666 L4 evaluation for every model: §1 throughput/memory with standard vs
  chunked CE, §2–3 loss agreement including FP16, §4 component numerics, §6 time-to-quality on FineWeb-Edu with
  a common GPT-2 tokenizer.
- **Topology ablation (internal):** which Kilat layer layout to use. MQAR (Zoology) and the stability metrics
  live here only.

Goal: fair, reproducible evidence — not to make Kilat win.

| Notebook | Runs on | Config | Phases |
|---|---|---|---|
| `colab_quick_benchmark.ipynb` | Colab (free T4) | `quick.yaml` | CE agreement + throughput in FP16 (1×1024), component numerics. Exploratory only. |
| `molab_full_benchmark.py` | molab (96 GB) | `full.yaml` | Kilat vs GPT-2 / Llama 3 / Mixtral: time-to-quality (per-model LR sweep + 3 seeds), CE ablation, memory scaling, component numerics |
| `molab_topology_ablation.py` | molab (96 GB) | `ablation.yaml` | MQAR on 8-layer topologies: presence / ratio / placement / micro vs macro, stability |
| `molab_mla_investigation.py` | molab (96 GB) | `mla_investigation.yaml` | Why all-MLA scores low on MQAR: analyze an existing sweep (no training), LR sweep 1e-4..3e-3, MLA latent 32/64/96/128 vs `llama_mha`; reports in `docs/research/mqar_mla_investigation/` |

## Full benchmark: models (`full.yaml` → `models`)

All ~124M width (GPT-2 small), vocab 50257, tied embeddings, no dropout:
`kilat_dense` (Macro-Synergy, dense FFN), `gpt2`, `llama3`, `kilat_moe` (8 experts, top-2 + 1 shared) and
`mixtral` (8 experts, top-2). Time-to-quality compares the dense models (`kilat_dense`, `gpt2`, `llama3`):
each model gets its own LR from a sweep on val (one seed), then 3 seeds at that LR are scored on a disjoint
test split. CE and memory phases cover all five.

| John6666 L4 | Phase | Output |
|---|---|---|
| §1 throughput, peak memory, standard vs chunked CE | `run_ce_phase` | `ce_throughput.csv` |
| §2–3 common loss across backbones, FP16 agreement | `run_ce_phase` | `ce_agreement.csv` |
| §4 Decay vs FP64; Kilat attention BF16/FP16 vs FP32 at recall 0/0.5/1; cache vs full; causal prefix | `run_component_numerics_phase` | `component_numerics.csv` |
| §6 NLL vs tokens and GPU time, common tokenizer | `run_time_to_quality_phase` | `ttq_results.csv` |
| §7 HF export left-padding mismatch | — | export bug, still open; not a benchmark |

On molab, press **VRAM fit check** first: a few steps per arm at the largest shape report peak GiB, the share
of the 96 GB used and an upper-bound wall time per phase. `full.yaml` and `ablation.yaml` are sized for 96 GB;
MQAR models are small (15–19 GiB per run), so `mqar.parallel_runs` runs several independent runs at once on the
same GPU (spawn pool). Each run seeds itself, so results equal a sequential run; batch, steps and recipe stay the
Zoology values. Keep `parallel_runs` ≤ the smallest `fits_parallel` the fit check reports.
In CE and memory-scaling phases `oom` rows are results.

Set `KILAT_REF` (Colab) or the git ref in the notebook header (molab). The exact installed commit, the config
and the environment are written into every CSV row and `config.json`. To change an experiment, edit the YAML.

## Ablation arms (MQAR)

`all_decay` (`DDDD`), `all_mla` (`MMMM`), `uniform_mixed` (`UUUU`, 50/50 heads in each layer),
`macro_synergy` (`DMDM`, native `recall_pattern="macro_synergy"`), `llama_mha` (HF Llama, MHA: the attention
reference). Any D/M/U string of `n_layer` letters is also an arm.

## What is held constant

Shape (`ArmShape`), production optimizer grouping (`create_optimizer`: no decay on norms, biases, `log_lambda`),
`cosine_with_min_lr` schedule, grad clip, steps, batch, identical data for every arm and seed, BF16 autocast
(FP32 where BF16 is unsupported; never FP16), standard CE on logits.

## MQAR protocol (Zoology)

Data and recipe follow Arora et al., ICLR 2024 (App. E.2 / F.1) and `zoology/data/multiquery_ar.py`: 100k train /
3k test examples, vocab 8192, power-law gaps (`power_a` 0.01), random non-query tokens, 2 layers, AdamW wd 0.1,
10 % linear warmup, LR `logspace(-4, -2, 4)`, 64 epochs; Exp 1 lengths 64–512 at KV = N/16 and Exp 2 KV 8–64 at
N = 256. Deviations (4 heads, val split for LR choice, 3 seeds, batch 256 from the repo config; ablation: 8 layers,
16 epochs, Wortsman LR grid) are listed in each YAML.

## Numerical stability (every MQAR run)

| Metric | Source | Definition |
|---|---|---|
| `loss_spike_score`, `grad_spike_score` | OLMo 2 (arXiv 2501.00656) | % of steps ≥ 7 std from the rolling mean of the previous 1000 |
| `lr_sensitivity` | Wortsman et al. (arXiv 2309.14322) | E_η[min(ℓ(η), ℓ0)] − ℓ* over the LR sweep; diverged = ℓ0 |
| `output_logZ_mean/max` | Wortsman et al. | log-normalizer of the output softmax (output-logit divergence) |
| `max_act`, `max_act_median_ratio`, `n_massive_layers` | Sun et al. (arXiv 2402.17762) | residual-stream \|a\| > 100 and ≥ 1000 × median |
| `m_act_mean` | Qwen Gated Attention (arXiv 2505.06708) | mean over layers of the per-layer max \|a\| |
| `bf16_logit_rel_l2` | — | BF16-autocast vs FP32 logits of the trained model |

Not measured: max attention logit and attention-sink fraction (Wortsman, Qwen): Decay heads have no attention
logits, so they do not compare across topologies.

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

Parameter-budget-matched arms; external efficient baselines (Mamba2,
Gated-DeltaNet hybrids); `pillars/p2_capability.py` still has its own MQAR loop (A1-style weight decay,
`num_kv` tied to `seq_len`) and is not used here.
