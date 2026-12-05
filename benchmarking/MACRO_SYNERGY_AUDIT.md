# Macro-Synergy Benchmark Audit (Phase A)

Audited commit: `5d52403`. Target: `benchmarking/kilat_benchmarks.py::run_capability_suite` and
`run_time_to_quality`, `src/kilat/benchmarking/tasks/mqar.py`, the model and optimizer code they use.
All numbers below were measured, not estimated. `kilat_benchmarks.py` is left unchanged; fixes live in
`macro_synergy_bench.py`.

## Findings

| # | Severity | Finding | Evidence | Fixed in `macro_synergy_bench.py` by |
|---|---|---|---|---|
| A1 | critical | `AdamW(model.parameters(), weight_decay=0.01)` decays **every** parameter, including `log_lambda`. λ = sigmoid(log_lambda) starts at 0.9; decay pulls it toward 0.5 (shorter memory). Production `create_optimizer` excludes it. | `attention.py:90`, `decay.py:48` | `create_optimizer` for every arm: no decay on ndim<2, norms, biases, `log_lambda`. One rule, all arms. |
| A2 | critical | MQAR train set = `batch_size*64` = 2,048 examples; 2,000 steps × 32 = **31 epochs**. Memorisation confounds capacity. | measured | ≥100k fresh examples (molab default 100k / 200k ablation); `epochs_over_train` recorded per run. |
| A3 | high | One seed (42), one LR (2e-3) for all families. A single LR can favour one arm. | code | Per-arm LR sweep on a separate **val** split; final numbers on a held-out **test** split, ≥3 seeds. |
| A4 | high | Only 2 MQAR configs (128/8, 256/16): length and KV count move together. | code | All 4 configs: 128/8, 256/8, 128/16, 256/16. |
| A5 | high | Difficulty changes with length: mean key→query distance 37.7 / 61.1 / 47.6 / 74.0 tokens and query density 0.071 / 0.033 / 0.167 / 0.071 for 128/8, 256/8, 128/16, 256/16. | measured | Accuracy reported in distance bins 1–32 / 33–64 / 65–128 / 129–256 plus a per-config difficulty table. |
| A6 | medium | Llama uses HF init N(0, 0.02) and full-head RoPE; Kilat uses `width_scaled` and 16-dim decoupled RoPE. Cannot be equalised without changing one family. | code | Documented; Llama is a *reference*, not one of the 4 controlled arms. The 4 Kilat arms share init, untied embeddings, RoPE dims. |
| A7 | medium | Parameter counts differ by mechanism (n_embd=128, 4 layers, V=256): total / non-embedding = Llama 722k / 657k, All MLA 681k / 616k, Uniform 648k / 583k, Macro 636k / 571k, All Decay 591k / 525k. | measured | Reported per run (`total_params`, `active_params`, `non_embedding_params`); not forced equal. Param-matched comparison is a separate experiment (not yet implemented). |
| A8 | medium | Time-to-quality (a) silently falls back to **random tokens** if the download fails, (b) downloads without a pinned revision (violates CLAUDE.md), (c) compares Kilat vs Llama/Mixtral, not the 4 topology arms. | code | Pinned revision `a33f75d…`, raises on failure, train shards for training and val shard for validation, all 5 arms. |
| A9 | low | `_kv_bytes_per_token` is analytical, hard-codes `n_head=4` and ignores recurrent state. | code | `inference_state_bytes_at_L`: measured bytes of every tensor in the returned cache (KV, latent KV, recurrent state). |

## Verified correct

- MQAR labels sit at the query-key position and equal that key's value (known-answer check on generated data); no second shift (the suite calls `model(x)` without `labels`, and `compute_causal_loss` does not shift).
- `MQARAnalyticalOracle` scores 100 %; `-100` positions are ignored by loss and accuracy.
- Validation examples are independent of training (0 duplicates in 2,048 vs 2,048; re-checked on every split build).
- Layer layouts: Macro = `[(4,0),(0,4),(4,0),(0,4)]` (Decay, MLA, …), Uniform = 2+2 heads per layer, native `macro_synergy` equals custom `DMDM`.
- Same batch size and supervised tokens (`kv_pairs` per example) for every arm; `width_scaled` with `tie_word_embeddings=False` as config validation requires.

## Not audited

- `induction_heads` / `selective_copying` tasks (outside this protocol).
- MoE-specific behaviour (expert-bias update, router aux loss) beyond the CE agreement check.
