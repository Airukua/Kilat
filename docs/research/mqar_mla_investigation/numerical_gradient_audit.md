# Numerical and gradient audit: all-MLA recall at the MQAR shape

Question: can an implementation error explain the low all-MLA (`MMMMMMMM`) MQAR accuracy?
Shape under test (from `configs/benchmark/mla_investigation.yaml`): `n_embd 128`, `4` heads, `Dh = 32`,
`Rd = 16` (one RoPE key shared by all heads), latent `32`, `recall_ratio 1.0` (no Decay heads).

Tests: `tests/unit/models/test_mqar_mla_numerics.py`. Measured 2026-12-05, torch 2.15.0+cu132, Triton 3.9.0,
RTX 4050 Laptop (SM 8.9), forward/backward only (no training).

## Which kernel runs where

`fused_recall_attention` (`src/kilat/models/mla.py`) picks the kernel from `Dh + Rd`:

| Situation in the benchmark | Path at `Dh + Rd = 48` |
|---|---|
| Training step (grad enabled) | `F.scaled_dot_product_attention` on `[Q_sem ‖ Q_rope]`, `[K_sem ‖ K_rope]`, `V` zero-padded to 48 (`Dh + Rd <= 128` prefers SDPA backward) |
| `evaluate_mqar` (`no_grad`, BF16, CUDA) | Triton `triton_flash_mla` forward |
| CPU | SDPA (math backend) |

On CUDA, Flash and memory-efficient SDPA backends both accept head dim 48 in BF16 (checked).
So training and evaluation run **different kernels**, and each is checked on its own below.

## Results

| Check | Path | Reference | Result | Pass |
|---|---|---|---|---|
| Forward, full layer | SDPA, FP64, CPU, N=64 | naive `softmax(QKᵀ/√(Dh+Rd) + causal)·V`, same weights | max abs diff 2.8e-16 | yes |
| Gradients: input + all 7 weight tensors | SDPA, FP64, CPU | same reference, autograd | max abs diff 1.4e-14 | yes |
| Nonzero gradients | SDPA, FP64 | — | all 8 nonzero (smallest max \|g\| = 1.35) | yes |
| No NaN/Inf | SDPA FP64 and BF16 | — | all finite | yes |
| Causal masking | SDPA, FP64 | grad of output t=20 wrt inputs | inputs 21..63 and the other batch row get exactly 0; inputs 0..20 nonzero | yes |
| Forward, BF16 autocast (benchmark precision) | SDPA, CUDA, N=256 | FP32 reference | cosine 0.999986 | yes |
| Gradients, BF16 autocast | SDPA, CUDA, N=256 | FP32 reference | min cosine 0.999969 (`k_rope_proj.weight`) | yes |
| Triton forward | `triton_flash_mla`, BF16, N=256, shared K_rope | FP32 reference | max abs diff 6.0e-3 | yes |
| Triton backward (dQ, dK, dV, dQ_rope, dK_rope) | `triton_flash_mla` | FP32 autograd | cosine 0.999997 for all five | yes |

Earlier checks in the same session (full 8-layer `MMMMMMMM` model, untrained): train vs eval logits identical on
CPU; CUDA grad-path (SDPA) vs `no_grad` path (Triton) logits differ by at most 0.004 at logit std 0.088.

## Conclusion

No implementation bug was found in the MLA recall path at this shape. Forward, gradients and causal masking match
an independent reference on the training path (SDPA) and the evaluation path (Triton). Before this audit, the
existing Triton test covered only `Dh = 64, Rd = 32, N = 96`; this shape is now tested too.

Not covered: the decode path (`absorbed_recall_decode`, used only for `N == 1` generation, not in MQAR), and the
other modules (FFN, norms, embedding), which every arm shares. Training dynamics (LR, convergence) and latent capacity
are open questions for `learning_rate_analysis.md` and `mla_capacity_analysis.md`. Those two files and
`combined_results.csv` are generated from the molab run by `kilat.benchmarking.mla_investigation.write_reports`
(notebook `benchmarking/molab_mla_investigation.py`).
