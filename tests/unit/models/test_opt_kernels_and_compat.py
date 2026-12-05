"""
Numerical & Backward-Compatibility BDD Tests for Kilat Group-1 Optimizations:
  - Chunked Parallel Triton Global Decay (BHND & zero-copy BNHD, non-multiple-of-64 N)
  - Fused Triton FlashMLA (shared 1-head and per-head K_rope, causal & batch isolation)
  - Single-Pass Chunked Linear Cross-Entropy (B>1, tied weights, z_loss, empty target C-07)
  - Fused RMSNorm (FP16 |x|=512 overflow guard & FP64 gradcheck) + non-persistent RoPECache
  - Strict checkpoint backward compatibility & bias_update_speed wiring
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from kilat.configs.model_config import KilatConfig
from kilat.configs.training_config import TrainingConfig
from kilat.engine.args import TrainingArguments
from kilat.models.attention import LayerHybridCache
from kilat.models.decay import run_global_decay_recurrence
from kilat.models.ffn import DeepSeekMoE, SwiGLU
from kilat.models.kernels.chunked_ce import chunked_linear_cross_entropy
from kilat.models.kernels.flash_decay import (
    HAS_TRITON,
    _reference_global_decay_fp64,
    triton_global_decay,
    triton_global_decay_bnhd,
)
from kilat.models.kernels.flash_mla import triton_flash_mla
from kilat.models.kernels.swiglu import triton_silu_mul
from kilat.models.norm import RMSNorm
from kilat.models.rope import RoPECache
from kilat.models.transformer import KilatTransformer
from tests.shared.bdd import And, Given, Scenario, Then, When

_CUDA_TRITON_REASON = "CUDA and Triton required"


def _ref_mla_fp64(
    q_sem: torch.Tensor,
    k_sem: torch.Tensor,
    v: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    kr = k_rope.expand(q_sem.shape[0], q_sem.shape[1], k_rope.shape[2], k_rope.shape[3]) if k_rope.shape[1] == 1 else k_rope
    scores = (
        torch.matmul(q_sem.double(), k_sem.double().transpose(-2, -1))
        + torch.matmul(q_rope.double(), kr.double().transpose(-2, -1))
    ) / scale
    n_seq = q_sem.shape[2]
    mask = torch.triu(torch.full((n_seq, n_seq), float("-inf"), device=q_sem.device, dtype=torch.float64), diagonal=1)
    probs = F.softmax(scores + mask, dim=-1)
    return torch.matmul(probs, v.double())


def test_chunked_linear_cross_entropy_parity_and_guards():
    with Scenario("Unit: Chunked Linear Cross-Entropy Matches Standard CE, z_loss, Tied Weights & Empty Target Guard"):
        with Given("a multi-batch (B=2) hidden tensor, untied weight, and labels with masked prefix"):
            torch.manual_seed(17)
            B, N, D, V = 2, 19, 32, 128
            h_std = torch.randn(B, N, D, dtype=torch.float32, requires_grad=True)
            w_std = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
            h_chk = h_std.detach().clone().requires_grad_(True)
            w_chk = w_std.detach().clone().requires_grad_(True)
            labels = torch.randint(0, V, (B, N), dtype=torch.long)
            labels[:, :3] = -100

            with When("comparing standard CE + z_loss against chunked_linear_cross_entropy (chunk_size=7)"):
                z_coef = 1e-3
                logits = F.linear(h_std, w_std)
                flat_l = logits[:, :-1, :].reshape(-1, V)
                flat_y = labels[:, 1:].reshape(-1)
                nll_ref = F.cross_entropy(flat_l, flat_y, ignore_index=-100, reduction="sum")
                valid = (flat_y != -100).sum().clamp(min=1).float()
                log_z = torch.logsumexp(flat_l, dim=-1)
                z_ref = z_coef * ((log_z.pow(2) * (flat_y != -100).float()).sum() / valid)
                loss_ref = (nll_ref / valid) + z_ref
                loss_ref.backward()

                loss_chk, ce_chk, z_chk, nll_chk, valid_chk = chunked_linear_cross_entropy(
                    h_chk, w_chk, labels, z_loss_coef=z_coef, chunk_size=7
                )
                loss_chk.backward()

                with Then("loss, breakdown metrics, dHidden, and dWeight match within 1e-5"):
                    assert abs(loss_chk.item() - loss_ref.item()) < 1e-5
                    assert abs(ce_chk.item() - (nll_ref / valid).item()) < 1e-5
                    assert abs(z_chk.item() - z_ref.item()) < 1e-5
                    assert abs(nll_chk.item() - nll_ref.item()) < 1e-4
                    assert int(valid_chk.item()) == int((flat_y != -100).sum().item())
                    assert h_chk.grad is not None and h_std.grad is not None
                    assert w_chk.grad is not None and w_std.grad is not None
                    assert (h_chk.grad - h_std.grad).abs().max().item() < 1e-5
                    assert (w_chk.grad - w_std.grad).abs().max().item() < 1e-5

        with Given("an all-masked (-100) label batch (Chaos C-07 empty target)"):
            h_empty = torch.randn(2, 8, 16, requires_grad=True)
            w_empty = torch.randn(32, 16, requires_grad=True)
            y_empty = torch.full((2, 8), -100, dtype=torch.long)

            with When("computing chunked_linear_cross_entropy with z_loss_coef=1e-4"):
                loss_e, ce_e, z_e, _, valid_e = chunked_linear_cross_entropy(
                    h_empty, w_empty, y_empty, z_loss_coef=1e-4, chunk_size=4
                )
                loss_e.backward()

                with Then("loss and gradients are finite exact zero (no NaN)"):
                    assert torch.isfinite(loss_e) and loss_e.item() == 0.0
                    assert ce_e.item() == 0.0 and z_e.item() == 0.0 and int(valid_e.item()) == 0
                    assert h_empty.grad is not None and torch.isfinite(h_empty.grad).all()
                    assert w_empty.grad is not None and torch.isfinite(w_empty.grad).all()


def test_chunked_linear_cross_entropy_fp16_autocast_does_not_underflow_weight_grads():
    with Scenario("Unit: FP16 Autocast Chunked CE Keeps ~1/(T*V) dlogits Instead of Rounding Them to Zero"):
        with Given("T=1024 targets, V=50257 (dlogits ~1.9e-8 < half the smallest FP16 subnormal), FP32 params"):
            T, D, V = 1024, 16, 50257

            def grads(fp16_autocast: bool) -> torch.Tensor:
                torch.manual_seed(22)
                h = torch.randn(1, T + 1, D, requires_grad=True)
                w = (torch.randn(V, D) * 0.02).requires_grad_(True)
                y = torch.randint(V, (1, T + 1))
                with torch.autocast("cpu", dtype=torch.float16, enabled=fp16_autocast):
                    loss, *_ = chunked_linear_cross_entropy(h, w, y, chunk_size=128)
                (loss * 65536.0).backward()  # GradScaler-style static scale
                assert w.grad is not None
                return w.grad / 65536.0

            with When("computing dWeight under FP16 autocast and in plain FP32"):
                g_ref = grads(False)
                g_fp16 = grads(True)

                with Then("no weight gradient is exactly zero and dWeight matches FP32"):
                    assert (g_fp16 == 0).float().mean().item() < 1e-4
                    assert ((g_fp16 - g_ref).norm() / g_ref.norm()).item() < 1e-3


def test_transformer_return_logits_false_and_rope_cache_non_persistent():
    with Scenario("Unit: KilatTransformer return_logits=False Matches Standard Loss and Preserves Exact state_dict"):
        with Given("a 50/50 Macro-Synergy DeepSeekMoE KilatTransformer with RoPE and bias_update_speed=0.005"):
            torch.manual_seed(99)
            cfg = KilatConfig(
                vocab_size=128,
                n_embd=64,
                n_layer=4,
                n_head=4,
                recall_pattern="macro_synergy",
                latent_dim=16,
                use_rope=True,
                rope_head_dim=16,
                ffn_mode="moe",
                num_experts=4,
                active_experts=2,
                num_shared_experts=1,
                router_balance_mode="bias_free",
                bias_update_speed=0.005,
                tie_word_embeddings=True,
            )
            model_a = KilatTransformer(cfg)
            model_b = KilatTransformer(cfg)
            state = {k: v.clone() for k, v in model_a.state_dict().items()}
            missing, unexpected = model_b.load_state_dict(state, strict=True)

            with When("comparing standard forward (return_logits=True) vs chunked forward (return_logits=False)"):
                x = torch.randint(0, 128, (2, 17), dtype=torch.long)
                labels = x.clone()
                labels[:, :2] = -100

                out_a = model_a(x, labels=labels, return_dict=True)
                out_a.loss.backward()

                out_b = model_b(x, labels=labels, return_dict=True, return_logits=False)
                out_b.loss.backward()

                with Then("RoPECache adds zero state_dict keys, strict load succeeds, and losses/grads match"):
                    assert not missing and not unexpected
                    assert all("rope_cache" not in k.lower() for k in state.keys())
                    assert out_a.logits is not None and out_b.logits is None
                    assert abs(out_a.loss.item() - out_b.loss.item()) < 1e-5
                    for (name, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
                        if pa.grad is None:
                            assert pb.grad is None, f"grad mismatch on {name}"
                        else:
                            assert pb.grad is not None, f"missing grad on {name}"
                            assert (pa.grad - pb.grad).abs().max().item() < 1e-4, f"grad drift on {name}"

                with And("bias_update_speed=0.005 is wired into every DeepSeekMoE module"):
                    moe_mods = [m for m in model_a.modules() if isinstance(m, DeepSeekMoE)]
                    assert len(moe_mods) == 4
                    assert all(math.isclose(m.bias_update_speed, 0.005, rel_tol=1e-9) for m in moe_mods)


def test_rmsnorm_and_decay_bnhd_and_config_roundtrip():
    with Scenario("Unit: RMSNorm FP16 Overflow Guard, BNHD Global Decay Cache Parity, and Config Round-Trip"):
        with Given("an RMSNorm layer tested on extreme FP16 |x|=512.0 and FP64 gradcheck"):
            norm = RMSNorm(8)
            norm_fp16 = RMSNorm(8).half()
            x_spike = torch.full((2, 4, 8), 512.0, dtype=torch.float16)
            out_spike = norm_fp16(x_spike)
            assert torch.isfinite(out_spike).all()
            assert out_spike.float().pow(2).mean().sqrt().item() > 0.5

            norm_64 = norm.double()
            x_64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradcheck(lambda inp: norm_64(inp), (x_64,), eps=1e-6, atol=1e-5, rtol=1e-4)

        with Given("Global Decay recurrence with use_cache=True at extreme log_lambda=25.0"):
            torch.manual_seed(5)
            v_flat = torch.randn(2, 11, 16, dtype=torch.float32)
            log_lam = torch.tensor([0.5, 25.0], dtype=torch.float32)
            out_full, state_full = run_global_decay_recurrence(
                v_flat, log_lam, n_global_heads=2, head_dim=8, use_cache=True
            )
            out_p1, state_p1 = run_global_decay_recurrence(
                v_flat[:, :6, :], log_lam, n_global_heads=2, head_dim=8, use_cache=True
            )
            out_p2, state_p2 = run_global_decay_recurrence(
                v_flat[:, 6:, :],
                log_lam,
                n_global_heads=2,
                head_dim=8,
                past_global_state=state_p1,
                past_seq_len=6,
                has_cache=True,
                use_cache=True,
            )
            with Then("vectorized O(1)-loop cache state matches chunked continuation within 1e-5"):
                assert state_full is not None and state_p2 is not None
                assert (out_full - torch.cat([out_p1, out_p2], dim=1)).abs().max().item() < 1e-5
                assert (state_full - state_p2).abs().max().item() < 1e-4

        with Given("TrainingConfig and TrainingArguments with new optional optimization fields"):
            tcfg = TrainingConfig(
                training_mode="steps",
                max_steps=10,
                precision="fp32",
                use_chunked_loss="auto",
                tf32=False,
                ddp_find_unused_parameters=False,
            )
            targs = tcfg.to_training_arguments()
            restored = TrainingArguments.from_dict(targs.to_dict())
            with Then("all fields serialize and round-trip cleanly"):
                assert restored.use_chunked_loss == "auto"
                assert restored.tf32 is False
                assert restored.ddp_find_unused_parameters is False

            rope_cache = RoPECache(rope_dim=16, max_seq_len=32)
            cos, sin = rope_cache.get(seq_len=10, offset=5, device=torch.device("cpu"), dtype=torch.float32)
            assert cos.shape == (1, 1, 10, 16) and sin.shape == (1, 1, 10, 16)


@pytest.mark.skipif(not torch.cuda.is_available() or not HAS_TRITON, reason=_CUDA_TRITON_REASON)
def test_cuda_triton_chunked_decay_flash_mla_and_swiglu_parity():
    with Scenario("CUDA Triton: Chunked BNHD Decay, FlashMLA (1-Head & H-Head), and Fused SiLU*Mul Parity"):
        dev = torch.device("cuda:0")

        with Given("CUDA non-multiple-of-64 sequence N=137 for Chunked Global Decay BNHD vs FP64 reference"):
            torch.manual_seed(42)
            B, N, H, D = 2, 137, 4, 32
            v_bnhd = torch.randn(B, N, H, D, device=dev, dtype=torch.float32, requires_grad=True)
            lam = torch.tensor([0.3, 0.85, 0.99, 0.99999], device=dev, dtype=torch.float32, requires_grad=True)
            out_bnhd = triton_global_decay_bnhd(lam, v_bnhd)
            g_seed = torch.randn_like(out_bnhd)
            out_bnhd.backward(g_seed)

            v_ref = v_bnhd.detach().transpose(1, 2).cpu().double().requires_grad_(True)
            lam_ref = lam.detach().cpu().double().requires_grad_(True)
            out_ref = _reference_global_decay_fp64(lam_ref, v_ref)
            out_ref.backward(g_seed.detach().transpose(1, 2).cpu().double())

            with Then("forward, dV, and dLam match FP64 oracle tightly"):
                assert (out_bnhd.transpose(1, 2).cpu().double() - out_ref).abs().max().item() < 1e-5
                assert v_bnhd.grad is not None and lam.grad is not None
                assert (v_bnhd.grad.transpose(1, 2).cpu().double() - v_ref.grad).abs().max().item() < 1e-4
                assert (lam.grad.cpu().double() - lam_ref.grad).abs().max().item() < 1e-3

        with Given("CUDA BF16 decoupled-RoPE MLA tensors (shared 1-head and per-head K_rope)"):
            torch.manual_seed(77)
            B, H, N, Dh, Rd = 2, 4, 96, 64, 32
            scale = math.sqrt(Dh + Rd) * 1.15
            for k_heads in (1, H):
                q_sem = torch.randn(B, H, N, Dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
                k_sem = torch.randn(B, H, N, Dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
                v_t = torch.randn(B, H, N, Dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
                q_rope = torch.randn(B, H, N, Rd, device=dev, dtype=torch.bfloat16, requires_grad=True)
                k_rope = torch.randn(B, k_heads, N, Rd, device=dev, dtype=torch.bfloat16, requires_grad=True)

                out_tri = triton_flash_mla(q_sem, k_sem, v_t, q_rope, k_rope, scale)
                g_out = torch.randn_like(out_tri)
                out_tri.backward(g_out)

                qs_r = q_sem.detach().clone().requires_grad_(True)
                ks_r = k_sem.detach().clone().requires_grad_(True)
                v_r = v_t.detach().clone().requires_grad_(True)
                qr_r = q_rope.detach().clone().requires_grad_(True)
                kr_r = k_rope.detach().clone().requires_grad_(True)
                out_ref = _ref_mla_fp64(qs_r, ks_r, v_r, qr_r, kr_r, scale)
                out_ref.backward(g_out.double())

                with Then(f"Triton FlashMLA matches FP64 reference in BF16 for k_heads={k_heads}"):
                    assert (out_tri.double() - out_ref).abs().max().item() < 2e-2
                    for g_tri, g_ref in [
                        (q_sem.grad, qs_r.grad),
                        (k_sem.grad, ks_r.grad),
                        (v_t.grad, v_r.grad),
                        (q_rope.grad, qr_r.grad),
                        (k_rope.grad, kr_r.grad),
                    ]:
                        assert g_tri is not None and g_ref is not None
                        cos = F.cosine_similarity(g_tri.flatten().float().unsqueeze(0), g_ref.flatten().float().unsqueeze(0)).item()
                        assert cos > 0.999

        with Given("CUDA BF16 gate and up tensors for fused triton_silu_mul"):
            g_in = torch.randn(4, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            u_in = torch.randn(4, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            out_s = triton_silu_mul(g_in, u_in)
            go_s = torch.randn_like(out_s)
            out_s.backward(go_s)

            g_ref = g_in.detach().float().requires_grad_(True)
            u_ref = u_in.detach().float().requires_grad_(True)
            out_ref_s = F.silu(g_ref) * u_ref
            out_ref_s.backward(go_s.float())

            with Then("fused triton_silu_mul matches FP32 reference within BF16 tolerance"):
                assert (out_s.float() - out_ref_s).abs().max().item() < 3e-2
                assert g_in.grad is not None and u_in.grad is not None
                assert F.cosine_similarity(g_in.grad.flatten().float().unsqueeze(0), g_ref.grad.flatten().unsqueeze(0)).item() > 0.999
                assert F.cosine_similarity(u_in.grad.flatten().float().unsqueeze(0), u_ref.grad.flatten().unsqueeze(0)).item() > 0.999

        with Given("CUDA FP32 hidden & weight under autocast(bf16) with odd vocab V=137 for aligned in-place Triton ChunkedCE"):
            torch.manual_seed(123)
            B_c, N_c, D_c, V_c = 2, 33, 64, 137
            h_f32 = torch.randn(B_c, N_c, D_c, device=dev, dtype=torch.float32, requires_grad=True)
            w_f32 = (torch.randn(V_c, D_c, device=dev, dtype=torch.float32) * 0.05).detach().requires_grad_(True)
            y_c = torch.randint(0, V_c, (B_c, N_c), device=dev, dtype=torch.long)
            y_c[:, :4] = -100

            with torch.autocast("cuda", dtype=torch.bfloat16):
                l_tri, ce_tri, z_tri, _, valid_tri = chunked_linear_cross_entropy(
                    h_f32, w_f32, y_c, z_loss_coef=1e-3, chunk_size=19
                )
            l_tri.backward()

            h_ref = h_f32.detach().bfloat16().requires_grad_(True)
            w_ref = w_f32.detach().bfloat16().requires_grad_(True)
            logits_ref = F.linear(h_ref[:, :-1, :], w_ref).reshape(-1, V_c).float()
            y_ref = y_c[:, 1:].reshape(-1)
            valid_ref = (y_ref != -100).sum().clamp(min=1).float()
            nll_ref = F.cross_entropy(logits_ref, y_ref, ignore_index=-100, reduction="sum") / valid_ref
            z_ref = 1e-3 * ((torch.logsumexp(logits_ref, dim=-1).pow(2) * (y_ref != -100).float()).sum() / valid_ref)
            (nll_ref + z_ref).backward()

            with Then("Triton aligned in-place ChunkedCE matches FP32 CE+z_loss and handles empty targets"):
                assert abs(l_tri.item() - (nll_ref + z_ref).item()) < 5e-3
                assert abs(ce_tri.item() - nll_ref.item()) < 5e-3
                assert abs(z_tri.item() - z_ref.item()) < 5e-3
                assert int(valid_tri.item()) == int((y_ref != -100).sum().item())
                assert h_f32.grad is not None and h_f32.grad.dtype == torch.float32
                assert w_f32.grad is not None and w_f32.grad.dtype == torch.float32
                assert F.cosine_similarity(h_f32.grad.flatten().unsqueeze(0), h_ref.grad.flatten().float().unsqueeze(0)).item() > 0.999
                assert F.cosine_similarity(w_f32.grad.flatten().unsqueeze(0), w_ref.grad.flatten().float().unsqueeze(0)).item() > 0.999

            h_em = torch.randn(2, 16, D_c, device=dev, dtype=torch.float32, requires_grad=True)
            w_em = torch.randn(V_c, D_c, device=dev, dtype=torch.float32, requires_grad=True)
            y_em = torch.full((2, 16), -100, device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l_em, ce_em, z_em, _, valid_em = chunked_linear_cross_entropy(
                    h_em, w_em, y_em, z_loss_coef=1e-3, chunk_size=16
                )
            l_em.backward()
            assert torch.isfinite(l_em) and l_em.item() == 0.0 and int(valid_em.item()) == 0
            assert ce_em.item() == 0.0 and z_em.item() == 0.0
            assert h_em.grad is not None and torch.isfinite(h_em.grad).all() and h_em.grad.abs().max().item() == 0.0
            assert w_em.grad is not None and torch.isfinite(w_em.grad).all() and w_em.grad.abs().max().item() == 0.0

        with Given("CUDA FP32 input to DeepSeekMoE under autocast(bf16)"):
            torch.manual_seed(55)
            moe = DeepSeekMoE(
                dim=64,
                num_routed_experts=4,
                num_shared_experts=1,
                active_experts=2,
                router_balance_mode="bias_free",
            ).to(dev)
            x_m = torch.randn(2, 16, 64, device=dev, dtype=torch.float32, requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_m, aux_m = moe(x_m)
            (y_m.float().sum() + aux_m.float()).backward()
            with Then("DeepSeekMoE runs routed dispatch in BF16 and produces finite gradients"):
                assert y_m.dtype == torch.bfloat16
                assert x_m.grad is not None and torch.isfinite(x_m.grad).all()

        with Given("CUDA FP16 GradScaler (scale=65536.0 > FP16 max) on chunked_linear_cross_entropy and eval no_grad path"):
            torch.manual_seed(777)
            h_fp16 = torch.randn(2, 17, 64, device=dev, dtype=torch.float32, requires_grad=True)
            w_fp16 = (torch.randn(137, 64, device=dev, dtype=torch.float32) * 0.05).detach().requires_grad_(True)
            y_fp16 = torch.randint(0, 137, (2, 17), device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16):
                loss_16, ce_16, _, _, _ = chunked_linear_cross_entropy(h_fp16, w_fp16, y_fp16, chunk_size=16)
            (loss_16 * 65536.0).backward()
            with Then("FP16 GradScaler backward produces strictly finite non-NaN gradients"):
                assert torch.isfinite(loss_16)
                assert h_fp16.grad is not None and torch.isfinite(h_fp16.grad).all()
                assert w_fp16.grad is not None and torch.isfinite(w_fp16.grad).all()

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss_ev, ce_ev, _, _, valid_ev = chunked_linear_cross_entropy(h_fp16, w_fp16, y_fp16, chunk_size=16)
            assert torch.isfinite(loss_ev) and abs(ce_ev.item() - ce_16.item()) < 5e-2
            assert int(valid_ev.item()) == 32

        if hasattr(torch, "library") and hasattr(torch.library, "opcheck"):
            with Given("non-contiguous transposed (B, N, H, Dh).transpose(1, 2) inputs to kilat::flash_mla_fwd"):
                q_s_nc = torch.randn(2, 32, 4, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2)
                q_r_nc = torch.randn(2, 32, 4, 32, device=dev, dtype=torch.bfloat16).transpose(1, 2)
                k_s_nc = torch.randn(2, 32, 4, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2)
                k_r_nc = torch.randn(2, 1, 32, 32, device=dev, dtype=torch.bfloat16)
                v_nc = torch.randn(2, 32, 4, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2)
                assert not q_s_nc.is_contiguous()
                torch.library.opcheck(
                    torch.ops.kilat.flash_mla_fwd,
                    (q_s_nc, q_r_nc, k_s_nc, k_r_nc, v_nc, float(96**0.5)),
                )


def test_routed_3d_moe_legacy_state_dict_migration_and_batched_decode():
    with Scenario("Unit: 3D RoutedSwiGLUExperts Migrates Legacy ModuleList state_dict (strict=True) & Matches Reference"):
        with Given("a DeepSeekMoE layer with 4 routed experts + 1 shared expert"):
            torch.manual_seed(31)
            moe = DeepSeekMoE(
                dim=32,
                num_routed_experts=4,
                num_shared_experts=1,
                active_experts=2,
                ff_mult=2.0,
                router_balance_mode="bias_free",
            )
            # Construct a legacy ModuleList state_dict from the 3D weights
            legacy_sd = {}
            for k, v in moe.state_dict().items():
                if k == "routed_experts.gate_up_proj":
                    for i in range(4):
                        g, u = v[i].chunk(2, dim=0)
                        legacy_sd[f"routed_experts.{i}.gate.weight"] = g.clone()
                        legacy_sd[f"routed_experts.{i}.up.weight"] = u.clone()
                elif k == "routed_experts.down_proj":
                    for i in range(4):
                        legacy_sd[f"routed_experts.{i}.down.weight"] = v[i].clone()
                else:
                    legacy_sd[k] = v.clone()

            moe_loaded = DeepSeekMoE(
                dim=32,
                num_routed_experts=4,
                num_shared_experts=1,
                active_experts=2,
                ff_mult=2.0,
                router_balance_mode="bias_free",
            )
            with When("loading legacy ModuleList state_dict with strict=True and comparing against naive reference"):
                missing, unexpected = moe_loaded.load_state_dict(legacy_sd, strict=True)
                x = torch.randn(2, 8, 32)
                y_orig, _ = moe(x)
                y_loaded, _ = moe_loaded(x)
                y_ref, _ = moe_loaded._naive_reference_forward(x)

                # Also verify batched_mm decode path
                moe_loaded.eval()
                moe_loaded.experts_implementation = "batched_mm"
                x_dec = torch.randn(2, 1, 32)
                y_bmm, _ = moe_loaded(x_dec)
                y_dec_ref, _ = moe_loaded._naive_reference_forward(x_dec)

                with Then("strict=True succeeds with zero missing/unexpected keys and exact numerical parity"):
                    assert not missing and not unexpected
                    assert (y_orig - y_loaded).abs().max().item() < 1e-6
                    assert (y_loaded - y_ref).abs().max().item() < 1e-5
                    assert (y_bmm - y_dec_ref).abs().max().item() < 1e-5

        with Given("TrainingConfig with eval_max_batches=150"):
            tcfg = TrainingConfig(training_mode="steps", max_steps=10, precision="fp32", eval_max_batches=150)
            targs = tcfg.to_training_arguments()
            restored = TrainingArguments.from_dict(targs.to_dict())
            assert restored.eval_max_batches == 150


def test_macro_synergy_moe_cached_decode_z_and_legacy_tuple_parity():
    with Scenario("Unit: M-05 Macro-Synergy 3D MoE Cached Decode (decay_z + legacy tuple + chunked prefill) Parity"):
        with Given("a Macro-Synergy 3D MoE KilatTransformer with RoPE and bias_free router"):
            torch.manual_seed(91)
            cfg = KilatConfig(
                vocab_size=64,
                n_embd=32,
                n_layer=2,
                n_head=4,
                latent_dim=16,
                recall_ratio=0.5,
                recall_pattern="macro_synergy",
                use_rope=True,
                rope_head_dim=8,
                ffn_mode="moe",
                num_experts=4,
                active_experts=2,
                num_shared_experts=1,
                router_balance_mode="bias_free",
            )
            model = KilatTransformer(cfg).eval()
            ids = torch.randint(0, 64, (2, 9))

        with When("comparing full prefill vs 1-by-1 cached decode (with decay_z) vs chunked (4+3+2) vs legacy raw-tuple cache"):
            with torch.no_grad():
                full_logits = model(ids, use_cache=False).logits

                # 1-by-1 incremental decode using cached decay_z
                past = None
                inc_steps = []
                for t in range(ids.shape[1]):
                    out = model(ids[:, t : t + 1], past_key_values=past, use_cache=True)
                    inc_steps.append(out.logits)
                    past = out.past_key_values
                inc_logits = torch.cat(inc_steps, dim=1)

                # Chunked prefill (4 + 3 + 2)
                o1 = model(ids[:, :4], use_cache=True)
                o2 = model(ids[:, 4:7], past_key_values=o1.past_key_values, use_cache=True)
                o3 = model(ids[:, 7:], past_key_values=o2.past_key_values, use_cache=True)
                chunk_logits = torch.cat([o1.logits, o2.logits, o3.logits], dim=1)

                # Cache without decay_z attribute (tests compute_decay_normalizer_from_logit fallback)
                no_z_past = tuple(
                    LayerHybridCache(tuple(lc), seq_len=lc.seq_len, rope_is_rotated=True, decay_z=None)
                    for lc in o1.past_key_values
                )
                o_legacy = model(ids[:, 4:5], past_key_values=no_z_past, use_cache=True)

            with Then("all decode paths preserve exact M-05 numerical parity within 1e-5"):
                assert (full_logits - inc_logits).abs().max().item() < 1e-5
                assert (full_logits - chunk_logits).abs().max().item() < 1e-5
                assert (full_logits[:, 4:5] - o_legacy.logits).abs().max().item() < 1e-5
                assert o1.past_key_values[0].decay_z is not None
                assert len(o1.past_key_values[0]) == 3
