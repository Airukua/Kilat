"""Numerical and gradient audit of all-MLA recall at the MQAR benchmark shape (Dh=32, Rd=16, latent 32, 4 heads).

The SDPA training path and the Triton FlashMLA path are checked separately: at Dh + Rd = 48 <= 128,
``fused_recall_attention`` routes training (grad enabled) to SDPA and only no-grad prefill to Triton.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from kilat.models.attention import KilatAttentionRoPE
from kilat.models.kernels.flash_decay import HAS_TRITON
from kilat.models.kernels.flash_mla import triton_flash_mla
from kilat.models.rope import apply_rotary_pos_emb, build_rope_cache
from tests.shared.bdd import And, Given, Scenario, Then, When

N_EMBD, N_HEAD, LATENT, RD = 128, 4, 32, 16  # configs/benchmark/mla_investigation.yaml shape, all-MLA layer
DH = N_EMBD // N_HEAD


def _layer() -> KilatAttentionRoPE:
    torch.manual_seed(0)
    return KilatAttentionRoPE(N_EMBD, N_HEAD, recall_ratio=1.0, latent_dim=LATENT, rope_head_dim=RD).train()


def _reference_layer(a: KilatAttentionRoPE, x: torch.Tensor) -> torch.Tensor:
    """Naive softmax(QK^T / sqrt(Dh + Rd) + causal) V for the same weights, written from the MLA definition."""
    B, N, _ = x.shape
    q = a.q_proj(x).view(B, N, N_HEAD, DH).transpose(1, 2)
    qr = a.q_rope_proj(x).view(B, N, N_HEAD, RD).transpose(1, 2)
    kv = a.kv_b_proj(a.kv_a_norm(a.kv_a_proj(x))).view(B, N, 2, N_HEAD, DH)
    k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
    kr = a.k_rope_proj(x).unsqueeze(1)  # one RoPE key shared by all heads
    cos, sin = build_rope_cache(seq_len=N, rope_dim=RD, device=x.device, dtype=x.dtype)
    qr, kr = apply_rotary_pos_emb(qr, cos, sin), apply_rotary_pos_emb(kr, cos, sin)
    s = (q @ k.transpose(-1, -2) + qr @ kr.transpose(-1, -2)) / math.sqrt(DH + RD)
    s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
    return a.o_proj_recall((s.softmax(-1) @ v).transpose(1, 2).reshape(B, N, N_EMBD))


def _grads(a: KilatAttentionRoPE, x: torch.Tensor, out: torch.Tensor, g: torch.Tensor) -> dict:
    a.zero_grad(set_to_none=True)
    x.grad = None
    out.backward(g)
    assert x.grad is not None
    return {"x": x.grad.clone(), **{n: p.grad.clone() for n, p in a.named_parameters() if p.grad is not None}}


def test_sdpa_training_path_matches_reference_fp64() -> None:
    with Scenario("All-MLA layer at MQAR dims: SDPA training path == naive reference (FP64, CPU)"):
        with Given("the layer in train mode and an FP64 input requiring grad"):
            a = _layer().double()
            x = torch.randn(2, 64, N_EMBD, dtype=torch.float64, requires_grad=True)
            g = torch.randn(2, 64, N_EMBD, dtype=torch.float64)
            with When("running forward/backward through the layer and through the reference"):
                out = a(x)
                got = _grads(a, x, out, g)
                ref_out = _reference_layer(a, x)
                ref = _grads(a, x, ref_out, g)
                with Then("outputs and every parameter/input gradient agree to 1e-10"):
                    assert (out - ref_out).abs().max().item() < 1e-10
                    assert got.keys() == ref.keys() and len(got) == 1 + len(list(a.parameters()))
                    for name in got:
                        assert (got[name] - ref[name]).abs().max().item() < 1e-10, name
                with And("every gradient is finite and nonzero"):
                    for name, grad in got.items():
                        assert torch.isfinite(grad).all() and grad.abs().max().item() > 0, name


def test_sdpa_training_path_is_causal() -> None:
    with Scenario("All-MLA layer at MQAR dims: output at t receives no gradient from inputs after t"):
        with Given("an FP64 input requiring grad"):
            a = _layer().double()
            x = torch.randn(2, 64, N_EMBD, dtype=torch.float64, requires_grad=True)
            with When("back-propagating only output position 20 of row 0"):
                a(x)[0, 20].sum().backward()
                with Then("inputs 21.. and the other row get exactly zero gradient, inputs <= 20 do not"):
                    assert x.grad is not None
                    assert x.grad[0, 21:].abs().max().item() == 0.0
                    assert x.grad[1].abs().max().item() == 0.0
                    assert x.grad[0, :21].abs().sum(-1).min().item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sdpa_training_path_bf16_cuda_matches_fp32_reference() -> None:
    with Scenario("All-MLA layer at MQAR dims under BF16 autocast (benchmark precision) vs FP32 reference"):
        with Given("the layer on CUDA, N=256 (MQAR seq_len)"):
            dev = torch.device("cuda")
            a = _layer().to(dev)
            x = torch.randn(4, 256, N_EMBD, device=dev, requires_grad=True)
            g = torch.randn(4, 256, N_EMBD, device=dev)
            with When("running the BF16 autocast training path and the FP32 reference"):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = a(x)
                got = _grads(a, x, out.float(), g)
                ref_out = _reference_layer(a, x)
                ref = _grads(a, x, ref_out, g)
                with Then("output and every gradient match in direction (cos > 0.999) and are finite"):
                    assert F.cosine_similarity(out.float().flatten(), ref_out.flatten(), dim=0).item() > 0.999
                    for name in ref:
                        assert torch.isfinite(got[name]).all(), name
                        assert F.cosine_similarity(got[name].flatten(), ref[name].flatten(), dim=0).item() > 0.999, name


@pytest.mark.skipif(not torch.cuda.is_available() or not HAS_TRITON, reason="CUDA and Triton required")
def test_triton_flash_mla_forward_backward_at_mqar_dims() -> None:
    with Scenario("Triton FlashMLA at Dh=32, Rd=16, N=256 with shared RoPE key vs FP32 reference"):
        with Given("BF16 Q/K/V and RoPE tensors requiring grad"):
            dev = torch.device("cuda")
            torch.manual_seed(1)
            B, N = 2, 256
            shapes = [(B, N_HEAD, N, DH)] * 3 + [(B, N_HEAD, N, RD), (B, 1, N, RD)]
            ins = [torch.randn(s, device=dev, dtype=torch.bfloat16, requires_grad=True) for s in shapes]
            ref_ins = [t.detach().float().requires_grad_(True) for t in ins]
            scale = math.sqrt(DH + RD)
            with When("running the kernel and an explicit FP32 reference forward and backward"):
                q, k, v, qr, kr = ins
                out = triton_flash_mla(q, k, v, qr, kr, scale)
                g = torch.randn_like(out)
                out.backward(g)
                rq, rk, rv, rqr, rkr = ref_ins
                s = (rq @ rk.transpose(-1, -2) + rqr @ rkr.transpose(-1, -2)) / scale
                s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device=dev).triu(1), float("-inf"))
                ref = s.softmax(-1) @ rv
                ref.backward(g.float())
                with Then("forward matches within BF16 tolerance and all five gradients agree (cos > 0.999)"):
                    assert (out.float() - ref).abs().max().item() < 2e-2
                    for t, r in zip(ins, ref_ins):
                        assert t.grad is not None and r.grad is not None and torch.isfinite(t.grad).all()
                        assert F.cosine_similarity(t.grad.float().flatten(), r.grad.flatten(), dim=0).item() > 0.999
