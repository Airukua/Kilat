"""Auto micro batch selection: the largest divisor of the effective batch that fits, OOM treated as not fitting."""
from __future__ import annotations

import torch

from kilat.configs.model_config import KilatConfig
from kilat.engine.memory import (
    all_micro_batch_divisors,
    apply_auto_micro_batch,
    choose_micro_batch,
    estimate_vram_breakdown,
    micro_batch_candidates,
    set_selective_recompute,
)
from kilat.models.transformer import KilatTransformer
from tests.shared.bdd import And, Given, Scenario, Then, When


def test_candidates_keep_the_effective_batch_and_cap_growth() -> None:
    with Scenario("effective batch 256, configured micro batch 32"):
        with Then("candidates are divisors of 256 from 4x32 down to 1"):
            assert micro_batch_candidates(256, 32) == [128, 64, 32, 16, 8, 4, 2, 1]
        with And("a micro batch is never larger than the effective batch"):
            assert micro_batch_candidates(48, 32)[0] == 16 and all(48 % c == 0 for c in micro_batch_candidates(48, 32))


def test_choose_skips_oom_and_over_budget_sizes() -> None:
    def peak(c: int) -> int:
        if c >= 128:
            raise torch.OutOfMemoryError("probe")
        return c * 10

    with Scenario("128 OOMs, 64 is over budget, 32 fits"):
        with Then("32 is chosen"):
            assert choose_micro_batch([128, 64, 32, 16], peak, budget_bytes=400) == 32
        with And("when nothing fits the smallest candidate is returned"):
            assert choose_micro_batch([128, 64], peak, budget_bytes=1) == 64


def test_all_divisors_and_selective_recompute() -> None:
    with Given("effective batch 240 and configured micro batch 48"):
        divs = all_micro_batch_divisors(240, 48)
        with Then("all divisors up to 4x48 (including 80 and 60) are included"):
            assert 80 in divs and 60 in divs and 48 in divs
            assert all(240 % d == 0 for d in divs)

    with Given("a small Kilat MoE model"):
        cfg = KilatConfig(
            vocab_size=64,
            n_embd=32,
            n_layer=2,
            n_head=4,
            max_position_embeddings=32,
            ffn_mode="moe",
            num_experts=4,
            active_experts=2,
            num_shared_experts=1,
            use_cache=False,
        )
        model = KilatTransformer(cfg)
        est = estimate_vram_breakdown(model, micro_batch=2, seq_len=16, precision="bf16")
        with Then("Level-1 analytical breakdown includes static and dynamic components"):
            assert est["static_mb"] > 0 and est["est_activations_mb"] > 0

        with When("selective recomputation is set to mlp and attn"):
            for mode in ("mlp", "attn", "none"):
                set_selective_recompute(model, mode)
                x = torch.randint(0, 64, (2, 16))
                model.zero_grad(set_to_none=True)
                loss = model(input_ids=x, labels=x, return_logits=False).loss
                loss.backward()
                with Then(f"backward succeeds with finite gradients in {mode} mode"):
                    assert all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in model.parameters()
                        if p.requires_grad
                    )


def test_apply_auto_micro_batch_uses_optimize_vram_config(monkeypatch: object) -> None:
    import kilat.engine.memory as mem
    from kilat.configs.main_config import MainConfig

    with Given("a small config with auto_micro_batch=True"):
        cfg = MainConfig.from_yaml("configs/debug_cpu.yaml")
        cfg.apply_overrides([
            "training.auto_micro_batch=true",
            "dataloader.train_batch_size=1",
            "training.gradient_accumulation_steps=4",
        ])
        model = KilatTransformer(cfg.model)
        calls: list[str] = []

        def fake_opt(m: torch.nn.Module, **kw: object) -> tuple[int, str, list[dict[str, object]]]:
            calls.append(str(kw["amp_dtype"]))
            set_selective_recompute(m, "mlp")
            return 4, "mlp", []

        monkeypatch.setattr(mem, "optimize_vram_config", fake_opt)  # type: ignore[attr-defined]
        changed = apply_auto_micro_batch(cfg, model, torch.device("cuda"), verbose=False)
        with Then("config is rewritten to 4x1 and selective recompute is applied"):
            assert changed is True
            assert cfg.dataloader.train_batch_size == 4
            assert cfg.training.gradient_accumulation_steps == 1
            assert any("mlp" in getattr(layer, "recompute_modules", set()) for layer in model.layers)
            assert len(calls) == 1


def test_moe_expert_bias_accumulation_matches_full_batch() -> None:
    import copy

    with Given("two identical bias-free DeepSeekMoE models and a batch of 4 sequences"):
        cfg = KilatConfig(
            vocab_size=64,
            n_embd=32,
            n_layer=2,
            n_head=4,
            max_position_embeddings=16,
            ffn_mode="moe",
            num_experts=4,
            active_experts=2,
            num_shared_experts=1,
            router_balance_mode="bias_free",
            bias_update_speed=1e-2,
            use_cache=False,
        )
        torch.manual_seed(7)
        m_full = KilatTransformer(cfg).train()
        m_acc = KilatTransformer(cfg).train()
        m_acc.load_state_dict(copy.deepcopy(m_full.state_dict()))
        x = torch.randint(0, 64, (4, 16))

        with When("one runs 4x1 and the other accumulates 1x4 before update_expert_bias"):
            m_full(input_ids=x, labels=x, return_logits=False)
            for mod in m_full.modules():
                if hasattr(mod, "update_expert_bias"):
                    mod.update_expert_bias()
            for k in range(4):
                m_acc(input_ids=x[k : k + 1], labels=x[k : k + 1], return_logits=False)
            for mod in m_acc.modules():
                if hasattr(mod, "update_expert_bias"):
                    mod.update_expert_bias()
            with Then("expert_bias vectors match identically across every MoE layer"):
                b_full = [m.expert_bias for m in m_full.modules() if hasattr(m, "expert_bias")]
                b_acc = [m.expert_bias for m in m_acc.modules() if hasattr(m, "expert_bias")]
                assert len(b_full) == 2 and all(torch.equal(a, b) for a, b in zip(b_full, b_acc))
