"""BDD tests for the published stability metrics (kilat.benchmarking.stability).

Proves:
1. OLMo 2 spike score flags an injected spike and ignores a smooth series.
2. Wortsman LR sensitivity is 0 for a flat sweep and counts diverged runs as the initial loss.
3. Post-training probes run for Kilat and Llama arms and detect an injected massive activation.
"""
from __future__ import annotations

import math

import pytest
import torch

from kilat.benchmarking.arms import build_arm
from kilat.benchmarking.benchmark_config import load_benchmark_config
from kilat.benchmarking.stability import lr_sensitivity, spike_score, trained_model_stability
from tests.shared.benchmark_fixtures import tiny_config_dict
from tests.shared.bdd import And, Given, Scenario, Then, When


def test_spike_score_flags_only_real_spikes() -> None:
    with Scenario("OLMo 2 spike score"):
        with Given("a noisy but smooth series of 2000 points"):
            smooth = (1.0 + 0.01 * torch.randn(2000, generator=torch.Generator().manual_seed(0))).tolist()
        with Then("no point is 7 std from its rolling mean"):
            assert spike_score(smooth, 1000, 7.0) == 0.0
        with When("one spike is injected after the window"):
            spiky = smooth.copy()
            spiky[1500] = 10.0
        with Then("exactly that point counts: 1 of 1000 scored points = 0.1 %"):
            assert spike_score(spiky, 1000, 7.0) == pytest.approx(0.1)
        with And("a series no longer than the window has no score"):
            assert math.isnan(spike_score(smooth[:1000], 1000, 7.0))


def test_lr_sensitivity_follows_wortsman() -> None:
    with Scenario("Wortsman LR sensitivity: E[min(l, l0)] - l*"):
        with Then("a flat sweep is perfectly insensitive"):
            assert lr_sensitivity([2.0, 2.0, 2.0], init_loss=9.0) == 0.0
        with And("a diverged run (NaN) and a run worse than init both count as l0"):
            # capped losses: [1.0, 9.0, 9.0] -> mean 19/3, best 1.0
            assert lr_sensitivity([1.0, float("nan"), 50.0], init_loss=9.0) == pytest.approx(19 / 3 - 1.0)


@pytest.mark.parametrize("arm", ["macro_synergy", "llama_mha"])
def test_trained_model_probes_run_for_every_family(arm: str) -> None:
    section = load_benchmark_config(tiny_config_dict()).mqar
    assert section is not None
    model = build_arm(arm, section.shape, 64, 32)
    out = trained_model_stability(model, torch.randint(0, 64, (4, 16)), section.stability)
    assert out["n_massive_layers"] == 0 and out["max_act"] > 0
    assert 0 <= out["bf16_logit_rel_l2"] < 0.1


def test_massive_activation_is_detected() -> None:
    section = load_benchmark_config(tiny_config_dict()).mqar
    assert section is not None
    with Scenario("Sun et al. massive activation"):
        with Given("a model whose first block writes one huge value into the residual stream"):
            model = build_arm("all_decay", section.shape, 64, 32)
            model.layers[0].register_forward_hook(lambda _m, _i, out: (out[0].index_put_(
                (torch.tensor([0]), torch.tensor([0]), torch.tensor([0])), torch.tensor(1e4, dtype=out[0].dtype)), *out[1:]))
        with Then("that layer is flagged (|a| > 100 and >= 1000 x the median)"):
            assert trained_model_stability(model, torch.randint(0, 64, (2, 16)), section.stability)["n_massive_layers"] >= 1
