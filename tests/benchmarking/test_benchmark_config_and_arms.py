"""BDD tests for the benchmark config loader, arms and shared recipe (CPU, tiny models).

Proves:
1. Every shipped configs/benchmark/*.yaml loads, validates and round-trips.
2. Missing/unknown keys, bad topologies, bad shapes and unpinned dataset revisions are rejected.
3. Native macro_synergy and the custom DMDM topology build the same layer layout.
4. Decay arms keep constant inference state; MLA state grows with length.
5. Audit A1 regression: log_lambda is never weight-decayed.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kilat.benchmarking.arms import arm_topology, build_arm, inference_state_bytes, parameter_counts
from kilat.benchmarking.benchmark_config import load_benchmark_config
from kilat.benchmarking.recipe import build_optimizer, optimizer_step
from tests.shared.benchmark_fixtures import tiny_config_dict
from tests.shared.bdd import And, Given, Scenario, Then, When

CPU = torch.device("cpu")
SHIPPED = sorted(Path("configs/benchmark").glob("*.yaml"))


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_benchmark_configs_load_and_round_trip(path: Path) -> None:
    with Scenario(f"{path.name} is a valid benchmark config"):
        with When("it is loaded"):
            cfg = load_benchmark_config(path)
        with Then("loading its dict again gives the same config"):
            assert load_benchmark_config(cfg.to_dict()) == cfg


def test_shipped_benchmark_configs_exist() -> None:
    assert {p.stem for p in SHIPPED} >= {"quick", "full", "ablation"}


def _break(path: str, value: object) -> dict:
    data = tiny_config_dict()
    *parents, leaf = path.split(".")
    node = data
    for key in parents:
        node = node[key]
    if value is KeyError:
        del node[leaf]
    else:
        node[leaf] = value
    return data


@pytest.mark.parametrize("path,value,match", [
    ("mqar.recipe.steps", KeyError, "missing"),
    ("mqar.recipe.momentum", 0.9, "unknown"),
    ("mqar.arms", ["DXD"], "topology"),
    ("mqar.shape.n_head", 3, "n_head"),
    ("mqar.seeds", [0, 0], "unique"),
    ("mqar.grid", [[8, 4]], "kv"),
    ("mqar.arm_groups", {"g": ["not_an_arm"]}, "arm_groups"),
    ("time_to_quality.dataset_revision", "main", "revision"),
    ("ce_ablation.precisions", ["fp8"], "precision"),
    ("ce_ablation.models", ["not_defined"], "not defined"),
    ("models.gpt2.family", "bert", "family"),
    ("time_to_quality.vocab_size", 50257, "vocab_size"),
    ("component_numerics.decay.decays", [1.0], "decays"),
    ("component_numerics.attention.prefix_len", 16, "inside seq_len"),
])
def test_invalid_benchmark_config_is_rejected(path: str, value: object, match: str) -> None:
    with Scenario(f"a config with a bad {path} is rejected before any run"):
        with Then("loading raises ValueError naming the problem"):
            with pytest.raises(ValueError, match=match):
                load_benchmark_config(_break(path, value))


def test_tiny_fixture_config_is_valid() -> None:
    cfg = load_benchmark_config(tiny_config_dict())
    assert cfg.mqar is not None and cfg.mqar.shape.n_layer == 2


def test_arm_topologies() -> None:
    with Scenario("canonical arm names map to per-layer topologies"):
        with Then("names expand, Llama has no topology, malformed strings raise"):
            assert [arm_topology(a, 4) for a in ("all_decay", "all_mla", "uniform_mixed", "macro_synergy")] == [
                "DDDD", "MMMM", "UUUU", "DMDM"]
            assert arm_topology("llama_mha", 4) == "-"
            for bad in ("DMD", "DMDX", "mamba"):
                with pytest.raises(ValueError):
                    arm_topology(bad, 4)


def test_latent_override_changes_only_the_mla_latent() -> None:
    shape = load_benchmark_config(tiny_config_dict()).mqar.shape  # type: ignore[union-attr]
    with Scenario("an '@latent=' arm differs from its base arm only in the MLA latent dimension"):
        with When("the base arm and a latent=24 variant are built"):
            base, wide = build_arm("MM", shape, 64, 32), build_arm("MM@latent=24", shape, 64, 32)
        with Then("topology and every non-latent module match; the latent and KV projections differ"):
            assert arm_topology("MM@latent=24", 2) == "MM" and _layer_kinds(base) == _layer_kinds(wide)
            assert wide.config.latent_dim == 24 != base.config.latent_dim
            assert wide.layers[0].attn.kv_a_proj.weight.shape == (24, shape.n_embd)
            changed = {n for n, p in base.named_parameters() if p.shape != dict(wide.named_parameters())[n].shape}
            assert changed and all(any(k in n for k in ("kv_a_proj", "kv_a_norm", "kv_b_proj")) for n in changed)
        with And("a bad value or a latent override on the Llama reference is rejected"):
            for bad in ("MM@latent=0", "MM@latent=x", "llama_mha@latent=8"):
                with pytest.raises(ValueError):
                    arm_topology(bad, 2)


def _layer_kinds(model: torch.nn.Module) -> list:
    return [(blk.attn.n_global_heads, blk.attn.n_recall_heads) for blk in model.layers]


def test_native_macro_synergy_matches_custom_dmdm_layout() -> None:
    shape = load_benchmark_config(tiny_config_dict()).mqar.shape  # type: ignore[union-attr]
    with Scenario("the native macro_synergy arm equals the explicit DM topology"):
        with When("both arms are built"):
            native, custom = build_arm("macro_synergy", shape, 64, 32), build_arm("DM", shape, 64, 32)
        with Then("every layer has the same decay/recall head split and the same parameter count"):
            assert _layer_kinds(native) == _layer_kinds(custom)
            assert parameter_counts(native) == parameter_counts(custom)


@pytest.mark.parametrize("arm", ["all_decay", "all_mla", "uniform_mixed", "macro_synergy", "llama_mha"])
def test_every_arm_runs_forward(arm: str) -> None:
    shape = load_benchmark_config(tiny_config_dict()).mqar.shape  # type: ignore[union-attr]
    model = build_arm(arm, shape, 64, 32)
    logits = model(torch.randint(0, 64, (2, 16)), use_cache=False).logits
    assert logits.shape == (2, 16, 64) and torch.isfinite(logits).all()


def test_decay_state_is_constant_and_mla_state_grows() -> None:
    shape = load_benchmark_config(tiny_config_dict()).mqar.shape  # type: ignore[union-attr]
    with Scenario("inference state scales by mechanism"):
        with Given("an all-Decay and an all-MLA arm"):
            decay, mla = build_arm("all_decay", shape, 64, 64), build_arm("all_mla", shape, 64, 64)
        with When("state bytes are measured at two lengths"):
            d = [inference_state_bytes(decay, n, 64, CPU) for n in (16, 64)]
            m = [inference_state_bytes(mla, n, 64, CPU) for n in (16, 64)]
        with Then("Decay is flat, MLA grows"):
            assert d[0] == d[1] > 0
            assert m[1] > m[0] > 0


def test_log_lambda_is_never_weight_decayed() -> None:
    cfg = load_benchmark_config(tiny_config_dict()).mqar
    assert cfg is not None
    with Scenario("audit A1: the benchmark uses production optimizer grouping"):
        with Given("a Decay arm and the shared recipe"):
            model = build_arm("all_decay", cfg.shape, 64, 32)
            optimizer, scheduler = build_optimizer(model, 1e-3, cfg.recipe)
        with Then("every log_lambda parameter is in a weight_decay=0 group"):
            ids = {id(p) for n, p in model.named_parameters() if "log_lambda" in n}
            assert ids
            for group in optimizer.param_groups:
                if any(id(p) in ids for p in group["params"]):
                    assert group["weight_decay"] == 0.0
        with And("a non-finite loss is refused before backward"):
            with pytest.raises(FloatingPointError):
                optimizer_step(model, torch.tensor(float("nan")), optimizer, scheduler, cfg.recipe, 0)
