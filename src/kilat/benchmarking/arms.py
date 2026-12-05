from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
)

from kilat.benchmarking.benchmark_config import ArmShape, MemoryScalingSection
from kilat.configs.model_config import KilatConfig
from kilat.models.transformer import KilatTransformer

CANONICAL_ARMS = ("all_decay", "all_mla", "uniform_mixed", "macro_synergy", "llama_mha")
LLAMA_ARM = "llama_mha"
MACRO_SYNERGY = "macro_synergy"
LAYER_RECALL_RATIO = {"D": 0.0, "M": 1.0, "U": 0.5}  # definition of the topology letters, not a hyperparameter
LATENT_SUFFIX = "@latent="  # e.g. "MMMMMMMM@latent=64": same arm, only the MLA latent dim differs


def split_latent_override(arm: str) -> Tuple[str, Optional[int]]:
    """``"MMMMMMMM@latent=64"`` -> ``("MMMMMMMM", 64)``; no suffix -> ``(arm, None)``. Raises on a bad value."""
    base, sep, value = arm.partition(LATENT_SUFFIX)
    if not sep:
        return arm, None
    if not value.isdigit() or int(value) < 1 or base == LLAMA_ARM:
        raise ValueError(f"arm {arm!r}: latent override needs a Kilat arm and a positive integer")
    return base, int(value)


def arm_topology(arm: str, n_layer: int) -> str:
    """Per-layer topology string for ``arm`` ('-' for the Llama reference). Raises on malformed input."""
    arm = split_latent_override(arm)[0]
    if arm == LLAMA_ARM:
        return "-"
    named = {
        "all_decay": "D" * n_layer,
        "all_mla": "M" * n_layer,
        "uniform_mixed": "U" * n_layer,
        MACRO_SYNERGY: "".join("DM"[i % 2] for i in range(n_layer)),
    }
    topology = named.get(arm, arm)
    if len(topology) != n_layer or set(topology) - set(LAYER_RECALL_RATIO):
        raise ValueError(f"arm {arm!r}: expected one of {CANONICAL_ARMS} or a {n_layer}-letter D/M/U topology")
    return topology


def build_arm(arm: str, shape: ArmShape, vocab_size: int, max_len: int) -> nn.Module:
    """Construct one arm with the shared shape."""
    if arm == LLAMA_ARM:
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=vocab_size, hidden_size=shape.n_embd, intermediate_size=int(shape.n_embd * shape.ff_mult),
            num_hidden_layers=shape.n_layer, num_attention_heads=shape.n_head, num_key_value_heads=shape.n_head,
            max_position_embeddings=max_len, tie_word_embeddings=False, use_cache=False,
        ))
    topology = arm_topology(arm, shape.n_layer)
    arm, latent_dim = split_latent_override(arm)
    pattern: Dict[str, Any] = (
        {"recall_pattern": MACRO_SYNERGY, "recall_ratio": LAYER_RECALL_RATIO["U"]} if arm == MACRO_SYNERGY
        else {"recall_pattern": "custom", "recall_ratios": [LAYER_RECALL_RATIO[c] for c in topology]}
    )
    head_dim = shape.n_embd // shape.n_head
    return KilatTransformer(KilatConfig(
        vocab_size=vocab_size, n_embd=shape.n_embd, n_layer=shape.n_layer, n_head=shape.n_head,
        max_position_embeddings=max_len, latent_dim=latent_dim or int(shape.n_embd * shape.latent_ratio), use_rope=True,
        rope_head_dim=int(head_dim * shape.rope_fraction), ffn_mode=shape.ffn_mode, ff_mult=shape.ff_mult,
        init_scheme=shape.init_scheme,
        tie_word_embeddings=False,  # width_scaled init requires untied embeddings; kept identical for every arm
        use_cache=False, **pattern,
    ))


def parameter_counts(model: nn.Module) -> Dict[str, int]:
    """Total, active (== total for dense arms) and non-embedding parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    embedding = sum(p.numel() for n, p in model.named_parameters() if any(k in n for k in ("embed", "wte", "lm_head")))
    return {"total_params": total, "active_params": total, "non_embedding_params": total - embedding}


def tensor_bytes(obj: Any, seen: Optional[Set[tuple]] = None) -> int:
    """Bytes of every distinct tensor reachable from ``obj`` (KV cache, latent KV, recurrent state)."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        key = (obj.data_ptr(), obj.numel())
        if key in seen:
            return 0
        seen.add(key)
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(o, seen) for o in obj)
    if isinstance(obj, dict):
        return sum(tensor_bytes(o, seen) for o in obj.values())
    if hasattr(obj, "__dict__"):
        return sum(tensor_bytes(o, seen) for o in vars(obj).values())
    return 0


@torch.no_grad()
def inference_state_bytes(model: nn.Module, seq_len: int, vocab_size: int, device: torch.device) -> int:
    """Measured cache + recurrent-state bytes after a single-sequence prefill of ``seq_len`` tokens."""
    model.eval()
    ids = torch.randint(0, vocab_size, (1, seq_len), device=device)
    return tensor_bytes(model(ids, use_cache=True).past_key_values)


def build_model(spec: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> nn.Module:
    """Model from ``{family, config}`` (``BenchmarkConfig.models``). Public baselines follow the Mamba/Zoology
    convention: ``gpt2`` = Transformer (learned positions, LayerNorm, GELU, MHA), ``llama`` = Transformer++
    (RoPE, SwiGLU, RMSNorm; Llama 3 adds GQA and rope_theta in the config), ``mixtral`` = public MoE.
    """
    cfg = {**spec["config"], **(overrides or {})}
    builders = {
        "kilat": lambda: KilatTransformer(KilatConfig(**cfg)),
        "gpt2": lambda: GPT2LMHeadModel(GPT2Config(**cfg)),
        "llama": lambda: LlamaForCausalLM(LlamaConfig(**cfg)),
        "mixtral": lambda: MixtralForCausalLM(MixtralConfig(**cfg)),
    }
    return builders[spec["family"]]()


def inference_memory_scaling(section: MemoryScalingSection, models: Dict[str, Dict[str, Any]],
                             device: torch.device) -> List[Dict[str, Any]]:
    """Inference state MiB per model across ``section.seq_lens`` (BF16 when supported). OOM rows are results."""
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    rows = []
    for name in section.models:
        spec = models[name]
        model = build_model(spec, {"max_position_embeddings": max(section.seq_lens)}).to(device=device, dtype=dtype)
        for seq_len in section.seq_lens:
            row = {"model": name, "family": spec["family"], "seq_len": seq_len, "state_MiB": float("nan"),
                   "dtype": str(dtype), "status": "ok"}
            try:
                row["state_MiB"] = inference_state_bytes(model, seq_len, spec["config"]["vocab_size"], device) / 2**20
            except torch.OutOfMemoryError:  # the length where a model stops fitting is itself a result
                row["status"] = "oom"
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows
