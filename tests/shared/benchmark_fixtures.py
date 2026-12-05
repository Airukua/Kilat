"""Tiny CPU benchmark config used by tests/benchmarking (seconds, not a benchmark)."""
from __future__ import annotations

import copy
from typing import Any, Dict

_SHAPE = {"n_embd": 32, "n_layer": 2, "n_head": 2, "ff_mult": 2.0, "latent_ratio": 0.25, "rope_fraction": 0.5,
          "init_scheme": "width_scaled", "ffn_mode": "dense"}
_RECIPE = {"steps": 3, "batch_size": 8, "weight_decay": 0.01, "grad_clip": 1.0, "lr_floor_ratio": 0.05, "warmup_steps": 0}

_VOCAB = "vocab_size"
_V = 64
_MACRO = "macro_synergy"

_TINY: Dict[str, Any] = {
    "name": "tiny",
    "output": {"directory": "results/tiny", "github_repo": "Airukua/Kilat"},
    "verdict": {"reference_arm": _MACRO, "min_seeds": 2},
    "mqar": {
        "arms": [_MACRO, "llama_mha", "DD"], "arm_groups": {"pure_vs_mixed": ["DD", _MACRO]},
        "shape": _SHAPE, "recipe": _RECIPE, _VOCAB: _V, "grid": [[32, 4]], "power_a": 0.01, "random_non_queries": True,
        "n_train": 200, "n_val": 32, "n_test": 32, "data_seed": 0, "sweep_lrs": [0.001, 0.003], "sweep_seed": 0,
        "seeds": [0, 1], "distance_bins": [[1, 8], [9, 32]], "eval_chunk": 16,
        "stability": {"spike_window": 2, "spike_n_std": 7.0, "massive_abs": 100.0, "massive_ratio": 1000.0,
                      "probe_rows": 16},
        "parallel_runs": 1,
    },
    "time_to_quality": {
        "arms": [_MACRO, "llama_mha"], "shape": _SHAPE, "recipe": {**_RECIPE, "batch_size": 2},
        "lr": 0.001, "seq_len": 16, _VOCAB: _V, "eval_every": 2, "n_val_seqs": 4, "seeds": [0],
        "dataset_repo": "karpathy/fineweb-edu-100B-gpt2-token-shards",
        "dataset_revision": "a33f75d78c7f74236fb03754ec1eb3cc77507d64", "shard_header_bytes": 1024,
    },
    "ce_ablation": {
        "models": {
            "kilat": {"family": "kilat", "config": {_VOCAB: _V, "n_embd": 32, "n_layer": 2, "n_head": 2,
                                                    "max_position_embeddings": 32, "ffn_mode": "dense", "use_cache": False}},
            "llama": {"family": "llama", "config": {_VOCAB: _V, "hidden_size": 32, "intermediate_size": 64,
                                                    "num_hidden_layers": 2, "num_attention_heads": 2,
                                                    "max_position_embeddings": 32, "use_cache": False}},
        },
        "precisions": ["fp32"], "shapes": [[1, 16]], "lr": 0.001, "weight_decay": 0.05, "model_seed": 0,
        "data_seed": 1, "warmup_steps": 1, "measure_steps": 1,
    },
    "memory_scaling": {"arms": ["all_decay", "all_mla"], "shape": _SHAPE, _VOCAB: _V, "seq_lens": [8, 16]},
}


def tiny_config_dict() -> Dict[str, Any]:
    """Fresh deep copy so a test can mutate it."""
    return copy.deepcopy(_TINY)
