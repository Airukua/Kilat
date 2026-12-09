"""Unit tests for mid-training multi-domain data mixer and 4K config."""
from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch

import numpy as np
import yaml

from kilat.data.midtrain_mix import DEFAULT_MIDTRAIN_SOURCES, DomainSource, build_midtrain_memmap


def test_default_midtrain_sources_cover_required_domains() -> None:
    names = {s.name for s in DEFAULT_MIDTRAIN_SOURCES}
    assert {"science_edu", "math", "coding", "indonesian_web", "indonesian_wiki"} <= names
    assert abs(sum(s.weight for s in DEFAULT_MIDTRAIN_SOURCES) - 1.0) < 1e-6


def test_midtrain_4k_config_is_valid_and_disables_early_stopping() -> None:
    cfg = yaml.safe_load(Path("configs/midtrain_moe_150m_4k.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["vocab_size"] == 58496
    assert cfg["model"]["max_position_embeddings"] == 4096
    assert cfg["model"]["rope_base"] == 100000.0
    assert cfg["dataloader"]["max_seq_length"] == 4096
    assert cfg["training"]["max_steps"] == 20000
    assert cfg["training"]["early_stopping_patience"] == 0


def test_build_midtrain_memmap_writes_int32_shards_and_meta(tmp_path: Path) -> None:
    class _FakeTok:
        eos_token_id = 50256
        vocab_size = 50257

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [ord(c) % 100 for c in text]

    sources = (
        DomainSource("science_edu", "fake/sci", None, "train", "text", 0.5),
        DomainSource("math", "fake/math", None, "train", "text", 0.5),
    )

    def _fake_stream(src: DomainSource) -> List[str]:
        return [f"{src.name}_{i}_" + ("x" * 15) for i in range(10)]

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()):
        meta = build_midtrain_memmap(
            output_dir=tmp_path,
            total_tokens=200,
            val_tokens=40,
            shard_tokens=80,
            sources=sources,
            stream_factory=_fake_stream,
        )

    assert meta["val_tokens"] == 40
    assert meta["train_tokens"] == 160
    assert meta["num_train_shards"] == 2
    val_arr = np.load(tmp_path / "val.npy")
    t0_arr = np.load(tmp_path / "train_0000.npy")
    t1_arr = np.load(tmp_path / "train_0001.npy")
    assert val_arr.dtype == np.int32 and len(val_arr) == 40
    assert t0_arr.dtype == np.int32 and len(t0_arr) == 80
    assert t1_arr.dtype == np.int32 and len(t1_arr) == 80
    saved_meta: Dict[str, object] = json.loads((tmp_path / "midtrain_meta.json").read_text(encoding="utf-8"))
    assert saved_meta["vocab_size"] == 50257


def test_init_model_from_checkpoint_extends_context_without_rope_mismatch(tmp_path: Path) -> None:
    import torch
    from kilat.configs import KilatConfig
    from kilat.models.loading import init_model_from_checkpoint
    from kilat.models.transformer import KilatTransformer

    base_cfg = KilatConfig(
        vocab_size=64, n_embd=32, n_layer=2, n_head=2,
        max_position_embeddings=16, rope_base=10000.0, ffn_mode="dense",
    )
    base_model = KilatTransformer(base_cfg)
    ckpt_dir = tmp_path / "base_ckpt"
    base_model.save_pretrained(str(ckpt_dir))

    mid_cfg = KilatConfig(
        vocab_size=64, n_embd=32, n_layer=2, n_head=2,
        max_position_embeddings=32, rope_base=100000.0, ffn_mode="dense",
    )
    mid_model = KilatTransformer(mid_cfg)
    n_loaded, n_skipped = init_model_from_checkpoint(mid_model, ckpt_dir)
    assert n_loaded > 0 and n_skipped >= 0
    assert torch.equal(mid_model.wte.weight, base_model.wte.weight)
    x = torch.randint(0, 64, (1, 32))
    out = mid_model(x)
    assert out.logits.shape == (1, 32, 64)


def test_init_model_extends_vocab_with_mean_subword_embeddings(tmp_path: Path) -> None:
    import torch
    from kilat.configs import KilatConfig
    from kilat.models.loading import init_model_from_checkpoint
    from kilat.models.transformer import KilatTransformer

    base_cfg = KilatConfig(vocab_size=64, n_embd=32, n_layer=2, n_head=2, max_position_embeddings=16, ffn_mode="dense")
    base_model = KilatTransformer(base_cfg)
    ckpt_dir = tmp_path / "base_ckpt"
    base_model.save_pretrained(str(ckpt_dir))

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "added_tokens_subwords.json").write_text(json.dumps({"64": [2, 4], "65": [1, 3, 5]}), encoding="utf-8")

    ext_cfg = KilatConfig(vocab_size=66, n_embd=32, n_layer=2, n_head=2, max_position_embeddings=32, ffn_mode="dense")
    ext_model = KilatTransformer(ext_cfg)
    init_model_from_checkpoint(ext_model, ckpt_dir, tok_dir)

    assert torch.equal(ext_model.wte.weight[:64], base_model.wte.weight)
    assert torch.allclose(ext_model.wte.weight[64], base_model.wte.weight[[2, 4]].mean(dim=0))
    assert torch.allclose(ext_model.wte.weight[65], base_model.wte.weight[[1, 3, 5]].mean(dim=0))


def test_merge_bpe_vocab_injects_real_merges_without_breaking_base() -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    from kilat.data.midtrain_mix import _merge_bpe_vocab

    base_vocab = {"<|endoftext|>": 0, "a": 1, "b": 2, "c": 3, "Ġ": 4, "y": 5, "n": 6, "g": 7, "ab": 8}
    base_merges = [("a", "b")]
    tok_obj = Tokenizer(models.BPE(vocab=base_vocab, merges=base_merges))
    tok_obj.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_obj.decoder = decoders.ByteLevel()
    base_json = json.loads(tok_obj.to_str())

    donor_merges = [("a", "b"), ("Ġ", "y"), ("Ġy", "a"), ("Ġya", "n"), ("Ġyan", "g")]
    merged_json, subword_map, added = _merge_bpe_vocab(
        base_json=base_json,
        donor_merges=donor_merges,
        base_tok_encode=lambda s: [1, 2],
        donor_decode_token=lambda t: t,
        target_vocab_size=13,
    )
    assert added == 4
    ext_tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(merged_json)))
    assert ext_tok.encode("ab") == [8]
    assert ext_tok.encode(" yang") == [12]
    assert set(subword_map.keys()) == {"9", "10", "11", "12"}
