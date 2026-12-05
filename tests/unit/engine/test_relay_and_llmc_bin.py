from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from kilat.configs.training_config import TrainingConfig
from kilat.data.dataset import PretrainingDataset, _LLMC_BIN_HEADER_INTS, _LLMC_BIN_MAGIC, _LLMC_BIN_VERSION
from kilat.engine.args import TrainingArguments
from kilat.engine.trainer import KilatTrainer


def _write_llmc_bin(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(_LLMC_BIN_HEADER_INTS, dtype=np.int32)
    header[0] = _LLMC_BIN_MAGIC
    header[1] = _LLMC_BIN_VERSION
    header[2] = len(tokens)
    with open(path, "wb") as f:
        header.tofile(f)
        tokens.astype(np.uint16).tofile(f)


def test_llmc_bin_autodetect_single_and_multifile(tmp_path: Path) -> None:
    shard1 = np.arange(100, 164, dtype=np.uint16)
    shard2 = np.arange(200, 264, dtype=np.uint16)
    p1 = tmp_path / "edu_fineweb_train_000001.bin"
    p2 = tmp_path / "edu_fineweb_train_000002.bin"
    _write_llmc_bin(p1, shard1)
    _write_llmc_bin(p2, shard2)

    ds = PretrainingDataset(str(tmp_path / "edu_fineweb_train_*.bin"), chunk_size=32)
    assert len(ds) == 4
    assert ds[0]["input_ids"] == list(range(100, 132))
    assert ds[2]["input_ids"] == list(range(200, 232))


def test_llmc_bin_rejects_truncated_shard(tmp_path: Path) -> None:
    p = tmp_path / "corrupt.bin"
    header = np.zeros(_LLMC_BIN_HEADER_INTS, dtype=np.int32)
    header[0] = _LLMC_BIN_MAGIC
    header[1] = _LLMC_BIN_VERSION
    header[2] = 5000  # claims 5000 uint16 tokens, but payload is only 16
    with open(p, "wb") as f:
        header.tofile(f)
        np.arange(16, dtype=np.uint16).tofile(f)

    with pytest.raises(ValueError, match="Corrupted llm.c shard"):
        PretrainingDataset(str(p), chunk_size=16)


def test_raw_bin_backward_compatible(tmp_path: Path) -> None:
    p = tmp_path / "raw_int32.bin"
    np.arange(64, dtype=np.int32).tofile(p)
    ds = PretrainingDataset(str(p), chunk_size=16, dtype=np.int32)
    assert len(ds) == 4
    assert ds[1]["input_ids"] == list(range(16, 32))


def test_training_config_and_args_relay_fields_roundtrip() -> None:
    cfg = TrainingConfig(
        training_mode="steps",
        max_steps=100,
        precision="fp32",
        max_duration_hours=10.5,
        reset_dataloader_on_resume=True,
    )
    d = cfg.to_dict()
    assert d["max_duration_hours"] == pytest.approx(10.5)
    assert d["reset_dataloader_on_resume"] is True

    args = TrainingArguments.from_dict(d)
    assert args.max_duration_hours == pytest.approx(10.5)
    assert args.reset_dataloader_on_resume is True

    with pytest.raises(ValueError, match="max_duration_hours"):
        TrainingConfig(training_mode="steps", max_steps=10, precision="fp32", max_duration_hours=0.0)


def test_trainer_max_duration_graceful_stop_and_shard_reset_resume(tmp_path: Path) -> None:
    from kilat.configs.model_config import KilatConfig
    from kilat.models.transformer import KilatTransformer

    tiny_cfg = KilatConfig(
        vocab_size=32,
        n_embd=16,
        n_layer=1,
        n_head=2,
        latent_dim=8,
        max_position_embeddings=16,
        use_rope=False,
        ffn_mode="dense",
    )

    def _make_loader(offset: int) -> DataLoader:
        samples = [
            {
                "input_ids": torch.arange(offset, offset + 8, dtype=torch.long) % 32,
                "labels": (torch.arange(offset, offset + 8, dtype=torch.long) + 1) % 32,
            }
            for _ in range(12)
        ]
        return DataLoader(samples, batch_size=2, shuffle=False)

    out_dir = tmp_path / "relay_ckpt"
    # Session 1: tiny wall-clock budget forces graceful stop before max_steps=6
    args1 = TrainingArguments(
        output_dir=str(out_dir),
        training_mode="steps",
        max_steps=6,
        precision="fp32",
        logging_steps=100,
        eval_steps=0,
        save_steps=100,
        max_duration_hours=1e-9,
        save_checkpoints=True,
        seed=42,
    )
    t1 = KilatTrainer(KilatTransformer(tiny_cfg), args1, _make_loader(0))
    time.sleep(0.002)
    state1 = t1.train()

    assert 1 <= state1.global_step < 6
    assert (out_dir / f"checkpoint-{state1.global_step}").is_dir()
    assert not (out_dir / "checkpoint-final").exists()

    # Session 2: resume on fresh shard with reset_dataloader_on_resume=True and finish
    args2 = TrainingArguments(
        output_dir=str(out_dir),
        training_mode="steps",
        max_steps=6,
        precision="fp32",
        logging_steps=100,
        eval_steps=0,
        save_steps=100,
        resume_from_checkpoint="latest",
        reset_dataloader_on_resume=True,
        save_checkpoints=True,
        seed=42,
    )
    t2 = KilatTrainer(KilatTransformer(tiny_cfg), args2, _make_loader(10))
    state2 = t2.train()

    assert state2.global_step == 6
    assert (out_dir / "checkpoint-final").is_dir()


def test_trainer_stops_at_data_end_and_next_block_resumes_from_its_first_batch(tmp_path: Path) -> None:
    import json

    from kilat.configs.model_config import KilatConfig
    from kilat.models.transformer import KilatTransformer

    tiny_cfg = KilatConfig(vocab_size=32, n_embd=16, n_layer=1, n_head=2, latent_dim=8,
                           max_position_embeddings=16, use_rope=False, ffn_mode="dense")

    def _loader(offset: int, batch_size: int = 2) -> DataLoader:
        samples = [{"input_ids": torch.arange(offset + i, offset + i + 8) % 32,
                    "labels": (torch.arange(offset + i, offset + i + 8) + 1) % 32} for i in range(12)]
        return DataLoader(samples, batch_size=batch_size, shuffle=False)

    out_dir = tmp_path / "blocks"

    def _args(**kw: object) -> TrainingArguments:
        return TrainingArguments(output_dir=str(out_dir), training_mode="steps", max_steps=10, precision="fp32",
                                 logging_steps=100, eval_steps=0, save_steps=100, gradient_accumulation_steps=2,
                                 stop_at_data_end=True, save_checkpoints=True, seed=42, **kw)

    # Block 0: 12 samples / batch 2 / accum 2 = 3 steps, then the data runs out
    state = KilatTrainer(KilatTransformer(tiny_cfg), _args(), _loader(0)).train()
    assert state.global_step == 3 and int(state.epoch) == 1
    manifest = json.loads((out_dir / "checkpoint-3" / "checkpoint_manifest.json").read_text())
    assert manifest["step"] == 3 and manifest["epoch"] == 1.0
    assert not (out_dir / "checkpoint-final").exists()

    # Block 1: exact resume, starts at the new block's first batch and stops at its end
    t2 = KilatTrainer(KilatTransformer(tiny_cfg), _args(resume_from_checkpoint=str(out_dir / "checkpoint-3")),
                      _loader(100))
    state2 = t2.train()
    assert state2.global_step == 6 and int(state2.epoch) == 2

    # A different micro batch on resume fast-forwards the same number of samples
    from kilat.engine.checkpoint import capture_rng_state

    t3 = KilatTrainer(KilatTransformer(tiny_cfg), _args(), _loader(0, batch_size=4))
    for saved, expected in (({"micro_batch": 2}, 3), ({}, 6)):
        object.__setattr__(t3.state, "_resumed_dataloader_state",
                           {"epoch_iter_rng_state": capture_rng_state(), "batches_in_current_cycle": 6, **saved})
        assert t3._open_data_iter()[1] == expected
