"""Stateless multi-session ("relay") pre-training (150M 100B; the 500M run keeps notebooks/kilat_moe_500m_relay_marimo.py) on karpathy FineWeb-Edu 100B shards with a private HF checkpoint repo.

One session: pull ``checkpoint-latest`` from the private repo (SHA-256 manifest verified), download only this
session's ``.bin`` shards, train with a wall-clock budget, and push each completed checkpoint in a background
thread. Notebooks pick a preset and call :func:`run_relay_session`; all logic lives here.
"""
from __future__ import annotations

import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from huggingface_hub import HfApi, snapshot_download

from kilat.engine.checkpoint import CHECKPOINT_MANIFEST_NAME, verify_checkpoint_manifest

DATASET_REPO = "karpathy/fineweb-edu-100B-gpt2-token-shards"
DATASET_REVISION = "a33f75d78c7f74236fb03754ec1eb3cc77507d64"  # same pin as configs/benchmark/full.yaml
LAST_TRAIN_SHARD = 1001  # at DATASET_REVISION: train_000001..001001 (100M tokens each, last 66M = 100.07B); 000000 is val
LATEST = "checkpoint-latest"
SYNC_POLL_S = 30.0
DOWNLOAD_WORKERS = 8
MAX_EVAL_BATCH = 32
MIN_COMPILE_SM = 8


@dataclass(frozen=True)
class RelayPreset:
    config: str                      # repo-relative training config (fetched from GitHub when absent locally)
    hf_repo: str                     # default private checkpoint repo
    out_dir: str
    data_dir: str
    base_tokens_b: float             # token budget that config.training.max_steps / num_decay_steps are sized for
    token_options_b: Dict[str, float]  # UI label -> target billions of tokens; first is the default
    shards_per_session: int
    batch_tiers: Dict[str, Tuple[int, int]]  # UI label -> (micro batch, grad accum)
    auto_tiers: List[Tuple[float, Tuple[int, int]]]  # (min VRAM GB, tier), checked in order; last is the fallback


RELAY_PRESETS: Dict[str, RelayPreset] = {
    "150m": RelayPreset(
        config="configs/pretrain_moe_150m_100b.yaml",
        hf_repo="AiRukua/kilat-150m-moe-checkpoints",
        out_dir="./checkpoints/moe_150m_100b",
        data_dir="./data_fineweb_edu_100b",
        base_tokens_b=100.0,
        token_options_b={"100B Token (semua 1001 shard, ~190.735 step @ 32x8)": 100.0},
        # shortcut: estimated from the 500M rate (~6B tokens / 10.8 h) x ~2 (half the active params); set from the
        # first session's measured tok/s
        shards_per_session=110,
        batch_tiers={"32 x 8 (eff=256 — A100/H100 80 GB, Blackwell 96 GB)": (32, 8),
                     "16 x 16 (eff=256 — A100 40 GB)": (16, 16)},
        # shortcut: only 32x8 is known to fit (150M 10B run on A100 80 GB); measure before raising the micro batch
        auto_tiers=[(70.0, (32, 8)), (0.0, (16, 16))],
    ),
}


def relay_steps(cfg_steps: int, cfg_eff_batch: int, base_tokens_b: float, target_tokens_b: float,
                eff_batch: int) -> int:
    """Rescale a config step count to another token budget and effective batch (same tokens, same cooldown share)."""
    return round(cfg_steps * (target_tokens_b / base_tokens_b) * cfg_eff_batch / eff_batch)


def session_shards(session: int, per_session: int) -> Tuple[int, int]:
    """Inclusive train-shard index range of a 1-based session."""
    start = (session - 1) * per_session + 1
    if start > LAST_TRAIN_SHARD:
        raise ValueError(f"session {session} starts at shard {start} > {LAST_TRAIN_SHARD}: dataset exhausted")
    return start, min(LAST_TRAIN_SHARD, session * per_session)


def sessions_needed(per_session: int) -> int:
    return -(-LAST_TRAIN_SHARD // per_session)


def pick_batch(preset: RelayPreset, tier_label: str) -> Tuple[str, int, int, bool]:
    """(precision, micro batch, grad accum, compile allowed) for this GPU; ``tier_label`` 'auto' picks by VRAM."""
    if not torch.cuda.is_available():
        return "fp32", 2, 1, False
    props = torch.cuda.get_device_properties(0)
    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if tier_label in preset.batch_tiers:
        micro, accum = preset.batch_tiers[tier_label]
    else:
        vram_gb = props.total_memory / 1e9
        micro, accum = next(tier for min_gb, tier in preset.auto_tiers if vram_gb >= min_gb)
    return precision, micro, accum, props.major >= MIN_COMPILE_SM


def pull_latest_checkpoint(api: HfApi, repo: str, token: str, out_dir: Path) -> Optional[Path]:
    """Download and verify ``checkpoint-latest`` from the private repo; None when the repo has none yet."""
    if not any(f.startswith(f"{LATEST}/") for f in api.list_repo_files(repo_id=repo, repo_type="model")):
        return None
    snapshot_download(repo_id=repo, repo_type="model", token=token, local_dir=str(out_dir),
                      allow_patterns=[f"{LATEST}/**"], max_workers=DOWNLOAD_WORKERS)
    latest = out_dir / LATEST
    verify_checkpoint_manifest(latest)
    return latest


def download_session_shards(data_dir: Path, start: int, end: int) -> None:
    """Delete shards outside [start, end] (disk is per-session), then fetch this range plus the val shard."""
    for old in data_dir.glob("edu_fineweb_train_*.bin"):
        if not start <= int(old.stem.split("_")[-1]) <= end:
            old.unlink(missing_ok=True)
    patterns = ["edu_fineweb_val_000000.bin"] + [f"edu_fineweb_train_{i:06d}.bin" for i in range(start, end + 1)]
    snapshot_download(repo_id=DATASET_REPO, repo_type="dataset", revision=DATASET_REVISION, local_dir=str(data_dir),
                      allow_patterns=patterns, max_workers=DOWNLOAD_WORKERS)


class CheckpointSync:
    """Background push of the newest completed checkpoint to ``repo/checkpoint-latest`` without blocking the GPU."""

    def __init__(self, api: HfApi, repo: str, out_dir: Path, session: int) -> None:
        self.api, self.repo, self.out_dir, self.session = api, repo, out_dir, session
        self.uploaded: Dict[str, float] = {}
        self.errors: List[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _newest(self) -> Optional[Path]:
        done = [d for d in self.out_dir.glob("checkpoint-*")
                if d.is_dir() and d.name not in (LATEST, "checkpoint-best") and (d / CHECKPOINT_MANIFEST_NAME).is_file()]
        return max(done, key=lambda p: p.stat().st_mtime) if done else None

    def _upload(self, ckpt: Path) -> None:
        self.api.upload_folder(folder_path=str(ckpt), repo_id=self.repo, repo_type="model", path_in_repo=LATEST,
                               delete_patterns="*", commit_message=f"Relay Session {self.session}: sync {ckpt.name}")

    def sync_once(self) -> None:
        ckpt = self._newest()
        if ckpt is None:
            return
        mtime = (ckpt / CHECKPOINT_MANIFEST_NAME).stat().st_mtime
        if self.uploaded.get(ckpt.name) == mtime:
            return
        try:
            print(f"☁️ Uploading {ckpt.name} -> {self.repo}/{LATEST} ...")
            self._upload(ckpt)
        except Exception as exc:  # network/Hub errors must not kill training; retried on the next poll
            if "Private storage limit" not in str(exc):
                self._fail(ckpt, exc)
                return
            try:  # free-tier private storage full: recreate the repo, but only after the local copy verifies
                verify_checkpoint_manifest(ckpt)
                print(f"♻️ Private storage full; recreating {self.repo} and retrying {ckpt.name} ...")
                self.api.delete_repo(repo_id=self.repo, repo_type="model")
                self.api.create_repo(repo_id=self.repo, repo_type="model", private=True, exist_ok=True)
                self._upload(ckpt)
            except Exception as retry_exc:
                self._fail(ckpt, retry_exc)
                return
        self.uploaded[ckpt.name] = mtime
        print(f"✅ Synced {ckpt.name} to {self.repo}/{LATEST}")

    def _fail(self, ckpt: Path, exc: Exception) -> None:
        self.errors.append(str(exc))
        print(f"⚠️ HF sync warning ({ckpt.name}): {exc}")

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sync_once()
            self._stop.wait(SYNC_POLL_S)

    def start(self) -> None:
        self._thread.start()

    def finish(self) -> None:
        """Stop polling and push the final checkpoint synchronously."""
        self._stop.set()
        self._thread.join(timeout=10.0)
        self.sync_once()


def run_relay_session(preset: RelayPreset, config_path: Path, *, hf_repo: str, token: str, session: int,
                      shards_per_session: int, target_tokens_b: float, tier_label: str, max_hours: float,
                      compile_model: bool) -> Dict[str, Any]:
    """Pull checkpoint, download shards, train one session with background sync. Returns a summary."""
    from kilat.configs.main_config import MainConfig

    if not token or not hf_repo:
        raise ValueError("hf_repo and an HF write token are required")
    cfg = MainConfig.from_yaml(str(config_path))
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    out_dir, data_dir = Path(preset.out_dir), Path(preset.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    latest = pull_latest_checkpoint(api, hf_repo, token, out_dir)
    print(f"✅ Verified SHA-256 manifest for {latest}" if latest else f"🆕 No {LATEST} in {hf_repo}; starting from scratch.")
    start, end = session_shards(session, shards_per_session)
    print(f"📥 Downloading shards {start:06d}..{end:06d} ({end - start + 1} train + 1 val) ...")
    download_session_shards(data_dir, start, end)

    precision, micro, accum, can_compile = pick_batch(preset, tier_label)
    cfg_eff = cfg.dataloader.train_batch_size * cfg.training.gradient_accumulation_steps
    steps = relay_steps(cfg.training.max_steps, cfg_eff, preset.base_tokens_b, target_tokens_b, micro * accum)
    decay = relay_steps(int(cfg.training.scheduler_kwargs["num_decay_steps"]), cfg_eff, preset.base_tokens_b,
                        target_tokens_b, micro * accum)

    sync = CheckpointSync(api, hf_repo, out_dir, session)
    sync.start()
    cmd = [
        sys.executable, "-m", "kilat.cli", "train", "--config", str(config_path),
        "--set", f"dataloader.train_data_path={data_dir / 'edu_fineweb_train_*.bin'}",
        "--set", f"dataloader.eval_data_path={data_dir / 'edu_fineweb_val_000000.bin'}",
        "--set", f"dataloader.train_batch_size={micro}",
        "--set", f"dataloader.eval_batch_size={min(micro, MAX_EVAL_BATCH)}",
        "--set", f"training.output_dir={out_dir}",
        "--set", f"training.resume_from_checkpoint={latest if latest else 'null'}",
        "--set", "training.reset_dataloader_on_resume=true",
        "--set", f"training.max_duration_hours={max_hours:.2f}",
        "--set", f"training.max_steps={steps}",
        "--set", f'training.scheduler_kwargs={{"num_decay_steps": {decay}}}',
        "--set", f"training.gradient_accumulation_steps={accum}",
        "--set", f"training.precision={precision}",
        "--set", f"training.torch_compile={'true' if compile_model and can_compile else 'false'}",
    ]
    print("🚀 Launching:", " ".join(cmd))
    try:
        returncode = subprocess.run(cmd, check=False).returncode  # noqa: S603 - argv list, no shell
    finally:
        sync.finish()
    return {"returncode": returncode, "session": session, "shards": (start, end), "max_steps": steps,
            "decay_steps": decay, "micro_batch": micro, "grad_accum": accum, "precision": precision,
            "sync_errors": sync.errors, "hf_repo": hf_repo}
