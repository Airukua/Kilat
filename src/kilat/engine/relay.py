"""Stateless multi-session ("relay") pre-training (150M 100B; the 500M run keeps notebooks/kilat_moe_500m_relay_marimo.py) on karpathy FineWeb-Edu 100B shards with a private HF checkpoint repo.

No session numbers: the checkpoint itself says where the data is. Shards are read in fixed blocks; the trainer stops
and saves when a block runs out (``stop_at_data_end``), which bumps the checkpoint's epoch, and the epoch is the
block index. A session pulls ``checkpoint-latest`` (SHA-256 verified), downloads the block that checkpoint is in,
resumes at the exact batch (``reset_dataloader_on_resume=false``), and moves to the next block until the wall-clock
budget runs out. Checkpoints are pushed in a background thread; superseded LFS blobs are deleted after each push
so repeated syncs never grow the repo. Notebooks pick a preset and call :func:`run_relay`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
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
MIN_LAUNCH_HOURS = 0.25  # model build + compile + exact-batch fast-forward; less than this left is not worth a launch


@dataclass(frozen=True)
class RelayPreset:
    config: str                      # repo-relative training config (fetched from GitHub when absent locally)
    hf_repo: str                     # default private checkpoint repo
    out_dir: str
    data_dir: str
    base_tokens_b: float             # token budget that config.training.max_steps / num_decay_steps are sized for
    token_options_b: Dict[str, float]  # UI label -> target billions of tokens; first is the default
    shards_per_block: int            # fixed for the whole run: the checkpoint epoch indexes these blocks


RELAY_PRESETS: Dict[str, RelayPreset] = {
    "150m": RelayPreset(
        config="configs/pretrain_moe_150m_100b.yaml",
        hf_repo="AiRukua/kilat-150m-moe-checkpoints",
        out_dir="./checkpoints/moe_150m_100b",
        data_dir="./data_fineweb_edu_100b",
        base_tokens_b=100.0,
        token_options_b={"100B Tokens (all 1001 shards, ~190,735 steps @ 32x8)": 100.0},
        # 40 shards = 4B tokens ~ 3.4 h at 1.61 s/step: ~3 blocks per 10.8 h session, ~8 GB of shards on disk
        shards_per_block=40,
    ),
}


def relay_steps(cfg_steps: int, cfg_eff_batch: int, base_tokens_b: float, target_tokens_b: float,
                eff_batch: int) -> int:
    """Rescale a config step count to another token budget and effective batch (same tokens, same cooldown share)."""
    return round(cfg_steps * (target_tokens_b / base_tokens_b) * cfg_eff_batch / eff_batch)


def block_shards(block: int, per_block: int) -> Tuple[int, int]:
    """Inclusive train-shard range of a 0-based block; raises once the dataset is exhausted."""
    start = block * per_block + 1
    if start > LAST_TRAIN_SHARD:
        raise ValueError(f"block {block} starts at shard {start} > {LAST_TRAIN_SHARD}: dataset exhausted")
    return start, min(LAST_TRAIN_SHARD, (block + 1) * per_block)


def n_blocks(per_block: int) -> int:
    return -(-LAST_TRAIN_SHARD // per_block)


def checkpoint_position(ckpt: Path) -> Tuple[int, int]:
    """(global step, data block) recorded in a checkpoint's manifest; (0, 0) for none or an old manifest."""
    manifest = ckpt / CHECKPOINT_MANIFEST_NAME
    if not manifest.is_file():
        return 0, 0
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return int(data.get("step") or 0), int(data.get("epoch") or 0)


def newest_checkpoint(out_dir: Path) -> Optional[Path]:
    """Completed checkpoint (manifest written) with the highest step, ``checkpoint-latest`` included."""
    done = [d for d in out_dir.glob("checkpoint-*") if d.is_dir() and d.name != "checkpoint-best"
            and (d / CHECKPOINT_MANIFEST_NAME).is_file()]
    return max(done, key=lambda d: (checkpoint_position(d)[0], d.stat().st_mtime)) if done else None


def gpu_precision() -> Tuple[str, bool]:
    """(precision, torch.compile allowed) for this GPU."""
    if not torch.cuda.is_available():
        return "fp32", False
    bf16 = torch.cuda.is_bf16_supported()
    return ("bf16" if bf16 else "fp16"), torch.cuda.get_device_properties(0).major >= MIN_COMPILE_SM


def prune_unreferenced_lfs(api: HfApi, repo: str) -> int:
    """Permanently delete LFS blobs the current repo head no longer references (old ``checkpoint-latest`` versions).

    Every push of ``checkpoint-latest`` leaves the previous weights and optimizer in git history; without this the
    private repo fills up after a few dozen syncs. Aborts (deletes nothing) unless every file at head is matched in
    the LFS listing, so the checkpoint just pushed can never be removed.
    """
    keep = {f.lfs.sha256 for f in api.list_repo_tree(repo, recursive=True, repo_type="model")
            if getattr(f, "lfs", None) is not None}
    lfs = list(api.list_lfs_files(repo, repo_type="model"))
    listed = {x.file_oid for x in lfs} | {x.oid for x in lfs}
    if not keep or not keep <= listed:
        return 0
    stale = [x for x in lfs if x.file_oid not in keep and x.oid not in keep]
    if stale:
        api.permanently_delete_lfs_files(repo, stale, repo_type="model")
    return len(stale)


def pull_latest_checkpoint(api: HfApi, repo: str, token: str, out_dir: Path) -> Optional[Path]:
    """Download and verify ``checkpoint-latest`` from the private repo; None when the repo has none yet."""
    if not any(f.startswith(f"{LATEST}/") for f in api.list_repo_files(repo_id=repo, repo_type="model")):
        return None
    snapshot_download(repo_id=repo, repo_type="model", token=token, local_dir=str(out_dir),
                      allow_patterns=[f"{LATEST}/**"], max_workers=DOWNLOAD_WORKERS)
    latest = out_dir / LATEST
    verify_checkpoint_manifest(latest)
    return latest


def download_block_shards(data_dir: Path, start: int, end: int) -> None:
    """Delete shards outside [start, end] (only one block on disk), then fetch this range plus the val shard."""
    for old in data_dir.glob("edu_fineweb_train_*.bin"):
        if not start <= int(old.stem.split("_")[-1]) <= end:
            old.unlink(missing_ok=True)
    patterns = ["edu_fineweb_val_000000.bin"] + [f"edu_fineweb_train_{i:06d}.bin" for i in range(start, end + 1)]
    snapshot_download(repo_id=DATASET_REPO, repo_type="dataset", revision=DATASET_REVISION, local_dir=str(data_dir),
                      allow_patterns=patterns, max_workers=DOWNLOAD_WORKERS)


class CheckpointSync:
    """Background push of the newest completed checkpoint to ``repo/checkpoint-latest`` without blocking the GPU."""

    def __init__(self, api: HfApi, repo: str, out_dir: Path) -> None:
        self.api, self.repo, self.out_dir = api, repo, out_dir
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
                               delete_patterns="*", commit_message=f"Relay sync {ckpt.name}")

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
        try:
            freed = prune_unreferenced_lfs(self.api, self.repo)
            if freed:
                print(f"🧹 Deleted {freed} superseded LFS files from {self.repo}")
        except Exception as exc:  # cleanup is best effort; the storage-limit path below still recovers
            print(f"⚠️ LFS cleanup skipped: {exc}")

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


def run_relay(preset: RelayPreset, config_path: Path, *, hf_repo: str, token: str, target_tokens_b: float,
              max_hours: float, compile_model: bool) -> Dict[str, Any]:
    """One molab session: resume from the latest checkpoint and train block after block until the budget runs out."""
    from kilat.configs.main_config import MainConfig

    if not token or not hf_repo:
        raise ValueError("hf_repo and an HF write token are required")
    t0 = time.monotonic()
    cfg = MainConfig.from_yaml(str(config_path))
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    out_dir, data_dir = Path(preset.out_dir), Path(preset.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    latest = pull_latest_checkpoint(api, hf_repo, token, out_dir)
    print(f"✅ Verified SHA-256 manifest for {latest}" if latest else f"🆕 No {LATEST} in {hf_repo}; starting from scratch.")
    precision, can_compile = gpu_precision()
    cfg_eff = cfg.dataloader.train_batch_size * cfg.training.gradient_accumulation_steps
    steps = relay_steps(cfg.training.max_steps, cfg_eff, preset.base_tokens_b, target_tokens_b, cfg_eff)
    decay = relay_steps(int(cfg.training.scheduler_kwargs["num_decay_steps"]), cfg_eff, preset.base_tokens_b,
                        target_tokens_b, cfg_eff)

    sync = CheckpointSync(api, hf_repo, out_dir)
    sync.start()
    returncode, blocks_done, status = 0, [], "budget"
    try:
        while True:
            ckpt = newest_checkpoint(out_dir)
            step, block = checkpoint_position(ckpt) if ckpt else (0, 0)
            if step >= steps:
                status = "finished"
                break
            left_h = max_hours - (time.monotonic() - t0) / 3600
            if left_h < MIN_LAUNCH_HOURS:
                break
            try:
                start, end = block_shards(block, preset.shards_per_block)
            except ValueError:
                status = "data_exhausted"
                break
            print(f"📥 Block {block + 1}/{n_blocks(preset.shards_per_block)}: shards {start:06d}..{end:06d}, "
                  f"resume step {step:,}, {left_h:.2f} h left")
            download_block_shards(data_dir, start, end)
            cmd = [
                sys.executable, "-m", "kilat.cli", "train", "--config", str(config_path),
                "--set", f"dataloader.train_data_path={data_dir / 'edu_fineweb_train_*.bin'}",
                "--set", f"dataloader.eval_data_path={data_dir / 'edu_fineweb_val_000000.bin'}",
                "--set", f"training.output_dir={out_dir}",
                "--set", f"training.resume_from_checkpoint={ckpt if ckpt else 'null'}",
                "--set", "training.reset_dataloader_on_resume=false",
                "--set", "training.stop_at_data_end=true",
                "--set", "training.early_stopping_patience=0",
                "--set", "training.auto_micro_batch=true",
                "--set", f"training.max_duration_hours={left_h:.3f}",
                "--set", f"training.max_steps={steps}",
                "--set", f'training.scheduler_kwargs={{"num_decay_steps": {decay}}}',
                "--set", f"training.precision={precision}",
                "--set", f"training.torch_compile={'true' if compile_model and can_compile else 'false'}",
            ]
            print("🚀 Launching:", " ".join(cmd))
            returncode = subprocess.run(cmd, check=False).returncode  # noqa: S603 - argv list, no shell
            new = newest_checkpoint(out_dir)
            new_step, new_block = checkpoint_position(new) if new else (0, 0)
            if returncode != 0:
                status = "error"
                break
            if new_block > block:
                blocks_done.append(block)
            elif new_step < steps:  # stopped inside the block
                rem_h = max_hours - (time.monotonic() - t0) / 3600
                if rem_h > MIN_LAUNCH_HOURS:
                    status = "stopped_early"
                    print(f"⚠️ Training exited at step {new_step:,} with {rem_h:.2f} h remaining.")
                break
    finally:
        sync.finish()
    final = newest_checkpoint(out_dir)
    step, block = checkpoint_position(final) if final else (0, 0)
    return {"returncode": returncode, "status": status, "step": step, "max_steps": steps, "decay_steps": decay,
            "block": block, "n_blocks": n_blocks(preset.shards_per_block), "blocks_done": blocks_done,
            "precision": precision, "sync_errors": sync.errors, "hf_repo": hf_repo}
