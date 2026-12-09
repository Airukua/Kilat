"""BDD tests for relay pre-training helpers. Only Hub network I/O is replaced (fake HfApi / snapshot_download)."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest

from kilat.engine.checkpoint import write_checkpoint_manifest
from kilat.engine import relay
from tests.shared.bdd import And, Given, Scenario, Then, When


def test_500m_step_math_matches_the_running_relay_notebook() -> None:
    with Scenario("the 500M run in progress keeps its exact schedule after the refactor"):
        for target in (60.0, 30.0):
            for eff in (240, 256):
                with Then(f"{target}B at eff batch {eff} gives the old notebook's max/decay steps"):
                    old = round(57220 * (target / 30.0) * 256 / eff), round(8583 * (target / 30.0) * 256 / eff)
                    assert (relay.relay_steps(57220, 256, 30.0, target, eff),
                            relay.relay_steps(8583, 256, 30.0, target, eff)) == old


def test_blocks_cover_the_dataset_once_and_stop_at_the_end() -> None:
    with Scenario("40 shards per block"):
        n = relay.n_blocks(40)
        ranges = [relay.block_shards(b, 40) for b in range(n)]
        with Then("ranges are contiguous, start at 1 and end at the last train shard"):
            assert ranges[0][0] == 1 and ranges[-1][1] == relay.LAST_TRAIN_SHARD
            assert all(b[0] == a[1] + 1 for a, b in zip(ranges, ranges[1:]))
        with And("a block past the end is rejected instead of downloading nothing"):
            with pytest.raises(ValueError, match="exhausted"):
                relay.block_shards(n, 40)


def test_resume_point_is_read_from_the_checkpoint_manifest(tmp_path: Path) -> None:
    with Scenario("a pulled checkpoint-latest and newer local checkpoints"):
        _ckpt(tmp_path, "checkpoint-latest", 5.0, step=3000, epoch=1.0)
        _ckpt(tmp_path, "checkpoint-4000", 1.0, step=4000, epoch=1.0)
        _ckpt(tmp_path, "checkpoint-4100", 2.0, step=4100, epoch=2.0)
        (tmp_path / "checkpoint-5000").mkdir()  # save in progress
        with Then("the highest completed step wins and its epoch is the data block"):
            newest = relay.newest_checkpoint(tmp_path)
            assert newest is not None and newest.name == "checkpoint-4100"
            assert relay.checkpoint_position(newest) == (4100, 2)
        with And("a checkpoint from before epochs were recorded starts at block 0"):
            old = _ckpt(tmp_path, "checkpoint-old", 1.0)
            assert relay.checkpoint_position(old) == (0, 0)


def test_download_deletes_only_shards_outside_this_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[dict] = []
    monkeypatch.setattr(relay, "snapshot_download", lambda **kw: calls.append(kw))
    with Scenario("session 2 of 3 shards each"):
        with Given("shards from session 1 and 2 on disk"):
            for i in (1, 3, 4):
                (tmp_path / f"edu_fineweb_train_{i:06d}.bin").write_bytes(b"x")
        with When("session 2 downloads"):
            relay.download_block_shards(tmp_path, 4, 6)
        with Then("session 1 shards are gone, session 2 shard stays, val + 4..6 at the pinned revision requested"):
            assert sorted(p.name for p in tmp_path.iterdir()) == ["edu_fineweb_train_000004.bin"]
            assert calls[0]["revision"] == relay.DATASET_REVISION
            assert calls[0]["allow_patterns"] == ["edu_fineweb_val_000000.bin"] + [
                f"edu_fineweb_train_{i:06d}.bin" for i in (4, 5, 6)]


class _FakeApi:
    def __init__(self, fail_first_with: str = "") -> None:
        self.fail_first_with, self.uploads, self.recreated = fail_first_with, [], 0

    def upload_folder(self, **kw: Any) -> None:
        if self.fail_first_with:
            msg, self.fail_first_with = self.fail_first_with, ""
            raise RuntimeError(msg)
        self.uploads.append(Path(kw["folder_path"]).name)

    def list_repo_tree(self, *a: Any, **kw: Any) -> List[Any]:
        return []

    def list_lfs_files(self, *a: Any, **kw: Any) -> List[Any]:
        return []

    def delete_repo(self, **kw: Any) -> None:
        self.recreated += 1

    def create_repo(self, **kw: Any) -> None:
        pass


def _ckpt(root: Path, name: str, mtime: float, step: Optional[int] = None, epoch: Optional[float] = None) -> Path:
    d = root / name
    d.mkdir()
    (d / "model.safetensors").write_bytes(name.encode())
    write_checkpoint_manifest(d, step=step, epoch=epoch)
    os.utime(d, (mtime, mtime))
    return d


def test_sync_pushes_newest_completed_checkpoint_once(tmp_path: Path) -> None:
    with Scenario("two completed checkpoints and one still being written"):
        _ckpt(tmp_path, "checkpoint-1000", 1.0)
        _ckpt(tmp_path, "checkpoint-2000", 2.0)
        (tmp_path / "checkpoint-3000").mkdir()  # no manifest yet: save in progress
        api = _FakeApi()
        sync = relay.CheckpointSync(api, "me/repo", tmp_path)  # type: ignore[arg-type]
        with When("it polls twice"):
            sync.sync_once()
            sync.sync_once()
        with Then("only the newest completed checkpoint is uploaded, once"):
            assert api.uploads == ["checkpoint-2000"]


def test_storage_limit_recreates_repo_only_for_a_verified_checkpoint(tmp_path: Path) -> None:
    with Scenario("private storage is full"):
        ckpt = _ckpt(tmp_path, "checkpoint-1000", 1.0)
        api = _FakeApi(fail_first_with="Private storage limit reached")
        sync = relay.CheckpointSync(api, "me/repo", tmp_path)  # type: ignore[arg-type]
        with When("the local checkpoint verifies"):
            sync.sync_once()
        with Then("the repo is recreated and the upload retried"):
            assert api.recreated == 1 and api.uploads == ["checkpoint-1000"] and not sync.errors
        with Given("a corrupted local checkpoint and a full repo again"):
            (ckpt / "model.safetensors").write_bytes(b"corrupt")
            sync.uploaded.clear()
            api.fail_first_with = "Private storage limit reached"
        with When("it syncs"):
            sync.sync_once()
        with Then("the remote repo is NOT deleted and the error is recorded"):
            assert api.recreated == 1 and sync.errors


class _LfsApi:
    def __init__(self, head: List[str], blobs: List[str]) -> None:
        self.head, self.blobs, self.deleted = head, blobs, []

    def list_repo_tree(self, *a: Any, **kw: Any) -> List[Any]:
        return [SimpleNamespace(path=f"checkpoint-latest/{h}", lfs=SimpleNamespace(sha256=h)) for h in self.head] + [
            SimpleNamespace(path="checkpoint-latest/config.json", lfs=None)]

    def list_lfs_files(self, *a: Any, **kw: Any) -> List[Any]:
        return [SimpleNamespace(file_oid=b, oid="x" + b) for b in self.blobs]

    def permanently_delete_lfs_files(self, repo: str, files: List[Any], **kw: Any) -> None:
        self.deleted += [f.file_oid for f in files]


def test_repeated_syncs_delete_superseded_blobs_but_never_the_current_checkpoint() -> None:
    with Scenario("checkpoint-latest pushed three times"):
        api = _LfsApi(head=["w3", "opt3"], blobs=["w1", "opt1", "w2", "opt2", "w3", "opt3"])
        with When("history is pruned"):
            n = relay.prune_unreferenced_lfs(api, "me/repo")  # type: ignore[arg-type]
        with Then("only the older versions are deleted"):
            assert n == 4 and sorted(api.deleted) == ["opt1", "opt2", "w1", "w2"]
        with Given("an LFS listing that does not contain a file at head (ids not comparable)"):
            api = _LfsApi(head=["w3", "opt3"], blobs=["w1", "w3"])
        with Then("nothing is deleted"):
            assert relay.prune_unreferenced_lfs(api, "me/repo") == 0 and api.deleted == []  # type: ignore[arg-type]
        with Given("a head listing with no LFS files at all"):
            api = _LfsApi(head=[], blobs=["w1"])
        with Then("nothing is deleted"):
            assert relay.prune_unreferenced_lfs(api, "me/repo") == 0 and api.deleted == []  # type: ignore[arg-type]


def test_pretrain_configs_disable_early_stopping() -> None:
    import yaml

    with Scenario("unattended pretraining configs never halt on val-loss plateau"):
        for path in sorted(Path("configs").glob("pretrain_*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            patience = data.get("training", {}).get("early_stopping_patience")
            with Then(f"{path.name} has early_stopping_patience disabled"):
                assert patience in (0, None), f"{path} has early_stopping_patience={patience}"
