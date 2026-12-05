"""BDD tests for relay pre-training helpers. Only Hub network I/O is replaced (fake HfApi / snapshot_download)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List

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


def test_session_shards_cover_the_dataset_once_and_stop_at_the_end() -> None:
    with Scenario("110 shards per session"):
        n = relay.sessions_needed(110)
        ranges = [relay.session_shards(s, 110) for s in range(1, n + 1)]
        with Then("ranges are contiguous, start at 1 and end at the last train shard"):
            assert ranges[0][0] == 1 and ranges[-1][1] == relay.LAST_TRAIN_SHARD
            assert all(b[0] == a[1] + 1 for a, b in zip(ranges, ranges[1:]))
        with And("a session past the end is rejected instead of downloading nothing"):
            with pytest.raises(ValueError, match="exhausted"):
                relay.session_shards(n + 1, 110)


def test_download_deletes_only_shards_outside_this_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[dict] = []
    monkeypatch.setattr(relay, "snapshot_download", lambda **kw: calls.append(kw))
    with Scenario("session 2 of 3 shards each"):
        with Given("shards from session 1 and 2 on disk"):
            for i in (1, 3, 4):
                (tmp_path / f"edu_fineweb_train_{i:06d}.bin").write_bytes(b"x")
        with When("session 2 downloads"):
            relay.download_session_shards(tmp_path, 4, 6)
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

    def delete_repo(self, **kw: Any) -> None:
        self.recreated += 1

    def create_repo(self, **kw: Any) -> None:
        pass


def _ckpt(root: Path, name: str, mtime: float) -> Path:
    d = root / name
    d.mkdir()
    (d / "model.safetensors").write_bytes(name.encode())
    write_checkpoint_manifest(d)
    os.utime(d, (mtime, mtime))
    return d


def test_sync_pushes_newest_completed_checkpoint_once(tmp_path: Path) -> None:
    with Scenario("two completed checkpoints and one still being written"):
        _ckpt(tmp_path, "checkpoint-1000", 1.0)
        _ckpt(tmp_path, "checkpoint-2000", 2.0)
        (tmp_path / "checkpoint-3000").mkdir()  # no manifest yet: save in progress
        api = _FakeApi()
        sync = relay.CheckpointSync(api, "me/repo", tmp_path, session=1)  # type: ignore[arg-type]
        with When("it polls twice"):
            sync.sync_once()
            sync.sync_once()
        with Then("only the newest completed checkpoint is uploaded, once"):
            assert api.uploads == ["checkpoint-2000"]


def test_storage_limit_recreates_repo_only_for_a_verified_checkpoint(tmp_path: Path) -> None:
    with Scenario("private storage is full"):
        ckpt = _ckpt(tmp_path, "checkpoint-1000", 1.0)
        api = _FakeApi(fail_first_with="Private storage limit reached")
        sync = relay.CheckpointSync(api, "me/repo", tmp_path, session=1)  # type: ignore[arg-type]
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
