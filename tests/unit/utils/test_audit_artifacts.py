"""Unit tests for distribution artifact security audit (tools/audit_artifacts.py)."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

from tests.shared.bdd import And, Given, Scenario, Then, When
from tools.audit_artifacts import audit_dist_dir


def _write_wheel(path: Path, entries: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for entry in entries:
            zf.writestr(entry, b"data")


def _write_sdist(path: Path, entries: list[str]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for entry in entries:
            info = tarfile.TarInfo(name=entry)
            payload = b"data"
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))


def test_audit_dist_dir_passes_on_clean_artifacts(tmp_path):
    with Scenario("Unit: Clean wheel and sdist pass artifact audit"):
        with Given("a dist directory with clean wheel and sdist"):
            _write_wheel(tmp_path / "kilat-2.0.1-py3-none-any.whl", ["kilat/__init__.py", "kilat-2.0.1.dist-info/METADATA"])
            _write_sdist(tmp_path / "kilat-2.0.1.tar.gz", ["kilat-2.0.1/src/kilat/__init__.py", "kilat-2.0.1/pyproject.toml"])
        with When("running audit_dist_dir"):
            rc = audit_dist_dir(tmp_path)
        with Then("the audit succeeds"):
            assert rc == 0


def test_audit_dist_dir_rejects_sensitive_and_ml_artifacts(tmp_path):
    with Scenario("Unit: Wheel/sdist with secrets, checkpoints, or .pth hooks fail audit"):
        for bad_entry in [
            "kilat/.env",
            "kilat/evil.pth",
            "kilat/weights.safetensors",
            "kilat/ckpt.pt",
            "verify_signoff/report.json",
        ]:
            dist_sub = tmp_path / bad_entry.replace("/", "_")
            dist_sub.mkdir()
            _write_wheel(dist_sub / "kilat-2.0.1-py3-none-any.whl", ["kilat/__init__.py", bad_entry])
            _write_sdist(dist_sub / "kilat-2.0.1.tar.gz", ["kilat-2.0.1/src/kilat/__init__.py"])
            with And(f"bad entry {bad_entry} is present"):
                assert audit_dist_dir(dist_sub) == 1
