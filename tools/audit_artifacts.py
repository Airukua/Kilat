#!/usr/bin/env python3
"""Audit built wheel and sdist distributions before publishing to PyPI.

Verifies that ``dist/*.whl`` and ``dist/*.tar.gz`` contain no accidental
secrets, training checkpoints, `.pth` startup hooks, or unexpected binaries.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN_EXACT_NAMES = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".pt",
        ".pth",
        ".bin",
        ".safetensors",
        ".ckpt",
        ".onnx",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
    }
)

FORBIDDEN_PATH_PREFIXES = (
    ".git/",
    ".venv/",
    "verify_signoff/",
    "reports/",
)


def _check_member(member_path: str) -> str | None:
    """Return a violation reason if ``member_path`` is forbidden, else None."""
    normalized = member_path.lstrip("./")
    # Strip top-level sdist directory prefix (e.g. kilat-2.0.1/...)
    parts = normalized.split("/", 1)
    rel = parts[1] if len(parts) == 2 and parts[0].startswith("kilat-") else normalized
    name = Path(rel).name
    lower_name = name.lower()

    if name in FORBIDDEN_EXACT_NAMES or lower_name.startswith(".env."):
        return f"forbidden sensitive file: {member_path}"
    if any(rel.startswith(prefix) or f"/{prefix}" in rel for prefix in FORBIDDEN_PATH_PREFIXES):
        return f"forbidden directory content: {member_path}"
    suffix = Path(lower_name).suffix
    if suffix in FORBIDDEN_EXTENSIONS:
        return f"forbidden file extension ({suffix}): {member_path}"
    return None


def audit_wheel(path: Path) -> list[str]:
    """Audit all entries in a wheel archive."""
    with zipfile.ZipFile(path, "r") as zf:
        return [v for name in zf.namelist() if (v := _check_member(name)) is not None]


def audit_sdist(path: Path) -> list[str]:
    """Audit all entries in a source distribution tarball."""
    with tarfile.open(path, "r:gz") as tf:
        return [v for m in tf.getmembers() if (v := _check_member(m.name)) is not None]


def audit_dist_dir(dist_dir: Path) -> int:
    """Audit all `.whl` and `.tar.gz` artifacts in ``dist_dir``."""
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if not wheels or not sdists:
        print(f"ERROR: Expected both .whl and .tar.gz in {dist_dir}, found {len(wheels)} wheel(s), {len(sdists)} sdist(s).")
        return 1

    violations: list[str] = []
    for whl in wheels:
        print(f"Auditing wheel: {whl.name}")
        violations.extend(audit_wheel(whl))
    for sdist in sdists:
        print(f"Auditing sdist: {sdist.name}")
        violations.extend(audit_sdist(sdist))

    if violations:
        print("FAILED: Distribution artifact audit found violations:")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(f"PASSED: {len(wheels)} wheel(s) and {len(sdists)} sdist(s) passed artifact audit.")
    return 0


def main() -> int:
    dist_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist")
    return audit_dist_dir(dist_dir)


if __name__ == "__main__":
    sys.exit(main())
