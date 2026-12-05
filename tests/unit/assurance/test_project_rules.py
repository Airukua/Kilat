"""BDD tests for the KLT ratchet rules run by ``make check`` (kilat.assurance.project_rules).

Proves:
1. New files over MAX_FILE_LINES fail; listed long files fail only when they grow.
2. Numeric literal defaults fail in benchmarking code (args and dataclass fields), not elsewhere.
3. Every debt-register entry points at an existing file and is not stale-high.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kilat.assurance.project_rules import KNOWN_HARDCODED_DEFAULTS, KNOWN_LONG_FILES, MAX_FILE_LINES
from kilat.assurance.quality import audit_python_code
from tests.shared.bdd import Scenario, Then, When


def _rules(code: str, filename: str) -> list:
    return [f.rule for f in audit_python_code(code, filename)]


def test_file_length_ratchet() -> None:
    long_file, ceiling = next(iter(KNOWN_LONG_FILES.items()))
    with Scenario("files may not grow past their limit"):
        with Then("a new long file fails, a listed file fails only above its recorded size"):
            assert "KLT-LOC" in _rules("x = 1\n" * (MAX_FILE_LINES + 1), "src/kilat/new_module.py")
            assert "KLT-LOC" not in _rules("x = 1\n" * ceiling, long_file)
            assert "KLT-LOC" in _rules("x = 1\n" * (ceiling + 1), long_file)


@pytest.mark.parametrize("code", [
    "def f(lr=3e-4):\n    pass\n",
    "def f(*, steps=-1):\n    pass\n",
    "class C:\n    steps: int = 1000\n",
])
def test_numeric_defaults_fail_in_benchmarking(code: str) -> None:
    with Scenario("experiment numbers belong in configs/benchmark/*.yaml"):
        with When("benchmarking code hardcodes a numeric default"):
            rules = _rules(code, "src/kilat/benchmarking/new_phase.py")
        with Then("the auditor flags it, but not outside benchmarking"):
            assert "KLT-HARDCODE" in rules
            assert "KLT-HARDCODE" not in _rules(code, "src/kilat/engine/new_module.py")


def test_non_numeric_defaults_are_allowed_in_benchmarking() -> None:
    assert _rules("def f(seen=None, name='x', flag=True):\n    pass\n", "src/kilat/benchmarking/a.py") == []


@pytest.mark.parametrize("path", sorted({**KNOWN_LONG_FILES, **KNOWN_HARDCODED_DEFAULTS}))
def test_debt_register_entries_exist(path: str) -> None:
    assert Path(path).is_file(), f"{path} is listed as debt but no longer exists: delete its entry"


@pytest.mark.parametrize("path,ceiling", sorted(KNOWN_LONG_FILES.items()))
def test_long_file_register_is_tight(path: str, ceiling: int) -> None:
    n_lines = len(Path(path).read_text().splitlines())
    assert n_lines == ceiling, f"{path} has {n_lines} lines; set its KNOWN_LONG_FILES entry to {n_lines}"
