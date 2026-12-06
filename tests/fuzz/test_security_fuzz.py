"""Property-based fuzz tests for Kilat security primitives."""

from __future__ import annotations

import os
import re
from pathlib import Path
from unittest.mock import patch

from hypothesis import given, settings
from hypothesis import strategies as st

from kilat.utils.security import (
    UnsafePathError,
    is_pinned_revision,
    is_trusted_module,
    safe_join,
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@settings(max_examples=100)
@given(rel=st.text(max_size=120))
def test_fuzz_safe_join_never_escapes_root(tmp_path_factory, rel: str):
    root = tmp_path_factory.mktemp("kilat_fuzz_root").resolve()
    try:
        resolved = safe_join(root, rel)
    except UnsafePathError:
        return
    # Any accepted path must strictly remain inside root.
    resolved.relative_to(root)


@settings(max_examples=100)
@given(mod=st.text(max_size=80))
def test_fuzz_is_trusted_module_default_allowlist(mod: str):
    env_clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("KILAT_TRUSTED_MODULES", "KILAT_TOKENIZER_BUILDER")
    }
    with patch.dict(os.environ, env_clean, clear=True):
        if is_trusted_module(mod):
            assert mod == "kilat" or mod.startswith("kilat.")


@settings(max_examples=100)
@given(rev=st.one_of(st.none(), st.integers(), st.text(max_size=60)))
def test_fuzz_is_pinned_revision_matches_only_40_lower_hex(rev):
    expected = isinstance(rev, str) and bool(_COMMIT_SHA_RE.fullmatch(rev))
    assert is_pinned_revision(rev) is expected
