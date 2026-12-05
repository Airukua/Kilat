#!/usr/bin/env bash
# Claude Code Stop hook: an agent may not finish while `make check` fails (exit 2 feeds the output back).
set -u
cd "$(dirname "$0")/.." || exit 0
PY=$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
# Second stop after a block: let it end, so a check the agent cannot fix never loops forever.
if "$PY" -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("stop_hook_active") else 1)' 2>/dev/null; then
  exit 0
fi
if command -v make >/dev/null 2>&1; then
  out=$(make check 2>&1)
else
  # Same targets as `make check` (lint, type-check, quality) when make is not installed.
  out=$("$PY" -m ruff check src tests benchmarking 2>&1 && "$PY" -m mypy src 2>&1 && "$PY" tools/sonar_auditor.py src tests benchmarking 2>&1)
fi
status=$?
if [ $status -ne 0 ]; then
  { echo "make check failed. Fix every finding before finishing:"; echo "$out" | tail -60; } >&2
  exit 2
fi
exit 0
