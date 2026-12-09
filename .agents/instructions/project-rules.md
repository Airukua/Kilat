# Project rules (every agent, every change)

Enforced automatically: `make check` runs on every Claude Code stop (`.claude/settings.json` →
`tools/stop_check_hook.sh`) and in CI. An agent may not finish while it fails.

| Rule | Enforced by |
|---|---|
| `make check` passes: ruff (`src tests benchmarking`), mypy (`src`), sonar audit | Stop hook, CI |
| No file over 400 lines. Files listed in `KNOWN_LONG_FILES` may shrink, never grow; update the entry when you shrink one | `KLT-LOC` (`kilat.assurance.project_rules`) |
| No numeric literal defaults in benchmarking code (args or dataclass fields). Experiment numbers live in `configs/benchmark/*.yaml` | `KLT-HARDCODE` |
| `make test` passes with 0 warnings (warnings are errors) | pytest `filterwarnings = error`, CI |
| Benchmarks and training runs never run on the local machine; they run on Colab / molab. Locally: static checks and CPU unit tests only | review |
| Commit directly to `main`; no feature branches | review |
| Engineering invariants in `CLAUDE.md` (optimizer before scheduler, `weights_only=True`, atomic checkpoints, ...) | tests, Gate 0 |
| Unattended pretraining (`configs/pretrain_*.yaml`, `relay.py`) must disable `early_stopping_patience` (`0`/`null`) | `test_relay.py` |

When a rule blocks you, fix the code. Do not raise a ratchet ceiling or add a register entry to get past it.
