# AGENTS.md — Kilat AI Coding Agent Engineering Standard

> **Core Philosophy**: Kilat requires an AI coding agent that deeply understands **ML Training Engineering**, not just Python syntax or PyTorch mechanics.
> In ML systems, errors rarely raise explicit exceptions. A model can run smoothly and report decreasing loss while silently corrupting gradients, learning on leaky data, breaking RNG determinism, skipping LR scheduler updates, or saving truncated checkpoints.

---

## 1. The 5 Golden Invariants of Kilat

Every AI coding agent operating in this repository must uphold these invariants:

1. **Numerical Proof over Syntax Passing**:
   Passing linters (`ruff`) and type-checkers (`mypy`) is a prerequisite, not proof of completion. Any modification to architectures, datasets, optimizers, or training loops must be proven via numerical assertions and invariant tests.
2. **Gradient & Optimization Sanity**:
   - `optimizer.step()` must always precede `lr_scheduler.step()` (or scaler unscaling order).
   - Zero-grad timing must be strictly preserved during gradient accumulation.
   - Every trainable parameter must receive non-zero, finite gradients during backprop; frozen parameters must have zero or `None` gradient.
3. **Data Leakage & Causal Integrity**:
   - Autoregressive targets must be strictly causal (`labels = input_ids[1:]`, loss masked on prompt/padding with `-100`).
   - Sample boundaries must never leak attention across concatenated sequences without document-boundary masking.
4. **Deterministic Checkpointing & State Recovery**:
   - Resuming training from step $N$ must match uninterrupted training state exactly.
   - Checkpoint state must preserve: model weights, optimizer states, lr scheduler, AMP scaler, step counters, and PyTorch/CUDA/NumPy/Python RNG states.
   - Saves must be atomic (written to temporary buffer/path, then renamed) to prevent corrupt files upon preemption.
5. **Hardware & Acceleration Awareness**:
   - Dataloaders must only enable `pin_memory=True` when hardware accelerators are present (`torch.cuda.is_available()`).
   - Mixed precision (`torch.cuda.amp.autocast`) must respect target hardware capabilities (BF16 for Ampere+, FP16 with GradScaler for older architectures).

---

## 2. Modular Skill Architecture

Agent guidance lives under `.agents/`:

| Directory | Purpose |
|---|---|
| `skills/` | Domain expertise an agent loads when working in that area |
| `agents/` | Agent definitions with a specific role and instructions |
| `instructions/` | Rules every agent must follow |
| `workflows/` | Step-by-step procedures for specific jobs |

```
.agents/
├── skills/
│   ├── pytorch-training/             # Autograd, loops, optimizers, schedulers, AMP, stability
│   ├── ml-data-engineering/          # Tokenization, sequence packing, causal masking, leak prevention
│   ├── training-configuration/       # Typed configs (non-dataclass safe), YAML/JSON, VRAM heuristics
│   ├── checkpoint-reproducibility/   # Atomic saves, full RNG restore, DDP barrier, resumption parity
│   ├── ml-testing/                   # Invariant tests, overfit-one-batch, gradient checks, BDD
│   ├── gpu-performance/              # VRAM profiling, zero-sync forward, activation checkpointing
│   ├── assurance-chaos-engineering/  # Gate 0 + 6-Gate pre-flight verify, Saboteur chaos injection, FlightRecorder
│   ├── senior-software-architecture/ # Modular package boundaries, clean layering, anti-pattern eradication, CLI/test consolidation
│   ├── integration-architecture/     # Ecosystem bridges (HF, PEFT, TRL): thin adapters, zero-duplication, automated bundling
│   └── ml-security-assurance/        # OWASP LLM/ML Top 10 + NCSC Secure AI: supply chain, deserialization, Gate 0
├── agents/                          # (empty: add a definition when a role needs one)
├── instructions/
│   └── project-rules.md              # Enforced rules: make check (Stop hook + CI), KLT ratchets, no local GPU runs
└── workflows/
    ├── code-change.md                # Read skill → callers → change + BDD test → make check/test → commit main
    └── benchmark.md                  # Edit YAML → module + CPU test → push main → run on Colab/molab
```

Agents must invoke and follow the relevant skill when working within its domain.

### Mandatory Architecture & Anti-Hallucination Blueprints (`docs/`)
Before editing any Python file in `src/` or `tests/`, every agent **MUST** read the ground-truth specifications in `docs/`:
- [`docs/README.md`](file:///docs/README.md) — Master Architecture & Documentation Index
- [`docs/01_AGENT_ANTI_HALLUCINATION_CONTRACT.md`](file:///docs/01_AGENT_ANTI_HALLUCINATION_CONTRACT.md) — Ground-truth file/class inventory, non-dataclass traps, canonical API contracts, and forbidden hallucinations
- [`docs/02_MATHEMATICAL_SPEC_AND_BUGFIX_PLAN.md`](file:///docs/02_MATHEMATICAL_SPEC_AND_BUGFIX_PLAN.md) — Exact mathematical equations and numerical invariants (`M-01`..`M-07`)
- [`docs/03_CODEBASE_RESTRUCTURE_PLAN.md`](file:///docs/03_CODEBASE_RESTRUCTURE_PLAN.md) — Modular package architecture (`models/`, `engine/`, `data/`, `inference/`, `distillation/`, `assurance/`), config system, DDP hardening, and unified CLI
- [`docs/04_ASSURANCE_AND_CHAOS_ENGINEERING_PLAN.md`](file:///docs/04_ASSURANCE_AND_CHAOS_ENGINEERING_PLAN.md) — `kilat verify` (Gates 1–6 & Stages 7–8), `kilat chaos` (`Saboteur` C-01–C-08), and `FlightRecorderCallback`
- [`docs/05_STEP_BY_STEP_EXECUTION_CHECKLIST.md`](file:///docs/05_STEP_BY_STEP_EXECUTION_CHECKLIST.md) — Verification & release readiness acceptance gates

---

## 3. Agent Execution Protocol (The 5-Step Workflow)

When given any engineering task, the agent must execute these steps sequentially:

```
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Reconnaissance        → Read existing configs, models, tests        │
│ 2. Invariant Analysis    → Identify tensor shapes, gradients, RNGs     │
│ 3. Implementation        → Apply modular changes with safety guards    │
│ 4. Numerical Proof       → Overfit one batch & run BDD verification    │
│ 5. Verification Artifact → Report metrics, memory delta, and test log │
└────────────────────────────────────────────────────────────────────────┘
```

Never declare a task finished—and never run `git commit` or `git push`—without running and passing both:
1. Full `make check` (`ruff check src tests benchmarking`, `mypy src`, and `tools/sonar_auditor.py src tests benchmarking`, including `KLT-LOC` and `KLT-HARDCODE` checks), and
2. Full `make test` (`pytest tests`, 0 failures and 0 warnings)—running only a single filtered test file is not sufficient to push.

---

## 4. Multi-Harness Compatibility

This repository supports all major AI coding harnesses:
- **Cursor IDE**: Read [`.cursorrules`](file:///.cursorrules) and [`.cursor/rules/`](file:///.cursor/rules/).
- **Claude Code**: Read [`CLAUDE.md`](file:///CLAUDE.md) (mirrors `AGENTS.md`).
- **Windsurf**: Read [`.windsurfrules`](file:///.windsurfrules).
- **GitHub Copilot**: Read [`.github/copilot-instructions.md`](file:///.github/copilot-instructions.md).
- **Antigravity / Gemini CLI**: Uses `AGENTS.md` and `.agents/skills/` natively.
