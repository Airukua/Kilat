# Workflow: change code in src/ or tests/

1. Read the skill for the area (`.agents/skills/<area>/SKILL.md`) and the `docs/01`–`05` plan files named in `CLAUDE.md`.
2. Find every caller, test and config the change touches before editing.
3. Make the change; add or update a BDD test (`tests.shared.bdd`) for new logic.
4. Run `make check` and the affected tests on CPU (`pytest tests/<area>`); then `make test`.
5. Commit to `main` with a conventional message (`feat(...)`, `fix(...)`).
