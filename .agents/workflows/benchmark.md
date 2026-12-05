# Workflow: change or run a benchmark

1. Edit the experiment in `configs/benchmark/<name>.yaml` (`quick` = Colab, `full` = molab, `ablation` = molab topology study).
   Every number lives there; `load_benchmark_config` rejects missing, unknown or inconsistent keys.
2. New logic goes in `src/kilat/benchmarking/` (one module per phase, ≤ 400 lines, no numeric defaults) with a
   CPU test in `tests/benchmarking/` using `tests/shared/benchmark_fixtures.tiny_config_dict()`.
3. Notebooks in `benchmarking/` only import and call `kilat.benchmarking.benchmark_runner` phases; no logic in notebooks.
4. `make check`, then push to `main`: notebooks install `kilat@main`, so unpushed code is not what runs.
5. Run the notebook on Colab / molab, never locally. Report verdicts as written in `benchmarking/README.md`.
