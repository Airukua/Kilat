# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
# ]
# ///
"""Kilat General Pretraining (Dense or MoE)"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("# Kilat General Pretraining (Dense or MoE)\n\nTrain any Kilat model from scratch using YAML presets (`debug_cpu.yaml`, `small_dense.yaml`, `small_moe.yaml`).")
    return (mo,)


@app.cell
def _():
    import torch
    from kilat import KilatTrainer, KilatTransformer, MainConfig, build_dataloaders_from_config
    from kilat.assurance.gates import run_gate0_security

    assert run_gate0_security().status == "PASS"

    cfg = MainConfig.from_yaml("configs/debug_cpu.yaml")
    model = KilatTransformer(cfg.model)
    train_loader, eval_loader = build_dataloaders_from_config(cfg)

    trainer = KilatTrainer(
        model=model,
        args=cfg.to_training_arguments(),
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
    )
    state = trainer.train()
    print(f"Finished at global step {state.global_step}")
    return


if __name__ == "__main__":
    app.run()
