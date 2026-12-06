# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
# ]
# ///
"""Kilat Dense Pretraining (Tier 1 SwiGLU Hybrid)"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("# Kilat Dense Pretraining (Tier 1 SwiGLU Hybrid)\n\nTrain a single-GPU Dense hybrid Kilat model (`configs/small_dense.yaml`, `ffn_mode='dense'`) from scratch.")
    return (mo,)


@app.cell
def _():
    import torch
    from kilat import KilatConfig, KilatTrainer, KilatTransformer, MainConfig, build_dataloaders_from_config

    # Tier 1 Dense preset: Global Exponential Decay + Latent MLA + SwiGLU FFN
    cfg = MainConfig.from_yaml("configs/small_dense.yaml")
    cfg.dataloader.dataset_format = "synthetic"
    cfg.training.max_steps = 20

    model = KilatTransformer(cfg.model)
    train_loader, eval_loader = build_dataloaders_from_config(cfg)

    trainer = KilatTrainer(
        model=model,
        args=cfg.to_training_arguments(),
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
    )
    state = trainer.train()
    print(f"Dense training finished at step {state.global_step}")
    return


if __name__ == "__main__":
    app.run()
