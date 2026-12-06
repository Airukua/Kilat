# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "peft>=0.10.0",
# ]
# ///
"""Kilat PEFT LoRA Fine-Tuning"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("# Kilat PEFT LoRA Fine-Tuning\n\nApply parameter-efficient LoRA adapters to `KilatTransformer` using Hugging Face `peft`.")
    return (mo,)


@app.cell
def _():
    from peft import LoraConfig, get_peft_model
    from kilat import KilatConfig, KilatTransformer

    model = KilatTransformer(KilatConfig(vocab_size=32000, n_embd=384, n_layer=6, n_head=6, ffn_mode="dense"))
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()
    return


if __name__ == "__main__":
    app.run()
