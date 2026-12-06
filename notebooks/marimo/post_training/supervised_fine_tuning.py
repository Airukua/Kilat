# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
# ]
# ///
"""Kilat Supervised Fine-Tuning (SFT)"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("# Kilat Supervised Fine-Tuning (SFT)\n\nInstruction-tune a Kilat checkpoint with `KilatSFTTrainer` and automatic `-100` prompt loss masking.")
    return (mo,)


@app.cell
def _():
    from kilat import KilatSFTTrainer, KilatTransformer, TrainingArguments
    from kilat.data.tokenizer import AutoTokenizer

    ckpt_dir = "./checkpoints/my_model/checkpoint-best"
    model = KilatTransformer.from_pretrained(ckpt_dir)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)

    args = TrainingArguments(
        output_dir="./checkpoints/my_sft_model",
        training_mode="epochs",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=3e-5,
    )
    trainer = KilatSFTTrainer(
        model=model,
        args=args,
        train_dataset="./my_instructions.jsonl",
        tokenizer=tokenizer,
        max_seq_length=512,
    )
    trainer.train()
    return


if __name__ == "__main__":
    app.run()
