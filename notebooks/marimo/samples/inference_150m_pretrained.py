# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "transformers>=4.40",
# ]
# ///
"""Sample: Inference with Released Kilat 150M Models"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("# Sample: Inference with Released Kilat 150M Models\n\nRun `AiRukua/Kilat2.0-150M-MoE-Base` or `AiRukua/Kilat2.0-150M-MoE-Instruct` via `transformers`.")
    return (mo,)


@app.cell
def _():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "AiRukua/Kilat2.0-150M-MoE-Base"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    inputs = tokenizer("Photosynthesis is the process by which green plants", return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=60, do_sample=True, temperature=0.75, top_p=0.92, repetition_penalty=1.18, no_repeat_ngram_size=3, use_cache=True)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    return


if __name__ == "__main__":
    app.run()
