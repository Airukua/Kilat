from __future__ import annotations

import os
import threading
from typing import Any, Iterator

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("KILAT_MODEL_ID", "AiRukua/kilat-small-150M-instruct")
MAX_CONTEXT_TOKENS = 2048

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    # FP32 is faster and safer than emulated BF16 on standard CPU Basic vCPUs (~606 MB RAM)
    DTYPE = torch.float32
    torch.set_num_threads(min(4, os.cpu_count() or 2))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=DTYPE,
).to(DEVICE).eval()


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return " ".join(parts).strip()
    return str(content or "").strip()


def build_prompt(
    message: str,
    history: list[Any],
    system_prompt: str,
    max_new_tokens: int,
) -> str:
    """Format history in Kilat's trained ### User / ### Assistant template within context budget."""
    eos = tokenizer.eos_token or "<|endoftext|>"
    sys_block = f"### System:\n{system_prompt.strip()}\n\n" if system_prompt.strip() else ""
    current_turn = f"### User:\n{message.strip()}\n\n### Assistant:\n"

    # Normalize Gradio messages-format dicts or legacy (user, assistant) tuples
    turns: list[str] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            text = _extract_text(item.get("content", ""))
            if not text:
                continue
            if role == "user":
                turns.append(f"### User:\n{text}\n\n")
            elif role == "assistant":
                turns.append(f"### Assistant:\n{text}{eos}")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            u_txt, a_txt = _extract_text(item[0]), _extract_text(item[1])
            if u_txt:
                turns.append(f"### User:\n{u_txt}\n\n")
            if a_txt:
                turns.append(f"### Assistant:\n{a_txt}{eos}")

    max_prompt_tokens = max(128, MAX_CONTEXT_TOKENS - int(max_new_tokens) - 16)
    kept_turns: list[str] = []
    for seg in reversed(turns):
        candidate = sys_block + "".join(reversed(kept_turns + [seg])) + current_turn
        if len(tokenizer.encode(candidate, add_special_tokens=False)) <= max_prompt_tokens:
            kept_turns.append(seg)
        else:
            break
    kept_turns.reverse()
    return sys_block + "".join(kept_turns) + current_turn


def respond(
    message: str,
    history: list[Any],
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> Iterator[str]:
    if not message or not message.strip():
        yield ""
        return

    prompt = build_prompt(message, history, system_prompt, max_new_tokens)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max(128, MAX_CONTEXT_TOKENS - int(max_new_tokens)),
    ).to(DEVICE)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    do_sample = float(temperature) > 0.0
    gen_kwargs: dict[str, Any] = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "repetition_penalty": float(repetition_penalty),
        "use_cache": True,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        gen_kwargs["top_k"] = 50

    error_box: list[str] = []

    def _run_generate() -> None:
        try:
            with torch.no_grad():
                model.generate(**gen_kwargs)
        except Exception as exc:
            error_box.append(str(exc))
            streamer.end()

    worker = threading.Thread(target=_run_generate, daemon=True)
    worker.start()

    partial = ""
    for chunk in streamer:
        partial += chunk
        yield partial

    worker.join(timeout=5.0)
    if error_box:
        yield f"{partial}\n\n[Generation error: {error_box[0]}]"


demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="⚡ Kilat Small 150M Instruct",
    description=(
        "Live chat powered by **[AiRukua/kilat-small-150M-instruct](https://huggingface.co/AiRukua/kilat-small-150M-instruct)** "
        "— 151.5M total / **66.5M active** hybrid Global Decay + Latent MLA + DeepSeekMoE "
        "(10B FineWeb-Edu + Full SFT + Full DPO)."
    ),
    additional_inputs=[
        gr.Textbox(
            value="",
            label="System Prompt (optional)",
            placeholder="e.g. You are a concise, helpful science tutor.",
        ),
        gr.Slider(minimum=32, maximum=512, value=200, step=16, label="Max New Tokens"),
        gr.Slider(minimum=0.0, maximum=1.2, value=0.7, step=0.05, label="Temperature"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-P"),
        gr.Slider(minimum=1.0, maximum=1.4, value=1.15, step=0.02, label="Repetition Penalty"),
    ],
    examples=[
        ["Explain what gravity is in three simple sentences.", "", 200, 0.7, 0.9, 1.15],
        ["What is the difference between RAM and storage in a computer?", "", 200, 0.7, 0.9, 1.15],
        ["Give three practical tips to stay focused while studying.", "", 200, 0.7, 0.9, 1.15],
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.queue(max_size=20).launch()
