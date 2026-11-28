---
title: Kilat Small 150M Instruct Chat
emoji: ⚡
colorFrom: yellow
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
license: apache-2.0
models:
  - AiRukua/kilat-small-150M-instruct
short_description: Live streaming chat with Kilat-150M MoE (66.5M active)
---

# ⚡ Kilat Small 150M Instruct — Live Chat Space

Interactive chat demo powered by [`AiRukua/kilat-small-150M-instruct`](https://huggingface.co/AiRukua/kilat-small-150M-instruct) — a **151.5M-parameter (`66.5M` active/token)** sub-quadratic hybrid **Global Decay + Latent MLA + DeepSeekMoE** language model post-trained with Full SFT (`smol-smoltalk`) + Full DPO (`ultrafeedback_binarized`).

Runs directly on **free CPU Basic** hardware thanks to 56.1% MoE sparsity and $O(1)$ Global Decay + Latent MLA KV-cache (`3.01 MB` @ `2048` context).
