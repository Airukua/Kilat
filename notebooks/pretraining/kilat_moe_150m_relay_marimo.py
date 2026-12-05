# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "safetensors>=0.4.0",
#     "huggingface_hub>=0.23.0",
# ]
# ///
"""150M MoE relay pre-training on FineWeb-Edu 100B (molab). Logic: kilat.engine.relay; config: pretrain_moe_150m_100b.yaml."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from kilat.engine.relay import RELAY_PRESETS

    mo.md(
            "# ⚡ Kilat 150M MoE relay pre-training — FineWeb-Edu 100B (private HF sync)\n\n"
            "Satu sesi = tarik `checkpoint-latest` dari repo HF privat (SHA-256 diverifikasi), unduh hanya shard "
            "`karpathy/fineweb-edu-100B-gpt2-token-shards` untuk sesi ini, latih sampai batas jam, lalu dorong "
            "checkpoint di latar belakang. Sesi berikutnya: naikkan **Nomor Sesi** dan klik lagi."
    )
    return RELAY_PRESETS, mo


@app.cell
def _(RELAY_PRESETS, mo):
    import os
    import urllib.request
    from pathlib import Path

    import torch

    from kilat.configs.main_config import MainConfig
    from kilat.engine.relay import sessions_needed
    from kilat.assurance.gates.gate1_theory import _estimate_active_parameters  # canonical MoE active count
    from kilat.models.transformer import KilatTransformer

    preset = RELAY_PRESETS["150m"]
    config_path = Path(preset.config)
    if not config_path.exists():  # pip install from git: fetch the config of the same branch
        config_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/Airukua/Kilat/main/{preset.config}", config_path)  # noqa: S310
    cfg = MainConfig.from_yaml(str(config_path))
    _total, _active = _estimate_active_parameters(KilatTransformer(cfg.model))
    _gpu = (f"`{torch.cuda.get_device_name(0)}`, {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB, "
            f"BF16 `{torch.cuda.is_bf16_supported()}`") if torch.cuda.is_available() else "❌ no CUDA"
    mo.md(
        f"## Config `{config_path}`\n"
        f"- GPU: {_gpu} · HF_TOKEN: {'✅' if os.environ.get('HF_TOKEN') else '⚠️ belum diset'}\n"
        f"- `n_layer={cfg.model.n_layer}`, `n_head={cfg.model.n_head}`, `n_embd={cfg.model.n_embd}`, "
        f"MoE {cfg.model.num_experts} routed (top-{cfg.model.active_experts}) + {cfg.model.num_shared_experts} shared\n"
        f"- Parameter: `{_total / 1e6:.1f}M` total, `{_active / 1e6:.1f}M` aktif per token\n"
        f"- Shard per sesi default `{preset.shards_per_session}` → `{sessions_needed(preset.shards_per_session)}` sesi untuk semua shard"
    )
    return config_path, os, preset


@app.cell
def _(mo, os, preset):
    hf_repo_ui = mo.ui.text(value=preset.hf_repo, label="Private HF checkpoint repo")
    hf_token_ui = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="HF write token")
    session_ui = mo.ui.number(value=1, start=1, stop=64, step=1, label="Nomor sesi")
    shards_ui = mo.ui.number(value=preset.shards_per_session, start=10, stop=300, step=10, label="Shard per sesi (100M token/shard)")
    hours_ui = mo.ui.number(value=10.8, start=0.5, stop=11.5, step=0.2, label="Graceful stop (jam, ≤10.8 untuk cap 12 jam)")
    tokens_ui = mo.ui.dropdown(options=preset.token_options_b, value=next(iter(preset.token_options_b)), label="Target token")
    tier_ui = mo.ui.dropdown(options={"Auto (berdasarkan VRAM)": "auto", **{k: k for k in preset.batch_tiers}},
                             value="Auto (berdasarkan VRAM)", label="Micro-batch x grad accum")
    compile_ui = mo.ui.checkbox(value=True, label="torch.compile per block (SM ≥ 8.0)")
    run_btn = mo.ui.run_button(label="🚀 Pull checkpoint + unduh shard + latih sesi ini")
    mo.vstack([mo.hstack([hf_repo_ui, hf_token_ui], justify="start"),
               mo.hstack([session_ui, shards_ui, hours_ui], justify="start"),
               mo.hstack([tokens_ui, tier_ui, compile_ui], justify="start"), run_btn])
    return compile_ui, hf_repo_ui, hf_token_ui, hours_ui, run_btn, session_ui, shards_ui, tier_ui, tokens_ui


@app.cell
def _(compile_ui, config_path, hf_repo_ui, hf_token_ui, hours_ui, mo, os, preset, run_btn, session_ui,
      shards_ui, tier_ui, tokens_ui):
    mo.stop(not run_btn.value, mo.md("*Klik 🚀 untuk memulai atau melanjutkan sesi.*"))
    from kilat.engine.relay import run_relay_session

    r = run_relay_session(
        preset, config_path, hf_repo=hf_repo_ui.value.strip(),
        token=(hf_token_ui.value or os.environ.get("HF_TOKEN", "")).strip(), session=int(session_ui.value),
        shards_per_session=int(shards_ui.value), target_tokens_b=float(tokens_ui.value), tier_label=tier_ui.value,
        max_hours=float(hours_ui.value), compile_model=compile_ui.value)
    _status = "✅ Sesi selesai, checkpoint terakhir tersinkron" if r["returncode"] == 0 else f"⚠️ Training exit code {r['returncode']}"
    mo.md(
        f"### {_status}\n"
        f"- Sesi `{r['session']}`, shard `{r['shards'][0]:06d}`–`{r['shards'][1]:06d}`\n"
        f"- `max_steps={r['max_steps']:,}`, cooldown `{r['decay_steps']:,}`, batch `{r['micro_batch']}x{r['grad_accum']}`, `{r['precision']}`\n"
        f"- Repo: `https://huggingface.co/{r['hf_repo']}` · sync errors: `{len(r['sync_errors'])}`\n"
        f"- Sesi berikutnya: set **Nomor sesi = {r['session'] + 1}**"
    )
    return


if __name__ == "__main__":
    app.run()
