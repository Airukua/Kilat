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
            "Click 🚀 every session — no session number or shard setup needed. The notebook pulls `checkpoint-latest` "
            "from the private HF repo (SHA-256 verified), reads the data position from that checkpoint, downloads the "
            "active shard block, resumes from the last batch, and moves to the next block until the hour limit. "
            "Micro batch size and selective recompute are tuned automatically for your GPU VRAM, and superseded HF "
            "checkpoint files are pruned after each upload."
    )
    return RELAY_PRESETS, mo


@app.cell
def _(RELAY_PRESETS, mo):
    import os
    import urllib.request
    from pathlib import Path

    import torch

    from kilat.configs.main_config import MainConfig
    from kilat.engine.relay import n_blocks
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
        f"- GPU: {_gpu} · HF_TOKEN: {'✅' if os.environ.get('HF_TOKEN') else '⚠️ not set'}\n"
        f"- `n_layer={cfg.model.n_layer}`, `n_head={cfg.model.n_head}`, `n_embd={cfg.model.n_embd}`, "
        f"MoE {cfg.model.num_experts} routed (top-{cfg.model.active_experts}) + {cfg.model.num_shared_experts} shared\n"
        f"- Parameters: `{_total / 1e6:.1f}M` total, `{_active / 1e6:.1f}M` active per token\n"
        f"- Data: `{n_blocks(preset.shards_per_block)}` blocks × `{preset.shards_per_block}` shards (position saved in checkpoint)"
    )
    return config_path, os, preset


@app.cell
def _(mo, os, preset):
    hf_repo_ui = mo.ui.text(value=preset.hf_repo, label="Private HF checkpoint repo")
    hf_token_ui = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="HF write token")
    hours_ui = mo.ui.number(value=10.8, start=0.5, stop=11.5, step=0.2, label="Graceful stop (hours, ≤10.8 for 12h cap)")
    tokens_ui = mo.ui.dropdown(options=preset.token_options_b, value=next(iter(preset.token_options_b)), label="Target tokens")
    compile_ui = mo.ui.checkbox(value=True, label="torch.compile per block (SM ≥ 8.0)")
    run_btn = mo.ui.run_button(label="🚀 Resume training from latest checkpoint")
    mo.vstack([mo.hstack([hf_repo_ui, hf_token_ui], justify="start"),
               mo.hstack([hours_ui, tokens_ui, compile_ui], justify="start"), run_btn])
    return compile_ui, hf_repo_ui, hf_token_ui, hours_ui, run_btn, tokens_ui


@app.cell
def _(compile_ui, config_path, hf_repo_ui, hf_token_ui, hours_ui, mo, os, preset, run_btn, tokens_ui):
    mo.stop(not run_btn.value, mo.md("*Click 🚀 to start or resume training.*"))
    from kilat.engine.relay import run_relay

    r = run_relay(
        preset, config_path, hf_repo=hf_repo_ui.value.strip(),
        token=(hf_token_ui.value or os.environ.get("HF_TOKEN", "")).strip(),
        target_tokens_b=float(tokens_ui.value), max_hours=float(hours_ui.value), compile_model=compile_ui.value)
    _status = {"finished": "🏁 Training finished", "budget": "✅ Session hour budget reached, checkpoint synced",
               "data_exhausted": "⚠️ Data exhausted before max_steps",
               "error": f"⚠️ Training exit code {r['returncode']}"}[r["status"]]
    mo.md(
        f"### {_status}\n"
        f"- Step `{r['step']:,}` / `{r['max_steps']:,}` (cooldown `{r['decay_steps']:,}`), `{r['precision']}`\n"
        f"- Data block `{r['block'] + 1}` / `{r['n_blocks']}` · blocks finished this session: `{len(r['blocks_done'])}`\n"
        f"- Repo: `https://huggingface.co/{r['hf_repo']}` · sync errors: `{len(r['sync_errors'])}`\n"
        f"- Next session: open this notebook again and click 🚀"
    )
    return


if __name__ == "__main__":
    app.run()
