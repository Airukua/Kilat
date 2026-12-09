# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "datasets>=2.18.0",
#     "safetensors>=0.4.0",
#     "huggingface_hub>=0.23.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git@9b1ed68a36885777471fcd89cd441a5dbf7f09e4",
# ]
# ///
"""150M MoE Mid-Training (Science, Math, Code, Indonesian + 4K Context) on molab."""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import urllib.request
    from pathlib import Path

    import marimo as mo
    import torch

    from kilat.configs.main_config import MainConfig
    from kilat.engine.relay import gpu_precision

    cfg_path = Path("configs/midtrain_moe_150m_4k.yaml")
    if not cfg_path.exists():
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(  # noqa: S310 - fixed https github raw host
            "https://raw.githubusercontent.com/Airukua/Kilat/main/configs/midtrain_moe_150m_4k.yaml",
            cfg_path,
        )
    cfg = MainConfig.from_yaml(str(cfg_path))
    precision, can_compile = gpu_precision()
    gpu_info = (
        f"`{torch.cuda.get_device_name(0)}`, {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB, `{precision}`"
        if torch.cuda.is_available()
        else "❌ no CUDA"
    )
    mo.md(
        "# ⚡ Kilat 150M MoE Mid-Training 4K (molab)\n\n"
        "1. Tarik `checkpoint-latest` dari repo Base HF (terverifikasi SHA-256).\n"
        "2. Siapkan shard `.npy` campuran **Natural Science/Edu, Math, Coding, Bahasa Indonesia** (tokenizer GPT-2).\n"
        "3. Jalankan `kilat train --init-from` pada `4096` ctx (`rope_base=100000`) & sync ke repo Mid-Train HF.\n\n"
        f"- GPU: {gpu_info} · HF_TOKEN: {'✅' if os.environ.get('HF_TOKEN') else '⚠️ isi di bawah'}\n"
        f"- Config: `{cfg_path}` (`max_steps={cfg.training.max_steps}`, `lr={cfg.training.learning_rate}`)"
    )
    return Path, can_compile, cfg_path, mo, os, precision


@app.cell
def _(mo, os):
    hf_token = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="HF Token (read/write)", full_width=True)
    base_repo = mo.ui.text(value="AiRukua/kilat-150m-moe-checkpoints", label="Repo HF Base Checkpoint", full_width=True)
    out_repo = mo.ui.text(value="AiRukua/kilat-150m-moe-midtrain-4k", label="Repo HF Output Mid-Training", full_width=True)
    total_b = mo.ui.number(value=10.5, start=0.1, stop=30.0, step=0.25, label="Total token mid-training (Miliar / B)")
    run_btn = mo.ui.run_button(label="▶ Jalankan Mid-Training 4K (Pull Base + Prep Data + Train + Sync HF)")
    mo.vstack([hf_token, base_repo, out_repo, total_b, run_btn])
    return base_repo, hf_token, out_repo, run_btn, total_b


@app.cell
def _(Path, base_repo, can_compile, cfg_path, hf_token, mo, out_repo, precision, run_btn, total_b):
    import subprocess
    import sys

    from huggingface_hub import HfApi, snapshot_download

    from kilat.data.midtrain_mix import build_midtrain_memmap, extend_gpt2_tokenizer
    from kilat.engine.relay import CheckpointSync, pull_latest_checkpoint

    mo.stop(not run_btn.value)
    token = hf_token.value.strip()
    if not token:
        raise ValueError("HF Token wajib diisi untuk menarik Base checkpoint dan sync hasil Mid-Training.")

    api = HfApi(token=token)
    out_repo_id = out_repo.value.strip()
    api.create_repo(repo_id=out_repo_id, repo_type="model", private=True, exist_ok=True)
    base_dir = Path("checkpoints/moe_150m_100b")
    out_dir = Path("checkpoints/moe_150m_midtrain_4k")
    data_dir = Path("data_midtrain")
    tok_dir = data_dir / "tokenizer"

    # Multi-session resume: if midtrain already has checkpoint-latest in out_repo, resume from it!
    mid_ckpt = pull_latest_checkpoint(api, out_repo_id, token, out_dir)
    if mid_ckpt is not None:
        if not (tok_dir / "added_tokens_subwords.json").exists():
            snapshot_download(repo_id=out_repo_id, repo_type="model", token=token,
                              allow_patterns=["tokenizer/*"], local_dir=str(data_dir))
        resume_args = [
            "--set", f"training.resume_from_checkpoint={mid_ckpt}",
            "--set", "training.reset_dataloader_on_resume=false",
        ]
    else:
        base_ckpt = pull_latest_checkpoint(api, base_repo.value.strip(), token, base_dir)
        if base_ckpt is None:
            raise FileNotFoundError(f"checkpoint-latest tidak ditemukan di {base_repo.value}")
        if not (tok_dir / "added_tokens_subwords.json").exists():
            extend_gpt2_tokenizer(tok_dir, target_vocab_size=58496)
            api.upload_folder(repo_id=out_repo_id, repo_type="model", folder_path=str(tok_dir),
                              path_in_repo="tokenizer", commit_message="Upload extended GPT-2 tokenizer (58496)")
        resume_args = ["--init-from", str(base_ckpt)]

    if not (data_dir / "midtrain_meta.json").exists():
        total_tok = int(float(total_b.value) * 1_000_000_000)
        val_tok = min(10_000_000, max(1_000_000, total_tok // 100))
        build_midtrain_memmap(data_dir, total_tokens=total_tok, val_tokens=val_tok, tokenizer_name=str(tok_dir))

    sync = CheckpointSync(api, out_repo_id, out_dir)
    sync.start()
    try:
        cmd = [
            sys.executable, "-m", "kilat.cli", "train",
            "--config", str(cfg_path),
            *resume_args,
            "--set", "training.auto_micro_batch=true",
            "--set", f"training.precision={precision}",
            "--set", f"training.torch_compile={'true' if can_compile else 'false'}",
        ]
        ret = subprocess.run(cmd, check=False).returncode  # noqa: S603 - argv list, no shell
    finally:
        sync.finish()
    mo.md(f"✅ Selesai dengan exit code `{ret}`. Sync errors: `{len(sync.errors)}`")
    return


if __name__ == "__main__":
    app.run()
