# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "datasets>=2.18.0",
#     "safetensors>=0.4.0",
#     "huggingface_hub>=0.23.0",
# ]
# ///

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # ⚡ Kilat: 500M MoE 30B Relay Pre-Training (Private HF Sync)

        Notebook estafet (*stateless multi-session*) untuk melatih **Kilat 500M MoE (`~519M` total / `~132M` aktif, Top-2/16 + 1 Shared)** pada **30B token FineWeb-Edu** (`karpathy/fineweb-edu-100B-gpt2-token-shards`) dengan batas sesi 12 jam:

        1. **Pull Checkpoint**: Otomatis mengunduh `checkpoint-latest` dari **Private Hugging Face Repo** Anda dan memverifikasi SHA-256 manifest.
        2. **Shard-per-Session**: Hanya mengunduh 60 shard `.bin` (`6B` token ≈ `12 GB`) untuk sesi aktif — **0 konversi** dan **0 detik fast-forward**.
        3. **Background Sync + Graceful Stop**: Setiap `save_steps` (~1.5 jam), thread latar belakang langsung mendorong `checkpoint-latest` ke Private HF Repo tanpa memblokir GPU; di `max_duration_hours` (default `10.8` jam), training berhenti rapi dan memastikan upload terakhir tuntas sebelum batas 12 jam.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import os
    import torch

    _lines = [
        f"- **PyTorch**: `{torch.__version__}`",
        f"- **CUDA Available**: `{torch.cuda.is_available()}`",
        f"- **HF_TOKEN in env/Secrets**: `{'✅ Found' if bool(os.environ.get('HF_TOKEN')) else '⚠️ Not set (paste below or add to molab Secrets)'}`",
    ]
    if torch.cuda.is_available():
        _props = torch.cuda.get_device_properties(0)
        _lines.extend(
            [
                f"- **GPU**: `{torch.cuda.get_device_name(0)}` (SM `{_props.major}.{_props.minor}`)",
                f"- **VRAM**: `{_props.total_memory / 1e9:.2f} GB`",
                f"- **BF16 Supported**: `{torch.cuda.is_bf16_supported()}`",
            ]
        )
    mo.md("## 1. Hardware & Secrets Check\n" + "\n".join(_lines))
    return os, torch


@app.cell
def _(mo):
    from pathlib import Path
    import urllib.request
    from kilat.configs.main_config import MainConfig
    from kilat.models.transformer import KilatTransformer

    CONFIG_PATH = Path("configs/pretrain_moe_500m.yaml")
    if not CONFIG_PATH.exists():
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/Airukua/Kilat/main/configs/pretrain_moe_500m.yaml",
            CONFIG_PATH,
        )

    main_cfg = MainConfig.from_yaml(str(CONFIG_PATH))
    _inspect_model = KilatTransformer(main_cfg.model)
    _total = sum(_p.numel() for _p in _inspect_model.parameters())
    _inactive = 0
    for _block in _inspect_model.layers:
        _moe = _block.mlp.layer
        if hasattr(_moe, "routed_experts"):
            _per_exp = sum(_p.numel() for _p in _moe.routed_experts.parameters()) // max(1, _moe.total_routed_experts)
            _inactive += (_moe.total_routed_experts - _moe.effective_active_experts) * _per_exp
    _active = _total - _inactive
    del _inspect_model

    mo.md(
        f"""
        ## 2. 500M MoE Config (`{CONFIG_PATH}`)
        - **Dimensi**: `n_layer={main_cfg.model.n_layer}`, `n_head={main_cfg.model.n_head}`, `n_embd={main_cfg.model.n_embd}`, `eos_token_id={main_cfg.model.eos_token_id}`
        - **MoE Topology**: `{main_cfg.model.num_experts}` routed (Top-`{main_cfg.model.active_experts}`) + `{main_cfg.model.num_shared_experts}` shared (`{main_cfg.model.router_balance_mode}`)
        - **Total Parameters**: `{_total / 1e6:.2f}M` | **Active / Token**: `{_active / 1e6:.2f}M` (`{100.0 * (1.0 - _active / _total):.1f}%` FFN sparsity)
        - **30B Budget**: `{main_cfg.training.max_steps:,}` steps @ `eff_batch=256`, WSD cooldown `{main_cfg.training.scheduler_kwargs.get('num_decay_steps', 8583):,}` steps
        """
    )
    return CONFIG_PATH, Path, main_cfg


@app.cell
def _(mo, os):
    hf_repo_ui = mo.ui.text(
        value="AiRukua/kilat-500m-moe-checkpoints",
        label="Private HF Checkpoint Repo (owner/name)",
    )
    hf_token_ui = mo.ui.text(
        value=os.environ.get("HF_TOKEN", ""),
        kind="password",
        label="HF Write Token (otomatis dari Secrets jika sudah diset)",
    )
    session_num_ui = mo.ui.number(
        value=1,
        start=1,
        stop=16,
        step=1,
        label="Nomor Sesi Estafet (1=shard 1..60, 2=61..120, ..., 10=541..600)",
    )
    target_tokens_ui = mo.ui.dropdown(
        options={
            "60B Token (~122.070 step @ 48x5 — Rekomendasi)": 60,
            "30B Token (~61.035 step @ 48x5)": 30,
        },
        value="60B Token (~122.070 step @ 48x5 — Rekomendasi)",
        label="Target Total Token",
    )
    shards_per_session_ui = mo.ui.number(
        value=60,
        start=10,
        stop=300,
        step=10,
        label="Jumlah Shard per Sesi (60 = 6B token ≈ 12 GB)",
    )
    max_hours_ui = mo.ui.number(
        value=10.8,
        start=0.5,
        stop=11.5,
        step=0.2,
        label="Batas Waktu Graceful Stop (jam; aman <= 10.8 jam untuk cap 12 jam)",
    )
    batch_tier_ui = mo.ui.dropdown(
        options={
            "Auto (berdasarkan VRAM GPU — terukur aman)": "auto",
            "48 x 5 (eff=240, ~72-78 GB / ~78% VRAM — Blackwell 96 GB)": "48x5",
            "32 x 8 (eff=256, ~51 GB / ~53% VRAM — Aman 80-96 GB)": "32x8",
            "16 x 16 (eff=256, ~30 GB VRAM — A100 40 GB)": "16x16",
        },
        value="Auto (berdasarkan VRAM GPU — terukur aman)",
        label="Micro-Batch x Grad Accum",
    )
    torch_compile_ui = mo.ui.checkbox(
        value=True,
        label="Enable per-Block torch.compile (SM >= 8.0)",
    )
    run_relay_btn = mo.ui.run_button(label="🚀 1-Click: Pull HF Ckpt + Download Shards + Train Relay")

    mo.vstack(
        [
            mo.md("## 3. Konfigurasi Sesi Estafet"),
            mo.hstack([hf_repo_ui, hf_token_ui], justify="start"),
            mo.hstack([session_num_ui, shards_per_session_ui, max_hours_ui], justify="start"),
            mo.hstack([target_tokens_ui, batch_tier_ui, torch_compile_ui], justify="start"),
            run_relay_btn,
        ]
    )
    return (
        batch_tier_ui,
        hf_repo_ui,
        hf_token_ui,
        max_hours_ui,
        run_relay_btn,
        session_num_ui,
        shards_per_session_ui,
        target_tokens_ui,
        torch_compile_ui,
    )


@app.cell
def _(
    CONFIG_PATH,
    Path,
    batch_tier_ui,
    hf_repo_ui,
    hf_token_ui,
    max_hours_ui,
    mo,
    os,
    run_relay_btn,
    session_num_ui,
    shards_per_session_ui,
    target_tokens_ui,
    torch,
    torch_compile_ui,
):
    mo.stop(
        not run_relay_btn.value,
        mo.md("*Klik **🚀 1-Click: Pull HF Ckpt + Download Shards + Train Relay** untuk memulai atau melanjutkan sesi.*"),
    )

    import shutil
    import subprocess
    import sys
    import threading
    import time
    from huggingface_hub import HfApi, snapshot_download
    from kilat.engine.checkpoint import CHECKPOINT_MANIFEST_NAME, verify_checkpoint_manifest

    _token = (hf_token_ui.value or os.environ.get("HF_TOKEN", "")).strip()
    _hf_repo = hf_repo_ui.value.strip()
    if not _token or not _hf_repo:
        mo.stop(True, mo.md("❌ Isi **Private HF Checkpoint Repo** dan **HF Write Token** terlebih dahulu."))

    _api = HfApi(token=_token)
    _api.create_repo(repo_id=_hf_repo, repo_type="model", private=True, exist_ok=True)

    _out_dir = Path("./checkpoints/moe_500m_30b")
    _out_dir.mkdir(parents=True, exist_ok=True)
    _data_dir = Path("./data_fineweb_edu_30b")
    _data_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Pull latest checkpoint from Private HF Repo if present
    _resume_flag = "null"
    _remote_files = _api.list_repo_files(repo_id=_hf_repo, repo_type="model")
    if any(_f.startswith("checkpoint-latest/") for _f in _remote_files):
        print(f"📥 Pulling checkpoint-latest from private HF repo {_hf_repo} ...")
        snapshot_download(
            repo_id=_hf_repo,
            repo_type="model",
            token=_token,
            local_dir=str(_out_dir),
            allow_patterns=["checkpoint-latest/**"],
            max_workers=8,
        )
        _latest_local = _out_dir / "checkpoint-latest"
        verify_checkpoint_manifest(_latest_local)
        _resume_flag = str(_latest_local)
        print(f"✅ Verified SHA-256 manifest for {_latest_local}")
    else:
        print(f"🆕 No checkpoint-latest found in {_hf_repo}; starting Session 1 from scratch.")

    # Step 2: Download only this session's Karpathy FineWeb-Edu 100B .bin shards
    _sess = int(session_num_ui.value)
    _per_sess = int(shards_per_session_ui.value)
    _start_idx = (_sess - 1) * _per_sess + 1
    _end_idx = min(998, _sess * _per_sess)
    # Remove stale shards from any previous session in the same workspace
    for _old in _data_dir.glob("edu_fineweb_train_*.bin"):
        _idx = int(_old.stem.split("_")[-1])
        if _idx < _start_idx or _idx > _end_idx:
            _old.unlink(missing_ok=True)

    _patterns = ["edu_fineweb_val_000000.bin"] + [
        f"edu_fineweb_train_{_i:06d}.bin" for _i in range(_start_idx, _end_idx + 1)
    ]
    print(f"📥 Downloading shards {_start_idx:06d}..{_end_idx:06d} ({len(_patterns) - 1} train + 1 val) ...")
    snapshot_download(
        repo_id="karpathy/fineweb-edu-100B-gpt2-token-shards",
        repo_type="dataset",
        local_dir=str(_data_dir),
        allow_patterns=_patterns,
        max_workers=8,
    )

    # Step 3: Select batch tier & compile settings
    if torch.cuda.is_available():
        _props = torch.cuda.get_device_properties(0)
        _vram_gb = _props.total_memory / 1e9
        _precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        _tier = batch_tier_ui.value
        if _tier == "48x5":
            _micro_bs, _grad_accum = 48, 5
        elif _tier == "32x8":
            _micro_bs, _grad_accum = 32, 8
        elif _tier == "16x16":
            _micro_bs, _grad_accum = 16, 16
        elif _vram_gb >= 90:
            _micro_bs, _grad_accum = 48, 5  # ~72-78 GB / ~78% VRAM on Blackwell 96 GB (64x4 risks OOM at ~92+ GB)
        elif _vram_gb >= 70:
            _micro_bs, _grad_accum = 32, 8  # ~51 GB VRAM on A100/H100 80 GB
        else:
            _micro_bs, _grad_accum = 16, 16
        _compile = "true" if (torch_compile_ui.value and _props.major >= 8) else "false"
    else:
        _precision, _micro_bs, _grad_accum, _compile = "fp32", 2, 1, "false"

    # Keep exact 30B/60B token budget & 15% WSD cooldown when eff_batch != 256 (e.g., 48x5=240)
    _eff_batch = _micro_bs * _grad_accum
    _scale = float(target_tokens_ui.value) / 30.0
    _max_steps = round(57220 * _scale * 256 / _eff_batch)
    _decay_steps = round(8583 * _scale * 256 / _eff_batch)

    # Step 4: Non-blocking background uploader watching atomic checkpoint saves
    _stop_sync = threading.Event()
    _uploaded: dict[str, float] = {}
    _sync_errors: list[str] = []

    def _find_newest_completed_ckpt() -> Path | None:
        _cands = [
            _d for _d in _out_dir.glob("checkpoint-*")
            if _d.is_dir()
            and _d.name not in ("checkpoint-latest", "checkpoint-best")
            and (_d / CHECKPOINT_MANIFEST_NAME).is_file()
        ]
        if not _cands:
            return None
        return max(_cands, key=lambda _p: _p.stat().st_mtime)

    def _sync_once() -> None:
        _newest = _find_newest_completed_ckpt()
        if _newest is None:
            return
        _mtime = (_newest / CHECKPOINT_MANIFEST_NAME).stat().st_mtime
        if _uploaded.get(_newest.name) == _mtime:
            return

        def _do_upload() -> None:
            _api.upload_folder(
                folder_path=str(_newest),
                repo_id=_hf_repo,
                repo_type="model",
                path_in_repo="checkpoint-latest",
                delete_patterns="*",
                commit_message=f"Relay Session {_sess}: sync {_newest.name}",
            )

        try:
            print(f"☁️ Uploading {_newest.name} -> {_hf_repo}/checkpoint-latest ...")
            _do_upload()
            _uploaded[_newest.name] = _mtime
            print(f"✅ Synced {_newest.name} to {_hf_repo}/checkpoint-latest")
        except Exception as _exc:
            if "Private storage limit" in str(_exc):
                try:
                    verify_checkpoint_manifest(_newest)
                    print(f"♻️ Private storage full; recreating {_hf_repo} and retrying {_newest.name} ...")
                    _api.delete_repo(repo_id=_hf_repo, repo_type="model")
                    _api.create_repo(repo_id=_hf_repo, repo_type="model", private=True, exist_ok=True)
                    _do_upload()
                    _uploaded[_newest.name] = _mtime
                    print(f"✅ Reset repo & synced {_newest.name} to {_hf_repo}/checkpoint-latest")
                    return
                except Exception as _retry_exc:
                    _exc = _retry_exc
            _sync_errors.append(str(_exc))
            print(f"⚠️ HF sync warning ({_newest.name}): {_exc}")

    def _sync_loop() -> None:
        while not _stop_sync.is_set():
            _sync_once()
            _stop_sync.wait(30.0)

    _sync_thread = threading.Thread(target=_sync_loop, daemon=True)
    _sync_thread.start()

    # Step 5: Launch Kilat training subprocess with wall-clock budget
    _cmd = [
        sys.executable, "-m", "kilat.cli", "train",
        "--config", str(CONFIG_PATH),
        "--set", f"dataloader.train_data_path={_data_dir / 'edu_fineweb_train_*.bin'}",
        "--set", f"dataloader.eval_data_path={_data_dir / 'edu_fineweb_val_000000.bin'}",
        "--set", f"dataloader.train_batch_size={_micro_bs}",
        "--set", f"dataloader.eval_batch_size={min(_micro_bs, 32)}",
        "--set", f"training.output_dir={_out_dir}",
        "--set", f"training.resume_from_checkpoint={_resume_flag}",
        "--set", "training.reset_dataloader_on_resume=true",
        "--set", f"training.max_duration_hours={float(max_hours_ui.value):.2f}",
        "--set", f"training.max_steps={_max_steps}",
        "--set", f'training.scheduler_kwargs={{"num_decay_steps": {_decay_steps}}}',
        "--set", f"training.gradient_accumulation_steps={_grad_accum}",
        "--set", f"training.precision={_precision}",
        "--set", f"training.torch_compile={_compile}",
    ]
    print("🚀 Launching:", " ".join(_cmd))
    _ret = subprocess.run(_cmd, check=False).returncode

    # Step 6: Flush final checkpoint upload synchronously before exiting
    _stop_sync.set()
    _sync_thread.join(timeout=10.0)
    _sync_once()

    _status = "✅ Sesi selesai & checkpoint terakhir tersinkronisasi!" if _ret == 0 else f"⚠️ Training exited with code {_ret}"
    mo.md(
        f"""
        ### {_status}
        - **Sesi**: `{_sess}` (shards `{_start_idx:06d}`–`{_end_idx:06d}`)
        - **Private HF Repo**: `https://huggingface.co/{_hf_repo}` (`checkpoint-latest`)
        - **Langkah Berikutnya**: Di sesi selanjutnya, cukup naikkan **Nomor Sesi Estafet** ke **`{_sess + 1}`** dan klik tombol lagi!
        """
    )
    return


if __name__ == "__main__":
    app.run()
