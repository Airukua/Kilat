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
        # ⚡ Kilat: 150M MoE Pre-Training from Scratch (Marimo Edition)

        Notebook ini dirancang khusus untuk **Marimo** (reactive Python notebook + `uv` / external venv — **tanpa** `git clone` dan **tanpa** `!pip install` di dalam cell).

        - **Arsitektur**: `configs/pretrain_moe_150m.yaml` (**50/50 Macro-Synergy** Global Decay + Latent MLA + DeepSeekMoE Top-2/8 + 1 Shared, `151.47M` total / `66.53M` aktif per token).
        - **Optimasi v2.0**: Fused Triton Global Decay, PyTorch FlashAttention/cuDNN SDPA (training) + Triton FlashMLA (prefill), Fused SwiGLU, Fused In-Place Triton `ChunkedCE` (64-aligned vocab, `chunk_size=4096`), AMP-BF16 Sparse Top-2 MoE, dan fused CUDA `AdamW`.
        - **Reaktif & Aman**: Step berat (download dataset, `kilat train`, export HF, inference) dipicu via tombol (`mo.ui.run_button`) agar tidak otomatis jalan saat notebook dibuka.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import torch

    _lines = [
        f"- **PyTorch**: `{torch.__version__}`",
        f"- **CUDA Available**: `{torch.cuda.is_available()}`",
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
    try:
        import triton

        _lines.append(f"- **Triton**: `{triton.__version__}`")
    except ImportError:
        _lines.append("- **Triton**: `not installed` (PyTorch fallback)")

    mo.md("## 1. Hardware & Environment Check\n" + "\n".join(_lines))
    return (torch,)


@app.cell
def _(mo):
    from pathlib import Path
    import urllib.request
    from kilat.configs.main_config import MainConfig
    from kilat.models.transformer import KilatTransformer

    CONFIG_PATH = Path("configs/pretrain_moe_150m.yaml")
    if not CONFIG_PATH.exists():
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/Airukua/Kilat/main/configs/pretrain_moe_150m.yaml",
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
        ## 2. 150M MoE Config (`{CONFIG_PATH}`)
        - **Dimensi**: `n_layer={main_cfg.model.n_layer}`, `n_head={main_cfg.model.n_head}`, `n_embd={main_cfg.model.n_embd}`, `use_rope={main_cfg.model.use_rope}`
        - **MoE Topology**: `{main_cfg.model.num_experts}` routed (Top-`{main_cfg.model.active_experts}`) + `{main_cfg.model.num_shared_experts}` shared (`{main_cfg.model.router_balance_mode}`)
        - **Total Parameters**: `{_total / 1e6:.2f}M` | **Active / Token**: `{_active / 1e6:.2f}M` (`{100.0 * (1.0 - _active / _total):.1f}%` FFN sparsity)
        """
    )
    return CONFIG_PATH, Path, main_cfg


@app.cell
def _(mo):
    output_dir_input = mo.ui.text(
        value="./checkpoints/moe_150m_10b",
        label="Checkpoint Output Dir",
    )
    data_dir_input = mo.ui.text(
        value="./data_fineweb_edu",
        label="Pre-Tokenized .npy Data Dir",
    )
    num_shards_input = mo.ui.number(
        value=99,
        start=1,
        stop=99,
        step=1,
        label="Train Shards (1 shard = 100M tok; 99 = full 10B)",
    )
    max_steps_input = mo.ui.number(
        value=19073,
        start=1,
        stop=200000,
        step=100,
        label="Max Training Steps (19,073 ~= 10B tokens @ eff_batch=256)",
    )
    batch_tier_ui = mo.ui.dropdown(
        options={
            "Auto (berdasarkan VRAM GPU — target ~80% VRAM)": "auto",
            "96 x 3 (eff=288, ~75 GB / ~80% VRAM — Blackwell 96 GB)": "96x3",
            "64 x 4 (eff=256, ~50 GB VRAM — Aman 80-96 GB)": "64x4",
            "32 x 8 (eff=256, ~27 GB VRAM — A100 80 GB)": "32x8",
            "16 x 16 (eff=256, ~16 GB VRAM — A100 40 GB)": "16x16",
        },
        value="Auto (berdasarkan VRAM GPU — target ~80% VRAM)",
        label="Micro-Batch x Grad Accum (10B token budget)",
    )
    torch_compile_ui = mo.ui.checkbox(
        value=True,
        label="Enable per-Block torch.compile (Ampere/Hopper/Blackwell SM >= 8.0)",
    )
    auto_export_ui = mo.ui.checkbox(
        value=True,
        label="Auto-export Hugging Face setelah training selesai",
    )
    run_pipeline_btn = mo.ui.run_button(label="🚀 1-Click: Download 10B (.npy) + Launch / Resume Training")
    export_hf_btn = mo.ui.run_button(label="📦 Export Trained Checkpoint to HF (Manual)")

    mo.vstack(
        [
            mo.md("## 3. 1-Click Pre-Training Pipeline"),
            mo.hstack([output_dir_input, data_dir_input], justify="start"),
            mo.hstack([num_shards_input, max_steps_input], justify="start"),
            batch_tier_ui,
            mo.hstack([torch_compile_ui, auto_export_ui], justify="start"),
            mo.hstack([run_pipeline_btn, export_hf_btn], justify="start"),
        ]
    )
    return (
        auto_export_ui,
        batch_tier_ui,
        data_dir_input,
        export_hf_btn,
        max_steps_input,
        num_shards_input,
        output_dir_input,
        run_pipeline_btn,
        torch_compile_ui,
    )


@app.cell
def _(
    CONFIG_PATH,
    Path,
    auto_export_ui,
    batch_tier_ui,
    data_dir_input,
    max_steps_input,
    mo,
    num_shards_input,
    output_dir_input,
    run_pipeline_btn,
    torch,
    torch_compile_ui,
):
    mo.stop(
        not run_pipeline_btn.value,
        mo.md(
            "*Klik **🚀 1-Click: Download 10B (.npy) + Launch / Resume Training** untuk langsung mengunduh shard `.npy` (skip otomatis jika sudah ada) dan segera menjalankan pre-training 150M MoE.*"
        ),
    )

    import os
    import subprocess
    import sys
    import numpy as np
    from huggingface_hub import snapshot_download

    _data_dir = Path(data_dir_input.value)
    _data_dir.mkdir(parents=True, exist_ok=True)
    _n_shards = int(num_shards_input.value)

    # Step 1: Download pre-tokenized FineWeb-Edu 10B .npy shards (resumable & skips existing files)
    _patterns = ["edufineweb_val_000000.npy"] + [
        f"edufineweb_train_{_i:06d}.npy" for _i in range(1, _n_shards + 1)
    ]
    snapshot_download(
        repo_id="ShallowU/FineWeb-Edu-10B-Tokens-NPY",
        repo_type="dataset",
        local_dir=str(_data_dir),
        allow_patterns=_patterns,
        max_workers=8,
    )

    train_npy_glob = str(_data_dir / "edufineweb_train_*.npy")
    val_npy_path = _data_dir / "edufineweb_val_000000.npy"
    _train_files = sorted(_data_dir.glob("edufineweb_train_*.npy"))
    _total_train_tok = sum(int(np.load(_f, mmap_mode="r").size) for _f in _train_files)
    _total_val_tok = int(np.load(val_npy_path, mmap_mode="r").size) if val_npy_path.exists() else 0

    # Step 2: Launch or resume 150M MoE pre-training
    # Per-Block torch.compile is validated on Blackwell SM 12.0 + PyTorch 2.11 (8.46 vs 7.92 step/s eager).
    if torch.cuda.is_available():
        _props = torch.cuda.get_device_properties(0)
        _vram_gb = _props.total_memory / 1e9
        _precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        _tier = batch_tier_ui.value
        if _tier == "96x3":
            _micro_bs, _grad_accum = 96, 3
        elif _tier == "64x4":
            _micro_bs, _grad_accum = 64, 4
        elif _tier == "32x8":
            _micro_bs, _grad_accum = 32, 8
        elif _tier == "16x16":
            _micro_bs, _grad_accum = 16, 16
        elif _vram_gb >= 90:
            _micro_bs, _grad_accum = 96, 3   # Blackwell 96GB (~75 GB / ~80% VRAM, eff=288)
        elif _vram_gb >= 70:
            _micro_bs, _grad_accum = 32, 8   # A100 80GB / H100 (~27 GB VRAM, eff=256)
        elif _vram_gb >= 35:
            _micro_bs, _grad_accum = 16, 16  # A100 40GB
        elif _vram_gb >= 20:
            _micro_bs, _grad_accum = 8, 32   # L4 24GB
        else:
            _micro_bs, _grad_accum = 4, 64   # T4 16GB
        _compile = "true" if (torch_compile_ui.value and _props.major >= 8) else "false"
    else:
        _precision, _micro_bs, _grad_accum, _compile = "fp32", 2, 1, "false"

    _eff_batch = _micro_bs * _grad_accum
    _max_steps = int(max_steps_input.value)
    _decay_steps = None
    if _max_steps == 19073 and _eff_batch != 256:
        _max_steps = max(1, round(19073 * 256 / _eff_batch))
        _decay_steps = max(1, round(3073 * 256 / _eff_batch))
    _eval_bs = min(_micro_bs, 32)

    _out_dir = Path(output_dir_input.value)
    _has_ckpt = _out_dir.is_dir() and any(_out_dir.glob("checkpoint-*"))
    _resume_flag = "latest" if _has_ckpt else "null"

    _env = dict(os.environ)
    _env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    _cmd = [
        sys.executable, "-m", "kilat.cli", "train",
        "--config", str(CONFIG_PATH),
        "--set", f"training.output_dir={_out_dir}",
        "--set", f"dataloader.train_data_path={train_npy_glob}",
        "--set", f"dataloader.eval_data_path={val_npy_path}",
        "--set", f"training.precision={_precision}",
        "--set", f"training.max_steps={_max_steps}",
        "--set", f"dataloader.train_batch_size={_micro_bs}",
        "--set", f"dataloader.eval_batch_size={_eval_bs}",
        "--set", f"training.gradient_accumulation_steps={_grad_accum}",
        "--set", "training.use_chunked_loss=auto",
        "--set", f"training.torch_compile={_compile}",
        "--set", f"training.resume_from_checkpoint={_resume_flag}",
    ]
    if _decay_steps is not None:
        _cmd.extend(["--set", f'training.scheduler_kwargs={{"num_decay_steps": {_decay_steps}}}'])
    subprocess.run(_cmd, check=True, env=_env)

    _export_note = ""
    if auto_export_ui.value and (_out_dir / "checkpoint-final").is_dir():
        from kilat.inference.export_hf import convert_checkpoint_to_hf as _auto_export_hf
        from transformers import AutoTokenizer as _AutoExportTok

        _auto_hf_dir = _out_dir / "hf_export"
        _auto_hf_dir.mkdir(parents=True, exist_ok=True)
        _auto_export_hf(
            checkpoint_dir=_out_dir / "checkpoint-final",
            output_dir=_auto_hf_dir,
            use_safetensors=True,
            device="cpu",
            strict=False,
            skip_validation=False,
            skip_tokenizer=False,
        )
        _AutoExportTok.from_pretrained("gpt2").save_pretrained(_auto_hf_dir)
        _export_note = f"\n- **Auto-Export HF**: `{_auto_hf_dir}`"

    mo.md(
        f"✅ **Pipeline selesai!**\n"
        f"- **Dataset**: `{len(_train_files)}` shard (`{_total_train_tok:,}` train + `{_total_val_tok:,}` val tokens)\n"
        f"- **Training**: `precision={_precision}`, `batch={_micro_bs}x{_grad_accum}`, `compile={_compile}`, `resume={_resume_flag}`\n"
        f"- **Checkpoints**: `{_out_dir}`{_export_note}"
    )
    return train_npy_glob, val_npy_path


@app.cell
def _(Path, export_hf_btn, mo, output_dir_input):
    mo.stop(
        not export_hf_btn.value,
        mo.md("*Klik **3. Export Trained Checkpoint to HF** setelah training menghasilkan `checkpoint-final`.*"),
    )

    from kilat.inference.export_hf import convert_checkpoint_to_hf
    from transformers import AutoTokenizer as _ExportTokenizer

    _out_dir = Path(output_dir_input.value)
    _ckpt_dir = _out_dir / "checkpoint-final"
    hf_export_dir = _out_dir / "hf_export"
    hf_export_dir.mkdir(parents=True, exist_ok=True)

    convert_checkpoint_to_hf(
        checkpoint_dir=_ckpt_dir,
        output_dir=hf_export_dir,
        use_safetensors=True,
        device="cpu",
        strict=False,
        skip_validation=False,
        skip_tokenizer=False,
    )
    _tok = _ExportTokenizer.from_pretrained("gpt2")
    _tok.save_pretrained(hf_export_dir)
    mo.md(f"✅ Export Hugging Face selesai di `{hf_export_dir}`.")
    return (hf_export_dir,)


@app.cell
def _(mo):
    prompt_input = mo.ui.text_area(
        value="The future of artificial intelligence lies in efficient",
        label="Inference Prompt",
    )
    generate_btn = mo.ui.run_button(label="⚡ Generate Text (Model Sendiri)")
    mo.vstack([mo.md("## 4. Test Inference"), prompt_input, generate_btn])
    return generate_btn, prompt_input


@app.cell
def _(Path, generate_btn, mo, output_dir_input, prompt_input, torch):
    mo.stop(
        not generate_btn.value,
        mo.md("*Klik **Generate Text** untuk menguji model hasil training Anda di `hf_export`.*"),
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer as _GenTokenizer

    _export_path = Path(output_dir_input.value) / "hf_export"
    _dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    _tok = _GenTokenizer.from_pretrained(_export_path, trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token

    _model = AutoModelForCausalLM.from_pretrained(
        _export_path,
        trust_remote_code=True,
        torch_dtype=_dtype,
    )
    if torch.cuda.is_available():
        _model = _model.cuda()
    _model.eval()

    _inputs = _tok(prompt_input.value, return_tensors="pt")
    if torch.cuda.is_available():
        _inputs = {_k: _v.cuda() for _k, _v in _inputs.items()}

    with torch.no_grad():
        _out = _model.generate(
            **_inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.75,
            top_p=0.92,
            top_k=50,
            repetition_penalty=1.18,
            no_repeat_ngram_size=3,
            pad_token_id=_tok.eos_token_id,
        )
    _text = _tok.decode(_out[0], skip_special_tokens=True)
    mo.md(f"**Output:**\n\n```\n{_text}\n```")
    return


if __name__ == "__main__":
    app.run()
