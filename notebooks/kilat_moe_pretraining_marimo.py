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
        - **Optimasi v2.0**: Fused Triton Global Decay, Flash MLA, Fused SwiGLU, `use_chunked_loss="auto"`, fused CUDA `AdamW`, serta dukungan penuh **Blackwell A6000 (96 GB VRAM)** (`grouped_mm` SM90+ & `bf16`).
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
            _per_exp = sum(_p.numel() for _p in _moe.routed_experts[0].parameters())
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
        label="Memmap Data Dir",
    )
    train_tokens_input = mo.ui.number(
        value=10_000_000_000,
        start=1_000_000,
        stop=10_000_000_000,
        step=100_000_000,
        label="Target Train Tokens (FineWeb-Edu)",
    )
    val_tokens_input = mo.ui.number(
        value=100_000_000,
        start=100_000,
        stop=500_000_000,
        step=10_000_000,
        label="Target Val Tokens",
    )
    max_steps_input = mo.ui.number(
        value=19073,
        start=1,
        stop=200000,
        step=100,
        label="Max Training Steps (19,073 ~= 10B tokens @ eff_batch=256)",
    )
    prepare_data_btn = mo.ui.run_button(label="📥 1. Prepare FineWeb-Edu Memmap")
    start_train_btn = mo.ui.run_button(label="🚀 2. Launch / Resume 150M MoE Training")
    export_hf_btn = mo.ui.run_button(label="📦 3. Export Trained Checkpoint to HF")

    mo.vstack(
        [
            mo.md("## 3. Training & Data Controls"),
            mo.hstack([output_dir_input, data_dir_input], justify="start"),
            mo.hstack([train_tokens_input, val_tokens_input, max_steps_input], justify="start"),
            mo.hstack([prepare_data_btn, start_train_btn, export_hf_btn], justify="start"),
        ]
    )
    return (
        data_dir_input,
        export_hf_btn,
        max_steps_input,
        output_dir_input,
        prepare_data_btn,
        start_train_btn,
        train_tokens_input,
        val_tokens_input,
    )


@app.cell
def _(
    Path,
    data_dir_input,
    mo,
    prepare_data_btn,
    train_tokens_input,
    val_tokens_input,
):
    mo.stop(
        not prepare_data_btn.value,
        mo.md("*Klik **1. Prepare FineWeb-Edu Memmap** untuk membuat `.npy` memmap.*"),
    )

    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer as _HFAutoTokenizer

    _data_dir = Path(data_dir_input.value)
    _data_dir.mkdir(parents=True, exist_ok=True)
    train_npy_path = _data_dir / "fineweb_edu_train.npy"
    val_npy_path = _data_dir / "fineweb_edu_validation_100M.npy"
    _target_train = int(train_tokens_input.value)
    _target_val = int(val_tokens_input.value)

    if train_npy_path.exists() and val_npy_path.exists():
        _tr_sz = np.load(train_npy_path, mmap_mode="r").size
        _va_sz = np.load(val_npy_path, mmap_mode="r").size
        _msg = f"✅ Memmap sudah ada: `train={_tr_sz:,}` tokens, `val={_va_sz:,}` tokens."
    else:
        import os

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
        _tok = _HFAutoTokenizer.from_pretrained("gpt2", use_fast=True)
        _tok.model_max_length = 1_000_000_000  # Memmap concatenation doesn't feed GPT-2 (1024 limit) directly
        _eos = _tok.eos_token_id
        _val_mm = np.lib.format.open_memmap(val_npy_path, mode="w+", dtype=np.uint16, shape=(_target_val,))
        _train_mm = np.lib.format.open_memmap(train_npy_path, mode="w+", dtype=np.uint16, shape=(_target_train,))
        _ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

        _val_pos, _train_pos = 0, 0
        with mo.status.progress_bar(total=_target_val + _target_train, title="Tokenizing FineWeb-Edu (Batched)") as _bar:
            for _batch in _ds.iter(batch_size=1000):
                _enc = _tok(_batch["text"], add_special_tokens=False, truncation=False)["input_ids"]
                _flat = []
                for _ids in _enc:
                    _flat.extend(_ids)
                    _flat.append(_eos)
                _arr = np.asarray(_flat, dtype=np.uint16)

                if _val_pos < _target_val:
                    _take = min(len(_arr), _target_val - _val_pos)
                    _val_mm[_val_pos : _val_pos + _take] = _arr[:_take]
                    _val_pos += _take
                    _bar.update(increment=_take)
                    _arr = _arr[_take:]
                if len(_arr) > 0 and _train_pos < _target_train:
                    _take = min(len(_arr), _target_train - _train_pos)
                    _train_mm[_train_pos : _train_pos + _take] = _arr[:_take]
                    _train_pos += _take
                    _bar.update(increment=_take)
                if _val_pos >= _target_val and _train_pos >= _target_train:
                    break
        _val_mm.flush()
        _train_mm.flush()
        _msg = f"✅ Memmap selesai dibuat: `train={_train_pos:,}` tokens, `val={_val_pos:,}` tokens."

    mo.md(_msg)
    return train_npy_path, val_npy_path


@app.cell
def _(
    CONFIG_PATH,
    Path,
    data_dir_input,
    max_steps_input,
    mo,
    output_dir_input,
    start_train_btn,
    torch,
):
    mo.stop(
        not start_train_btn.value,
        mo.md("*Klik **2. Launch / Resume 150M MoE Training** untuk memulai pre-training dari nol.*"),
    )

    import subprocess
    import sys

    if torch.cuda.is_available():
        _vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        _precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        if _vram_gb >= 90:
            _micro_bs, _grad_accum = 64, 4   # Blackwell A6000 96GB / H200
        elif _vram_gb >= 70:
            _micro_bs, _grad_accum = 32, 8   # A100 80GB / H100
        elif _vram_gb >= 35:
            _micro_bs, _grad_accum = 16, 16  # A100 40GB
        elif _vram_gb >= 20:
            _micro_bs, _grad_accum = 8, 32   # L4 24GB
        else:
            _micro_bs, _grad_accum = 4, 64   # T4 16GB
        _compile = "true" if torch.cuda.get_device_properties(0).major >= 8 else "false"
    else:
        _precision, _micro_bs, _grad_accum, _compile = "fp32", 2, 1, "false"

    _out_dir = Path(output_dir_input.value)
    _data_dir = Path(data_dir_input.value)
    _has_ckpt = _out_dir.is_dir() and any(_out_dir.glob("checkpoint-*"))
    _resume_flag = "latest" if _has_ckpt else "null"

    _cmd = [
        sys.executable, "-m", "kilat.cli", "train",
        "--config", str(CONFIG_PATH),
        "--set", f"training.output_dir={_out_dir}",
        "--set", f"dataloader.train_data_path={_data_dir / 'fineweb_edu_train.npy'}",
        "--set", f"dataloader.eval_data_path={_data_dir / 'fineweb_edu_validation_100M.npy'}",
        "--set", f"training.precision={_precision}",
        "--set", f"training.max_steps={int(max_steps_input.value)}",
        "--set", f"dataloader.train_batch_size={_micro_bs}",
        "--set", f"dataloader.eval_batch_size={_micro_bs}",
        "--set", f"training.gradient_accumulation_steps={_grad_accum}",
        "--set", "training.use_chunked_loss=auto",
        "--set", f"training.torch_compile={_compile}",
        "--set", f"training.resume_from_checkpoint={_resume_flag}",
    ]
    subprocess.run(_cmd, check=True)
    mo.md(
        f"✅ Training selesai! `precision={_precision}`, `batch={_micro_bs}x{_grad_accum}`, `resume={_resume_flag}`, output di `{_out_dir}`."
    )
    return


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
