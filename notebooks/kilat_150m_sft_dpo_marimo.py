# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "torch>=2.2.0",
#     "transformers>=4.44.0",
#     "datasets>=2.18.0",
#     "huggingface_hub>=0.23.0",
#     "safetensors>=0.4.0",
#     "tqdm>=4.66.0",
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
        # ⚡ Kilat-150M MoE: Post-Training Pipeline (Full SFT + DPO)

        Notebook Marimo *end-to-end* untuk melatih **`AiRukua/kilat-small-150M`** menjadi model asisten instruksi (**Instruct**) menggunakan dataset yang paling cocok untuk skala **150M**:

        1. **Stage 1 — Full SFT:** [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) *(dikurasi khusus oleh Hugging Face untuk SmolLM2-135M/360M)* atau [`yahma/alpaca-cleaned`](https://huggingface.co/datasets/yahma/alpaca-cleaned), dengan **exact prompt loss masking (`-100`)**, **FP32 master weights + BF16 autocast**, dan `weight_decay=0.0` untuk 1D params (`log_lambda`, RMSNorm).
        2. **Stage 2 — Full DPO:** [`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) *(resep SmolLM2-135M-Instruct)* atau [`argilla/distilabel-capybara-dpo-7k-binarized`](https://huggingface.co/datasets/argilla/distilabel-capybara-dpo-7k-binarized), dengan frozen BF16 reference model + metrik `reward_margin` & `reward_acc`.
        3. **Stage 3 — Uji Chat & Push ke Hugging Face Hub** lengkap dengan `eos_token_id=50256` (`<|endoftext|>`) di `config.json` **dan** `generation_config.json` agar berhenti rapi tanpa topic drift.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import math
    import os
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    # Always-defined output paths (never gated behind mo.stop so downstream UI cells always render)
    SFT_OUT_DIR = Path("./checkpoints/kilat_150m_sft")
    DPO_OUT_DIR = Path("./checkpoints/kilat_150m_sft_dpo")

    def build_adamw_param_groups(model: torch.nn.Module, weight_decay: float = 0.01) -> list[dict]:
        """Keep 1D params (Global Decay log_lambda, RMSNorm, biases) at weight_decay=0.0."""
        decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def sync_eos_config(model: torch.nn.Module, eos_id: int) -> None:
        """Align both config and generation_config to GPT-2 EOT (50256) to prevent topic drift."""
        model.config.eos_token_id = eos_id
        model.config.pad_token_id = eos_id
        model.config.bos_token_id = eos_id
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.eos_token_id = eos_id
            gen_cfg.pad_token_id = eos_id
            gen_cfg.bos_token_id = eos_id

    _lines = [
        f"- **PyTorch**: `{torch.__version__}`",
        f"- **CUDA Available**: `{torch.cuda.is_available()}`",
        f"- **HF_TOKEN in env/Secrets**: `{'✅ Found' if bool(os.environ.get('HF_TOKEN')) else '⚠️ Optional (dibutuhkan saat Push ke HF)'}`",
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
    mo.md("## 1. Hardware & Environment\n" + "\n".join(_lines))
    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        DPO_OUT_DIR,
        DataLoader,
        F,
        HfApi,
        Path,
        SFT_OUT_DIR,
        build_adamw_param_groups,
        get_cosine_schedule_with_warmup,
        hf_hub_download,
        load_dataset,
        math,
        os,
        sync_eos_config,
        torch,
        tqdm,
    )


@app.cell
def _(mo):
    base_model_ui = mo.ui.text(
        value="AiRukua/kilat-small-150M",
        label="Base Pre-Trained Model (HF repo atau path lokal)",
    )
    sft_dataset_ui = mo.ui.dropdown(
        options={
            "HuggingFaceTB/smol-smoltalk (Direkomendasikan untuk 150M)": "HuggingFaceTB/smol-smoltalk",
            "yahma/alpaca-cleaned (51k single-turn bersih)": "yahma/alpaca-cleaned",
        },
        value="HuggingFaceTB/smol-smoltalk (Direkomendasikan untuk 150M)",
        label="Dataset SFT",
    )
    sft_samples_ui = mo.ui.number(
        value=40000,
        start=1000,
        stop=460000,
        step=5000,
        label="Jumlah Contoh SFT (40k ≈ ~10-15 menit di 1 GPU)",
    )
    sft_epochs_ui = mo.ui.number(value=2, start=1, stop=5, step=1, label="SFT Epochs")
    sft_lr_ui = mo.ui.number(value=3e-5, start=1e-6, stop=5e-4, step=5e-6, label="SFT Peak LR")
    sft_bs_ui = mo.ui.number(value=16, start=2, stop=64, step=2, label="SFT Micro Batch Size")
    sft_max_len_ui = mo.ui.number(value=1024, start=256, stop=2048, step=256, label="Max Seq Length")
    run_sft_btn = mo.ui.run_button(label="🚀 Stage 1: Jalankan Full SFT")

    mo.vstack(
        [
            mo.md("## 2. Stage 1 — Full Supervised Fine-Tuning (SFT)"),
            base_model_ui,
            mo.hstack([sft_dataset_ui, sft_samples_ui], justify="start"),
            mo.hstack([sft_epochs_ui, sft_lr_ui, sft_bs_ui, sft_max_len_ui], justify="start"),
            run_sft_btn,
        ]
    )
    return (
        base_model_ui,
        run_sft_btn,
        sft_bs_ui,
        sft_dataset_ui,
        sft_epochs_ui,
        sft_lr_ui,
        sft_max_len_ui,
        sft_samples_ui,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DataLoader,
    Path,
    SFT_OUT_DIR,
    base_model_ui,
    build_adamw_param_groups,
    get_cosine_schedule_with_warmup,
    hf_hub_download,
    load_dataset,
    math,
    mo,
    run_sft_btn,
    sft_bs_ui,
    sft_dataset_ui,
    sft_epochs_ui,
    sft_lr_ui,
    sft_max_len_ui,
    sft_samples_ui,
    sync_eos_config,
    torch,
    tqdm,
):
    mo.stop(
        not run_sft_btn.value,
        mo.md("*Klik **🚀 Stage 1: Jalankan Full SFT** untuk melatih model instruksi dari `AiRukua/kilat-small-150M`.*"),
    )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _use_amp = _device.type == "cuda" and _amp_dtype == torch.bfloat16
    _max_len = int(sft_max_len_ui.value)

    print(f"📥 Loading base model (FP32 master weights for AMP-BF16): {base_model_ui.value} ...")
    _tok = AutoTokenizer.from_pretrained(base_model_ui.value, trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _eos_id = int(_tok.eos_token_id)

    # Keep FP32 master weights so small fine-tuning LR updates never underflow BF16 ULP
    _model = AutoModelForCausalLM.from_pretrained(
        base_model_ui.value,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(_device)
    _model.config.use_cache = False
    sync_eos_config(_model, _eos_id)
    _model.train()

    _ds_name = sft_dataset_ui.value
    print(f"📥 Loading SFT dataset: {_ds_name} ...")
    _raw = load_dataset(_ds_name, split="train")
    _n = min(int(sft_samples_ui.value), len(_raw))
    _raw = _raw.shuffle(seed=42).select(range(_n))

    def _encode_sft(example: dict) -> dict | None:
        if "messages" in example and isinstance(example["messages"], list):
            msgs = example["messages"]
            ids: list[int] = []
            labels: list[int] = []
            for m in msgs:
                role = m.get("role", "user")
                content = str(m.get("content", "")).strip()
                if not content:
                    continue
                if role == "assistant":
                    prefix_ids = _tok.encode("### Assistant:\n", add_special_tokens=False)
                    resp_ids = _tok.encode(content, add_special_tokens=False) + [_eos_id]
                    ids.extend(prefix_ids + resp_ids)
                    labels.extend([-100] * len(prefix_ids) + resp_ids)
                elif role == "system":
                    seg = _tok.encode(f"### System:\n{content}\n\n", add_special_tokens=False)
                    ids.extend(seg)
                    labels.extend([-100] * len(seg))
                else:
                    seg = _tok.encode(f"### User:\n{content}\n\n", add_special_tokens=False)
                    ids.extend(seg)
                    labels.extend([-100] * len(seg))
        else:
            instr = str(example.get("instruction", "")).strip()
            inp = str(example.get("input", "")).strip()
            out = str(example.get("output", "")).strip()
            prompt = f"### User:\n{instr}\n{inp}\n\n### Assistant:\n" if inp else f"### User:\n{instr}\n\n### Assistant:\n"
            p_ids = _tok.encode(prompt, add_special_tokens=False)
            r_ids = _tok.encode(out, add_special_tokens=False) + [_eos_id]
            ids = p_ids + r_ids
            labels = [-100] * len(p_ids) + r_ids

        ids = ids[:_max_len]
        labels = labels[:_max_len]
        # Require at least one unmasked shifted target token (labels[1:]) to avoid 0-token loss
        if len(ids) < 8 or all(x == -100 for x in labels[1:]):
            return None
        return {"input_ids": ids, "labels": labels}

    _encoded = [item for item in (_encode_sft(ex) for ex in _raw) if item is not None]
    print(f"✅ Encoded {len(_encoded):,} valid SFT examples (prompt-masked with -100)")

    def _collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        in_ids = torch.full((len(batch), max_l), _eos_id, dtype=torch.long)
        lbls = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            in_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            lbls[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
        return {"input_ids": in_ids, "labels": lbls}

    _bs = int(sft_bs_ui.value)
    _grad_acc = max(1, 64 // _bs)
    _epochs = int(sft_epochs_ui.value)
    _loader = DataLoader(_encoded, batch_size=_bs, shuffle=True, collate_fn=_collate, drop_last=True)

    _total_steps = max(1, (len(_loader) // _grad_acc) * _epochs)
    _opt = torch.optim.AdamW(
        build_adamw_param_groups(_model, weight_decay=0.01),
        lr=float(sft_lr_ui.value),
        betas=(0.9, 0.95),
    )
    _sched = get_cosine_schedule_with_warmup(
        _opt,
        num_warmup_steps=max(1, int(0.05 * _total_steps)),
        num_training_steps=_total_steps,
    )
    _moe_mods = [m for m in _model.modules() if hasattr(m, "update_expert_bias")]

    _step = 0
    _last_loss = 0.0
    _pbar = tqdm(total=_total_steps, desc="SFT")
    for _ep in range(_epochs):
        _opt.zero_grad(set_to_none=True)
        _acc = 0
        _acc_loss = 0.0
        for _batch in _loader:
            _in = _batch["input_ids"].to(_device, non_blocking=True)
            _lb = _batch["labels"].to(_device, non_blocking=True)
            with torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=_use_amp):
                _out = _model(input_ids=_in, labels=_lb)
                _loss = _out.loss / _grad_acc
            _loss.backward()
            _acc_loss += float(_out.loss.detach())
            _acc += 1
            if _acc >= _grad_acc:
                torch.nn.utils.clip_grad_norm_(_model.parameters(), 1.0)
                _opt.step()
                _sched.step()
                for _m in _moe_mods:
                    _m.update_expert_bias()
                _opt.zero_grad(set_to_none=True)
                _step += 1
                _last_loss = _acc_loss / _grad_acc
                _pbar.update(1)
                _pbar.set_postfix(
                    loss=f"{_last_loss:.4f}",
                    ppl=f"{math.exp(min(_last_loss, 20.0)):.2f}",
                    lr=f"{_sched.get_last_lr()[0]:.2e}",
                )
                _acc = 0
                _acc_loss = 0.0
    _pbar.close()

    SFT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _model.config.use_cache = True
    sync_eos_config(_model, _eos_id)
    _model.to(dtype=torch.bfloat16 if _use_amp else torch.float32)
    _model.save_pretrained(SFT_OUT_DIR)
    _tok.save_pretrained(SFT_OUT_DIR)
    for _fname in ("modeling_kilat.py", "configuration_kilat.py"):
        try:
            _src = hf_hub_download(repo_id=base_model_ui.value, filename=_fname)
            Path(SFT_OUT_DIR / _fname).write_bytes(Path(_src).read_bytes())
        except Exception as _exc:
            print(f"⚠️ Could not copy {_fname}: {_exc}")

    del _model, _opt, _sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mo.md(
        f"""
        ### ✅ Stage 1 SFT Selesai!
        - **Saved to**: `{SFT_OUT_DIR}`
        - **Steps**: `{_step:,}` | **Final Loss**: `{_last_loss:.4f}` (`PPL {math.exp(min(_last_loss, 20.0)):.2f}`)
        - Lanjut ke **Stage 2 (DPO)** di bawah!
        """
    )
    return


@app.cell
def _(mo):
    dpo_dataset_ui = mo.ui.dropdown(
        options={
            "HuggingFaceH4/ultrafeedback_binarized (Resep SmolLM2-135M)": "HuggingFaceH4/ultrafeedback_binarized",
            "argilla/distilabel-capybara-dpo-7k-binarized (7.5k super cepat)": "argilla/distilabel-capybara-dpo-7k-binarized",
        },
        value="HuggingFaceH4/ultrafeedback_binarized (Resep SmolLM2-135M)",
        label="Dataset DPO",
    )
    dpo_samples_ui = mo.ui.number(
        value=15000,
        start=500,
        stop=61000,
        step=2500,
        label="Jumlah Pair DPO (15k ≈ ~8-12 menit di 1 GPU)",
    )
    dpo_beta_ui = mo.ui.number(value=0.1, start=0.02, stop=0.5, step=0.05, label="DPO Beta (0.1 standar)")
    dpo_lr_ui = mo.ui.number(value=5e-6, start=5e-7, stop=5e-5, step=1e-6, label="DPO Peak LR (lebih kecil dari SFT)")
    dpo_bs_ui = mo.ui.number(value=8, start=2, stop=32, step=2, label="DPO Micro Batch Size (pair)")
    run_dpo_btn = mo.ui.run_button(label="🎯 Stage 2: Jalankan Full DPO")

    mo.vstack(
        [
            mo.md("## 3. Stage 2 — Direct Preference Optimization (DPO)"),
            mo.hstack([dpo_dataset_ui, dpo_samples_ui], justify="start"),
            mo.hstack([dpo_beta_ui, dpo_lr_ui, dpo_bs_ui], justify="start"),
            run_dpo_btn,
        ]
    )
    return (
        dpo_beta_ui,
        dpo_bs_ui,
        dpo_dataset_ui,
        dpo_lr_ui,
        dpo_samples_ui,
        run_dpo_btn,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DPO_OUT_DIR,
    DataLoader,
    F,
    SFT_OUT_DIR,
    build_adamw_param_groups,
    dpo_beta_ui,
    dpo_bs_ui,
    dpo_dataset_ui,
    dpo_lr_ui,
    dpo_samples_ui,
    get_cosine_schedule_with_warmup,
    load_dataset,
    mo,
    run_dpo_btn,
    sft_max_len_ui,
    sync_eos_config,
    torch,
    tqdm,
):
    mo.stop(
        not run_dpo_btn.value,
        mo.md("*Klik **🎯 Stage 2: Jalankan Full DPO** setelah Stage 1 SFT selesai.*"),
    )
    if not SFT_OUT_DIR.exists():
        mo.stop(True, mo.md(f"❌ Folder SFT `{SFT_OUT_DIR}` belum ada. Jalankan Stage 1 SFT terlebih dahulu."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _use_amp = _device.type == "cuda" and _amp_dtype == torch.bfloat16
    _max_len = int(sft_max_len_ui.value)
    _beta = float(dpo_beta_ui.value)

    print(f"📥 Loading SFT policy (FP32 master weights) & frozen ref from {SFT_OUT_DIR} ...")
    _tok = AutoTokenizer.from_pretrained(str(SFT_OUT_DIR), trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _eos_id = int(_tok.eos_token_id)

    # Policy MUST stay in FP32 master weights so lr=5e-6 updates never underflow BF16 ULP
    _policy = AutoModelForCausalLM.from_pretrained(
        str(SFT_OUT_DIR),
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(_device)
    _policy.config.use_cache = False
    sync_eos_config(_policy, _eos_id)
    _policy.train()

    # Frozen reference model loaded independently (~300 MB in BF16 for 150M)
    _ref = AutoModelForCausalLM.from_pretrained(
        str(SFT_OUT_DIR),
        trust_remote_code=True,
        torch_dtype=_amp_dtype if _use_amp else torch.float32,
    ).to(_device).eval()
    _ref.config.use_cache = False
    for _p in _ref.parameters():
        _p.requires_grad_(False)

    _ds_name = dpo_dataset_ui.value
    _split = "train_prefs" if "ultrafeedback" in _ds_name else "train"
    print(f"📥 Loading DPO dataset: {_ds_name} ({_split}) ...")
    _raw = load_dataset(_ds_name, split=_split)
    _n = min(int(dpo_samples_ui.value), len(_raw))
    _raw = _raw.shuffle(seed=42).select(range(_n))

    def _extract_last_assistant(msgs: list | str) -> str:
        if isinstance(msgs, str):
            return msgs.strip()
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                return str(m.get("content", "")).strip()
        return ""

    def _encode_pair(ex: dict) -> dict | None:
        prompt_text = str(ex.get("prompt", "")).strip()
        chosen_text = _extract_last_assistant(ex.get("chosen", []))
        rejected_text = _extract_last_assistant(ex.get("rejected", []))
        if not prompt_text or not chosen_text or not rejected_text or chosen_text == rejected_text:
            return None
        p_ids = _tok.encode(f"### User:\n{prompt_text}\n\n### Assistant:\n", add_special_tokens=False)
        c_ids = _tok.encode(chosen_text, add_special_tokens=False) + [_eos_id]
        r_ids = _tok.encode(rejected_text, add_special_tokens=False) + [_eos_id]
        c_full = (p_ids + c_ids)[:_max_len]
        r_full = (p_ids + r_ids)[:_max_len]
        c_lbl = ([-100] * len(p_ids) + c_ids)[:_max_len]
        r_lbl = ([-100] * len(p_ids) + r_ids)[:_max_len]
        if (
            len(c_full) < 8
            or len(r_full) < 8
            or all(x == -100 for x in c_lbl[1:])
            or all(x == -100 for x in r_lbl[1:])
        ):
            return None
        return {"c_ids": c_full, "c_lbl": c_lbl, "r_ids": r_full, "r_lbl": r_lbl}

    _pairs = [p for p in (_encode_pair(ex) for ex in _raw) if p is not None]
    print(f"✅ Encoded {len(_pairs):,} valid DPO preference pairs")

    def _collate_dpo(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(max(len(x["c_ids"]), len(x["r_ids"])) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        B = len(batch)
        in_ids = torch.full((2 * B, max_l), _eos_id, dtype=torch.long)
        lbls = torch.full((2 * B, max_l), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            lc, lr = len(item["c_ids"]), len(item["r_ids"])
            in_ids[i, :lc] = torch.tensor(item["c_ids"], dtype=torch.long)
            lbls[i, :lc] = torch.tensor(item["c_lbl"], dtype=torch.long)
            in_ids[B + i, :lr] = torch.tensor(item["r_ids"], dtype=torch.long)
            lbls[B + i, :lr] = torch.tensor(item["r_lbl"], dtype=torch.long)
        return {"input_ids": in_ids, "labels": lbls}

    def _seq_logps(model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = model(input_ids=input_ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        safe_labels = shift_labels.clamp(min=0)
        per_tok = torch.gather(F.log_softmax(shift_logits, dim=-1), -1, safe_labels.unsqueeze(-1)).squeeze(-1)
        return (per_tok * mask).sum(dim=-1)

    _bs = int(dpo_bs_ui.value)
    _grad_acc = max(1, 32 // _bs)
    _loader = DataLoader(_pairs, batch_size=_bs, shuffle=True, collate_fn=_collate_dpo, drop_last=True)
    _total_steps = max(1, len(_loader) // _grad_acc)

    _opt = torch.optim.AdamW(
        build_adamw_param_groups(_policy, weight_decay=0.01),
        lr=float(dpo_lr_ui.value),
        betas=(0.9, 0.95),
    )
    _sched = get_cosine_schedule_with_warmup(
        _opt,
        num_warmup_steps=max(1, int(0.1 * _total_steps)),
        num_training_steps=_total_steps,
    )
    _moe_mods = [m for m in _policy.modules() if hasattr(m, "update_expert_bias")]

    _step = 0
    _last_loss = 0.0
    _last_margin = 0.0
    _last_acc = 0.0
    _opt.zero_grad(set_to_none=True)
    _acc = 0
    _sum_loss = 0.0
    _sum_margin = 0.0
    _sum_acc = 0.0
    _pbar = tqdm(total=_total_steps, desc="DPO")

    for _batch in _loader:
        _in = _batch["input_ids"].to(_device, non_blocking=True)
        _lb = _batch["labels"].to(_device, non_blocking=True)
        _half = _in.size(0) // 2

        with torch.no_grad(), torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=_use_amp):
            _ref_logps = _seq_logps(_ref, _in, _lb)
        with torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=_use_amp):
            _pol_logps = _seq_logps(_policy, _in, _lb)

        _pi_logratios = _pol_logps[:_half] - _pol_logps[_half:]
        _ref_logratios = _ref_logps[:_half] - _ref_logps[_half:]
        _logits_dpo = _beta * (_pi_logratios - _ref_logratios)
        _loss = -F.logsigmoid(_logits_dpo).mean()

        (_loss / _grad_acc).backward()
        _chosen_r = _beta * (_pol_logps[:_half] - _ref_logps[:_half]).detach()
        _reject_r = _beta * (_pol_logps[_half:] - _ref_logps[_half:]).detach()
        _sum_loss += float(_loss.detach())
        _sum_margin += float((_chosen_r - _reject_r).mean())
        _sum_acc += float((_chosen_r > _reject_r).float().mean())
        _acc += 1

        if _acc >= _grad_acc:
            torch.nn.utils.clip_grad_norm_(_policy.parameters(), 1.0)
            _opt.step()
            _sched.step()
            for _m in _moe_mods:
                _m.update_expert_bias()
            _opt.zero_grad(set_to_none=True)
            _step += 1
            _last_loss = _sum_loss / _grad_acc
            _last_margin = _sum_margin / _grad_acc
            _last_acc = _sum_acc / _grad_acc
            _pbar.update(1)
            _pbar.set_postfix(
                loss=f"{_last_loss:.4f}",
                margin=f"{_last_margin:+.3f}",
                acc=f"{100 * _last_acc:.1f}%",
            )
            _acc = 0
            _sum_loss = _sum_margin = _sum_acc = 0.0
    _pbar.close()

    DPO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _policy.config.use_cache = True
    sync_eos_config(_policy, _eos_id)
    _policy.to(dtype=torch.bfloat16 if _use_amp else torch.float32)
    _policy.save_pretrained(DPO_OUT_DIR)
    _tok.save_pretrained(DPO_OUT_DIR)
    for _fname in ("modeling_kilat.py", "configuration_kilat.py"):
        _src = SFT_OUT_DIR / _fname
        if _src.exists():
            (DPO_OUT_DIR / _fname).write_bytes(_src.read_bytes())

    del _policy, _ref, _opt, _sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mo.md(
        f"""
        ### ✅ Stage 2 DPO Selesai!
        - **Saved to**: `{DPO_OUT_DIR}`
        - **Steps**: `{_step:,}` | **DPO Loss**: `{_last_loss:.4f}` | **Reward Margin**: `{_last_margin:+.3f}` | **Reward Acc**: `{100 * _last_acc:.1f}%`
        """
    )
    return


@app.cell
def _(DPO_OUT_DIR, SFT_OUT_DIR, mo, os):
    eval_prompt_ui = mo.ui.text_area(
        value="Explain what gravity is in three simple sentences.",
        label="Prompt Uji Chat",
    )
    push_repo_ui = mo.ui.text(
        value="AiRukua/kilat-small-150M-instruct",
        label="Target Hugging Face Repo (SFT+DPO)",
    )
    hf_token_ui = mo.ui.text(
        value=os.environ.get("HF_TOKEN", ""),
        kind="password",
        label="HF Write Token",
    )
    test_chat_btn = mo.ui.run_button(label="💬 Uji Generasi Model Instruct")
    push_hf_btn = mo.ui.run_button(label="☁️ Push Model Instruct ke Hugging Face")

    _active_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR
    mo.vstack(
        [
            mo.md(f"## 4. Uji Chat & Push ke Hugging Face (`{_active_dir}`)"),
            eval_prompt_ui,
            test_chat_btn,
            mo.hstack([push_repo_ui, hf_token_ui], justify="start"),
            push_hf_btn,
        ]
    )
    return eval_prompt_ui, hf_token_ui, push_hf_btn, push_repo_ui, test_chat_btn


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DPO_OUT_DIR,
    SFT_OUT_DIR,
    eval_prompt_ui,
    mo,
    test_chat_btn,
    torch,
):
    mo.stop(not test_chat_btn.value)
    _model_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR
    if not _model_dir.exists():
        mo.stop(True, mo.md("❌ Belum ada checkpoint SFT/DPO lokal untuk diuji."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _tok = AutoTokenizer.from_pretrained(str(_model_dir), trust_remote_code=True)
    _m = AutoModelForCausalLM.from_pretrained(
        str(_model_dir),
        trust_remote_code=True,
        torch_dtype=_dtype,
    ).to(_device).eval()

    _formatted = f"### User:\n{eval_prompt_ui.value.strip()}\n\n### Assistant:\n"
    _inputs = _tok(_formatted, return_tensors="pt").to(_device)
    with torch.no_grad():
        _out = _m.generate(
            **_inputs,
            max_new_tokens=160,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            use_cache=True,
            eos_token_id=_tok.eos_token_id,
            pad_token_id=_tok.eos_token_id,
        )
    _reply = _tok.decode(_out[0][_inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    mo.md(f"### 🤖 Output (`{_model_dir.name}`)\n\n{_reply}")
    return


@app.cell
def _(DPO_OUT_DIR, HfApi, SFT_OUT_DIR, hf_token_ui, mo, os, push_hf_btn, push_repo_ui):
    mo.stop(not push_hf_btn.value)
    _model_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR
    _token = (hf_token_ui.value or os.environ.get("HF_TOKEN", "")).strip()
    if not _model_dir.exists() or not _token:
        mo.stop(True, mo.md("❌ Pastikan model SFT/DPO sudah ada dan HF Write Token sudah diisi."))

    _api = HfApi(token=_token)
    _repo = push_repo_ui.value.strip()
    _api.create_repo(repo_id=_repo, repo_type="model", exist_ok=True)
    _api.upload_folder(
        folder_path=str(_model_dir),
        repo_id=_repo,
        repo_type="model",
        commit_message=f"Upload Kilat-150M Instruct ({_model_dir.name})",
    )
    mo.md(f"✅ Berhasil push ke **https://huggingface.co/{_repo}**!")
    return


if __name__ == "__main__":
    app.run()
