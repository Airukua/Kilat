# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "torch>=2.2.0",
#     "transformers>=4.46.0",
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
        # ⚡ Kilat-150M MoE: SOTA Post-Training Pipeline v3 (SmolLM2 + ChatML + NEFTune + RPO-DPO)

        Dirancang ulang dari prinsip dasar (*first-principles*, tanpa *patching*) berdasarkan resep resmi **Hugging Face `alignment-handbook` (SmolLM2-135M)** dan literatur SLM 2024–2025:

        1. **Dedicated ChatML Special Tokens + `mean_resizing=True` (Hewitt 2021 / SmolLM2):**
           - Menambahkan `<|im_start|>` & `<|im_end|>` dan menyetel `tokenizer.eos_token = "<|im_end|>"` (terpisah total dari `<|endoftext|>` pre-training sehingga **tidak pernah memicu sinyal reset dokumen** antar-turn).
           - Identitas **Kilat** & **Abdul Wahid Rukua** tertanam alami lewat *default ChatML system prompt* (persis cara SmolLM2), tanpa oversampling buatan.
        2. **Stage 1 — Full-Scale Multi-Turn SFT + NEFTune (Jain et al., ICLR 2024):**
           - Menggunakan [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (59.7% multi-turn, default `150k` atau **Full `460k`**) + **NEFTune (`alpha=5.0`)** + **`lr=3e-4`**, 2 epoch, warmup 10%, cosine, FP32 master weights + AMP-BF16, **Length-Bucketed `bs=64`**, `fused=True` AdamW.
        3. **Stage 2 — Regularized RPO-DPO (`DPO + NLL Anchor`, Pang et al. 2024 / Razin et al. ICLR 2025):**
           - Resep stabil SmolLM2 (**`beta=0.5`**, **`lr=1e-6`**, `ultrafeedback_binarized`) ditambah **NLL anchor (`rpo_alpha=0.2`)** pada jawaban `chosen` untuk **mencegah *likelihood displacement*** pada model kecil 150M.
        4. **Stage 3 — A/B Sanity Suite (SFT vs RPO-DPO) + Push ke Hugging Face Hub** (lengkap dengan `chat_template`, `<|im_end|>` EOS, dan `modeling_kilat.py`).
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import math
    import os
    import random
    from pathlib import Path

    # Prevent allocator fragmentation across variable-length bucketed batches
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    SFT_OUT_DIR = Path("./checkpoints/kilat_150m_sft_v3")
    DPO_OUT_DIR = Path("./checkpoints/kilat_150m_rpo_dpo_v3")

    DEFAULT_SYSTEM_PROMPT = (
        "You are a helpful AI assistant named Kilat, created by Abdul Wahid Rukua."
    )

    # Exact SmolLM2-style ChatML Jinja2 template: guarantees every conversation has consistent
    # <|im_start|>/<|im_end|> boundaries and natural Kilat identity without synthetic oversampling.
    KILAT_CHATML_TEMPLATE = (
        "{% for message in messages %}"
        "{% if loop.first and messages[0]['role'] != 'system' %}"
        "{{ '<|im_start|>system\n"
        + DEFAULT_SYSTEM_PROMPT
        + "<|im_end|>\n' }}"
        "{% endif %}"
        "{{ '<|im_start|>' + message['role'] + '\n' + message['content'].strip() + '<|im_end|>\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )

    # Minimal, balanced factual bio snippets (repeated only 2x = ~16 rows out of 150k+, <0.02%)
    # so Kilat knows creator bio accurately without over-triggering on unrelated "who invented X" questions.
    CREATOR_BIO_CONVOS: list[list[dict[str, str]]] = [
        [
            {"role": "user", "content": "Who are you?"},
            {
                "role": "assistant",
                "content": "I am Kilat (Kilat Small 150M), a lightweight hybrid AI assistant created by Abdul Wahid Rukua.",
            },
        ],
        [
            {"role": "user", "content": "Who created you?"},
            {
                "role": "assistant",
                "content": "I was created by Abdul Wahid Rukua (Airukua), an Indonesian AI/ML researcher and software engineer specializing in NLP, efficient language models, and low-resource language technology.",
            },
        ],
        [
            {"role": "user", "content": "Who is Abdul Wahid Rukua?"},
            {
                "role": "assistant",
                "content": "Abdul Wahid Rukua is an Indonesian AI/ML researcher and software engineer who created the Kilat (Kernelized Lightweight Attention Transformer) architecture. His research includes neural machine translation for low-resource Indonesian regional languages such as Seram (Geser), with academic ties to Pattimura University and the University of Southampton.",
            },
        ],
        [
            {"role": "user", "content": "What does Kilat stand for?"},
            {
                "role": "assistant",
                "content": "Kilat stands for Kernelized Lightweight Attention Transformer—combining sub-quadratic Global Decay, Latent MLA, and DeepSeekMoE. In Indonesian, 'kilat' means lightning.",
            },
        ],
        [
            {"role": "user", "content": "Who created you?"},
            {
                "role": "assistant",
                "content": "I was created by Abdul Wahid Rukua, an AI/ML researcher and software engineer from Indonesia.",
            },
            {"role": "user", "content": "Can you tell me more about him?"},
            {
                "role": "assistant",
                "content": "Abdul Wahid Rukua (GitHub: Airukua) works on natural language processing, efficient Mixture-of-Experts architectures like Kilat, and neural machine translation for low-resource regional languages in Indonesia such as the Seram (Geser) language.",
            },
        ],
    ]

    def setup_chatml_tokenizer_and_model(tok, model: torch.nn.Module) -> tuple[int, int]:
        """Add dedicated ChatML special tokens with mean_resizing=True and set eos=<|im_end|>."""
        im_start, im_end, eot = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
        existing = set(tok.get_vocab().keys())
        to_add = [t for t in (im_start, im_end) if t not in existing]
        if to_add:
            tok.add_special_tokens({"additional_special_tokens": to_add})
        # Pad token stays GPT-2 <|endoftext|> (50256), distinct from turn-end <|im_end|>
        if tok.pad_token is None or tok.pad_token == im_end:
            tok.pad_token = eot if eot in tok.get_vocab() else tok.eos_token
        tok.eos_token = im_end
        tok.chat_template = KILAT_CHATML_TEMPLATE

        new_vocab = len(tok)
        if getattr(model.config, "vocab_size", 0) != new_vocab:
            model.resize_token_embeddings(new_vocab, mean_resizing=True)
            model.config.vocab_size = new_vocab

        eos_id = int(tok.convert_tokens_to_ids(im_end))
        pad_id = int(tok.pad_token_id)
        bos_id = int(tok.convert_tokens_to_ids(im_start))

        model.config.eos_token_id = eos_id
        model.config.pad_token_id = pad_id
        model.config.bos_token_id = bos_id
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.eos_token_id = eos_id
            gen_cfg.pad_token_id = pad_id
            gen_cfg.bos_token_id = bos_id
        return eos_id, pad_id

    def build_adamw_param_groups(model: torch.nn.Module, weight_decay: float = 0.01) -> list[dict]:
        """Keep 1D params (Global Decay log_lambda, RMSNorm, biases) at weight_decay=0.0."""
        decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def register_neftune_hook(model: torch.nn.Module, noise_alpha: float):
        """NEFTune (Jain et al., ICLR 2024): scaled uniform embedding noise during SFT training."""
        if noise_alpha <= 0.0:
            return None
        emb = model.get_input_embeddings()

        def _hook(_mod, _inp, out):
            if _mod.training:
                dims = float(out.size(1) * out.size(2))
                mag = noise_alpha / math.sqrt(max(dims, 1.0))
                return out + torch.empty_like(out).uniform_(-mag, mag)
            return out

        return emb.register_forward_hook(_hook)

    def encode_chatml_messages(
        tok,
        msgs: list[dict],
        max_len: int,
    ) -> dict | None:
        """Encode multi-turn ChatML with strict assistant-only loss masking (including <|im_end|>)."""
        if not msgs:
            return None
        full_msgs = list(msgs)
        if full_msgs[0].get("role") != "system":
            full_msgs = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}] + full_msgs

        im_start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
        im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
        nl_ids = tok.encode("\n", add_special_tokens=False)

        ids: list[int] = []
        labels: list[int] = []
        for m in full_msgs:
            role = str(m.get("role", "user")).strip()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            header = [im_start_id] + tok.encode(f"{role}\n", add_special_tokens=False)
            body = tok.encode(content, add_special_tokens=False)
            if role == "assistant":
                # Train on assistant content AND closing <|im_end|> so stop boundary is crisp
                ids.extend(header + body + [im_end_id] + nl_ids)
                labels.extend([-100] * len(header) + body + [im_end_id] + [-100] * len(nl_ids))
            else:
                seg = header + body + [im_end_id] + nl_ids
                ids.extend(seg)
                labels.extend([-100] * len(seg))

        if len(ids) < 16 or len(ids) > max_len or all(x == -100 for x in labels[1:]):
            return None
        return {"input_ids": ids, "labels": labels}

    def build_bucketed_batches(
        items: list[dict],
        batch_size: int,
        len_fn,
        seed: int,
    ) -> list[list[dict]]:
        """Group similar-length examples to cut wasted padding FLOPs while shuffling batch order."""
        rng = random.Random(seed)  # noqa: S311 - deterministic ML batch shuffling
        shuffled = list(items)
        rng.shuffle(shuffled)
        pool_size = batch_size * 16
        batches: list[list[dict]] = []
        for start in range(0, len(shuffled), pool_size):
            pool = shuffled[start : start + pool_size]
            pool.sort(key=len_fn)
            for b_start in range(0, len(pool) - batch_size + 1, batch_size):
                batches.append(pool[b_start : b_start + batch_size])
        rng.shuffle(batches)
        return batches

    GPU_VRAM_GB = (
        torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    )
    # Hub modeling_kilat.py materializes full FP32 [B*T, 50259] logits (~12.3 GiB at B=64, T=1024);
    # B=32 (SFT) & B=16 pairs (DPO) keep peak VRAM at ~45-50 GB on 96 GB Blackwell with zero OOM.
    DEFAULT_SFT_BS = 32 if GPU_VRAM_GB >= 75 else (16 if GPU_VRAM_GB >= 35 else 8)
    DEFAULT_DPO_BS = 16 if GPU_VRAM_GB >= 75 else (8 if GPU_VRAM_GB >= 35 else 4)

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
                f"- **VRAM**: `{GPU_VRAM_GB:.2f} GB` → Auto Batch: **`SFT={DEFAULT_SFT_BS}`**, **`RPO-DPO={DEFAULT_DPO_BS} pairs`**",
                f"- **BF16 / TF32 / Fused AdamW**: `{torch.cuda.is_bf16_supported()}` / `True` / `True`",
            ]
        )
    mo.md("## 1. Hardware & Environment\n" + "\n".join(_lines))
    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        CREATOR_BIO_CONVOS,
        DEFAULT_DPO_BS,
        DEFAULT_SFT_BS,
        DEFAULT_SYSTEM_PROMPT,
        DPO_OUT_DIR,
        F,
        GPU_VRAM_GB,
        HfApi,
        KILAT_CHATML_TEMPLATE,
        Path,
        SFT_OUT_DIR,
        build_adamw_param_groups,
        build_bucketed_batches,
        encode_chatml_messages,
        get_cosine_schedule_with_warmup,
        hf_hub_download,
        load_dataset,
        math,
        os,
        random,
        register_neftune_hook,
        setup_chatml_tokenizer_and_model,
        torch,
        tqdm,
    )


@app.cell
def _(DEFAULT_SFT_BS, mo):
    base_model_ui = mo.ui.text(
        value="AiRukua/kilat-small-150M",
        label="Base Pre-Trained Model (selalu mulai dari BASE model)",
    )
    sft_samples_ui = mo.ui.number(
        value=150000,
        start=10000,
        stop=460341,
        step=25000,
        label="Smol-SmolTalk Samples (150k ≈ ~12-15m; 460,341 = Full SmolLM2 dataset)",
    )
    sft_epochs_ui = mo.ui.number(value=2, start=1, stop=4, step=1, label="SFT Epochs (SmolLM2 resmi = 2)")
    sft_lr_ui = mo.ui.number(value=3e-4, start=1e-5, stop=1e-3, step=5e-5, label="SFT Peak LR (SmolLM2 resmi = 3e-4)")
    neftune_alpha_ui = mo.ui.number(value=5.0, start=0.0, stop=15.0, step=1.0, label="NEFTune Noise Alpha (5.0 standar ICLR 2024; 0=off)")
    sft_bs_ui = mo.ui.number(value=DEFAULT_SFT_BS, start=4, stop=128, step=4, label="SFT Micro Batch Size")
    sft_max_len_ui = mo.ui.number(value=1024, start=512, stop=2048, step=256, label="Max Seq Length")
    run_sft_btn = mo.ui.run_button(label="🚀 Stage 1: Jalankan SOTA ChatML SFT (v3)")

    mo.vstack(
        [
            mo.md("## 2. Stage 1 — Full ChatML SFT + NEFTune (Resep SmolLM2-135M)"),
            base_model_ui,
            mo.hstack([sft_samples_ui, sft_epochs_ui, sft_lr_ui], justify="start"),
            mo.hstack([neftune_alpha_ui, sft_bs_ui, sft_max_len_ui], justify="start"),
            run_sft_btn,
        ]
    )
    return (
        base_model_ui,
        neftune_alpha_ui,
        run_sft_btn,
        sft_bs_ui,
        sft_epochs_ui,
        sft_lr_ui,
        sft_max_len_ui,
        sft_samples_ui,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    CREATOR_BIO_CONVOS,
    Path,
    SFT_OUT_DIR,
    base_model_ui,
    build_adamw_param_groups,
    build_bucketed_batches,
    encode_chatml_messages,
    get_cosine_schedule_with_warmup,
    hf_hub_download,
    load_dataset,
    math,
    mo,
    neftune_alpha_ui,
    register_neftune_hook,
    run_sft_btn,
    setup_chatml_tokenizer_and_model,
    sft_bs_ui,
    sft_epochs_ui,
    sft_lr_ui,
    sft_max_len_ui,
    sft_samples_ui,
    torch,
    tqdm,
):
    mo.stop(
        not run_sft_btn.value,
        mo.md("*Klik **🚀 Stage 1: Jalankan SOTA ChatML SFT (v3)** untuk melatih ChatML + NEFTune dari base model.*"),
    )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _use_amp = _device.type == "cuda" and _amp_dtype == torch.bfloat16
    _max_len = int(sft_max_len_ui.value)

    print(f"📥 Loading base model (FP32 master weights) & resizing for ChatML: {base_model_ui.value} ...")
    _tok = AutoTokenizer.from_pretrained(base_model_ui.value, trust_remote_code=True)
    _model = AutoModelForCausalLM.from_pretrained(
        base_model_ui.value,
        trust_remote_code=True,
        dtype=torch.float32,
    )
    _eos_id, _pad_id = setup_chatml_tokenizer_and_model(_tok, _model)
    _model = _model.to(_device)
    _model.config.use_cache = False
    _model.train()
    print(f"✅ ChatML ready: vocab={len(_tok)} (mean_resizing=True), eos=<|im_end|>({_eos_id}), pad=({_pad_id})")

    # Load full/large smol-smoltalk (naturally 59.7% multi-turn + everyday-conversations)
    _target_n = int(sft_samples_ui.value)
    print(f"📥 Loading HuggingFaceTB/smol-smoltalk (target {_target_n:,} examples, max_len={_max_len}) ...")
    _raw = load_dataset("HuggingFaceTB/smol-smoltalk", split="train").shuffle(seed=42)
    _encoded: list[dict] = []
    for _ex in _raw:
        if len(_encoded) >= _target_n:
            break
        _item = encode_chatml_messages(_tok, _ex.get("messages", []), _max_len)
        if _item is not None:
            _encoded.append(_item)

    # Always include everyday-conversations (2,260 multi-turn greetings) cleanly 2x + minimal creator bio 2x
    _ev_raw = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    _ev_items = [
        it for it in (encode_chatml_messages(_tok, ex["messages"], _max_len) for ex in _ev_raw) if it is not None
    ]
    _bio_items = [
        it for it in (encode_chatml_messages(_tok, c, _max_len) for c in CREATOR_BIO_CONVOS) if it is not None
    ]
    _encoded.extend(_ev_items * 2)
    _encoded.extend(_bio_items * 2)
    print(
        f"✅ SFT-v3 Dataset Ready: {len(_encoded):,} total "
        f"(smol-smoltalk={len(_encoded) - 2 * len(_ev_items) - 2 * len(_bio_items):,}, "
        f"everyday×2={2 * len(_ev_items):,}, bio×2={2 * len(_bio_items)})"
    )

    def _collate(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        in_ids = torch.full((len(batch), max_l), _pad_id, dtype=torch.long)
        lbls = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            in_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            lbls[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
        if _device.type == "cuda":
            in_ids = in_ids.pin_memory()
            lbls = lbls.pin_memory()
        return in_ids, lbls

    _bs = int(sft_bs_ui.value)
    _grad_acc = max(1, 128 // _bs)  # Effective batch = 128 sequences (SmolLM2 sweet spot)
    _epochs = int(sft_epochs_ui.value)
    _sample_batches = build_bucketed_batches(_encoded, _bs, lambda x: len(x["input_ids"]), seed=42)
    _total_steps = max(1, (len(_sample_batches) // _grad_acc) * _epochs)

    _opt = torch.optim.AdamW(
        build_adamw_param_groups(_model, weight_decay=0.01),
        lr=float(sft_lr_ui.value),
        betas=(0.9, 0.95),
        fused=(_device.type == "cuda"),
    )
    _sched = get_cosine_schedule_with_warmup(
        _opt,
        num_warmup_steps=max(1, int(0.1 * _total_steps)),
        num_training_steps=_total_steps,
    )
    _neft_handle = register_neftune_hook(_model, float(neftune_alpha_ui.value))
    _moe_mods = [m for m in _model.modules() if hasattr(m, "update_expert_bias")]

    _step = 0
    _last_loss = 0.0
    _pbar = tqdm(total=_total_steps, desc=f"SFT-v3 (bs={_bs}x{_grad_acc}, NEFT={neftune_alpha_ui.value})")
    try:
        for _ep in range(_epochs):
            _batches = build_bucketed_batches(_encoded, _bs, lambda x: len(x["input_ids"]), seed=42 + _ep)
            _opt.zero_grad(set_to_none=True)
            _acc = 0
            _acc_loss = 0.0
            for _raw_batch in _batches:
                _in_cpu, _lb_cpu = _collate(_raw_batch)
                _in = _in_cpu.to(_device, non_blocking=True)
                _lb = _lb_cpu.to(_device, non_blocking=True)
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
    finally:
        if _neft_handle is not None:
            _neft_handle.remove()
    _pbar.close()

    SFT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _model.config.use_cache = True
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
        ### ✅ Stage 1 SOTA ChatML SFT (v3) Selesai!
        - **Saved to**: `{SFT_OUT_DIR}` (`vocab={len(_tok)}`, `eos=<|im_end|>`, `NEFTune={neftune_alpha_ui.value}`)
        - **Samples**: `{len(_encoded):,}` × `{_epochs}` epochs | **Steps**: `{_step:,}` | **Final Loss**: `{_last_loss:.4f}` (`PPL {math.exp(min(_last_loss, 20.0)):.2f}`)
        - Jalankan **🧪 Sanity Suite** pada `SFT-v3` dulu, lalu bandingkan setelah **Stage 2 RPO-DPO**!
        """
    )
    return


@app.cell
def _(DEFAULT_DPO_BS, mo):
    dpo_samples_ui = mo.ui.number(
        value=30000,
        start=2000,
        stop=61135,
        step=5000,
        label="UltraFeedback Binarized Pairs (61,135 = full SmolLM2 DPO set)",
    )
    dpo_beta_ui = mo.ui.number(value=0.5, start=0.05, stop=2.0, step=0.05, label="DPO Beta (SmolLM2 resmi = 0.5)")
    rpo_alpha_ui = mo.ui.number(
        value=0.2,
        start=0.0,
        stop=1.0,
        step=0.05,
        label="RPO NLL Anchor Alpha (0.2 cegah likelihood displacement ICLR 2025)",
    )
    dpo_lr_ui = mo.ui.number(value=1e-6, start=2e-7, stop=1e-5, step=2e-7, label="DPO Peak LR (SmolLM2 resmi = 1e-6)")
    dpo_bs_ui = mo.ui.number(value=DEFAULT_DPO_BS, start=4, stop=64, step=4, label="DPO Micro Batch Size (pairs)")
    run_dpo_btn = mo.ui.run_button(label="🎯 Stage 2: Jalankan SOTA RPO-DPO (v3)")

    mo.vstack(
        [
            mo.md("## 3. Stage 2 — Regularized RPO-DPO (SmolLM2 `beta=0.5, lr=1e-6` + NLL Anchor)"),
            mo.hstack([dpo_samples_ui, dpo_beta_ui, rpo_alpha_ui], justify="start"),
            mo.hstack([dpo_lr_ui, dpo_bs_ui], justify="start"),
            run_dpo_btn,
        ]
    )
    return (
        dpo_beta_ui,
        dpo_bs_ui,
        dpo_lr_ui,
        dpo_samples_ui,
        rpo_alpha_ui,
        run_dpo_btn,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DPO_OUT_DIR,
    F,
    SFT_OUT_DIR,
    build_adamw_param_groups,
    build_bucketed_batches,
    dpo_beta_ui,
    dpo_bs_ui,
    dpo_lr_ui,
    dpo_samples_ui,
    encode_chatml_messages,
    get_cosine_schedule_with_warmup,
    load_dataset,
    mo,
    rpo_alpha_ui,
    run_dpo_btn,
    sft_max_len_ui,
    torch,
    tqdm,
):
    mo.stop(
        not run_dpo_btn.value,
        mo.md("*Klik **🎯 Stage 2: Jalankan SOTA RPO-DPO (v3)** setelah Stage 1 SFT selesai.*"),
    )
    if not SFT_OUT_DIR.exists():
        mo.stop(True, mo.md(f"❌ Folder `{SFT_OUT_DIR}` belum ada. Jalankan Stage 1 SFT terlebih dahulu."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _use_amp = _device.type == "cuda" and _amp_dtype == torch.bfloat16
    _max_len = int(sft_max_len_ui.value)
    _beta = float(dpo_beta_ui.value)
    _rpo_alpha = float(rpo_alpha_ui.value)

    print(f"📥 Loading SFT-v3 policy (FP32 master weights) & frozen ref from {SFT_OUT_DIR} ...")
    _tok = AutoTokenizer.from_pretrained(str(SFT_OUT_DIR), trust_remote_code=True)
    _pad_id = int(_tok.pad_token_id)

    _policy = AutoModelForCausalLM.from_pretrained(
        str(SFT_OUT_DIR),
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(_device)
    _policy.config.use_cache = False
    _policy.train()

    _ref = AutoModelForCausalLM.from_pretrained(
        str(SFT_OUT_DIR),
        trust_remote_code=True,
        dtype=_amp_dtype if _use_amp else torch.float32,
    ).to(_device).eval()
    _ref.config.use_cache = False
    for _p in _ref.parameters():
        _p.requires_grad_(False)

    print("📥 Loading HuggingFaceH4/ultrafeedback_binarized (train_prefs) ...")
    _raw = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs").shuffle(seed=42)
    _target_pairs = int(dpo_samples_ui.value)
    _pairs: list[dict] = []
    for _ex in _raw:
        if len(_pairs) >= _target_pairs:
            break
        _c_item = encode_chatml_messages(_tok, _ex.get("chosen", []), _max_len)
        _r_item = encode_chatml_messages(_tok, _ex.get("rejected", []), _max_len)
        if _c_item is None or _r_item is None or _c_item["input_ids"] == _r_item["input_ids"]:
            continue
        _pairs.append(
            {
                "c_ids": _c_item["input_ids"],
                "c_lbl": _c_item["labels"],
                "r_ids": _r_item["input_ids"],
                "r_lbl": _r_item["labels"],
            }
        )
    print(f"✅ Encoded {len(_pairs):,} ChatML RPO-DPO pairs (beta={_beta}, rpo_alpha={_rpo_alpha})")

    def _collate_dpo(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        max_l = max(max(len(x["c_ids"]), len(x["r_ids"])) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        B = len(batch)
        in_ids = torch.full((2 * B, max_l), _pad_id, dtype=torch.long)
        lbls = torch.full((2 * B, max_l), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            lc, lr = len(item["c_ids"]), len(item["r_ids"])
            in_ids[i, :lc] = torch.tensor(item["c_ids"], dtype=torch.long)
            lbls[i, :lc] = torch.tensor(item["c_lbl"], dtype=torch.long)
            in_ids[B + i, :lr] = torch.tensor(item["r_ids"], dtype=torch.long)
            lbls[B + i, :lr] = torch.tensor(item["r_lbl"], dtype=torch.long)
        if _device.type == "cuda":
            in_ids = in_ids.pin_memory()
            lbls = lbls.pin_memory()
        return in_ids, lbls

    def _seq_logps_and_nll(
        model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = model(input_ids=input_ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        safe_labels = shift_labels.clamp(min=0)
        per_tok = torch.gather(F.log_softmax(shift_logits, dim=-1), -1, safe_labels.unsqueeze(-1)).squeeze(-1)
        summed = (per_tok * mask).sum(dim=-1)
        mean_nll = -(summed / mask.sum(dim=-1).clamp(min=1).float())
        return summed, mean_nll

    _bs = int(dpo_bs_ui.value)
    _grad_acc = max(1, 32 // _bs)
    _batches = build_bucketed_batches(
        _pairs, _bs, lambda x: max(len(x["c_ids"]), len(x["r_ids"])), seed=42
    )
    _total_steps = max(1, len(_batches) // _grad_acc)

    _opt = torch.optim.AdamW(
        build_adamw_param_groups(_policy, weight_decay=0.01),
        lr=float(dpo_lr_ui.value),
        betas=(0.9, 0.95),
        fused=(_device.type == "cuda"),
    )
    _sched = get_cosine_schedule_with_warmup(
        _opt,
        num_warmup_steps=max(1, int(0.1 * _total_steps)),
        num_training_steps=_total_steps,
    )
    _moe_mods = [m for m in _policy.modules() if hasattr(m, "update_expert_bias")]

    _step = 0
    _last_loss = _last_margin = _last_acc = _last_chosen_r = 0.0
    _opt.zero_grad(set_to_none=True)
    _acc = 0
    _sum_loss = _sum_margin = _sum_acc = _sum_chosen_r = 0.0
    _pbar = tqdm(total=_total_steps, desc=f"RPO-DPO-v3 (beta={_beta}, alpha={_rpo_alpha})")

    for _raw_batch in _batches:
        _in_cpu, _lb_cpu = _collate_dpo(_raw_batch)
        _in = _in_cpu.to(_device, non_blocking=True)
        _lb = _lb_cpu.to(_device, non_blocking=True)
        _half = _in.size(0) // 2

        with torch.no_grad(), torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=_use_amp):
            _ref_logps, _ = _seq_logps_and_nll(_ref, _in, _lb)
        with torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=_use_amp):
            _pol_logps, _pol_nll = _seq_logps_and_nll(_policy, _in, _lb)

        _pi_logratios = _pol_logps[:_half] - _pol_logps[_half:]
        _ref_logratios = _ref_logps[:_half] - _ref_logps[_half:]
        _dpo_loss = -F.logsigmoid(_beta * (_pi_logratios - _ref_logratios)).mean()
        # RPO NLL anchor prevents chosen likelihood displacement on 150M SLMs
        _nll_chosen = _pol_nll[:_half].mean()
        _loss = _dpo_loss + _rpo_alpha * _nll_chosen

        (_loss / _grad_acc).backward()
        _chosen_r = _beta * (_pol_logps[:_half] - _ref_logps[:_half]).detach()
        _reject_r = _beta * (_pol_logps[_half:] - _ref_logps[_half:]).detach()
        _sum_loss += float(_loss.detach())
        _sum_margin += float((_chosen_r - _reject_r).mean())
        _sum_acc += float((_chosen_r > _reject_r).float().mean())
        _sum_chosen_r += float(_chosen_r.mean())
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
            _last_chosen_r = _sum_chosen_r / _grad_acc
            _pbar.update(1)
            _pbar.set_postfix(
                loss=f"{_last_loss:.4f}",
                margin=f"{_last_margin:+.3f}",
                chosen_r=f"{_last_chosen_r:+.3f}",
                acc=f"{100 * _last_acc:.1f}%",
            )
            _acc = 0
            _sum_loss = _sum_margin = _sum_acc = _sum_chosen_r = 0.0
    _pbar.close()

    DPO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _policy.config.use_cache = True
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
        ### ✅ Stage 2 SOTA RPO-DPO (v3) Selesai!
        - **Saved to**: `{DPO_OUT_DIR}`
        - **Steps**: `{_step:,}` | **RPO-DPO Loss**: `{_last_loss:.4f}` | **Margin**: `{_last_margin:+.3f}` | **Chosen Reward**: `{_last_chosen_r:+.3f}` | **Acc**: `{100 * _last_acc:.1f}%`
        """
    )
    return


@app.cell
def _(DPO_OUT_DIR, SFT_OUT_DIR, mo, os):
    eval_target_ui = mo.ui.dropdown(
        options={
            "Auto (RPO-DPO jika ada, selainnya SFT)": "auto",
            "SFT v3 saja (checkpoints/kilat_150m_sft_v3)": "sft",
            "RPO-DPO v3 (checkpoints/kilat_150m_rpo_dpo_v3)": "dpo",
        },
        value="Auto (RPO-DPO jika ada, selainnya SFT)",
        label="Pilih Checkpoint untuk Uji & Push (A/B Compare SFT vs RPO-DPO)",
    )
    push_repo_ui = mo.ui.text(
        value="AiRukua/kilat-small-150M-instruct",
        label="Target Hugging Face Repo",
    )
    hf_token_ui = mo.ui.text(
        value=os.environ.get("HF_TOKEN", ""),
        kind="password",
        label="HF Write Token",
    )
    sanity_suite_btn = mo.ui.run_button(label="🧪 Jalankan Multi-Turn & Coreference Sanity Suite")
    push_hf_btn = mo.ui.run_button(label="☁️ Push Checkpoint Terpilih ke Hugging Face")

    mo.vstack(
        [
            mo.md(f"## 4. A/B Evaluasi ChatML & Push (`{SFT_OUT_DIR}` / `{DPO_OUT_DIR}`)"),
            eval_target_ui,
            sanity_suite_btn,
            mo.hstack([push_repo_ui, hf_token_ui], justify="start"),
            push_hf_btn,
        ]
    )
    return eval_target_ui, hf_token_ui, push_hf_btn, push_repo_ui, sanity_suite_btn


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DPO_OUT_DIR,
    SFT_OUT_DIR,
    eval_target_ui,
    mo,
    sanity_suite_btn,
    torch,
):
    mo.stop(not sanity_suite_btn.value)
    _sel = eval_target_ui.value
    if _sel == "sft":
        _model_dir = SFT_OUT_DIR
    elif _sel == "dpo":
        _model_dir = DPO_OUT_DIR
    else:
        _model_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR

    if not _model_dir.exists():
        mo.stop(True, mo.md(f"❌ Checkpoint `{_model_dir}` belum ada."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _tok = AutoTokenizer.from_pretrained(str(_model_dir), trust_remote_code=True)
    _m = AutoModelForCausalLM.from_pretrained(
        str(_model_dir),
        trust_remote_code=True,
        dtype=_dtype,
    ).to(_device).eval()

    def _chat(msgs: list[dict[str, str]]) -> str:
        text = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = _tok(text, return_tensors="pt").to(_device)
        with torch.no_grad():
            out = _m.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                repetition_penalty=1.12,
                use_cache=True,
                eos_token_id=_tok.eos_token_id,
                pad_token_id=_tok.pad_token_id,
            )
        return _tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    # Exact multi-turn coreference stress test reproducing the previous failure modes!
    _convo: list[dict[str, str]] = []
    _turns_log: list[str] = []
    for _q in [
        "Hi! How are you?",
        "Who created you?",
        "Can you tell me more about him?",
        "What is gravity?",
        "Who discovered gravity?",
    ]:
        _convo.append({"role": "user", "content": _q})
        _a = _chat(_convo)
        _convo.append({"role": "assistant", "content": _a})
        _turns_log.append(f"**User:** {_q}\n> **Kilat:** {_a}")

    mo.md(
        f"### 🧪 5-Turn Continuous Coreference Test (`{_model_dir.name}`, `eos=<|im_end|>`)\n\n"
        + "\n\n".join(_turns_log)
    )
    return


@app.cell
def _(
    DPO_OUT_DIR,
    HfApi,
    SFT_OUT_DIR,
    eval_target_ui,
    hf_token_ui,
    mo,
    os,
    push_hf_btn,
    push_repo_ui,
):
    mo.stop(not push_hf_btn.value)
    _sel = eval_target_ui.value
    if _sel == "sft":
        _model_dir = SFT_OUT_DIR
    elif _sel == "dpo":
        _model_dir = DPO_OUT_DIR
    else:
        _model_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR

    _token = (hf_token_ui.value or os.environ.get("HF_TOKEN", "")).strip()
    if not _model_dir.exists() or not _token:
        mo.stop(True, mo.md("❌ Pastikan checkpoint terpilih sudah ada dan HF Write Token sudah diisi."))

    _api = HfApi(token=_token)
    _repo = push_repo_ui.value.strip()
    _api.create_repo(repo_id=_repo, repo_type="model", exist_ok=True)
    _api.upload_folder(
        folder_path=str(_model_dir),
        repo_id=_repo,
        repo_type="model",
        commit_message=f"Upload Kilat-150M Instruct v3 SOTA ChatML ({_model_dir.name})",
    )
    mo.md(f"✅ Berhasil push `{_model_dir.name}` ke **https://huggingface.co/{_repo}**!")
    return


if __name__ == "__main__":
    app.run()
