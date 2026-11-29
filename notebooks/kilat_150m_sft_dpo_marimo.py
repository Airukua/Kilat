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
        # ⚡ Kilat-150M MoE: Post-Training Pipeline v2.1 (Blackwell Fast SFT + Anti-Verbosity DPO)

        Dioptimalkan khusus untuk memanfaatkan **GPU Blackwell 96 GB** secara maksimal + identitas resmi **Kilat** karya **Abdul Wahid Rukua**:

        1. **Kecepatan Blackwell (~3–4× lebih cepat):** Auto-scale `SFT micro_bs=64 (grad_acc=1)` & `DPO micro_bs=32 pairs (grad_acc=1)`, **Length-Bucketed Batching** (pangkas ~65% padding terbuang), `fused=True` CUDA AdamW, dan TF32 aktif.
        2. **Stage 1 — Clean Chat SFT:** ~25% `everyday-conversations-llama3.1-2k` (upsampled 4×) + **Kilat & Abdul Wahid Rukua Identity Pack** + filtered concise `smol-smoltalk` QA (`<= 512` tok, bebas subset essay-rewriting), `lr=1.5e-4`, 3 epoch.
        3. **Stage 2 — Length-Normalized Anti-Verbosity DPO:** Mean per-token log-prob (`beta=2.0`) + length-balanced `ultrafeedback_binarized` agar jawaban tetap ringkas.
        4. **Stage 3 — 6-Prompt Sanity Suite** (termasuk uji *"Hi, how are you?"*, *"Who are you?"*, *"Who created you?"*, *"Who is Abdul Wahid Rukua?"*, dan multi-turn) + Push ke HF Hub.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import math
    import os
    import random
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    SFT_OUT_DIR = Path("./checkpoints/kilat_150m_sft_v2")
    DPO_OUT_DIR = Path("./checkpoints/kilat_150m_sft_dpo_v2")

    # Standard Hugging Face Jinja2 chat_template matching our exact SFT/DPO format so
    # users can call tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    KILAT_CHAT_TEMPLATE = (
        "{% for message in messages %}"
        "{% if message['role'] == 'system' %}### System:\n{{ message['content'].strip() }}\n\n"
        "{% elif message['role'] == 'user' %}### User:\n{{ message['content'].strip() }}\n\n"
        "{% elif message['role'] == 'assistant' %}### Assistant:\n{{ message['content'].strip() }}{{ eos_token }}"
        "{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}### Assistant:\n{% endif %}"
    )

    EXCLUDED_SMOLTALK_SOURCES = frozenset(
        {
            "smollm-rewrite-30k",
            "explore-instruct-rewrite",
            "smol-summarize-20k",
            "smol-summarize-5k",
            "longalign",
            "self-oss-instruct",
        }
    )

    KILAT_IDENTITY_CONVOS: list[list[dict[str, str]]] = [
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hi! I'm Kilat. How can I help you today?"},
        ],
        [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hello! What would you like to talk about or learn today?"},
        ],
        [
            {"role": "user", "content": "Hi, how are you?"},
            {"role": "assistant", "content": "I'm doing great, thanks for asking! How can I help you today?"},
        ],
        [
            {"role": "user", "content": "Hey, how's it going?"},
            {"role": "assistant", "content": "Going well, thanks! What can I help you with?"},
        ],
        [
            {"role": "user", "content": "Good morning!"},
            {"role": "assistant", "content": "Good morning! How can I assist you today?"},
        ],
        [
            {"role": "user", "content": "Who are you?"},
            {
                "role": "assistant",
                "content": "I am Kilat (Kilat Small 150M), a compact hybrid AI assistant created by Abdul Wahid Rukua to give clear and concise answers.",
            },
        ],
        [
            {"role": "user", "content": "What is your name?"},
            {
                "role": "assistant",
                "content": "My name is Kilat (Kilat Small 150M), created by Abdul Wahid Rukua.",
            },
        ],
        [
            {"role": "user", "content": "Who created you?"},
            {
                "role": "assistant",
                "content": "I was created by Abdul Wahid Rukua, an Indonesian AI researcher and software engineer who focuses on NLP, efficient language models, and low-resource language technology.",
            },
        ],
        [
            {"role": "user", "content": "Who made Kilat?"},
            {
                "role": "assistant",
                "content": "Kilat was created by Abdul Wahid Rukua (known on GitHub as Airukua), an AI researcher working on efficient Transformer architectures and natural language processing.",
            },
        ],
        [
            {"role": "user", "content": "Who is Abdul Wahid Rukua?"},
            {
                "role": "assistant",
                "content": "Abdul Wahid Rukua is an AI and machine learning researcher and software engineer from Indonesia. He created the Kilat (Kernelized Lightweight Attention Transformer) architecture and has worked on neural machine translation for low-resource Indonesian regional languages such as the Seram (Geser) language, with academic ties to Pattimura University and the University of Southampton.",
            },
        ],
        [
            {"role": "user", "content": "Tell me about your creator."},
            {
                "role": "assistant",
                "content": "My creator is Abdul Wahid Rukua (Airukua), an Indonesian AI/ML researcher and developer focused on NLP, neural machine translation for low-resource languages, and lightweight Mixture-of-Experts models like Kilat.",
            },
        ],
        [
            {"role": "user", "content": "What does Kilat stand for?"},
            {
                "role": "assistant",
                "content": "Kilat stands for Kernelized Lightweight Attention Transformer—and in Indonesian, 'kilat' means lightning, reflecting its fast and memory-efficient design.",
            },
        ],
        [
            {"role": "user", "content": "Tell me about yourself."},
            {
                "role": "assistant",
                "content": "I am Kilat Small 150M, a lightweight Mixture-of-Experts AI assistant built by Abdul Wahid Rukua. I use a hybrid Global Decay and Latent MLA architecture with 151.5M total parameters and 66.5M active parameters per token.",
            },
        ],
        [
            {"role": "user", "content": "What can you do?"},
            {
                "role": "assistant",
                "content": "I can answer general knowledge questions, explain science and everyday topics simply, brainstorm ideas, and have short, helpful conversations.",
            },
        ],
        [
            {"role": "user", "content": "Are you a human or an AI?"},
            {
                "role": "assistant",
                "content": "I am an AI language model named Kilat, created by Abdul Wahid Rukua—not a human.",
            },
        ],
        [
            {"role": "user", "content": "Thanks for your help!"},
            {"role": "assistant", "content": "You're welcome! Let me know if you need anything else."},
        ],
        [
            {"role": "user", "content": "Thank you!"},
            {"role": "assistant", "content": "Happy to help! Feel free to ask another question anytime."},
        ],
        [
            {"role": "user", "content": "Bye!"},
            {"role": "assistant", "content": "Goodbye! Have a great day!"},
        ],
        [
            {"role": "user", "content": "Hi, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you! How are you doing?"},
            {"role": "user", "content": "I'm good. Who are you?"},
            {
                "role": "assistant",
                "content": "I'm Kilat, a compact AI assistant created by Abdul Wahid Rukua. How can I help you today?",
            },
            {"role": "user", "content": "Who is Abdul Wahid Rukua?"},
            {
                "role": "assistant",
                "content": "Abdul Wahid Rukua is an Indonesian AI/ML researcher and developer who created the Kilat architecture and works on NLP and neural machine translation for low-resource languages.",
            },
        ],
        [
            {"role": "user", "content": "Explain photosynthesis simply."},
            {
                "role": "assistant",
                "content": "Photosynthesis is how plants turn sunlight, water, and carbon dioxide into food (sugar) and oxygen.",
            },
            {"role": "user", "content": "What did you mean? I don't get it."},
            {
                "role": "assistant",
                "content": "Simply put, plants use sunlight like a kitchen stove to turn water and air into their own food, and they release fresh oxygen for us to breathe.",
            },
        ],
        [
            {"role": "user", "content": "What is gravity?"},
            {
                "role": "assistant",
                "content": "Gravity is the invisible force that pulls objects with mass toward each other. It keeps us on the ground and keeps Earth orbiting the Sun.",
            },
            {"role": "user", "content": "Can you make that even simpler?"},
            {
                "role": "assistant",
                "content": "Gravity is Earth's invisible pull that stops things from floating into space and makes dropped objects fall down.",
            },
        ],
        [
            {"role": "user", "content": "I don't understand."},
            {
                "role": "assistant",
                "content": "No problem! Tell me which part was confusing, and I will explain it in simpler words.",
            },
        ],
        [
            {"role": "user", "content": "What did you mean?"},
            {
                "role": "assistant",
                "content": "Sorry if that was unclear! Let me know what you'd like me to clarify and I'll keep it short and simple.",
            },
        ],
        [
            {"role": "user", "content": "Hello, can you help me?"},
            {"role": "assistant", "content": "Of course! What do you need help with today?"},
            {"role": "user", "content": "What is RAM in a computer?"},
            {
                "role": "assistant",
                "content": "RAM is your computer's short-term working memory. It holds the apps and data you are using right now so the CPU can access them quickly.",
            },
        ],
        [
            {"role": "user", "content": "Say hello in one short sentence."},
            {"role": "assistant", "content": "Hello! I'm Kilat, and it's great to meet you."},
        ],
    ]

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

    def build_bucketed_batches(
        items: list[dict],
        batch_size: int,
        len_fn,
        seed: int,
    ) -> list[list[dict]]:
        """Group similar-length examples to cut ~65% wasted padding FLOPs while keeping batch order random."""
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
    DEFAULT_SFT_BS = 64 if GPU_VRAM_GB >= 75 else (32 if GPU_VRAM_GB >= 35 else 16)
    DEFAULT_DPO_BS = 32 if GPU_VRAM_GB >= 75 else (16 if GPU_VRAM_GB >= 35 else 8)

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
                f"- **VRAM**: `{GPU_VRAM_GB:.2f} GB` → Auto Batch: **`SFT={DEFAULT_SFT_BS} (grad_acc=1)`**, **`DPO={DEFAULT_DPO_BS} pairs (grad_acc=1)`**",
                f"- **BF16 / TF32 / Fused AdamW**: `{torch.cuda.is_bf16_supported()}` / `True` / `True`",
            ]
        )
    mo.md("## 1. Hardware & Environment\n" + "\n".join(_lines))
    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        DEFAULT_DPO_BS,
        DEFAULT_SFT_BS,
        DPO_OUT_DIR,
        EXCLUDED_SMOLTALK_SOURCES,
        F,
        GPU_VRAM_GB,
        HfApi,
        KILAT_CHAT_TEMPLATE,
        KILAT_IDENTITY_CONVOS,
        Path,
        SFT_OUT_DIR,
        build_adamw_param_groups,
        build_bucketed_batches,
        get_cosine_schedule_with_warmup,
        hf_hub_download,
        load_dataset,
        math,
        os,
        random,
        sync_eos_config,
        torch,
        tqdm,
    )


@app.cell
def _(DEFAULT_SFT_BS, mo):
    base_model_ui = mo.ui.text(
        value="AiRukua/kilat-small-150M",
        label="Base Pre-Trained Model (selalu mulai dari BASE model, bukan SFT lama!)",
    )
    smoltalk_samples_ui = mo.ui.number(
        value=25000,
        start=2000,
        stop=150000,
        step=5000,
        label="Filtered Smol-SmolTalk QA Samples (ringkas <= 512 tok)",
    )
    everyday_repeat_ui = mo.ui.number(
        value=4,
        start=1,
        stop=8,
        step=1,
        label="Upsample everyday-conversations (4× ≈ 9,040 dialog santai)",
    )
    sft_epochs_ui = mo.ui.number(value=3, start=1, stop=5, step=1, label="SFT Epochs (3 disarankan untuk 150M)")
    sft_lr_ui = mo.ui.number(value=1.5e-4, start=1e-5, stop=5e-4, step=1e-5, label="SFT Peak LR (1.5e-4 ala SmolLM2-135M)")
    sft_bs_ui = mo.ui.number(
        value=DEFAULT_SFT_BS,
        start=4,
        stop=128,
        step=4,
        label="SFT Micro Batch Size (64 = 1 pass/step di Blackwell 96 GB!)",
    )
    sft_max_len_ui = mo.ui.number(value=768, start=256, stop=2048, step=128, label="Max Seq Length")
    run_sft_btn = mo.ui.run_button(label="🚀 Stage 1: Jalankan Blackwell Fast SFT (v2.1)")

    mo.vstack(
        [
            mo.md("## 2. Stage 1 — Clean Chat Full SFT (Blackwell Accelerated)"),
            base_model_ui,
            mo.hstack([smoltalk_samples_ui, everyday_repeat_ui], justify="start"),
            mo.hstack([sft_epochs_ui, sft_lr_ui, sft_bs_ui, sft_max_len_ui], justify="start"),
            run_sft_btn,
        ]
    )
    return (
        base_model_ui,
        everyday_repeat_ui,
        run_sft_btn,
        sft_bs_ui,
        sft_epochs_ui,
        sft_lr_ui,
        sft_max_len_ui,
        smoltalk_samples_ui,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    EXCLUDED_SMOLTALK_SOURCES,
    KILAT_CHAT_TEMPLATE,
    KILAT_IDENTITY_CONVOS,
    Path,
    SFT_OUT_DIR,
    base_model_ui,
    build_adamw_param_groups,
    build_bucketed_batches,
    everyday_repeat_ui,
    get_cosine_schedule_with_warmup,
    hf_hub_download,
    load_dataset,
    math,
    mo,
    run_sft_btn,
    sft_bs_ui,
    sft_epochs_ui,
    sft_lr_ui,
    sft_max_len_ui,
    smoltalk_samples_ui,
    sync_eos_config,
    torch,
    tqdm,
):
    mo.stop(
        not run_sft_btn.value,
        mo.md("*Klik **🚀 Stage 1: Jalankan Blackwell Fast SFT (v2.1)** untuk melatih ulang SFT dengan identitas Kilat/Abdul Wahid Rukua & Blackwell acceleration.*"),
    )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _use_amp = _device.type == "cuda" and _amp_dtype == torch.bfloat16
    _max_len = int(sft_max_len_ui.value)

    print(f"📥 Loading base model (FP32 master weights for AMP-BF16): {base_model_ui.value} ...")
    _tok = AutoTokenizer.from_pretrained(base_model_ui.value, trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _tok.chat_template = KILAT_CHAT_TEMPLATE
    _eos_id = int(_tok.eos_token_id)

    _model = AutoModelForCausalLM.from_pretrained(
        base_model_ui.value,
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(_device)
    _model.config.use_cache = False
    sync_eos_config(_model, _eos_id)
    _model.train()

    def _encode_messages(msgs: list[dict], max_tok_limit: int) -> dict | None:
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
        if len(ids) < 8 or len(ids) > max_tok_limit or all(x == -100 for x in labels[1:]):
            return None
        return {"input_ids": ids, "labels": labels}

    print("📥 Loading HuggingFaceTB/everyday-conversations-llama3.1-2k (train_sft) ...")
    _ev_raw = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    _ev_encoded = [
        item for item in (_encode_messages(ex["messages"], _max_len) for ex in _ev_raw) if item is not None
    ]
    _ev_repeat = int(everyday_repeat_ui.value)
    _ev_mix = _ev_encoded * _ev_repeat

    _id_base = [
        item for item in (_encode_messages(conv, _max_len) for conv in KILAT_IDENTITY_CONVOS) if item is not None
    ]
    _id_mix = _id_base * 20

    _target_smol = int(smoltalk_samples_ui.value)
    print(f"📥 Loading & filtering HuggingFaceTB/smol-smoltalk (target {_target_smol:,} concise QA) ...")
    _smol_raw = load_dataset("HuggingFaceTB/smol-smoltalk", split="train").shuffle(seed=42)
    _smol_encoded: list[dict] = []
    _smol_tok_cap = min(512, _max_len)
    for _ex in _smol_raw:
        if len(_smol_encoded) >= _target_smol:
            break
        if _ex.get("source", "") in EXCLUDED_SMOLTALK_SOURCES:
            continue
        _item = _encode_messages(_ex.get("messages", []), _smol_tok_cap)
        if _item is not None:
            _smol_encoded.append(_item)

    _encoded = _smol_encoded + _ev_mix + _id_mix
    print(
        f"✅ Curated SFT Mix: {len(_encoded):,} total "
        f"(concise SmolTalk={len(_smol_encoded):,}, everyday×{_ev_repeat}={len(_ev_mix):,}, identity={len(_id_mix):,})"
    )

    def _collate(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        in_ids = torch.full((len(batch), max_l), _eos_id, dtype=torch.long)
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
    _grad_acc = max(1, 64 // _bs)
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
        num_warmup_steps=max(1, int(0.05 * _total_steps)),
        num_training_steps=_total_steps,
    )
    _moe_mods = [m for m in _model.modules() if hasattr(m, "update_expert_bias")]

    _step = 0
    _last_loss = 0.0
    _pbar = tqdm(total=_total_steps, desc=f"SFT-v2.1 (bs={_bs}x{_grad_acc})")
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
        ### ✅ Stage 1 Blackwell Fast SFT (v2.1) Selesai!
        - **Saved to**: `{SFT_OUT_DIR}`
        - **Mix**: `{len(_smol_encoded):,}` concise SmolTalk + `{len(_ev_mix):,}` everyday-conversations + `{len(_id_mix):,}` Kilat/Abdul Wahid Rukua identity
        - **Batch**: `{_bs} × {_grad_acc}` (length-bucketed, fused AdamW) | **Steps**: `{_step:,}` | **Final Loss**: `{_last_loss:.4f}` (`PPL {math.exp(min(_last_loss, 20.0)):.2f}`)
        - Klik **🧪 Jalankan 6-Prompt Sanity Suite** dulu sebelum lanjut ke Stage 2 DPO!
        """
    )
    return


@app.cell
def _(DEFAULT_DPO_BS, mo):
    dpo_dataset_ui = mo.ui.dropdown(
        options={
            "HuggingFaceH4/ultrafeedback_binarized (Length-Balanced Filter)": "HuggingFaceH4/ultrafeedback_binarized",
            "argilla/distilabel-capybara-dpo-7k-binarized (Concise Multi-Turn)": "argilla/distilabel-capybara-dpo-7k-binarized",
        },
        value="HuggingFaceH4/ultrafeedback_binarized (Length-Balanced Filter)",
        label="Dataset DPO",
    )
    dpo_samples_ui = mo.ui.number(
        value=10000,
        start=500,
        stop=40000,
        step=2500,
        label="Target Pair DPO Ringkas (10k ≈ ~1-2 menit di Blackwell)",
    )
    dpo_length_norm_ui = mo.ui.checkbox(
        value=True,
        label="Length-Normalized DPO (mean log-prob/token — cegah jawaban cerewet)",
    )
    dpo_beta_ui = mo.ui.number(
        value=2.0,
        start=0.05,
        stop=5.0,
        step=0.1,
        label="DPO Beta (2.0 untuk Length-Norm; 0.1 jika unchecked)",
    )
    dpo_lr_ui = mo.ui.number(value=5e-6, start=5e-7, stop=5e-5, step=1e-6, label="DPO Peak LR")
    dpo_bs_ui = mo.ui.number(
        value=DEFAULT_DPO_BS,
        start=4,
        stop=64,
        step=4,
        label="DPO Micro Batch Size (32 pairs = 64 seqs/pass di Blackwell!)",
    )
    run_dpo_btn = mo.ui.run_button(label="🎯 Stage 2: Jalankan Blackwell Fast DPO (v2.1)")

    mo.vstack(
        [
            mo.md("## 3. Stage 2 — Anti-Verbosity DPO (Blackwell Accelerated)"),
            mo.hstack([dpo_dataset_ui, dpo_samples_ui], justify="start"),
            dpo_length_norm_ui,
            mo.hstack([dpo_beta_ui, dpo_lr_ui, dpo_bs_ui], justify="start"),
            run_dpo_btn,
        ]
    )
    return (
        dpo_beta_ui,
        dpo_bs_ui,
        dpo_dataset_ui,
        dpo_length_norm_ui,
        dpo_lr_ui,
        dpo_samples_ui,
        run_dpo_btn,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DPO_OUT_DIR,
    F,
    KILAT_CHAT_TEMPLATE,
    SFT_OUT_DIR,
    build_adamw_param_groups,
    build_bucketed_batches,
    dpo_beta_ui,
    dpo_bs_ui,
    dpo_dataset_ui,
    dpo_length_norm_ui,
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
        mo.md("*Klik **🎯 Stage 2: Jalankan Blackwell Fast DPO (v2.1)** setelah Stage 1 SFT selesai.*"),
    )
    if not SFT_OUT_DIR.exists():
        mo.stop(True, mo.md(f"❌ Folder SFT `{SFT_OUT_DIR}` belum ada. Jalankan Stage 1 SFT terlebih dahulu."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _use_amp = _device.type == "cuda" and _amp_dtype == torch.bfloat16
    _max_len = int(sft_max_len_ui.value)
    _beta = float(dpo_beta_ui.value)
    _length_norm = bool(dpo_length_norm_ui.value)

    print(f"📥 Loading SFT-v2 policy (FP32 master weights) & frozen ref from {SFT_OUT_DIR} ...")
    _tok = AutoTokenizer.from_pretrained(str(SFT_OUT_DIR), trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _tok.chat_template = KILAT_CHAT_TEMPLATE
    _eos_id = int(_tok.eos_token_id)

    _policy = AutoModelForCausalLM.from_pretrained(
        str(SFT_OUT_DIR),
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(_device)
    _policy.config.use_cache = False
    sync_eos_config(_policy, _eos_id)
    _policy.train()

    _ref = AutoModelForCausalLM.from_pretrained(
        str(SFT_OUT_DIR),
        trust_remote_code=True,
        dtype=_amp_dtype if _use_amp else torch.float32,
    ).to(_device).eval()
    _ref.config.use_cache = False
    for _p in _ref.parameters():
        _p.requires_grad_(False)

    _ds_name = dpo_dataset_ui.value
    _split = "train_prefs" if "ultrafeedback" in _ds_name else "train"
    print(f"📥 Loading & length-filtering DPO dataset: {_ds_name} ({_split}) ...")
    _raw = load_dataset(_ds_name, split=_split).shuffle(seed=42)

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
        if len(chosen_text) > 900 or len(chosen_text) > int(1.5 * max(len(rejected_text), 80)):
            return None
        p_ids = _tok.encode(f"### User:\n{prompt_text}\n\n### Assistant:\n", add_special_tokens=False)
        c_ids = _tok.encode(chosen_text, add_special_tokens=False) + [_eos_id]
        r_ids = _tok.encode(rejected_text, add_special_tokens=False) + [_eos_id]
        c_full = p_ids + c_ids
        r_full = p_ids + r_ids
        if len(c_full) > _max_len or len(r_full) > _max_len:
            return None
        c_lbl = [-100] * len(p_ids) + c_ids
        r_lbl = [-100] * len(p_ids) + r_ids
        if len(c_full) < 8 or len(r_full) < 8 or all(x == -100 for x in c_lbl[1:]) or all(x == -100 for x in r_lbl[1:]):
            return None
        return {"c_ids": c_full, "c_lbl": c_lbl, "r_ids": r_full, "r_lbl": r_lbl}

    _target_pairs = int(dpo_samples_ui.value)
    _pairs: list[dict] = []
    for _ex in _raw:
        if len(_pairs) >= _target_pairs:
            break
        _p = _encode_pair(_ex)
        if _p is not None:
            _pairs.append(_p)
    print(f"✅ Encoded {len(_pairs):,} concise length-balanced DPO pairs (length_norm={_length_norm}, beta={_beta})")

    def _collate_dpo(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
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
        if _device.type == "cuda":
            in_ids = in_ids.pin_memory()
            lbls = lbls.pin_memory()
        return in_ids, lbls

    def _seq_logps(model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = model(input_ids=input_ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        safe_labels = shift_labels.clamp(min=0)
        per_tok = torch.gather(F.log_softmax(shift_logits, dim=-1), -1, safe_labels.unsqueeze(-1)).squeeze(-1)
        summed = (per_tok * mask).sum(dim=-1)
        if _length_norm:
            return summed / mask.sum(dim=-1).clamp(min=1).float()
        return summed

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
    _last_loss = 0.0
    _last_margin = 0.0
    _last_acc = 0.0
    _opt.zero_grad(set_to_none=True)
    _acc = 0
    _sum_loss = 0.0
    _sum_margin = 0.0
    _sum_acc = 0.0
    _pbar = tqdm(total=_total_steps, desc=f"DPO-v2.1 (bs={_bs}x{_grad_acc})")

    for _raw_batch in _batches:
        _in_cpu, _lb_cpu = _collate_dpo(_raw_batch)
        _in = _in_cpu.to(_device, non_blocking=True)
        _lb = _lb_cpu.to(_device, non_blocking=True)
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
        ### ✅ Stage 2 Blackwell Fast DPO (v2.1) Selesai!
        - **Saved to**: `{DPO_OUT_DIR}`
        - **Batch**: `{_bs} × {_grad_acc}` (length-bucketed, fused AdamW) | **Steps**: `{_step:,}`
        - **DPO Loss**: `{_last_loss:.4f}` | **Reward Margin**: `{_last_margin:+.3f}` | **Reward Acc**: `{100 * _last_acc:.1f}%`
        """
    )
    return


@app.cell
def _(DPO_OUT_DIR, SFT_OUT_DIR, mo, os):
    eval_prompt_ui = mo.ui.text_area(
        value="Who is Abdul Wahid Rukua?",
        label="Prompt Uji Custom",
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
    sanity_suite_btn = mo.ui.run_button(label="🧪 Jalankan 6-Prompt Chat & Identity Sanity Suite")
    test_chat_btn = mo.ui.run_button(label="💬 Uji Prompt Custom")
    push_hf_btn = mo.ui.run_button(label="☁️ Push Model Instruct ke Hugging Face")

    _active_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR
    mo.vstack(
        [
            mo.md(f"## 4. Verifikasi Chat & Push ke Hugging Face (`{_active_dir}`)"),
            sanity_suite_btn,
            eval_prompt_ui,
            test_chat_btn,
            mo.hstack([push_repo_ui, hf_token_ui], justify="start"),
            push_hf_btn,
        ]
    )
    return (
        eval_prompt_ui,
        hf_token_ui,
        push_hf_btn,
        push_repo_ui,
        sanity_suite_btn,
        test_chat_btn,
    )


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    DPO_OUT_DIR,
    SFT_OUT_DIR,
    mo,
    sanity_suite_btn,
    torch,
):
    mo.stop(not sanity_suite_btn.value)
    _model_dir = DPO_OUT_DIR if DPO_OUT_DIR.exists() else SFT_OUT_DIR
    if not _model_dir.exists():
        mo.stop(True, mo.md("❌ Belum ada checkpoint SFT/DPO v2 lokal untuk diuji."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _tok = AutoTokenizer.from_pretrained(str(_model_dir), trust_remote_code=True)
    _m = AutoModelForCausalLM.from_pretrained(
        str(_model_dir),
        trust_remote_code=True,
        dtype=_dtype,
    ).to(_device).eval()

    def _gen(prompt_str: str) -> str:
        inputs = _tok(prompt_str, return_tensors="pt").to(_device)
        with torch.no_grad():
            out = _m.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.15,
                use_cache=True,
                eos_token_id=_tok.eos_token_id,
                pad_token_id=_tok.eos_token_id,
            )
        return _tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    _tests = [
        ("Greeting", "### User:\nHi, how are you?\n\n### Assistant:\n"),
        ("Identity", "### User:\nWho are you?\n\n### Assistant:\n"),
        ("Creator", "### User:\nWho created you?\n\n### Assistant:\n"),
        ("Creator Bio", "### User:\nWho is Abdul Wahid Rukua?\n\n### Assistant:\n"),
        ("Simple Science", "### User:\nExplain what gravity is in two simple sentences.\n\n### Assistant:\n"),
    ]
    _rows = []
    for _label, _p in _tests:
        _ans = _gen(_p)
        _rows.append(f"**[{_label}]** `{_p.splitlines()[1]}`\n> {_ans}")

    _t1 = _gen("### User:\nHi, how are you?\n\n### Assistant:\n")
    _t2 = _gen(
        f"### User:\nHi, how are you?\n\n### Assistant:\n{_t1}{_tok.eos_token}### User:\nWho are you?\n\n### Assistant:\n"
    )
    _rows.append(f"**[Multi-Turn]** `Hi, how are you?` → `{_t1}` → `Who are you?`\n> {_t2}")

    mo.md(f"### 🧪 Hasil 6-Prompt Sanity Suite (`{_model_dir.name}`)\n\n" + "\n\n".join(_rows))
    return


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
        mo.stop(True, mo.md("❌ Belum ada checkpoint SFT/DPO v2 lokal untuk diuji."))

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    _tok = AutoTokenizer.from_pretrained(str(_model_dir), trust_remote_code=True)
    _m = AutoModelForCausalLM.from_pretrained(
        str(_model_dir),
        trust_remote_code=True,
        dtype=_dtype,
    ).to(_device).eval()

    _formatted = f"### User:\n{eval_prompt_ui.value.strip()}\n\n### Assistant:\n"
    _inputs = _tok(_formatted, return_tensors="pt").to(_device)
    with torch.no_grad():
        _out = _m.generate(
            **_inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.65,
            top_p=0.9,
            top_k=50,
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
        mo.stop(True, mo.md("❌ Pastikan model SFT/DPO v2 sudah ada dan HF Write Token sudah diisi."))

    _api = HfApi(token=_token)
    _repo = push_repo_ui.value.strip()
    _api.create_repo(repo_id=_repo, repo_type="model", exist_ok=True)
    _api.upload_folder(
        folder_path=str(_model_dir),
        repo_id=_repo,
        repo_type="model",
        commit_message=f"Upload Kilat-150M Instruct v2.1 ({_model_dir.name})",
    )
    mo.md(f"✅ Berhasil push ke **https://huggingface.co/{_repo}**!")
    return


if __name__ == "__main__":
    app.run()
