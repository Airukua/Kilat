# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10.0",
#     "kilat @ git+https://github.com/Airukua/Kilat.git",
#     "accelerate>=0.30.0",
#     "matplotlib>=3.8.0",
#     "pandas>=2.0.0",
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
        # ⚡ Kilat v2.0 vs Hugging Face: Training Benchmark (Marimo / molab)

        Benchmark **fair & apples-to-apples** antara **Kilat v2.0** melawan arsitektur dan metode training populer di **Hugging Face `transformers`** pada GPU, precision, batch size, dan sequence length yang identik:

        - **Suite 1 — Arsitektur (~150M, `N=2048`)**: HF LLaMA-3, Qwen2, Mistral, GPT-2, Mixtral MoE vs **Kilat v2.0 Dense & DeepSeekMoE**.
        - **Suite 2 — Metode Training**: `HF Trainer` (`adamw_torch`, `adamw_torch_fused`, `+grad_ckpt`, Mixtral MoE) vs **`KilatTrainer`** (`v2.0 default` & `+torch.compile`).
        - **Suite 3 — Long-Context Scaling (`N = 512, 1024, 2048, 4096`)**: Throughput (`tok/s`) & Peak VRAM (`GB`) dengan penanganan OOM otomatis.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import gc
    import json
    import time
    from pathlib import Path
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        mo.stop(True, mo.md("❌ **GPU CUDA tidak terdeteksi.** Pilih runtime GPU (T4 / L4 / A100 / Blackwell A6000 / H100) di molab."))

    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_PROPS = torch.cuda.get_device_properties(0)
    VRAM_GB = GPU_PROPS.total_memory / 1e9
    USE_BF16 = torch.cuda.is_bf16_supported()
    AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
    PRECISION_STR = "bf16" if USE_BF16 else "fp16"
    VOCAB_SIZE = 50257

    if GPU_PROPS.major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    DEFAULT_BATCH = 16 if VRAM_GB >= 70 else (8 if VRAM_GB >= 20 else 2)

    try:
        import triton

        _triton_ver = triton.__version__
    except ImportError:
        _triton_ver = "not installed"

    mo.md(
        f"""
        ## 1. Hardware Active
        - **GPU**: `{GPU_NAME}` (SM `{GPU_PROPS.major}.{GPU_PROPS.minor}`, `{VRAM_GB:.1f} GB` VRAM)
        - **PyTorch**: `{torch.__version__}` | **Triton**: `{_triton_ver}` | **Precision**: `{PRECISION_STR.upper()}`
        """
    )
    return (
        AMP_DTYPE,
        DEFAULT_BATCH,
        GPU_NAME,
        GPU_PROPS,
        PRECISION_STR,
        Path,
        USE_BF16,
        VOCAB_SIZE,
        VRAM_GB,
        gc,
        json,
        pd,
        time,
        torch,
    )


@app.cell
def _(
    AMP_DTYPE,
    USE_BF16,
    VOCAB_SIZE,
    gc,
    time,
    torch,
):
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        MistralConfig,
        MistralForCausalLM,
        MixtralConfig,
        MixtralForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
    )
    from kilat.configs.model_config import KilatConfig
    from kilat.models.transformer import KilatTransformer

    def cleanup_gpu():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def build_benchmark_models(max_seq_len: int = 4096):
        return {
            "HF LLaMA-3 (~140M Dense)": (
                lambda: LlamaForCausalLM(
                    LlamaConfig(
                        vocab_size=VOCAB_SIZE,
                        hidden_size=768,
                        intermediate_size=2048,
                        num_hidden_layers=12,
                        num_attention_heads=12,
                        num_key_value_heads=4,
                        max_position_embeddings=max_seq_len,
                        tie_word_embeddings=True,
                        use_cache=False,
                        attn_implementation="sdpa",
                    )
                ),
                False,
            ),
            "HF Qwen2 (~140M Dense)": (
                lambda: Qwen2ForCausalLM(
                    Qwen2Config(
                        vocab_size=VOCAB_SIZE,
                        hidden_size=768,
                        intermediate_size=2048,
                        num_hidden_layers=12,
                        num_attention_heads=12,
                        num_key_value_heads=4,
                        max_position_embeddings=max_seq_len,
                        tie_word_embeddings=True,
                        use_cache=False,
                        attn_implementation="sdpa",
                    )
                ),
                False,
            ),
            "HF Mistral (~140M SWA)": (
                lambda: MistralForCausalLM(
                    MistralConfig(
                        vocab_size=VOCAB_SIZE,
                        hidden_size=768,
                        intermediate_size=2048,
                        num_hidden_layers=12,
                        num_attention_heads=12,
                        num_key_value_heads=4,
                        sliding_window=1024,
                        max_position_embeddings=max_seq_len,
                        tie_word_embeddings=True,
                        use_cache=False,
                        attn_implementation="sdpa",
                    )
                ),
                False,
            ),
            "HF GPT-2 (~127M Classic)": (
                lambda: GPT2LMHeadModel(
                    GPT2Config(
                        vocab_size=VOCAB_SIZE,
                        n_embd=768,
                        n_layer=12,
                        n_head=12,
                        n_positions=max_seq_len,
                        tie_word_embeddings=True,
                        use_cache=False,
                        attn_implementation="sdpa",
                    )
                ),
                False,
            ),
            "HF Mixtral (~140M MoE 2/8)": (
                lambda: MixtralForCausalLM(
                    MixtralConfig(
                        vocab_size=VOCAB_SIZE,
                        hidden_size=384,
                        intermediate_size=1024,
                        num_hidden_layers=12,
                        num_attention_heads=6,
                        num_key_value_heads=2,
                        num_local_experts=8,
                        num_experts_per_tok=2,
                        max_position_embeddings=max_seq_len,
                        tie_word_embeddings=True,
                        use_cache=False,
                        attn_implementation="sdpa",
                    )
                ),
                False,
            ),
            "Kilat v2.0 Dense (~140M)": (
                lambda: KilatTransformer(
                    KilatConfig(
                        vocab_size=VOCAB_SIZE,
                        n_embd=768,
                        n_layer=12,
                        n_head=12,
                        latent_dim=192,
                        max_position_embeddings=max_seq_len,
                        recall_ratio=0.5,
                        recall_pattern="macro_synergy",
                        use_rope=True,
                        rope_head_dim=32,
                        ffn_mode="dense",
                        ff_mult=8 / 3,
                        tie_word_embeddings=True,
                        use_cache=False,
                    )
                ),
                True,
            ),
            "Kilat v2.0 MoE (151M, 2/8+1)": (
                lambda: KilatTransformer(
                    KilatConfig(
                        vocab_size=VOCAB_SIZE,
                        n_embd=384,
                        n_layer=12,
                        n_head=6,
                        latent_dim=96,
                        max_position_embeddings=max_seq_len,
                        recall_ratio=0.5,
                        recall_pattern="macro_synergy",
                        use_rope=True,
                        rope_head_dim=32,
                        ffn_mode="moe",
                        ff_mult=8 / 3,
                        num_experts=8,
                        active_experts=2,
                        num_shared_experts=1,
                        router_balance_mode="bias_free",
                        bias_update_speed=0.001,
                        tie_word_embeddings=True,
                        use_cache=False,
                    )
                ),
                True,
            ),
        }

    def _estimate_gpu_peak_tflops(gpu_name: str, use_bf16: bool) -> float | None:
        _n = gpu_name.upper()
        if "RTX PRO 6000" in _n or "5090" in _n:
            return 503.8  # GB202 dense BF16/FP16 Tensor Core (FP32 accumulate)
        if "B200" in _n:
            return 2250.0
        if "H100" in _n or "H200" in _n:
            return 989.0
        if "A100" in _n:
            return 312.0
        if "L40" in _n:
            return 181.0
        if "L4" in _n:
            return 121.0
        if "T4" in _n:
            return 65.0
        return None

    def _active_params_count(model) -> int:
        total = sum(p.numel() for p in model.parameters())
        inactive = 0
        for mod in model.modules():
            if hasattr(mod, "routed_experts") and hasattr(mod, "total_routed_experts"):
                per_exp = sum(p.numel() for p in mod.routed_experts.parameters()) // max(1, mod.total_routed_experts)
                inactive += (mod.total_routed_experts - mod.effective_active_experts) * per_exp
            elif hasattr(mod, "experts") and hasattr(mod, "top_k") and hasattr(mod, "num_experts"):
                per_exp = sum(p.numel() for p in mod.experts.parameters()) // max(1, mod.num_experts)
                inactive += (mod.num_experts - mod.top_k) * per_exp
        return total - inactive

    def benchmark_model_step(
        name: str,
        factory,
        is_kilat: bool,
        batch_size: int,
        seq_len: int,
        warmup_steps: int = 5,
        measure_steps: int = 15,
        chunked_ce: bool = True,
    ):
        cleanup_gpu()
        model = opt = scaler = input_ids = labels = None
        try:
            model = factory().cuda()
            n_params = sum(p.numel() for p in model.parameters())
            n_active = _active_params_count(model)
            model.train()

            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05, fused=True)
            scaler = torch.amp.GradScaler("cuda", enabled=(not USE_BF16))
            input_ids = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len), device="cuda", dtype=torch.long)
            labels = input_ids.clone()

            def _one_step():
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                    if is_kilat and chunked_ce:
                        out = model(input_ids=input_ids, labels=labels, return_logits=False)
                    else:
                        out = model(input_ids=input_ids, labels=labels)
                    loss = out.loss
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()

            for _ in range(warmup_steps):
                _one_step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            for _ in range(measure_steps):
                _one_step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            tok_s = (batch_size * seq_len * measure_steps) / elapsed
            achieved_tflops = (6.0 * n_active * tok_s) / 1e12
            peak_tf = _estimate_gpu_peak_tflops(torch.cuda.get_device_name(0), USE_BF16)
            mfu_pct = round(100.0 * achieved_tflops / peak_tf, 2) if peak_tf else None
            result = {
                "model": name,
                "params_M": round(n_params / 1e6, 2),
                "active_M": round(n_active / 1e6, 2),
                "seq_len": seq_len,
                "batch_size": batch_size,
                "ms_per_step": round((elapsed / measure_steps) * 1000.0, 2),
                "tok_per_sec": round(tok_s, 1),
                "tflops_6N": round(achieved_tflops, 2),
                "mfu_pct": mfu_pct,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "status": "OK",
            }
        except torch.cuda.OutOfMemoryError:
            result = {
                "model": name,
                "params_M": None,
                "active_M": None,
                "seq_len": seq_len,
                "batch_size": batch_size,
                "ms_per_step": None,
                "tok_per_sec": 0.0,
                "tflops_6N": None,
                "mfu_pct": None,
                "peak_vram_gb": None,
                "status": "OOM",
            }
        finally:
            model = opt = scaler = input_ids = labels = None
            cleanup_gpu()
        return result

    models_registry = build_benchmark_models(max_seq_len=4096)
    return benchmark_model_step, cleanup_gpu, models_registry


@app.cell
def _(DEFAULT_BATCH, mo):
    batch_size_ui = mo.ui.number(value=DEFAULT_BATCH, start=1, stop=64, step=1, label="Batch Size (N=2048)")
    warmup_ui = mo.ui.number(value=5, start=1, stop=20, step=1, label="Warmup Steps")
    measure_ui = mo.ui.number(value=15, start=3, stop=50, step=1, label="Measured Steps")

    run_suite1_btn = mo.ui.run_button(label="🚀 Run Suite 1: Architectures (N=2048)")
    run_suite2_btn = mo.ui.run_button(label="⚡ Run Suite 2: HF Trainer vs KilatTrainer")
    run_suite3_btn = mo.ui.run_button(label="📈 Run Suite 3: Context Scaling (512..4096)")

    mo.vstack(
        [
            mo.md("## 2. Benchmark Controls"),
            mo.hstack([batch_size_ui, warmup_ui, measure_ui], justify="start"),
            mo.hstack([run_suite1_btn, run_suite2_btn, run_suite3_btn], justify="start"),
        ]
    )
    return (
        batch_size_ui,
        measure_ui,
        run_suite1_btn,
        run_suite2_btn,
        run_suite3_btn,
        warmup_ui,
    )


@app.cell
def _(
    GPU_NAME,
    PRECISION_STR,
    Path,
    batch_size_ui,
    benchmark_model_step,
    measure_ui,
    mo,
    models_registry,
    pd,
    run_suite1_btn,
    warmup_ui,
):
    mo.stop(
        not run_suite1_btn.value,
        mo.md("*Klik **Run Suite 1: Architectures (N=2048)** untuk memulai benchmark arsitektur.*"),
    )

    import matplotlib.pyplot as _plt

    _rows = []
    _bs = int(batch_size_ui.value)
    with mo.status.progress_bar(total=len(models_registry), title="Suite 1: Architectures") as _bar:
        for _name, (_factory, _is_kilat) in models_registry.items():
            _rows.append(
                benchmark_model_step(
                    name=_name,
                    factory=_factory,
                    is_kilat=_is_kilat,
                    batch_size=_bs,
                    seq_len=2048,
                    warmup_steps=int(warmup_ui.value),
                    measure_steps=int(measure_ui.value),
                )
            )
            _bar.update()

    df_suite1 = pd.DataFrame(_rows)
    _out_dir = Path("./benchmark_results")
    _out_dir.mkdir(parents=True, exist_ok=True)
    df_suite1.to_csv(_out_dir / "suite1_architectures.csv", index=False)

    _ok = df_suite1[df_suite1["status"] == "OK"]
    _colors = ["#f59e0b" if "Kilat" in _m else "#64748b" for _m in _ok["model"]]
    _fig, _axes = _plt.subplots(1, 2, figsize=(13, 4.5))
    _fig.suptitle(f"Suite 1: Architectures @ N=2048, B={_bs} ({GPU_NAME}, {PRECISION_STR.upper()})")
    _axes[0].barh(_ok["model"], _ok["tok_per_sec"], color=_colors)
    _axes[0].set_title("Throughput (tok/s, Higher is Better)")
    _axes[1].barh(_ok["model"], _ok["peak_vram_gb"], color=_colors)
    _axes[1].set_title("Peak VRAM (GB, Lower is Better)")
    _plt.tight_layout()

    mo.vstack([mo.md("### Suite 1 Results"), mo.ui.table(df_suite1), _fig])
    return (df_suite1,)


@app.cell
def _(
    AMP_DTYPE,
    GPU_NAME,
    GPU_PROPS,
    PRECISION_STR,
    Path,
    USE_BF16,
    VOCAB_SIZE,
    batch_size_ui,
    cleanup_gpu,
    mo,
    models_registry,
    pd,
    run_suite2_btn,
    time,
    torch,
):
    mo.stop(
        not run_suite2_btn.value,
        mo.md("*Klik **Run Suite 2: HF Trainer vs KilatTrainer** untuk membandingkan metode training.*"),
    )

    import tempfile
    import matplotlib.pyplot as _plt2
    from torch.utils.data import DataLoader, Dataset
    from transformers import Trainer as HFTrainer, TrainingArguments as HFTrainingArguments
    from kilat.data.collator import KilatDataCollator
    from kilat.data.dataset import SyntheticTokenDataset
    from kilat.engine.args import TrainingArguments as KilatTrainingArguments
    from kilat.engine.trainer import KilatTrainer

    _bs = int(batch_size_ui.value)
    _steps = 20
    _seq_len = 2048
    _n_samples = _bs * (_steps + 4)

    class _HFSynthDS(Dataset):
        def __init__(self, n: int, sl: int):
            _g = torch.Generator().manual_seed(42)
            self.data = torch.randint(0, VOCAB_SIZE, (n, sl), generator=_g, dtype=torch.long)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            _x = self.data[idx]
            return {"input_ids": _x, "labels": _x.clone()}

    def _bench_hf(label: str, factory, optim_name: str, grad_ckpt: bool = False):
        cleanup_gpu()
        with tempfile.TemporaryDirectory() as _tmp:
            _m = factory()
            _ds = _HFSynthDS(_n_samples, _seq_len)
            _args = HFTrainingArguments(
                output_dir=_tmp,
                max_steps=_steps,
                per_device_train_batch_size=_bs,
                learning_rate=3e-4,
                optim=optim_name,
                bf16=USE_BF16,
                fp16=not USE_BF16,
                gradient_checkpointing=grad_ckpt,
                logging_steps=1000,
                save_strategy="no",
                report_to="none",
                dataloader_pin_memory=True,
                seed=42,
            )
            _tr = HFTrainer(model=_m, args=_args, train_dataset=_ds)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _t0 = time.perf_counter()
            _tr.train()
            torch.cuda.synchronize()
            _el = time.perf_counter() - _t0
            _pk = torch.cuda.max_memory_allocated() / 1e9
            del _tr, _m, _ds
            cleanup_gpu()
        return {
            "method": label,
            "tok_per_sec": round((_bs * _seq_len * _steps) / _el, 1),
            "ms_per_step": round((_el / _steps) * 1000.0, 2),
            "peak_vram_gb": round(_pk, 2),
        }

    def _bench_kilat(label: str, factory, use_compile: bool = False):
        cleanup_gpu()
        with tempfile.TemporaryDirectory() as _tmp:
            _m = factory().cuda()
            _ds = SyntheticTokenDataset(vocab_size=VOCAB_SIZE, seq_len=_seq_len, num_samples=_n_samples, seed=42)
            _dl = DataLoader(
                _ds,
                batch_size=_bs,
                shuffle=False,
                collate_fn=KilatDataCollator(pad_token_id=0, max_length=_seq_len),
                pin_memory=True,
            )
            _args = KilatTrainingArguments(
                output_dir=_tmp,
                training_mode="steps",
                max_steps=_steps,
                per_device_train_batch_size=_bs,
                gradient_accumulation_steps=1,
                learning_rate=3e-4,
                precision=PRECISION_STR,
                use_chunked_loss="auto",
                torch_compile=use_compile,
                save_checkpoints=False,
                logging_steps=1000,
                seed=42,
            )
            _tr = KilatTrainer(model=_m, args=_args, train_dataloader=_dl)
            if use_compile:
                # Warm up TorchInductor per-block compilation once so Suite 2 measures steady-state speed
                _warm = torch.randint(0, VOCAB_SIZE, (_bs, _seq_len), device="cuda", dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                    _tr.model(input_ids=_warm, labels=_warm, return_logits=False).loss.backward()
                _tr.model.zero_grad(set_to_none=True)
                del _warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _t0 = time.perf_counter()
            _tr.train()
            torch.cuda.synchronize()
            _el = time.perf_counter() - _t0
            _pk = torch.cuda.max_memory_allocated() / 1e9
            del _tr, _m, _dl, _ds
            cleanup_gpu()
        return {
            "method": label,
            "tok_per_sec": round((_bs * _seq_len * _steps) / _el, 1),
            "ms_per_step": round((_el / _steps) * 1000.0, 2),
            "peak_vram_gb": round(_pk, 2),
        }

    _llama = models_registry["HF LLaMA-3 (~140M Dense)"][0]
    _mixtral = models_registry["HF Mixtral (~140M MoE 2/8)"][0]
    _kilat_moe = models_registry["Kilat v2.0 MoE (151M, 2/8+1)"][0]

    _jobs = [
        ("HF Trainer (LLaMA-3, adamw_torch)", lambda: _bench_hf("HF Trainer (LLaMA-3, adamw_torch)", _llama, "adamw_torch", False)),
        ("HF Trainer (LLaMA-3, adamw_fused)", lambda: _bench_hf("HF Trainer (LLaMA-3, adamw_fused)", _llama, "adamw_torch_fused", False)),
        ("HF Trainer (LLaMA-3, fused+grad_ckpt)", lambda: _bench_hf("HF Trainer (LLaMA-3, fused+grad_ckpt)", _llama, "adamw_torch_fused", True)),
        ("HF Trainer (Mixtral MoE, adamw_fused)", lambda: _bench_hf("HF Trainer (Mixtral MoE, adamw_fused)", _mixtral, "adamw_torch_fused", False)),
        ("KilatTrainer (150M MoE, v2.0 default)", lambda: _bench_kilat("KilatTrainer (150M MoE, v2.0 default)", _kilat_moe, False)),
    ]
    if GPU_PROPS.major >= 8:
        _jobs.append(("KilatTrainer (150M MoE, +torch.compile)", lambda: _bench_kilat("KilatTrainer (150M MoE, +torch.compile)", _kilat_moe, True)))

    _rows2 = []
    with mo.status.progress_bar(total=len(_jobs), title="Suite 2: Training Methods") as _bar2:
        for _, _fn in _jobs:
            _rows2.append(_fn())
            _bar2.update()

    df_suite2 = pd.DataFrame(_rows2)
    _out_dir2 = Path("./benchmark_results")
    _out_dir2.mkdir(parents=True, exist_ok=True)
    df_suite2.to_csv(_out_dir2 / "suite2_training_methods.csv", index=False)

    _colors2 = ["#f59e0b" if "Kilat" in _m else "#3b82f6" for _m in df_suite2["method"]]
    _fig2, _ax2 = _plt2.subplots(1, 2, figsize=(13, 4.5))
    _fig2.suptitle(f"Suite 2: Training Methods @ N=2048, B={_bs} ({GPU_NAME}, {PRECISION_STR.upper()})")
    _ax2[0].barh(df_suite2["method"], df_suite2["tok_per_sec"], color=_colors2)
    _ax2[0].set_title("Throughput (tok/s, Higher is Better)")
    _ax2[1].barh(df_suite2["method"], df_suite2["peak_vram_gb"], color=_colors2)
    _ax2[1].set_title("Peak VRAM (GB, Lower is Better)")
    _plt2.tight_layout()

    mo.vstack([mo.md("### Suite 2 Results"), mo.ui.table(df_suite2), _fig2])
    return (df_suite2,)


@app.cell
def _(
    GPU_NAME,
    PRECISION_STR,
    Path,
    batch_size_ui,
    benchmark_model_step,
    mo,
    models_registry,
    pd,
    run_suite3_btn,
):
    mo.stop(
        not run_suite3_btn.value,
        mo.md("*Klik **Run Suite 3: Context Scaling (512..4096)** untuk melihat kurva scaling panjang konteks.*"),
    )

    import matplotlib.pyplot as _plt3

    _targets = [
        "HF LLaMA-3 (~140M Dense)",
        "HF Mixtral (~140M MoE 2/8)",
        "Kilat v2.0 Dense (~140M)",
        "Kilat v2.0 MoE (151M, 2/8+1)",
    ]
    _seqs = [512, 1024, 2048, 4096]
    _bs3 = max(1, int(batch_size_ui.value) // 2)

    _rows3 = []
    with mo.status.progress_bar(total=len(_seqs) * len(_targets), title="Suite 3: Context Scaling") as _bar3:
        for _sl in _seqs:
            for _name in _targets:
                _fac, _is_k = models_registry[_name]
                _rows3.append(
                    benchmark_model_step(
                        name=_name,
                        factory=_fac,
                        is_kilat=_is_k,
                        batch_size=_bs3,
                        seq_len=_sl,
                        warmup_steps=3,
                        measure_steps=10,
                    )
                )
                _bar3.update()

    df_suite3 = pd.DataFrame(_rows3)
    _out_dir3 = Path("./benchmark_results")
    _out_dir3.mkdir(parents=True, exist_ok=True)
    df_suite3.to_csv(_out_dir3 / "suite3_seq_scaling.csv", index=False)

    _fig3, _ax3 = _plt3.subplots(1, 2, figsize=(13, 4.5))
    _fig3.suptitle(f"Suite 3: Context Length Scaling @ B={_bs3} ({GPU_NAME}, {PRECISION_STR.upper()})")
    for _name in _targets:
        _sub = df_suite3[(df_suite3["model"] == _name) & (df_suite3["status"] == "OK")]
        if not _sub.empty:
            _lw = 3.0 if "Kilat" in _name else 1.8
            _ax3[0].plot(_sub["seq_len"], _sub["tok_per_sec"], marker="o", linewidth=_lw, label=_name)
            _ax3[1].plot(_sub["seq_len"], _sub["peak_vram_gb"], marker="o", linewidth=_lw, label=_name)
    _ax3[0].set_title("Throughput vs Sequence Length (Higher is Better)")
    _ax3[0].set_xlabel("Sequence Length (N)")
    _ax3[0].set_ylabel("Tokens / sec")
    _ax3[0].legend(fontsize=8)
    _ax3[0].grid(True, alpha=0.3)
    _ax3[1].set_title("Peak VRAM vs Sequence Length (Lower is Better)")
    _ax3[1].set_xlabel("Sequence Length (N)")
    _ax3[1].set_ylabel("Peak VRAM (GB)")
    _ax3[1].legend(fontsize=8)
    _ax3[1].grid(True, alpha=0.3)
    _plt3.tight_layout()

    mo.vstack([mo.md("### Suite 3 Results"), mo.ui.table(df_suite3), _fig3])
    return (df_suite3,)


if __name__ == "__main__":
    app.run()
