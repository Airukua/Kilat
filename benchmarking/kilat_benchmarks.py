"""Deep validation benchmarks: 4-cell loss ablation, multi-task capability (vs Llama), KV-cache scaling, Time-to-Quality."""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from transformers import LlamaConfig, LlamaForCausalLM, MixtralConfig, MixtralForCausalLM

from kilat.benchmarking.tasks import induction_heads, mqar, selective_copying
from kilat.configs.model_config import KilatConfig
from kilat.models.kernels.chunked_ce import chunked_linear_cross_entropy
from kilat.models.transformer import KilatTransformer


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_4cell_models(vocab_size: int = 50257) -> Dict[str, Tuple[str, Callable[[], Any]]]:
    """Return constructors for matched Dense & MoE Kilat vs HF models."""
    return {
        "Kilat Dense": (
            "kilat",
            lambda: KilatTransformer(
                KilatConfig(
                    vocab_size=vocab_size,
                    n_embd=768,
                    n_layer=12,
                    n_head=12,
                    max_position_embeddings=2048,
                    recall_ratio=0.5,
                    recall_pattern="macro_synergy",
                    latent_dim=192,
                    use_rope=True,
                    rope_head_dim=32,
                    ffn_mode="dense",
                    ff_mult=8.0 / 3.0,
                    tie_word_embeddings=True,
                    use_cache=False,
                )
            ),
        ),
        "HF Llama": (
            "hf",
            lambda: LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=vocab_size,
                    hidden_size=768,
                    intermediate_size=2048,
                    num_hidden_layers=12,
                    num_attention_heads=12,
                    num_key_value_heads=4,
                    max_position_embeddings=2048,
                    tie_word_embeddings=True,
                    use_cache=False,
                )
            ),
        ),
        "Kilat MoE": (
            "kilat",
            lambda: KilatTransformer(
                KilatConfig(
                    vocab_size=vocab_size,
                    n_embd=384,
                    n_layer=12,
                    n_head=6,
                    max_position_embeddings=2048,
                    recall_ratio=0.5,
                    recall_pattern="macro_synergy",
                    latent_dim=96,
                    use_rope=True,
                    rope_head_dim=32,
                    ffn_mode="moe",
                    ff_mult=8.0 / 3.0,
                    num_experts=8,
                    active_experts=2,
                    num_shared_experts=1,
                    tie_word_embeddings=True,
                    use_cache=False,
                )
            ),
        ),
        "HF Mixtral": (
            "hf",
            lambda: MixtralForCausalLM(
                MixtralConfig(
                    vocab_size=vocab_size,
                    hidden_size=384,
                    intermediate_size=1024,
                    num_hidden_layers=12,
                    num_attention_heads=6,
                    num_key_value_heads=2,
                    num_local_experts=8,
                    num_experts_per_tok=2,
                    max_position_embeddings=2048,
                    tie_word_embeddings=True,
                    use_cache=False,
                )
            ),
        ),
    }


def _step_loss(family: str, model: Any, ids: torch.Tensor, ce_mode: str) -> torch.Tensor:
    if family == "kilat":
        out = model(input_ids=ids, labels=ids, use_cache=False, return_logits=(ce_mode == "standard"))
        return out.loss if hasattr(out, "loss") else out[0]
    if ce_mode == "standard":
        return model(input_ids=ids, labels=ids, use_cache=False).loss
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    loss, *_ = chunked_linear_cross_entropy(hidden, model.lm_head.weight, ids)
    return loss


def _run_one_step(
    family: str,
    model: Any,
    ids: torch.Tensor,
    ce_mode: str,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device_type: str,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
) -> None:
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type, dtype=amp_dtype, enabled=amp_enabled):
        loss = _step_loss(family, model, ids, ce_mode)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


def run_4cell_benchmark(
    batch_size: int = 1,
    seq_len: int = 2048,
    dtype_str: str = "bf16",
    warmup_steps: int = 2,
    measure_steps: int = 4,
    use_compile: bool = False,
) -> List[Dict[str, Any]]:
    """Run 4-cell (Architecture x Standard/Chunked CE) step throughput & peak VRAM benchmark."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    amp_enabled = device.type == "cuda"
    results: List[Dict[str, Any]] = []

    for name, (family, builder) in _build_4cell_models().items():
        for ce_mode in ("standard", "chunked"):
            torch.manual_seed(83)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(83)
                torch.cuda.empty_cache()

            model = builder().to(device)
            if use_compile and device.type == "cuda":
                model = torch.compile(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
            scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

            gen = torch.Generator(device="cpu").manual_seed(271 + batch_size * 10000 + seq_len)
            ids = torch.randint(0, 50257, (batch_size, seq_len), generator=gen).to(device)

            for _ in range(warmup_steps):
                _run_one_step(family, model, ids, ce_mode, opt, scaler, device.type, amp_dtype, amp_enabled)
            _sync_cuda()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            for _ in range(measure_steps):
                _run_one_step(family, model, ids, ce_mode, opt, scaler, device.type, amp_dtype, amp_enabled)
            _sync_cuda()
            dt = time.perf_counter() - t0

            peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            tok_s = (batch_size * seq_len * measure_steps) / max(dt, 1e-9)
            n_params = sum(p.numel() for p in model.parameters())
            results.append(
                {
                    "model": name,
                    "ce_mode": ce_mode,
                    "shape": f"{batch_size}x{seq_len}",
                    "dtype": dtype_str,
                    "params_M": round(n_params / 1e6, 2),
                    "tok_s": round(tok_s, 0),
                    "ms_step": round(1000.0 * dt / measure_steps, 2),
                    "peak_GiB": round(peak_gib, 3),
                }
            )
            del model, opt, scaler, ids
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return results


def _build_capability_model(
    variant: str,
    vocab_size: int,
    max_seq_len: int,
    n_embd: int,
    n_layer: int,
    n_head: int,
) -> Any:
    """Construct matched-size capability baselines including Standard Transformer (HF Llama)."""
    if variant == "hf_llama_mha":
        return LlamaForCausalLM(
            LlamaConfig(
                vocab_size=vocab_size,
                hidden_size=n_embd,
                intermediate_size=n_embd * 2,
                num_hidden_layers=n_layer,
                num_attention_heads=n_head,
                num_key_value_heads=n_head,
                max_position_embeddings=max_seq_len,
                tie_word_embeddings=False,
                use_cache=False,
            )
        )
    ratio, pattern = {
        "all_decay": (0.0, "uniform"),
        "all_mla": (1.0, "uniform"),
        "uniform_mixed": (0.5, "uniform"),
        "macro_synergy": (0.5, "macro_synergy"),
    }[variant]
    return KilatTransformer(
        KilatConfig(
            vocab_size=vocab_size,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            max_position_embeddings=max_seq_len,
            recall_ratio=ratio,
            recall_pattern=pattern,
            latent_dim=n_embd // 4,
            use_rope=True,
            rope_head_dim=n_embd // n_head // 2,
            ffn_mode="dense",
            ff_mult=2.0,
            init_scheme="width_scaled",
            tie_word_embeddings=False,
            use_cache=False,
        )
    )


def _kv_bytes_per_token(variant: str, n_embd: int, n_layer: int, bytes_per_elem: int = 2) -> int:
    """Analytical per-token KV-cache bytes (excludes O(1) recurrent state)."""
    if variant == "hf_llama_mha":
        return 2 * n_layer * n_embd * bytes_per_elem
    if variant == "all_decay":
        return 0
    latent_dim = n_embd // 4
    rope_dim = (n_embd // 4) // 2  # assumes n_head=4
    active_mla_layers = n_layer if variant == "all_mla" else (n_layer // 2 if variant == "macro_synergy" else n_layer)
    return active_mla_layers * (latent_dim + rope_dim) * bytes_per_elem


def run_capability_suite(
    steps: int = 2000,
    eval_every: int = 200,
    batch_size: int = 32,
    n_embd: int = 128,
    n_layer: int = 4,
    n_head: int = 4,
    lr: float = 2e-3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Train HF Llama (MHA), All-MLA, Macro-Synergy, Uniform Mixed, and All-Decay to convergence
    across 3 synthetic capability tasks: MQAR (2 difficulties), Induction Heads, and Selective Copying.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = ["hf_llama_mha", "all_mla", "macro_synergy", "uniform_mixed", "all_decay"]

    def _make_tasks() -> List[Tuple[str, int, int, Callable[[int], Tuple[torch.Tensor, torch.Tensor]], Any]]:
        mqar_easy = mqar.MQARConfig(seq_len=128, vocab_size=256, num_kv_pairs=8, batch_size=batch_size)
        mqar_hard = mqar.MQARConfig(seq_len=256, vocab_size=256, num_kv_pairs=16, batch_size=batch_size)
        ind_cfg = induction_heads.InductionHeadsConfig(seq_len=128, vocab_size=64, batch_size=batch_size)
        sel_cfg = selective_copying.SelectiveCopyingConfig(seq_len=128, vocab_size=32, num_data_tokens=8, batch_size=batch_size)

        def _gen_ind(s: int) -> Tuple[torch.Tensor, torch.Tensor]:
            g = torch.Generator().manual_seed(s)
            return induction_heads.generate_batch(ind_cfg, device=str(device), generator=g)

        def _gen_sel(s: int) -> Tuple[torch.Tensor, torch.Tensor]:
            g = torch.Generator().manual_seed(s)
            return selective_copying.generate_batch(sel_cfg, device=str(device), generator=g)

        return [
            ("MQAR (L=128, KV=8)", 256, 128, lambda s: mqar.generate_dataset(mqar_easy, batch_size * 64, s), mqar),
            ("MQAR (L=256, KV=16)", 256, 256, lambda s: mqar.generate_dataset(mqar_hard, batch_size * 64, s), mqar),
            ("Induction Heads (L=128)", 64, 128, _gen_ind, induction_heads),
            ("Selective Copying (L=128, K=8)", 32, 128, _gen_sel, selective_copying),
        ]

    rows: List[Dict[str, Any]] = []
    for task_name, vocab_sz, max_len, gen_fn, task_mod in _make_tasks():
        if task_mod is mqar:
            tr_x, tr_y = gen_fn(seed)
            va_x, va_y = gen_fn(seed + 999)
            tr_x, tr_y, va_x, va_y = tr_x.to(device), tr_y.to(device), va_x.to(device), va_y.to(device)
        else:
            va_x, va_y = gen_fn(seed + 999)

        for variant in variants:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = _build_capability_model(variant, vocab_sz, max_len, n_embd, n_layer, n_head).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

            peak_acc = 0.0
            final_acc = 0.0
            final_loss = 0.0
            steps_to_95: Optional[int] = None

            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                model.train()
                if task_mod is mqar:
                    idx = ((step - 1) * batch_size) % tr_x.shape[0]
                    bx, by = tr_x[idx : idx + batch_size], tr_y[idx : idx + batch_size]
                else:
                    bx, by = gen_fn(seed + step)

                opt.zero_grad(set_to_none=True)
                logits = model(bx, use_cache=False).logits
                loss = task_mod.compute_causal_loss(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

                if step % eval_every == 0 or step == steps:
                    model.eval()
                    with torch.no_grad():
                        v_logits = model(va_x, use_cache=False).logits
                        final_loss = float(task_mod.compute_causal_loss(v_logits, va_y).item())
                        final_acc = float(task_mod.compute_causal_accuracy(v_logits, va_y)) * 100.0
                        peak_acc = max(peak_acc, final_acc)
                        if steps_to_95 is None and final_acc >= 95.0:
                            steps_to_95 = step

            _sync_cuda()
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "task": task_name,
                    "variant": variant,
                    "final_acc_%": round(final_acc, 2),
                    "peak_acc_%": round(peak_acc, 2),
                    "steps_to_95%": steps_to_95 if steps_to_95 is not None else "-",
                    "val_loss": round(final_loss, 4),
                    "kv_B_per_tok": _kv_bytes_per_token(variant, n_embd, n_layer),
                    "time_s": round(elapsed, 2),
                }
            )
            del model, opt, sched
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return rows


def _cache_bytes(past_kv: Any) -> int:
    total = 0
    if isinstance(past_kv, (tuple, list)):
        for item in past_kv:
            total += _cache_bytes(item)
    elif torch.is_tensor(past_kv):
        total += past_kv.numel() * past_kv.element_size()
    elif hasattr(past_kv, "layers"):  # transformers >= 5.x DynamicCache
        for layer in past_kv.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if torch.is_tensor(t):
                    total += t.numel() * t.element_size()
    elif hasattr(past_kv, "key_cache"):  # transformers 4.x DynamicCache
        for k, v in zip(past_kv.key_cache, past_kv.value_cache):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total


def run_kv_cache_scaling(seq_lens: Tuple[int, ...] = (512, 1024, 2048, 4096)) -> List[Dict[str, Any]]:
    """Measure real inference KV-cache + recurrent state footprint across sequence lengths (B=1, BF16)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    models = {
        "Kilat Dense (Macro-Synergy)": lambda L: KilatTransformer(
            KilatConfig(
                vocab_size=50257,
                n_embd=768,
                n_layer=12,
                n_head=12,
                max_position_embeddings=max(seq_lens),
                recall_ratio=0.5,
                recall_pattern="macro_synergy",
                latent_dim=192,
                use_rope=True,
                rope_head_dim=32,
                ffn_mode="dense",
                ff_mult=8.0 / 3.0,
                use_cache=True,
            )
        ),
        "HF Llama (GQA-4)": lambda L: LlamaForCausalLM(
            LlamaConfig(
                vocab_size=50257,
                hidden_size=768,
                intermediate_size=2048,
                num_hidden_layers=12,
                num_attention_heads=12,
                num_key_value_heads=4,
                max_position_embeddings=max(seq_lens),
                use_cache=True,
            )
        ),
        "HF Llama (MHA-12)": lambda L: LlamaForCausalLM(
            LlamaConfig(
                vocab_size=50257,
                hidden_size=768,
                intermediate_size=2048,
                num_hidden_layers=12,
                num_attention_heads=12,
                num_key_value_heads=12,
                max_position_embeddings=max(seq_lens),
                use_cache=True,
            )
        ),
    }

    rows: List[Dict[str, Any]] = []
    for name, builder in models.items():
        model = builder(max(seq_lens)).to(device=device, dtype=dtype).eval()
        for L in seq_lens:
            ids = torch.randint(0, 50257, (1, L), device=device)
            with torch.no_grad():
                out = model(ids, use_cache=True)
            kv_mb = _cache_bytes(out.past_key_values) / (1024**2)
            rows.append({"model": name, "seq_len": L, "cache_MiB": round(kv_mb, 2)})
            del out, ids
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def run_time_to_quality(
    steps: int = 400,
    eval_every: int = 100,
    batch_size: int = 4,
    seq_len: int = 1024,
    use_real_fineweb: bool = True,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Compare validation NLL vs tokens & elapsed GPU time on paired FineWeb-Edu stream."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    data_source = "synthetic"
    total_tokens_needed = (steps + 16) * batch_size * seq_len
    token_stream: Optional[torch.Tensor] = None

    if use_real_fineweb:
        try:
            import numpy as np
            from huggingface_hub import hf_hub_download

            val_path = hf_hub_download(
                repo_id="karpathy/fineweb-edu-100B-gpt2-token-shards",
                repo_type="dataset",
                filename="edu_fineweb_val_000000.bin",
            )
            arr = np.memmap(val_path, dtype=np.uint16, mode="r", offset=1024)
            usable = min(len(arr), total_tokens_needed + 16 * batch_size * seq_len)
            token_stream = torch.from_numpy(np.array(arr[:usable], dtype=np.int64))
            data_source = "fineweb-edu-val-shard"
        except Exception:
            token_stream = None

    if token_stream is None:
        g = torch.Generator().manual_seed(seed)
        token_stream = torch.randint(0, 50257, (total_tokens_needed + 16 * batch_size * seq_len,), generator=g)

    val_offset = steps * batch_size * seq_len
    val_batches = [
        token_stream[val_offset + i * batch_size * seq_len : val_offset + (i + 1) * batch_size * seq_len]
        .view(batch_size, seq_len)
        .to(device)
        for i in range(8)
    ]

    builders = _build_4cell_models()
    curve: List[Dict[str, Any]] = []

    for name in ("Kilat Dense", "HF Llama", "Kilat MoE", "HF Mixtral"):
        family, builder = builders[name]
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = builder().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05)

        elapsed_gpu = 0.0
        for step in range(1, steps + 1):
            start = (step - 1) * batch_size * seq_len
            bx = token_stream[start : start + batch_size * seq_len].view(batch_size, seq_len).to(device)
            lr_mult = min(1.0, step / max(1, min(50, steps // 5)))
            for pg in opt.param_groups:
                pg["lr"] = 3e-4 * lr_mult

            _sync_cuda()
            t0 = time.perf_counter()
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                loss = _step_loss(family, model, bx, "chunked")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _sync_cuda()
            elapsed_gpu += time.perf_counter() - t0

            if step % eval_every == 0 or step == steps:
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for vb in val_batches:
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                            val_losses.append(float(_step_loss(family, model, vb, "chunked").item()))
                mean_val = sum(val_losses) / len(val_losses)
                curve.append(
                    {
                        "model": name,
                        "source": data_source,
                        "step": step,
                        "tokens_M": round((step * batch_size * seq_len) / 1e6, 2),
                        "gpu_s": round(elapsed_gpu, 2),
                        "val_nll": round(mean_val, 4),
                        "val_ppl": round(math.exp(min(mean_val, 20.0)), 2),
                    }
                )
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return curve
