"""Three-level Kilat VRAM optimizer & profiler (Analytical, Steady-State Empirical, Adaptive Throughput).

1. Level 1 (``estimate_vram_breakdown``): Architecture-aware static + dynamic VRAM breakdown
   accounting for all routed/shared MoE parameters, MLA latent dims, and O(1) Global Decay.
2. Level 2 (``profile_steady_state``): Measures steady-state ``peak_allocated`` and
   ``peak_reserved`` (capturing MoE allocator fragmentation) across full forward + backward +
   ``AdamW.step()`` iterations, plus optional PyTorch Memory Snapshot export.
3. Level 3 (``optimize_vram_config`` / ``auto_micro_batch``): Evaluates all valid divisors of
   ``effective_batch`` (and optional selective module recomputation ``attn`` / ``mlp``) to pick
   the highest-``tok/s`` configuration fitting within ``USABLE_FRAC`` of GPU VRAM.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

USABLE_FRAC = 0.88  # keep 12% headroom for CUDA driver, NCCL, and allocator fragmentation
ADAM_BYTES_PER_PARAM = 8  # AdamW exp_avg + exp_avg_sq (fp32)
STATIC_BYTES_PER_PARAM_AMP = 16  # fp32 weights (4) + grads (4) + AdamW m,v (8)
STATIC_BYTES_PER_PARAM_FP32 = 16
MAX_GROWTH = 4  # never try more than 4x the configured micro batch
_KEY_MICRO = "micro_batch"
_KEY_ACCUM = "grad_accum"


def micro_batch_candidates(effective_batch: int, configured: int) -> List[int]:
    """Power-of-two divisors of the effective batch from ``MAX_GROWTH * configured`` down to 1."""
    out, c = [], configured * MAX_GROWTH
    while c >= 1:
        if c <= effective_batch and effective_batch % c == 0:
            out.append(c)
        c //= 2
    return out or [1]


def all_micro_batch_divisors(effective_batch: int, configured: int, max_growth: int = MAX_GROWTH) -> List[int]:
    """All integer divisors of ``effective_batch`` up to ``max_growth * configured``, largest first."""
    limit = min(effective_batch, max(1, configured) * max_growth)
    divs = [d for d in range(limit, 0, -1) if effective_batch % d == 0]
    return divs or [1]


def choose_micro_batch(candidates: List[int], peak_bytes: Callable[[int], int], budget_bytes: float) -> int:
    """First (largest) candidate whose probed peak fits the budget; OOM counts as not fitting."""
    for c in candidates:
        try:
            if peak_bytes(c) <= budget_bytes:
                return c
        except torch.OutOfMemoryError:
            pass
    return candidates[-1]


def set_selective_recompute(model: nn.Module, mode: str) -> None:
    """Configure per-block selective activation recomputation: ``none``, ``mlp``, ``attn``, or ``full``."""
    valid = ("none", "mlp", "attn", "full")
    if mode not in valid:
        raise ValueError(f"recompute mode must be one of {valid}, got {mode!r}")
    for mod in model.modules():
        if hasattr(mod, "recompute_modules"):
            if mode == "none":
                mod.recompute_modules = set()
            elif mode == "full":
                mod.recompute_modules = {"attn", "mlp"}
            else:
                mod.recompute_modules = {mode}


def estimate_vram_breakdown(
    model: nn.Module,
    *,
    micro_batch: int,
    seq_len: int,
    precision: str = "bf16",
) -> Dict[str, float]:
    """Level 1: Analytical static + dynamic activation VRAM breakdown (in MiB)."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = getattr(model, "config", None)

    weights_bytes = total_params * 4  # FP32 master weights
    grads_bytes = trainable_params * (4 if precision == "fp32" else 2)
    opt_bytes = trainable_params * ADAM_BYTES_PER_PARAM
    static_bytes = weights_bytes + grads_bytes + opt_bytes

    act_bytes = 0
    if cfg is not None:
        n_embd = int(getattr(cfg, "n_embd", 0))
        n_layer = int(getattr(cfg, "n_layer", 0))
        latent_dim = int(getattr(cfg, "latent_dim", None) or (n_embd // 4))
        recall_ratio = float(getattr(cfg, "recall_ratio", 0.5))
        ffn_mode = str(getattr(cfg, "ffn_mode", "dense"))
        ff_mult = float(getattr(cfg, "ff_mult", 8.0 / 3.0))
        active_exp = int(getattr(cfg, "active_experts", None) or 2)
        shared_exp = int(getattr(cfg, "num_shared_experts", None) or 0)
        elem = 4 if precision == "fp32" else 2
        tokens = micro_batch * seq_len

        # Approximate per-layer saved activations (norms, MLA latent/QKVO, Decay V, FFN intermediates)
        attn_per_layer = tokens * elem * (2 * n_embd + int(recall_ratio * (2 * n_embd + latent_dim)) + int((1.0 - recall_ratio) * n_embd))
        ffn_width = int(n_embd * ff_mult) * ((active_exp + shared_exp) if ffn_mode == "moe" else 1)
        ffn_per_layer = tokens * elem * (2 * n_embd + 3 * ffn_width)
        act_bytes = n_layer * (attn_per_layer + ffn_per_layer)

    mib = float(1024**2)
    return {
        "total_params_M": round(total_params / 1e6, 2),
        "weights_mb": round(weights_bytes / mib, 1),
        "grads_mb": round(grads_bytes / mib, 1),
        "optimizer_mb": round(opt_bytes / mib, 1),
        "static_mb": round(static_bytes / mib, 1),
        "est_activations_mb": round(act_bytes / mib, 1),
        "est_total_mb": round((static_bytes + act_bytes) / mib, 1),
    }


def profile_steady_state(
    model: nn.Module,
    *,
    micro_batch: int,
    grad_accum: int = 1,
    seq_len: int,
    vocab: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    steps: int = 2,
    snapshot_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Level 2: Empirical steady-state profiler including ``AdamW.step()`` and ``peak_reserved``."""
    was_training = model.training
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    recording = False
    try:
        torch.cuda.empty_cache()
        if snapshot_path:
            torch.cuda.memory._record_memory_history(max_entries=100_000)
            recording = True

        # Warmup step allocates persistent AdamW exp_avg / exp_avg_sq states
        x0 = torch.randint(0, vocab, (micro_batch, seq_len), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            loss0 = model(input_ids=x0, labels=x0, return_logits=False).loss
        scaler.scale(loss0).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize(device)
        static_mb = torch.cuda.memory_allocated(device) / (1024**2)

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x = torch.randint(0, vocab, (micro_batch, seq_len), device=device)
                with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                    loss = model(input_ids=x, labels=x, return_logits=False).loss / grad_accum
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        if recording and snapshot_path:
            torch.cuda.memory._dump_snapshot(snapshot_path)

        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
        tok_s = (steps * micro_batch * grad_accum * seq_len) / max(dt, 1e-9)
        return {
            _KEY_MICRO: micro_batch,
            _KEY_ACCUM: grad_accum,
            "static_mb": round(static_mb, 1),
            "dyn_act_mb": round(max(0.0, peak_alloc_mb - static_mb), 1),
            "peak_alloc_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_res_mb, 1),
            "frag_mb": round(max(0.0, peak_res_mb - peak_alloc_mb), 1),
            "tok_s": round(tok_s, 0),
            "status": "OK",
        }
    finally:
        if recording:
            torch.cuda.memory._record_memory_history(enabled=None)
        model.zero_grad(set_to_none=True)
        del opt, scaler
        torch.cuda.empty_cache()
        model.train(was_training)


def probe_peak_bytes(
    model: nn.Module,
    micro: int,
    seq_len: int,
    vocab: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> int:
    """Peak reserved bytes of one training forward+backward; leaves weights untouched and grads cleared."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        x = torch.randint(0, vocab, (micro, seq_len), device=device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            loss = model(input_ids=x, labels=x, return_logits=False).loss
        loss.backward()
        torch.cuda.synchronize(device)
        return int(torch.cuda.max_memory_reserved(device))
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def optimize_vram_config(
    model: nn.Module,
    *,
    effective_batch: int,
    configured: int,
    seq_len: int,
    vocab: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    usable_frac: float = USABLE_FRAC,
) -> Tuple[int, str, List[Dict[str, Any]]]:
    """Level 3: Find highest-``tok/s`` ``(micro_batch, recompute_mode)`` fitting under ``usable_frac`` VRAM."""
    total_mb = torch.cuda.get_device_properties(device).total_memory / (1024**2)
    budget_mb = usable_frac * total_mb
    candidates = all_micro_batch_divisors(effective_batch, configured)
    trials: List[Dict[str, Any]] = []

    for recomp_mode in ("none", "mlp"):
        set_selective_recompute(model, recomp_mode)
        fitting: List[Dict[str, Any]] = []
        for mb in candidates:
            ga = effective_batch // mb
            try:
                res = profile_steady_state(
                    model,
                    micro_batch=mb,
                    grad_accum=ga,
                    seq_len=seq_len,
                    vocab=vocab,
                    device=device,
                    amp_dtype=amp_dtype,
                    steps=2,
                )
                res["recompute"] = recomp_mode
                trials.append(res)
                if res["peak_reserved_mb"] <= budget_mb:
                    fitting.append(res)
            except torch.OutOfMemoryError:
                trials.append({_KEY_MICRO: mb, _KEY_ACCUM: ga, "recompute": recomp_mode, "status": "OOM"})
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
        if fitting:
            peak_tps = max(float(r["tok_s"]) for r in fitting)
            near_best = [r for r in fitting if float(r["tok_s"]) >= 0.97 * peak_tps]
            best = max(near_best, key=lambda r: int(r[_KEY_MICRO]))
            set_selective_recompute(model, recomp_mode)
            return int(best[_KEY_MICRO]), recomp_mode, trials

    set_selective_recompute(model, "full")
    return candidates[-1], "full", trials


def auto_micro_batch(
    model: nn.Module,
    *,
    effective_batch: int,
    configured: int,
    seq_len: int,
    vocab: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> int:
    """Largest/fastest micro batch dividing ``effective_batch`` whose peak + optimizer state fits ``USABLE_FRAC``."""
    total = torch.cuda.get_device_properties(device).total_memory
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    budget = USABLE_FRAC * total - ADAM_BYTES_PER_PARAM * n_params
    was_training = model.training
    model.train()
    try:
        return choose_micro_batch(
            all_micro_batch_divisors(effective_batch, configured),
            lambda c: probe_peak_bytes(model, c, seq_len, vocab, device, amp_dtype),
            budget,
        )
    finally:
        model.train(was_training)


def apply_auto_micro_batch(cfg: Any, model: nn.Module, device: torch.device, verbose: bool = True) -> bool:
    """With ``training.auto_micro_batch`` on CUDA, rewrite the config's micro batch / grad accum; True if changed."""
    if not cfg.training.auto_micro_batch or device.type != "cuda":
        return False
    from kilat.engine.optimizer import resolve_amp_dtype

    micro, accum = int(cfg.dataloader.train_batch_size), int(cfg.training.gradient_accumulation_steps)
    new, recomp, _ = optimize_vram_config(
        model,
        effective_batch=micro * accum,
        configured=micro,
        seq_len=int(cfg.dataloader.max_seq_length),
        vocab=int(cfg.model.vocab_size),
        device=device,
        amp_dtype=resolve_amp_dtype(cfg.training.precision),
    )
    if verbose:
        print(f"Auto micro batch: {new} x {micro * accum // new} (was {micro} x {accum}), recompute={recomp}")
    if new == micro:
        return False
    cfg.apply_overrides(
        [
            f"dataloader.train_batch_size={new}",
            f"training.gradient_accumulation_steps={micro * accum // new}",
        ]
    )
    return True


def run_profile_cli(args: argparse.Namespace) -> int:
    """Run Level 1-3 VRAM breakdown, steady-state profiling, and optional throughput optimization."""
    from kilat.configs.main_config import MainConfig
    from kilat.engine.optimizer import resolve_amp_dtype
    from kilat.models.transformer import KilatTransformer

    cfg = MainConfig.from_yaml(args.config)
    if args.set:
        cfg.apply_overrides(args.set)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KilatTransformer(cfg.model).to(device)
    micro = int(cfg.dataloader.train_batch_size)
    accum = int(cfg.training.gradient_accumulation_steps)
    seq_len = int(cfg.dataloader.max_seq_length)
    precision = str(cfg.training.precision)

    level1 = estimate_vram_breakdown(model, micro_batch=micro, seq_len=seq_len, precision=precision)
    out: Dict[str, Any] = {"level1_analytical_mb": level1}

    if device.type == "cuda":
        amp_dtype = resolve_amp_dtype(precision)
        out["level2_steady_state"] = profile_steady_state(
            model,
            micro_batch=micro,
            grad_accum=accum,
            seq_len=seq_len,
            vocab=int(cfg.model.vocab_size),
            device=device,
            amp_dtype=amp_dtype,
            steps=2,
            snapshot_path=args.snapshot_out,
        )
        if args.optimize:
            best_mb, recomp, trials = optimize_vram_config(
                model,
                effective_batch=micro * accum,
                configured=micro,
                seq_len=seq_len,
                vocab=int(cfg.model.vocab_size),
                device=device,
                amp_dtype=amp_dtype,
            )
            out["level3_recommended"] = {
                _KEY_MICRO: best_mb,
                _KEY_ACCUM: (micro * accum) // best_mb,
                "recompute": recomp,
                "trials": trials,
            }

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Level 1 Analytical: {level1}")
        if "level2_steady_state" in out:
            print(f"Level 2 Steady-State: {out['level2_steady_state']}")
        if "level3_recommended" in out:
            rec = out["level3_recommended"]
            print(f"Level 3 Recommended: {rec[_KEY_MICRO]}x{rec[_KEY_ACCUM]} (recompute={rec['recompute']})")
    return 0
