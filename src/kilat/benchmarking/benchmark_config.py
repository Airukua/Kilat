"""Typed benchmark configuration: every experiment number lives in ``configs/benchmark/*.yaml``.

Fields have no defaults on purpose: a YAML file that omits a value fails loudly instead of
silently falling back to a number hidden in code. ``load_benchmark_config`` validates the
structural constraints before any compute is spent.
"""
from __future__ import annotations

import urllib.request
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

T = TypeVar("T")
MODEL_FAMILIES = ("kilat", "gpt2", "llama", "mixtral")
PRECISIONS = ("bf16", "fp16", "fp32")


@dataclass
class ArmShape:
    """Shape shared by every arm of one comparison (only sequence mixing differs between arms)."""

    n_embd: int
    n_layer: int
    n_head: int
    ff_mult: float
    latent_ratio: float   # MLA latent_dim = n_embd * latent_ratio
    rope_fraction: float  # decoupled RoPE dims = head_dim * rope_fraction
    init_scheme: str
    ffn_mode: str


@dataclass
class TrainRecipe:
    steps: int
    batch_size: int
    weight_decay: float
    grad_clip: float
    lr_floor_ratio: float  # cosine schedule ends at lr * lr_floor_ratio
    warmup_steps: int


@dataclass
class StabilityMetrics:
    """Thresholds of the published stability metrics (see kilat.benchmarking.stability)."""

    spike_window: int  # OLMo 2: rolling window of previous values
    spike_n_std: float  # OLMo 2: standard deviations that count as a spike
    massive_abs: float  # Sun et al.: |activation| above this ...
    massive_ratio: float  # ... and at least this many times the median |activation| of its hidden state
    probe_rows: int  # eval-split rows used for initial loss and post-training probes


@dataclass
class MQARSection:
    arms: List[str]
    arm_groups: Dict[str, List[str]]  # named subsets for reading results (e.g. ablation hypotheses); may be {}
    shape: ArmShape
    recipe: TrainRecipe
    vocab_size: int
    grid: List[List[int]]  # [seq_len, kv_pairs] pairs, varied independently
    power_a: float  # power-law exponent of key->query gaps (Zoology MQARConfig.power_a)
    random_non_queries: bool  # fill non-query slots with random tokens (Zoology default: True)
    n_train: int
    n_val: int
    n_test: int
    data_seed: int
    sweep_lrs: List[float]
    sweep_seed: int
    seeds: List[int]
    distance_bins: List[List[int]]
    eval_chunk: int
    stability: StabilityMetrics
    parallel_runs: int  # independent runs executed at once on one GPU (runtime only; results unchanged)


@dataclass
class TimeToQualitySection:
    models: List[str]  # names in BenchmarkConfig.models
    recipe: TrainRecipe
    sweep_lrs: List[float]  # per-model LR sweep on the held-out split (one seed), then seeds at each model's best LR
    sweep_seed: int
    seq_len: int
    vocab_size: int
    eval_every: int
    n_val_seqs: int
    seeds: List[int]
    dataset_repo: str
    dataset_revision: str
    shard_header_bytes: int


@dataclass
class CEAblationSection:
    models: List[str]  # names in BenchmarkConfig.models
    precisions: List[str]
    shapes: List[List[int]]            # [batch, seq_len]
    lr: float
    weight_decay: float
    model_seed: int
    data_seed: int
    warmup_steps: int
    measure_steps: int


@dataclass
class MemoryScalingSection:
    models: List[str]  # names in BenchmarkConfig.models; max_position_embeddings is raised to max(seq_lens)
    seq_lens: List[int]


@dataclass
class DecayNumerics:
    batch: int
    seq_len: int
    head_dim: int
    decays: List[float]  # one lambda per head, in (0, 1); log_lambda = logit(lambda)


@dataclass
class AttentionNumerics:
    batch: int
    seq_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    n_layer: int
    latent_dim: int
    rope_head_dim: int
    recall_ratios: List[float]  # 0 = all Decay heads, 1 = all MLA heads
    cache_split: int  # tokens in the first chunk of the cache-vs-full check
    prefix_len: int  # tokens kept identical in the causal-prefix check


@dataclass
class ComponentNumericsSection:
    """John6666 L4 check 4: Decay vs FP64 recurrence; Kilat attention BF16/FP16 vs FP32, cache vs full, causal prefix."""

    precisions: List[str]
    seed: int
    decay: DecayNumerics
    attention: AttentionNumerics


@dataclass
class VerdictSection:
    reference_arm: str
    min_seeds: int


@dataclass
class OutputSection:
    directory: str
    github_repo: str


@dataclass
class BenchmarkConfig:
    name: str
    output: OutputSection
    verdict: VerdictSection
    models: Dict[str, Dict[str, Any]]  # name -> {family: kilat|gpt2|llama|mixtral, config: {...}}; may be {}
    mqar: Optional[MQARSection]
    time_to_quality: Optional[TimeToQualitySection]
    ce_ablation: Optional[CEAblationSection]
    memory_scaling: Optional[MemoryScalingSection]
    component_numerics: Optional[ComponentNumericsSection]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build(cls: Type[T], data: Any, where: str) -> T:
    """Recursively build dataclass ``cls`` from a dict; missing or unknown keys raise ValueError."""
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    missing, unknown = names - data.keys(), data.keys() - names
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    kwargs = {}
    for name in names:
        tp, value = hints[name], data[name]
        if get_origin(tp) is Union:  # Optional[Section]: null disables the section
            tp = next(a for a in get_args(tp) if a is not type(None))
            if value is None:
                kwargs[name] = None
                continue
        kwargs[name] = _build(tp, value, f"{where}.{name}") if is_dataclass(tp) else value
    return cls(**kwargs)


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _validate_shape(shape: ArmShape, arms: List[str], where: str) -> None:
    from kilat.benchmarking.arms import arm_topology

    _require(shape.n_embd % shape.n_head == 0, f"{where}: n_embd {shape.n_embd} not divisible by n_head {shape.n_head}")
    _require(0 < shape.latent_ratio <= 1 and 0 < shape.rope_fraction <= 1, f"{where}: ratios must be in (0, 1]")
    for arm in arms:
        arm_topology(arm, shape.n_layer)  # raises on malformed topology


def validate_benchmark_config(cfg: BenchmarkConfig) -> None:
    """Structural checks; each failure names the offending key."""
    _require(cfg.verdict.min_seeds >= 1, "verdict.min_seeds must be >= 1")
    if cfg.mqar:
        m = cfg.mqar
        _validate_shape(m.shape, m.arms, "mqar.shape")
        _require(m.recipe.steps > 0 and m.recipe.batch_size > 0, "mqar.recipe: steps and batch_size must be > 0")
        _require(all(lr > 0 for lr in m.sweep_lrs) and len(m.sweep_lrs) >= 1, "mqar.sweep_lrs must be positive")
        _require(len(set(m.seeds)) == len(m.seeds), "mqar.seeds must be unique")
        for group, members in m.arm_groups.items():
            _require(set(members) <= set(m.arms), f"mqar.arm_groups.{group}: {sorted(set(members) - set(m.arms))} not in mqar.arms")
        for seq_len, kv in m.grid:
            _require(4 * kv <= seq_len and m.vocab_size // 2 > kv,
                     f"mqar.grid [{seq_len}, {kv}]: needs seq_len >= 4*kv and vocab_size//2 > kv")
        _require(0 < m.power_a < 1, "mqar.power_a must be in (0, 1)")
        _require(m.parallel_runs >= 1, "mqar.parallel_runs must be >= 1")
        st = m.stability
        _require(min(st.spike_window, st.spike_n_std, st.massive_abs, st.massive_ratio, st.probe_rows) > 0,
                 "mqar.stability values must be positive")
        _require(st.probe_rows <= min(m.n_val, m.n_test), "mqar.stability.probe_rows exceeds n_val/n_test")
        bins = [b for pair in m.distance_bins for b in pair]
        _require(bins == sorted(bins), "mqar.distance_bins must be ascending and non-overlapping")
    for name, spec in cfg.models.items():
        _require(spec.get("family") in MODEL_FAMILIES and isinstance(spec.get("config"), dict),
                 f"models.{name}: needs family in {'|'.join(MODEL_FAMILIES)} and a config mapping")
    for section, names in (("time_to_quality", cfg.time_to_quality and cfg.time_to_quality.models),
                           ("ce_ablation", cfg.ce_ablation and cfg.ce_ablation.models),
                           ("memory_scaling", cfg.memory_scaling and cfg.memory_scaling.models)):
        unknown = sorted(set(names or []) - set(cfg.models))
        _require(not unknown, f"{section}.models: {unknown} not defined in models")
    if cfg.time_to_quality:
        t = cfg.time_to_quality
        _require(len(t.dataset_revision) == 40, "time_to_quality.dataset_revision must be a pinned 40-char commit")
        _require(0 < t.eval_every <= t.recipe.steps, "time_to_quality.eval_every must be in (0, steps]")
        _require(all(lr > 0 for lr in t.sweep_lrs) and len(t.sweep_lrs) >= 1, "time_to_quality.sweep_lrs must be positive")
        _require(len(set(t.seeds)) == len(t.seeds), "time_to_quality.seeds must be unique")
        for name in t.models:  # common tokenizer (John6666 sec. 6): every model must use the shards' vocabulary
            model_cfg = cfg.models[name]["config"]
            _require(model_cfg.get("vocab_size") == t.vocab_size,
                     f"models.{name}.config.vocab_size must equal time_to_quality.vocab_size {t.vocab_size}")
            _require(model_cfg.get("max_position_embeddings", 0) >= t.seq_len,
                     f"models.{name}.config.max_position_embeddings must be >= time_to_quality.seq_len")
    if cfg.ce_ablation:
        _require(set(cfg.ce_ablation.precisions) <= set(PRECISIONS), "ce_ablation.precisions: bf16|fp16|fp32")
    if cfg.component_numerics:
        n = cfg.component_numerics
        _require(set(n.precisions) <= {"bf16", "fp16"}, "component_numerics.precisions: bf16|fp16 (fp32/fp64 are references)")
        _require(all(0 < d < 1 for d in n.decay.decays), "component_numerics.decay.decays must be in (0, 1)")
        a = n.attention
        _require(a.n_embd % a.n_head == 0, "component_numerics.attention: n_embd must be divisible by n_head")
        _require(all(0 <= r <= 1 for r in a.recall_ratios), "component_numerics.attention.recall_ratios in [0, 1]")
        _require(0 < a.cache_split < a.seq_len and 0 < a.prefix_len < a.seq_len,
                 "component_numerics.attention: cache_split and prefix_len must be inside seq_len")


def load_benchmark_config(source: Union[str, Path, Dict[str, Any]]) -> BenchmarkConfig:
    """Load and validate a benchmark config from a YAML path or an already-parsed mapping."""
    if isinstance(source, dict):
        data = source
    else:
        with open(source, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    cfg = _build(BenchmarkConfig, data, "config")
    validate_benchmark_config(cfg)
    return cfg


def fetch_benchmark_config(name: str, commit: str, repo: str, dest: Union[str, Path]) -> Path:
    """Download ``configs/benchmark/<name>.yaml`` at an exact commit (for Colab/molab)."""
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/configs/benchmark/{name}.yaml"
    path = Path(dest) / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310 - fixed https host
        path.write_bytes(r.read())
    return path
