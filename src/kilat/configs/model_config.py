from __future__ import annotations
from pathlib import Path
from typing import Optional, Literal, Any
import warnings
import yaml
from .base import dump_yaml_file, load_yaml_file
from kilat.models.base import BaseConfig


PARAM_MAX_POSITION_EMBEDDINGS = "max_position_embeddings"
RECALL_PATTERN_MACRO_SYNERGY = "macro_synergy"
INIT_SCHEME_WIDTH_SCALED = "width_scaled"
PARAM_VOCAB_SIZE = "vocab_size"
PARAM_N_EMBD = "n_embd"
PARAM_N_LAYER = "n_layer"
PARAM_N_HEAD = "n_head"
PARAM_RECALL_RATIO = "recall_ratio"
PARAM_RECALL_PATTERN = "recall_pattern"
PARAM_LATENT_DIM = "latent_dim"
PARAM_ROPE_HEAD_DIM = "rope_head_dim"
PARAM_TIE_WORD_EMBEDDINGS = "tie_word_embeddings"
PARAM_INIT_SCHEME = "init_scheme"


def _normalize_aliases(d: dict) -> None:
    """Normalize common hyperparameter alias names."""
    if "d_model" in d and "n_embd" not in d:
        d["n_embd"] = d.pop("d_model")
    if "n_heads" in d and "n_head" not in d:
        d["n_head"] = d.pop("n_heads")
    if "n_layers" in d and "n_layer" not in d:
        d["n_layer"] = d.pop("n_layers")
    if "max_seq_len" in d and PARAM_MAX_POSITION_EMBEDDINGS not in d:
        d[PARAM_MAX_POSITION_EMBEDDINGS] = d.pop("max_seq_len")

class KilatConfig(BaseConfig):
    """
    Configuration class for KilatTransformer model architecture.

    WHY THIS EXTENDS BaseConfig:
        Inheriting from HuggingFace's BaseConfig provides:
        - Seamless integration with transformers ecosystem (save_pretrained/from_pretrained)
        - Automatic serialisation to JSON (config.json) for model hub compatibility
        - Support for push_to_hub, AutoModel, and other HF tooling
        - Standardised handling of common fields (pad_token_id, tie_word_embeddings, etc.)

    ARCHITECTURE SUPPORT:
        - **Dense transformer**: Standard attention + SwiGLU FFN (ffn_mode="dense")
        - **Mixture of Experts (MoE)**: Sparse routing with configurable experts
        - **DeepSeek-V2 MoE**: Shared experts + fine-grained expert segmentation
        - **Retention/MLA hybrid**: Configurable recall_ratio for efficient long-context
        - **Decoupled RoPE**: Optional rotary position embedding for MLA recall path

    KEY PARAMETER INTERACTIONS:
        - `latent_dim` defaults to `n_embd // 4` for 4x KV-cache compression in MLA path
        - `recall_ratio` splits heads between precise (latent MLA) and efficient (decay) paths
        - `num_shared_experts` > 0 enables DeepSeek-V2 style (distinct from standard MoE)
        - `fine_grained_factor` splits each expert into smaller sub-experts for finer routing
        - `use_rope=True` enables Decoupled RoPE on MLA recall path (DeepSeek-V2 style)
        - `rope_head_dim` defaults to `head_dim // 2` when None

    VALIDATION:
        All critical constraints are checked at construction time (fail fast):
        - n_embd must be divisible by n_head (integer head_dim)
        - Shared experts only allowed in MoE mode
        - Dropout probabilities in [0, 1)
        - MoE routing constraints (active_experts ≤ num_experts)
        - RoPE constraints: rope_head_dim must be even and ≤ head_dim when use_rope=True

    Example Usage
    -------------
        >>> # Dense model (NoPE)
        >>> config = KilatConfig(vocab_size=32000, n_embd=768, n_head=12, n_layer=12)
        >>>
        >>> # Model with Decoupled RoPE (positional encoding enabled)
        >>> config = KilatConfig(
        ...     vocab_size=32000, n_embd=768, n_head=12, n_layer=12,
        ...     use_rope=True, rope_head_dim=32, rope_base=10000.0
        ... )
        >>>
        >>> # DeepSeek-V2 style MoE with RoPE
        >>> config = KilatConfig(
        ...     vocab_size=64000, n_embd=2048, n_head=32, n_layer=32,
        ...     ffn_mode="moe", num_experts=64, active_experts=8,
        ...     num_shared_experts=2, fine_grained_factor=2,
        ...     use_rope=True, rope_head_dim=64
        ... )
        >>>
        >>> # Save for later use
        >>> config.save_pretrained("./models/my-model")
        >>> loaded = KilatConfig.from_pretrained("./models/my-model")
    """

    model_type = "kilat_transformer"
    attribute_map = {
        "num_hidden_layers": "n_layer",
        "hidden_size": "n_embd",
        "num_attention_heads": "n_head",
    }

    def __init__(
        self,
        # ---- Core dimensions (max <= 13 parameters to satisfy Sonar S107) ----
        vocab_size: int = 32000,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        recall_ratio: float = 0.5,
        recall_pattern: Literal["uniform", "macro_synergy", "custom"] = RECALL_PATTERN_MACRO_SYNERGY,
        use_rope: bool = False,
        ffn_mode: Literal["dense", "moe", "swiglu"] = "moe",
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs: Any,
    ):
        _normalize_aliases(kwargs)
        if "n_embd" in kwargs and n_embd == 768:
            n_embd = kwargs.pop("n_embd")
        if "n_head" in kwargs and n_head == 12:
            n_head = kwargs.pop("n_head")
        if "n_layer" in kwargs and n_layer == 12:
            n_layer = kwargs.pop("n_layer")

        recall_ratios: Optional[list[float]] = kwargs.pop("recall_ratios", None)
        latent_dim: Optional[int] = kwargs.pop(PARAM_LATENT_DIM, None)
        q_lora_rank: Optional[int] = kwargs.pop("q_lora_rank", None)
        use_fusion_gate: bool = kwargs.pop("use_fusion_gate", False)
        attn_drop: float = kwargs.pop("attn_drop", 0.0)
        rope_head_dim: Optional[int] = kwargs.pop(PARAM_ROPE_HEAD_DIM, None)
        rope_base: float = kwargs.pop("rope_base", 10000.0)
        yarn_scale: Optional[float] = kwargs.pop("yarn_scale", None)
        yarn_base_seq_len: int = kwargs.pop("yarn_base_seq_len", 4096)
        ff_mult: float = kwargs.pop("ff_mult", 8 / 3)
        ffn_dropout: float = kwargs.pop("ffn_dropout", 0.0)
        num_experts: int = kwargs.pop("num_experts", 8)
        active_experts: int = kwargs.pop("active_experts", 2)
        num_shared_experts: int = kwargs.pop("num_shared_experts", 0)
        fine_grained_factor: int = kwargs.pop("fine_grained_factor", 1)
        aux_loss_coef: float = kwargs.pop("aux_loss_coef", 0.01)
        device_balance_coef: float = kwargs.pop("device_balance_coef", 0.001)
        router_balance_mode: Literal["aux_loss", "bias_free"] = kwargs.pop("router_balance_mode", "aux_loss")
        bias_update_speed: float = kwargs.pop("bias_update_speed", 1e-3)
        embd_drop: float = kwargs.pop("embd_drop", 0.0)
        resid_drop: float = kwargs.pop("resid_drop", 0.0)
        z_loss_coef: float = kwargs.pop("z_loss_coef", 0.0)
        debug_nan_checks: bool = kwargs.pop("debug_nan_checks", False)
        return_dict: bool = kwargs.pop("return_dict", True)
        tie_word_embeddings: bool = kwargs.pop(PARAM_TIE_WORD_EMBEDDINGS, True)
        use_cache: bool = kwargs.pop("use_cache", False)
        initializer_range: float = kwargs.pop("initializer_range", 0.02)
        init_scheme: Literal["gpt2", "width_scaled"] = kwargs.pop(PARAM_INIT_SCHEME, "gpt2")
        # Set internal flags expected by HuggingFace (prevents AttributeError)
        # These are not user-configurable but are required by the base class.
        self._output_attentions = False
        self._output_hidden_states = False
        self._use_cache = use_cache
        self._attn_implementation = None
        self._attn_implementation_internal = None
        self._experts_implementation_internal = None

        # Initialise HF parent with standard token config
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        # Core dimensions
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head

        # Attention parameters
        self.recall_ratio = recall_ratio
        self.recall_pattern = recall_pattern
        self.recall_ratios = recall_ratios
        self.latent_dim = latent_dim
        self.q_lora_rank = q_lora_rank
        self.use_fusion_gate = use_fusion_gate
        self.attn_drop = attn_drop

        # Decoupled RoPE parameters
        self.use_rope = use_rope
        self.rope_head_dim = rope_head_dim
        self.rope_base = rope_base
        self.yarn_scale = yarn_scale
        self.yarn_base_seq_len = yarn_base_seq_len

        # Feed-forward parameters
        self.ffn_mode = ffn_mode
        self.ff_mult = ff_mult
        self.ffn_dropout = ffn_dropout

        # MoE parameters
        self.num_experts = num_experts
        self.active_experts = active_experts
        self.num_shared_experts = num_shared_experts
        self.fine_grained_factor = fine_grained_factor
        self.aux_loss_coef = aux_loss_coef
        self.device_balance_coef = device_balance_coef
        self.router_balance_mode = router_balance_mode
        self.bias_update_speed = float(bias_update_speed)

        # Regularisation & Stability
        self.embd_drop = embd_drop
        self.resid_drop = resid_drop
        self.z_loss_coef = z_loss_coef
        self.debug_nan_checks = debug_nan_checks

        # Other
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        # "gpt2": every Linear/Embedding ~ N(0, initializer_range) (legacy default, keeps old checkpoints identical).
        # "width_scaled": muP-style — Linear std 1/sqrt(fan_in), embedding N(0, 1), untied lm_head std 1/n_embd.
        # Required for narrow models: with N(0, 0.02) embeddings at n_embd=64 the token identity is drowned in the
        # pre-norm residual stream after layer 0, and pure-attention stacks stall on MQAR (~1/num_kv accuracy).
        self.init_scheme = init_scheme
        self.return_dict = return_dict 

        # Run validation after all attributes are set
        self._validate()

    @property
    def num_hidden_layers(self) -> int:
        return self.n_layer

    @num_hidden_layers.setter
    def num_hidden_layers(self, value: int) -> None:
        self.n_layer = value

    @property
    def hidden_size(self) -> int:
        return self.n_embd

    @hidden_size.setter
    def hidden_size(self, value: int) -> None:
        self.n_embd = value

    @property
    def num_attention_heads(self) -> int:
        return self.n_head

    @num_attention_heads.setter
    def num_attention_heads(self, value: int) -> None:
        self.n_head = value


    def __post_init__(self, **kwargs):
        """
        Post-initialisation hook called by HuggingFace after loading from checkpoint.

        WHY: This method is called automatically by HF's `from_pretrained` mechanism.
        However, we already perform validation in `__init__`, so we do nothing here.
        Returning None prevents the base class from running extra validation that
        might fail on our custom fields.
        """
        return None

    def _validate(self):
        """
        Validate configuration consistency and catch common misconfigurations.

        WHY FAIL FAST: A misconfiguration (e.g., n_embd not divisible by n_head)
        will cause cryptic dimension mismatch errors deep in the model code.
        Validating at construction gives clear error messages immediately,
        saving hours of debugging.

        CHECKS PERFORMED:
            1. n_embd must be divisible by n_head (integer head dimension)
            2. Shared experts require MoE mode (not dense)
            3. active_experts ≤ num_experts in MoE mode
            4. num_experts ≥ 1 in MoE mode
            5. recall_ratio in [0, 1]
            6. Dropout probabilities in [0, 1)
            7. RoPE: rope_head_dim must be even when use_rope=True
            8. RoPE: rope_head_dim cannot exceed head_dim when use_rope=True
        """
        # Architectural constraint: integer head dimension
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head}) "
                f"to compute integer head_dim = n_embd / n_head."
            )

        # Shared experts are only meaningful in MoE routing
        if self.num_shared_experts > 0 and self.ffn_mode != "moe":
            raise ValueError(
                f"num_shared_experts={self.num_shared_experts} requires "
                f"ffn_mode='moe', got ffn_mode='{self.ffn_mode}'."
            )

        # MoE routing constraints
        if self.ffn_mode == "moe":
            if self.active_experts > self.num_experts:
                raise ValueError(
                    f"active_experts ({self.active_experts}) must be ≤ "
                    f"num_experts ({self.num_experts})."
                )
            if self.num_experts < 1:
                raise ValueError(
                    f"num_experts must be ≥ 1 in MoE mode, got {self.num_experts}."
                )
            if self.fine_grained_factor < 1:
                raise ValueError(
                    f"fine_grained_factor must be ≥ 1, got {self.fine_grained_factor}."
                )
        if self.router_balance_mode not in ("aux_loss", "bias_free"):
            raise ValueError(
                f"router_balance_mode must be 'aux_loss' or 'bias_free', got {self.router_balance_mode!r}."
            )
        if self.bias_update_speed < 0.0:
            raise ValueError(f"bias_update_speed must be >= 0.0, got {self.bias_update_speed}.")
        if self.z_loss_coef < 0.0:
            raise ValueError(f"z_loss_coef must be >= 0.0, got {self.z_loss_coef}.")

        if self.init_scheme not in ("gpt2", INIT_SCHEME_WIDTH_SCALED):
            raise ValueError(f"init_scheme must be 'gpt2' or '{INIT_SCHEME_WIDTH_SCALED}', got {self.init_scheme!r}.")
        if self.init_scheme == INIT_SCHEME_WIDTH_SCALED and self.tie_word_embeddings:
            raise ValueError(
                "init_scheme='width_scaled' requires tie_word_embeddings=False: the input embedding must be O(1) "
                "while the output head must start small, which a single shared matrix cannot satisfy."
            )

        # Recall ratio and pattern validation
        if not 0 <= self.recall_ratio <= 1:
            raise ValueError(f"recall_ratio must be in [0, 1], got {self.recall_ratio}.")
        if self.recall_pattern not in ("uniform", "macro_synergy", "custom"):
            raise ValueError(
                f"recall_pattern must be 'uniform', 'macro_synergy', or 'custom', got {self.recall_pattern!r}."
            )
        if self.recall_pattern == "custom":
            if not self.recall_ratios or len(self.recall_ratios) != self.n_layer:
                raise ValueError(
                    f"recall_pattern='custom' requires recall_ratios of length {self.n_layer}, "
                    f"got {len(self.recall_ratios) if self.recall_ratios else 0}."
                )
            for i, r in enumerate(self.recall_ratios):
                if not 0.0 <= r <= 1.0:
                    raise ValueError(f"recall_ratios[{i}] must be in [0, 1], got {r}.")
        if self.yarn_scale is not None and self.yarn_scale < 1.0:
            raise ValueError(f"yarn_scale must be >= 1.0, got {self.yarn_scale}.")

        # Dropout probability bounds (all share same [0, 1) range)
        for name in ["attn_drop", "ffn_dropout", "embd_drop", "resid_drop"]:
            value = getattr(self, name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {value}.")

        # Decoupled RoPE validation (DeepSeek-V2 MLA extension)
        if self.use_rope:
            head_dim = self.n_embd // self.n_head
            
            # rope_head_dim must be even (requirement for rotation)
            if self.rope_head_dim is not None and self.rope_head_dim % 2 != 0:
                raise ValueError(
                    f"rope_head_dim must be even for RoPE rotation, "
                    f"got {self.rope_head_dim}."
                )
            
            # rope_head_dim cannot exceed head_dim (would exceed token dimension)
            if self.rope_head_dim is not None and self.rope_head_dim > head_dim:
                raise ValueError(
                    f"rope_head_dim ({self.rope_head_dim}) cannot exceed "
                    f"head_dim ({head_dim})."
                )
            
            # rope_base must be positive (frequency denominator)
            if self.rope_base <= 0:
                raise ValueError(
                    f"rope_base must be positive, got {self.rope_base}."
                )

    def to_yaml(self, path: Optional[str | Path] = None) -> str:
        """
        Export configuration to human-readable YAML format.

        WHY: JSON (used by save_pretrained) is machine-friendly but hard to read
        and diff. YAML supports comments and block formatting, making it ideal
        for version-controlled config files that humans review.

        The exported YAML excludes HuggingFace internal fields (transformers_version,
        model_type) that are not user-configurable.

        Parameters
        ----------
        path : Optional[str | Path]
            If provided, writes YAML to this file. If None, returns the YAML string.

        Returns
        -------
        str
            YAML string representation.
        """
        config_dict = self.to_dict()
        # Remove HF internal metadata (runtime artifacts, not user configurable)
        config_dict.pop("transformers_version", None)
        config_dict.pop("model_type", None)

        if path is not None:
            return dump_yaml_file(config_dict, path)
        return yaml.dump(
            config_dict,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "KilatConfig":
        """
        Load configuration from a YAML file.

        Enables workflow:
            1. Edit config.yaml with desired hyperparameters
            2. Load: config = KilatConfig.from_yaml("config.yaml")
            3. Create model: model = KilatTransformer(config)

        Parameters
        ----------
        yaml_path : str | Path
            Path to YAML configuration file.

        Returns
        -------
        KilatConfig
            Validated configuration instance.
        """
        config_dict = load_yaml_file(yaml_path)
        return cls(**config_dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "KilatConfig":
        """
        Backward-compatible alias for from_yaml.

        WHY: Some existing scripts may call from_file. Keeping this alias
        prevents breaking existing code while encouraging the more explicit
        from_yaml name.
        """
        return cls.from_yaml(path)

    def save_pretrained(self, save_directory: str | Path, **kwargs):
        """
        Save configuration to directory in multiple formats.

        Extends HuggingFace's save_pretrained to write:
        - config.json: Standard HF format (for from_pretrained)
        - config.yaml: Human-readable format (for manual editing)

        WHY: Dual format ensures compatibility with HF ecosystem while providing
        a human-friendly version for configuration management.

        Parameters
        ----------
        save_directory : str | Path
            Directory to save configuration files.
        **kwargs : dict
            Additional arguments passed to BaseConfig.save_pretrained.
        """
        # Save standard HF JSON config (required for from_pretrained)
        super().save_pretrained(save_directory, **kwargs)

        # Additionally save human-readable YAML version
        save_dir = Path(save_directory)
        self.to_yaml(save_dir / "config.yaml")

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        **override_kwargs: Any,
    ) -> "KilatConfig":
        """
        Instantiate a KilatConfig from a canonical preset name, YAML preset, or file path.

        Canonical Presets:
            - 'kilat' / 'kilat-macro-synergy': Flagship interleaved L0 Decay -> L1 Latent MLA
            - 'kilat-pure-attention': Pure Latent MLA Attention (recall_ratio=1.0)
            - 'kilat-pure-decay': Pure Sub-Quadratic Global Decay (recall_ratio=0.0)
            - 'kilat-micro': Minimal 2-layer test model (d_model=64, n_heads=4)
            - 'kilat-mini': Compact 4-layer model (d_model=256, n_heads=4)
            - 'small_dense', 'small_moe', 'standard_moe', 'debug_cpu': Standard repository YAML presets
            - 'custom': Custom base configuration accepting arbitrary overrides
            - Direct file path to .yaml or .json configuration

        Args:
            preset_name: Canonical preset name or path to configuration file.
            **override_kwargs: Hyperparameter overrides applied to the preset.
        """
        # 1. Check if preset_name is a direct file path or repository preset yaml
        target_path: Optional[Path] = None
        preset_path = Path(preset_name)
        if preset_path.is_file():
            target_path = preset_path
        else:
            repo_root = Path(__file__).resolve().parents[3]
            candidate = repo_root / "configs" / f"{preset_name}.yaml"
            if candidate.is_file():
                target_path = candidate

        if target_path is not None:
            raw_data = load_yaml_file(target_path)
            model_data = raw_data.get("model", raw_data)
            _normalize_aliases(override_kwargs)
            model_data.update(override_kwargs)
            return cls(**model_data)

        # 2. Normalize hyperparameter aliases
        _normalize_aliases(override_kwargs)

        # 3. Canonical preset dictionaries
        base_preset = {
            PARAM_VOCAB_SIZE: 64,
            PARAM_N_EMBD: 64,
            PARAM_N_LAYER: 2,
            PARAM_N_HEAD: 4,
            PARAM_RECALL_RATIO: 0.5,
            PARAM_RECALL_PATTERN: RECALL_PATTERN_MACRO_SYNERGY,
            "use_rope": True,
            "ffn_mode": "swiglu",
            PARAM_MAX_POSITION_EMBEDDINGS: 4096,
            PARAM_INIT_SCHEME: INIT_SCHEME_WIDTH_SCALED,
            PARAM_TIE_WORD_EMBEDDINGS: False,
        }

        canonical_presets = {
            "kilat": dict(base_preset),
            "kilat-macro-synergy": dict(base_preset),
            "kilat-pure-attention": {
                **base_preset,
                PARAM_RECALL_RATIO: 1.0,
                PARAM_RECALL_PATTERN: "uniform",
            },
            "kilat-pure-decay": {
                **base_preset,
                PARAM_RECALL_RATIO: 0.0,
                PARAM_RECALL_PATTERN: "uniform",
            },
            "kilat-micro": {
                **base_preset,
                PARAM_LATENT_DIM: 64,
                PARAM_ROPE_HEAD_DIM: 8,
            },
            "kilat-mini": {
                **base_preset,
                PARAM_VOCAB_SIZE: 1024,
                PARAM_N_EMBD: 256,
                PARAM_N_LAYER: 4,
                PARAM_LATENT_DIM: 128,
                PARAM_ROPE_HEAD_DIM: 32,
            },
            "custom": {
                **base_preset,
                PARAM_RECALL_PATTERN: "uniform",
            },
        }

        if preset_name not in canonical_presets:
            available = sorted(list(canonical_presets.keys()) + ["small_dense", "small_moe", "standard_moe", "debug_cpu"])
            raise KeyError(
                f"Unknown preset '{preset_name}'. Available presets: {available}"
            )

        config_kwargs = dict(canonical_presets[preset_name])
        n_embd = override_kwargs.get("n_embd", config_kwargs["n_embd"])
        n_head = override_kwargs.get("n_head", config_kwargs["n_head"])
        head_dim = n_embd // n_head
        if PARAM_LATENT_DIM not in config_kwargs and PARAM_LATENT_DIM not in override_kwargs:
            config_kwargs[PARAM_LATENT_DIM] = max(32, n_embd)
        if PARAM_ROPE_HEAD_DIM not in config_kwargs and PARAM_ROPE_HEAD_DIM not in override_kwargs:
            config_kwargs[PARAM_ROPE_HEAD_DIM] = max(8, head_dim if head_dim % 2 == 0 else head_dim - 1)

        config_kwargs.update(override_kwargs)
        return cls(**config_kwargs)