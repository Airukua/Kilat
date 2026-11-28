from __future__ import annotations
import json
import logging
import warnings
from pathlib import Path
from typing import Tuple, Optional, Union, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from .blocks import Block, RMSNorm
from .ffn import RoutedSwiGLUExperts
from .kernels.chunked_ce import chunked_linear_cross_entropy
from .norm import resolve_amp_dtype
from .rope import RoPECache
from kilat.configs.model_config import KilatConfig
from kilat.configs.main_config import MainConfig
from kilat.inference.generation_mixin import GenerationMixin
from .base import (
    BasePreTrainedModel,
    CONFIG_NAME,
    WEIGHTS_NAME,
    SAFE_WEIGHTS_NAME,
    SAFE_WEIGHTS_INDEX,
    WEIGHTS_INDEX_NAME,
    _SAFETENSORS_AVAILABLE,
    _st_load,
    enforce_revision_policy,
)
from kilat.utils.validators import (
    validate_finite_tensor,
    validate_tensor_rank,
)
from kilat.utils.security import safe_join

logger = logging.getLogger(__name__)

# Register Kilat architecture with Hugging Face AutoConfig so AutoTokenizer
# and HF ecosystem tools resolve checkpoints cleanly without fallback warnings.
try:
    from transformers import AutoConfig, PretrainedConfig

    class KilatHFConfig(PretrainedConfig):
        model_type = "kilat_transformer"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            for k, v in kwargs.items():
                setattr(self, k, v)

    AutoConfig.register("kilat_transformer", KilatHFConfig)
except Exception as _register_exc:  # already registered or transformers too old: non-fatal
    logger.debug("Skipping AutoConfig registration for kilat_transformer: %s", _register_exc)

KilatModelOutput = CausalLMOutputWithPast
_CAUSAL_LM_CACHE_KEY = (
    "cache"
    if "cache" in getattr(CausalLMOutputWithPast, "__dataclass_fields__", {})
    else "past_key_values"
)


class KilatPreTrainedModel(BasePreTrainedModel):
    """
    Abstract base for KilatTransformer – handles weight init and HF integration.

    This class bridges the gap between a custom transformer architecture and
    the HuggingFace ecosystem. By subclassing ``PreTrainedModel``, we get:

    - **Serialization**: ``from_pretrained`` / ``save_pretrained`` work out of
      the box, including sharded checkpoints and safetensors.
    - **Gradient checkpointing**: ``supports_gradient_checkpointing = True``
      enables activation recomputation for memory‑efficient training.
    - **Weight initialization**: ``_init_weights`` is called automatically by
      ``post_init()`` during construction and after loading checkpoints.
    - **Config integration**: ``config_class`` tells HF which config class to
      use when loading config.json alongside model weights.

    Weight Initialization Strategy
    -----------------------------
    N(0, 0.02) for weights, zero for biases. This follows GPT‑2 initialization
    and is standard for decoder‑only transformers trained with AdamW:
    - σ = 0.02 is a "small" initialization that prevents early saturation of
      softmax/activation functions while allowing gradients to flow.
    - Biases are zero‑initialized because the normalization layers (RMSNorm)
      handle distribution shifting — no need for non‑zero bias priors.
    - For residual networks, small initialization prevents the residual stream
      from being dominated by early layers' random outputs.

    Subclass this to inherit standard Hugging Face functionality:
        - ``from_pretrained`` / ``save_pretrained``
        - Gradient checkpointing support
        - Shared weight‑initialisation logic
    """
    config_class = KilatConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def _init_weights(self, module: nn.Module):
        """
        Default initialisation: Linear/Embedding weights ~ N(0, initializer_range), biases = 0.
        When initializer_range is None, preserves PyTorch module default initialization.
        """
        init_range = getattr(getattr(self, "config", None), "initializer_range", 0.02)
        if init_range is None:
            return
        std = float(init_range)
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, RoutedSwiGLUExperts):
            torch.nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            torch.nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)

    def _apply_residual_depth_scaling(self) -> None:
        """
        GPT-2 / DeepSeek residual projection scaling:
            sigma_res = initializer_range / sqrt(2 * n_layer)
        Applied to residual-branch output projections (`attn.c_proj`, FFN `.down`,
        and 3D `RoutedSwiGLUExperts.down_proj`) so residual stream variance remains O(1).
        """
        init_range = getattr(self.config, "initializer_range", 0.02)
        if init_range is None:
            return
        n_layer = max(1, int(getattr(self.config, "n_layer", 1)))
        base_std = float(init_range)
        res_std = base_std / (float(2 * n_layer) ** 0.5)
        for name, module in self.named_modules():
            if isinstance(module, RoutedSwiGLUExperts):
                torch.nn.init.normal_(module.down_proj, mean=0.0, std=res_std)
            elif isinstance(module, nn.Linear) and (
                name.endswith("attn.c_proj")
                or name.endswith("attn.o_proj_recall")
                or name.endswith("attn.o_proj_global")
                or name.endswith(".down")
            ):
                torch.nn.init.normal_(module.weight, mean=0.0, std=res_std)

    def _apply_width_scaled_init(self) -> None:
        """
        muP-style width-scaled initialisation (``init_scheme="width_scaled"``):

        - hidden ``nn.Linear``:            std = 1 / sqrt(fan_in)
        - residual output projections:     std = 1 / sqrt(fan_in) / sqrt(2 * n_layer)
        - input embedding ``wte``:         std = 1          (token identity O(1) in the residual stream)
        - untied output head ``lm_head``:  std = 1 / n_embd (logit std ~ 1/sqrt(n_embd) => L(0) ~ ln V)

        WHY: a fixed N(0, 0.02) is GPT-2's value for n_embd=768. At n_embd=64 it makes the embedding ~50x
        smaller than an O(1) residual stream, so after the first attention layer the current token's identity is
        swamped and pure-attention stacks plateau at 1/num_kv accuracy on MQAR (diagnosed via bidirectional
        transplant ablations; see docs/06).
        """
        n_layer = max(1, int(getattr(self.config, "n_layer", 1)))
        depth = float(2 * n_layer) ** 0.5
        for name, module in self.named_modules():
            if isinstance(module, RoutedSwiGLUExperts):
                torch.nn.init.normal_(module.gate_up_proj, mean=0.0, std=module.dim ** -0.5)
                torch.nn.init.normal_(module.down_proj, mean=0.0, std=(module.hidden_dim ** -0.5) / depth)
                continue
            if not isinstance(module, nn.Linear) or module is self.lm_head:
                continue
            std = module.in_features ** -0.5
            if (
                name.endswith("attn.c_proj")
                or name.endswith("attn.o_proj_recall")
                or name.endswith("attn.o_proj_global")
                or name.endswith(".down")
            ):
                std = std / depth
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        torch.nn.init.normal_(self.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=1.0 / float(self.config.n_embd))


class KilatTransformer(KilatPreTrainedModel, GenerationMixin):
    """
    Hugging Face‑compatible KilatTransformer for causal language modelling with generation support.

    Architecture Overview
    --------------------
    This is a standard decoder‑only transformer (GPT‑style) with the
    KilatTransformer enhancements:

    1. **Embedding layer**: Maps token IDs to continuous vectors.
    2. **Dropout**: Applied to embeddings (optional, configurable).
    3. **Transformer blocks**: Stack of ``Block`` modules, each containing:
       - KilatAttention (global decay + latent MLA) or KilatAttentionRoPE (with RoPE)
       - FeedForward (dense SwiGLU or DeepSeek‑V2 MoE)
    4. **Final RMSNorm**: Pre‑output normalization (standard in pre‑norm arch).
    5. **LM Head**: Linear projection to vocabulary size for next‑token prediction.

    Weight Tying
    -----------
    The input embedding matrix (``wte``) and output projection (``lm_head``)
    share the same weight tensor. This is standard in modern LLMs because:
    - Saves ``vocab_size * n_embd`` parameters (typically 30‑40% of total for
      small/medium models, decreasing as depth increases)
    - Empirically performs as well as separate weights (Press & Wolf, 2017)
    - The embedding matrix already learns good token representations; reusing
      it for output projection means the model "reads" and "writes" in the
      same space

    RoPE Support (NEW)
    -----------------
    The model now supports Decoupled RoPE via the `use_rope` config flag.
    When enabled, KilatAttentionRoPE is used instead of KilatAttention:
    - Adds positional awareness to MLA recall path
    - Cache structure becomes (global_state, latent_kv, rope_k)
    - Enables better long-range position handling

    MoE Auxiliary Loss Handling
    ---------------------------
    When any block uses MoE (``ffn_mode='moe'``), the forward pass accumulates
    auxiliary load‑balancing losses from all blocks. This loss is added to the
    primary cross‑entropy loss so it backpropagates through all parameters.
    The individual layer losses are already multiplied by ``aux_loss_coef``
    in their respective blocks; the sum here simply aggregates them.

    HuggingFace Integration Details
    -------------------------------
    - **kwargs absorption**: The ``**kwargs`` parameter absorbs extra arguments
      that HuggingFace's Trainer may pass (e.g., ``attention_mask``, ``token_type_ids``)
      even when the model doesn't use them. Without this, Trainer raises
      TypeError due to unexpected keyword arguments.
    - **return_dict**: Respects both the function argument and the config default,
      enabling tuple output for backward compatibility with older HF code.
    - **CausalLMOutputWithPast**: Includes ``past_key_values=None`` as a
      placeholder. Full KV‑cache support requires implementing a cache object
      that tracks the compressed MLA KV states.

    Generation Support (via GenerationMixin)
    -----------------------------------------
    The model now inherits from ``GenerationMixin``, which provides the ``generate()``
    method for text generation. This supports:
    - Greedy decoding (do_sample=False, num_beams=1)
    - Multinomial sampling (do_sample=True, num_beams=1)
    - Beam search (num_beams>1, do_sample=False)
    - Various sampling strategies (temperature, top-k, top-p, typical, contrastive)
    - Stopping criteria (max_length, max_new_tokens, EOS token)
    - Logits processors (repetition penalty, no repeat n-gram, etc.)

    Incremental Decoding Support
    ----------------------------
    The model supports efficient autoregressive generation using a compressed
    KV‑cache. The cache structure depends on config.use_rope:
    - If use_rope=False (NoPE): (global_state, latent_kv) per layer
    - If use_rope=True (RoPE): (global_state, latent_kv, rope_k) per layer

    Usage:
        # First forward (prompt processing)
        outputs = model(input_ids, use_cache=True)
        past_key_values = outputs.past_key_values

        # Generate text (uses KV-cache automatically)
        generated = model.generate(input_ids, max_new_tokens=100)

        # Or manual incremental decoding
        next_token = sample(outputs.logits[:, -1, :])
        outputs = model(next_token, past_key_values=past_key_values, use_cache=True)

    Example::
        >>> # NoPE model (legacy)
        >>> config = KilatConfig(vocab_size=50257, n_embd=512, n_head=8, n_layer=8, use_rope=False)
        >>> model = KilatTransformer(config)
        >>>
        >>> # Load pretrained model (auto-detects RoPE/NoPE)
        >>> model = KilatTransformer.from_pretrained("AiRukua/BabyKilat")
        >>>
        >>> input_ids = torch.randint(0, 50257, (2, 128))
        >>> out = model(input_ids, labels=input_ids.clone())
        >>> print(out.loss)
    """

    def __init__(self, config: KilatConfig):
        if isinstance(config, MainConfig):
            config = config.model

        # Ensure config is either KilatConfig or MainConfig
        if not isinstance(config, KilatConfig):
            raise TypeError(
                f"Parameter config must be a KilatConfig or MainConfig instance, "
                f"got {type(config)}. If you want to load a pretrained model, "
                f"use `KilatTransformer.from_pretrained(...)`."
            )

        # ===== BACKWARD COMPATIBILITY: Inject missing RoPE & Synergy fields =====
        # Older configs (NoPE models) don't have these fields
        if not hasattr(config, 'use_rope'):
            config.use_rope = False
        if not hasattr(config, 'rope_head_dim'):
            config.rope_head_dim = None
        if not hasattr(config, 'rope_base'):
            config.rope_base = 10000.0
        if not hasattr(config, 'ff_mult'):
            config.ff_mult = 8 / 3
        if not hasattr(config, 'recall_pattern'):
            config.recall_pattern = "uniform"
        if not hasattr(config, 'recall_ratios'):
            config.recall_ratios = None
        if not hasattr(config, 'yarn_scale'):
            config.yarn_scale = None
        if not hasattr(config, 'yarn_base_seq_len'):
            config.yarn_base_seq_len = 4096
        # ===============================================================

        super().__init__(config)
        self.config = config

        # Token embeddings: maps token IDs → dense vectors.
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)

        # Embedding dropout
        self.drop = (
            nn.Dropout(config.embd_drop) if config.embd_drop > 0 else nn.Identity()
        )

        # Determine per-layer recall ratios (Macro-Synergy vs Uniform vs Custom)
        if config.recall_pattern == "macro_synergy":
            layer_recall_ratios = [0.0 if (i % 2 == 0) else 1.0 for i in range(config.n_layer)]
        elif config.recall_pattern == "custom" and config.recall_ratios is not None:
            layer_recall_ratios = [float(r) for r in config.recall_ratios]
        else:
            layer_recall_ratios = [float(config.recall_ratio) for _ in range(config.n_layer)]

        # Stack of transformer blocks configured from single source of truth (KilatConfig)
        self.layers = nn.ModuleList([
            Block(config=config, layer_recall_ratio=layer_recall_ratios[i])
            for i in range(config.n_layer)
        ])

        # Non-persistent model-level RoPE cache (zero state_dict keys; 1x lookup per forward)
        if config.use_rope:
            head_dim = config.n_embd // config.n_head
            rope_dim = config.rope_head_dim if config.rope_head_dim is not None else (head_dim // 2)
            max_pos = int(getattr(config, "max_position_embeddings", 2048) or 2048)
            self._rope_cache: Optional[RoPECache] = RoPECache(
                rope_dim=rope_dim,
                max_seq_len=max_pos,
                base=float(getattr(config, "rope_base", 10000.0)),
                yarn_scale=getattr(config, "yarn_scale", None),
                yarn_base_seq_len=int(getattr(config, "yarn_base_seq_len", 4096)),
            )
        else:
            self._rope_cache = None

        # Final normalisation + LM head
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying (optional, based on config)
        if getattr(config, "tie_word_embeddings", True):
            self.wte.weight = self.lm_head.weight
            self._tied_weights_keys = {"lm_head.weight": "wte.weight"}
        else:
            self._tied_weights_keys = {}

        # Initialise weights + residual depth scaling
        self.post_init()
        self._apply_residual_depth_scaling()
        if getattr(config, "init_scheme", "gpt2") == "width_scaled":
            self._apply_width_scaled_init()
        self._last_loss_breakdown: Optional[dict[str, torch.Tensor]] = None

    def __len__(self) -> int:
        """Return number of transformer layers."""
        return len(self.layers)

    def __bool__(self) -> bool:
        """Always True to avoid Dynamo OptimizedModule truthiness traps."""
        return True

    def _tie_weights(self):
        """
        Tie the weights between input embeddings and output embeddings.

        This method is called automatically by Hugging Face's `from_pretrained`
        after loading the weights. It ensures weight tying is restored even if
        the checkpoint doesn't contain lm_head.weight.
        """
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight

    @classmethod
    def _detect_rope_from_weights(cls, pretrained_path: Path) -> bool:
        """
        Detect if model uses RoPE by checking for rope-specific keys in weights.

        Looks for 'q_rope_proj.weight' or 'k_rope_proj.weight' in any weight file.
        """
        # Try safetensors
        weights_path = pretrained_path / SAFE_WEIGHTS_NAME
        if weights_path.exists() and _SAFETENSORS_AVAILABLE:
            try:
                weights = _st_load(str(weights_path))
                for key in weights.keys():
                    if 'q_rope_proj' in key or 'k_rope_proj' in key:
                        return True
            except Exception as exc:
                # Never swallow silently: a corrupt weight file would otherwise mis-detect RoPE.
                logger.warning("RoPE detection could not read %s: %s", weights_path, exc)

        # Try pickle format
        weights_path = pretrained_path / WEIGHTS_NAME
        if weights_path.exists():
            try:
                weights = torch.load(weights_path, map_location='cpu', weights_only=True)
                for key in weights.keys():
                    if 'q_rope_proj' in key or 'k_rope_proj' in key:
                        return True
            except Exception as exc:
                # Never swallow silently: a corrupt weight file would otherwise mis-detect RoPE.
                logger.warning("RoPE detection could not read %s: %s", weights_path, exc)

        # Try sharded formats
        for index_name in [SAFE_WEIGHTS_INDEX, WEIGHTS_INDEX_NAME]:
            index_path = pretrained_path / index_name
            if index_path.exists():
                try:
                    with open(index_path, 'r', encoding='utf-8') as f:
                        index = json.load(f)
                    for key in index.get('weight_map', {}).keys():
                        if 'q_rope_proj' in key or 'k_rope_proj' in key:
                            return True
                except Exception as exc:
                    logger.warning("RoPE detection could not read %s: %s", index_path, exc)

        return False

    @classmethod
    def _load_state_dict_from_path(cls, pretrained_path: Path) -> dict:
        """
        Load state dict from disk, handling both single-file and sharded formats.
        """
        # Try safetensors single file
        weights_path = pretrained_path / SAFE_WEIGHTS_NAME
        if weights_path.exists() and _SAFETENSORS_AVAILABLE:
            return _st_load(str(weights_path))

        # Try pickle single file
        weights_path = pretrained_path / WEIGHTS_NAME
        if weights_path.exists():
            return torch.load(weights_path, map_location='cpu', weights_only=True)

        # Try sharded safetensors
        index_path = pretrained_path / SAFE_WEIGHTS_INDEX
        if index_path.exists() and _SAFETENSORS_AVAILABLE:
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            shard_files = sorted(set(index["weight_map"].values()))
            state_dict = {}
            for shard_name in shard_files:
                shard_path = safe_join(pretrained_path, shard_name)
                shard_dict = _st_load(str(shard_path))
                state_dict.update(shard_dict)
            return state_dict

        # Try sharded pickle
        index_path = pretrained_path / WEIGHTS_INDEX_NAME
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            shard_files = sorted(set(index["weight_map"].values()))
            state_dict = {}
            for shard_name in shard_files:
                shard_path = safe_join(pretrained_path, shard_name)
                shard_dict = torch.load(shard_path, map_location='cpu', weights_only=True)
                state_dict.update(shard_dict)
            return state_dict

        raise FileNotFoundError(f"No weights found at {pretrained_path}")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """
        Load a pretrained KilatTransformer model with automatic:
        1. Config loading from checkpoint
        2. RoPE vs NoPE detection (backward compatibility)
        3. Weight tying restoration

        This method properly reads the config.json from the checkpoint and
        builds the model with the correct dimensions (n_embd, n_layer, etc.)

        Parameters
        ----------
        pretrained_model_name_or_path : str or Path
            Hugging Face model ID or local path.
        *args, **kwargs
            Additional arguments passed to the parent from_pretrained.

        Returns
        -------
        KilatTransformer
            Loaded model with proper configuration.
        """
        # Resolve path (download from Hub if needed)
        pretrained_path = Path(pretrained_model_name_or_path)

        if not pretrained_path.exists():
            try:
                from huggingface_hub import snapshot_download
                revision = kwargs.get('revision')
                enforce_revision_policy(str(pretrained_model_name_or_path), revision)
                logger.info(f"Downloading from Hugging Face Hub: {pretrained_model_name_or_path}")
                pretrained_path = Path(
                    snapshot_download(
                        str(pretrained_model_name_or_path),
                        revision=revision,
                        local_files_only=kwargs.get('local_files_only', False),
                    )
                )
            except ImportError:
                raise ImportError(
                    f"Path '{pretrained_path}' not found locally, "
                    "and huggingface_hub not installed. "
                    "Install with: pip install huggingface_hub"
                )

        # ===== STEP 1: Load config from checkpoint =====
        config_path = pretrained_path / CONFIG_NAME
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found at {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        logger.info(f"Loaded config from checkpoint: n_embd={config_dict.get('n_embd')}, "
                   f"n_layer={config_dict.get('n_layer')}, vocab_size={config_dict.get('vocab_size')}")

        # ===== STEP 2: Detect RoPE from weights =====
        detected_rope = cls._detect_rope_from_weights(pretrained_path)
        logger.info(f"Detected from weights: use_rope={detected_rope}")

        # ===== STEP 3: Inject missing fields =====
        config_dict['use_rope'] = detected_rope
        if 'rope_head_dim' not in config_dict:
            n_embd = config_dict.get('n_embd', 512)
            n_head = config_dict.get('n_head', 8)
            head_dim = n_embd // n_head
            config_dict['rope_head_dim'] = head_dim // 2
        if 'rope_base' not in config_dict:
            config_dict['rope_base'] = 10000.0
        if 'ff_mult' not in config_dict:
            hidden_dim = config_dict.get('ffn_hidden_dim', None)
            if hidden_dim:
                n_embd = config_dict.get('n_embd', 512)
                config_dict['ff_mult'] = hidden_dim / n_embd
            else:
                config_dict['ff_mult'] = 8 / 3

        # ===== STEP 4: Create config object =====
        config = cls.config_class.from_dict(config_dict)

        # ===== STEP 5: Build model with the config from checkpoint =====
        model = cls(config)

        # ===== STEP 6: Load state_dict from disk =====
        state_dict = cls._normalize_state_dict_keys(
            cls._load_state_dict_from_path(pretrained_path)
        )

        # ===== STEP 7: Load with strict=False =====
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        if missing:
            # Filter out tied weights from missing keys (they're expected)
            tied_keys = set(model._tied_weights_keys.keys()) | set(
                model._tied_weights_keys.values()
            )
            missing_filtered = [k for k in missing if k not in tied_keys]
            if missing_filtered:
                logger.warning(
                    f"Missing keys (may affect functionality): {missing_filtered[:10]}..."
                )
        if unexpected:
            logger.warning(f"Unexpected keys (ignored): {unexpected[:10]}...")

        # ===== STEP 8: Restore weight tying =====
        if config.tie_word_embeddings:
            if model.lm_head.weight is not model.wte.weight:
                warnings.warn(
                    "lm_head.weight not tied to wte.weight. "
                    "Automatically restoring weight tying...",
                    UserWarning,
                    stacklevel=2
                )
                model.lm_head.weight = model.wte.weight
                logger.info("Weight tying restored successfully")

        # ===== STEP 9: Log final status =====
        if config.use_rope:
            logger.info("✅ Model loaded in RoPE mode (positional encoding ENABLED)")
        else:
            logger.info("✅ Model loaded in NoPE mode (positional encoding DISABLED)")

        return model

    def get_input_embeddings(self) -> nn.Embedding:
        """Return input embedding layer for HF generation pipeline compatibility."""
        return self.wte

    def set_input_embeddings(self, value: nn.Embedding):
        """Replace input embeddings while preserving weight tying."""
        self.wte = value
        self.lm_head.weight = value.weight

    def get_output_embeddings(self) -> nn.Linear:
        """Return output embedding layer (LM head) for HF compatibility."""
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear):
        """Replace output embeddings while preserving weight tying."""
        self.lm_head = new_embeddings

    @staticmethod
    def _resolve_rope_cache_args(
        x: torch.Tensor,
        past_key_values: Any,
    ) -> Tuple[Optional[int], torch.dtype]:
        """Resolve shared past_seq_len (None if layers disagree) and active autocast dtype."""
        dev_type = x.device.type
        try:
            is_amp = torch.is_autocast_enabled(dev_type)
        except TypeError:
            is_amp = torch.is_autocast_enabled() if dev_type == "cuda" else False

        if is_amp:
            if hasattr(torch, "get_autocast_dtype"):
                rope_dtype = torch.get_autocast_dtype(dev_type)
            else:
                rope_dtype = torch.get_autocast_gpu_dtype()
        else:
            rope_dtype = x.dtype

        if all(c is None for c in past_key_values):
            return 0, rope_dtype

        explicit_lens = {
            int(getattr(c, "seq_len"))
            for c in past_key_values
            if c is not None and getattr(c, "seq_len", None) is not None
        }
        has_untracked = any(
            c is not None and getattr(c, "seq_len", None) is None for c in past_key_values
        )
        if not has_untracked and len(explicit_lens) == 1:
            return next(iter(explicit_lens)), rope_dtype
        return None, rope_dtype

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        past_key_values: Optional[Tuple] = None,
        use_cache: Optional[bool] = None,
        return_logits: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple[torch.Tensor, ...], CausalLMOutputWithPast]:
        """
        Forward pass for causal language modeling.

        Parameters
        ----------
        input_ids : torch.Tensor
            (B, N) LongTensor of token indices.
        labels : Optional[torch.Tensor]
            (B, N) LongTensor for loss computation.
        return_dict : Optional[bool]
            Whether to return CausalLMOutputWithPast or a tuple.
        past_key_values : Optional[Tuple]
            Caches from previous forward calls for incremental decoding.
        use_cache : Optional[bool]
            If True, returns `past_key_values` for incremental decoding.
        **kwargs : dict
            Absorbs extra arguments from HF Trainer.

        Returns
        -------
        Union[Tuple, CausalLMOutputWithPast]
            Model output with loss, logits, and past_key_values if use_cache=True.
        """
        if past_key_values is None and "cache" in kwargs:
            past_key_values = kwargs.pop("cache")
        return_dict = return_dict if return_dict is not None else self.config.return_dict
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if self.training and self.is_gradient_checkpointing and use_cache:
            logger.warning("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.")
            use_cache = False

        validate_tensor_rank(input_ids, 2, "input_ids")

        # Embed and apply dropout. Under BF16 autocast, keep the residual stream in BF16
        # (same 8-bit exponent as FP32, zero overflow risk, cuts residual HBM bandwidth 2x).
        # Under FP16 autocast (e.g. T4), keep FP32 residual stream and let RMSNorm cast down.
        x = self.drop(self.wte(input_ids))
        if resolve_amp_dtype(x) == torch.bfloat16 and x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)

        # Prepare per‑layer cache list
        if past_key_values is None or not isinstance(past_key_values, (tuple, list)):
            past_key_values = [None] * self.config.n_layer
        else:
            if len(past_key_values) != self.config.n_layer:
                raise ValueError(
                    f"past_key_values length ({len(past_key_values)}) does not match "
                    f"number of layers ({self.config.n_layer})"
                )

        # Compute shared model-level RoPE (cos, sin) once for all MLA layers
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if self._rope_cache is not None:
            past_seq_len, rope_dtype = self._resolve_rope_cache_args(x, past_key_values)
            if past_seq_len is not None:
                rope_cos_sin = self._rope_cache.get(
                    seq_len=x.shape[1],
                    offset=past_seq_len,
                    device=x.device,
                    dtype=rope_dtype,
                )

        # Pass through transformer blocks
        total_aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        has_moe = False
        present_key_values = []

        for i, block in enumerate(self.layers):
            grad_ckpt = getattr(block, "gradient_checkpointing", False)
            if self.training and bool(grad_ckpt):
                ckpt_fn = (
                    grad_ckpt
                    if callable(grad_ckpt)
                    else lambda fn, *a: torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=False)
                )
                x, layer_aux_loss, layer_present = ckpt_fn(
                    block.__call__,
                    x,
                    None,
                    False,
                    rope_cos_sin,
                )
            else:
                x, layer_aux_loss, layer_present = block(
                    x,
                    past_key_values=past_key_values[i] if past_key_values else None,
                    use_cache=use_cache,
                    rope_cos_sin=rope_cos_sin,
                )
            if layer_aux_loss is not None:
                total_aux_loss = total_aux_loss + layer_aux_loss
                has_moe = True
            if use_cache:
                present_key_values.append(layer_present)

        if use_cache:
            present_key_values = tuple(present_key_values)
        else:
            present_key_values = None

        # Final norm + LM head / chunked loss
        x = self.ln_f(x)
        want_logits = True if return_logits is None else bool(return_logits)
        debug_nan = bool(getattr(self.config, "debug_nan_checks", False))
        use_chunked_ce = (labels is not None) and (not want_logits) and (not debug_nan)

        loss = None
        ce_loss_val: Optional[torch.Tensor] = None
        logits: Optional[torch.Tensor] = None

        if use_chunked_ce:
            assert labels is not None
            loss_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            z_loss_coef = float(getattr(self.config, "z_loss_coef", 0.0))
            ce_plus_z, ce_loss_up, z_loss_up, nll_sum, valid_tokens = chunked_linear_cross_entropy(
                x,
                self.lm_head.weight,
                labels,
                z_loss_coef=z_loss_coef,
            )
            ce_loss_val = ce_loss_up
            total_loss = ce_plus_z + total_aux_loss.to(loss_dtype) if has_moe else ce_plus_z
            loss = total_loss if x.dtype == torch.float64 else total_loss.to(torch.float32)

            self._last_loss_breakdown = {
                "ce_loss": ce_loss_up,
                "nll_sum": nll_sum,
                "valid_tokens": valid_tokens,
                "aux_loss": total_aux_loss.detach(),
                "z_loss": z_loss_up,
            }
        else:
            logits = self.lm_head(x)
            if debug_nan:
                validate_finite_tensor(logits, "Logits Output")

            if labels is not None:
                shift_logits = logits[..., :-1, :]
                shift_labels = labels[..., 1:]
                loss_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
                flat_logits = shift_logits.reshape(-1, shift_logits.size(-1)).to(loss_dtype)
                flat_labels = shift_labels.reshape(-1)

                # Safe sum / clamp(min=1) avoids 0/0 -> NaN on all-(-100) micro-batches with zero GPU sync
                nll_sum = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum")
                valid_tokens = (flat_labels != -100).sum()
                safe_denom = valid_tokens.clamp(min=1).to(loss_dtype)
                ce_loss_up = nll_sum / safe_denom

                z_loss_coef = float(getattr(self.config, "z_loss_coef", 0.0))
                if z_loss_coef > 0.0:
                    log_z = torch.logsumexp(flat_logits, dim=-1)
                    active_mask = (flat_labels != -100).to(loss_dtype)
                    z_loss_up = z_loss_coef * ((log_z.pow(2) * active_mask).sum() / safe_denom)
                else:
                    z_loss_up = ce_loss_up * 0.0

                ce_loss_val = ce_loss_up.to(logits.dtype) if logits.dtype == torch.float64 else ce_loss_up
                total_loss = ce_loss_up + z_loss_up
                if has_moe:
                    total_loss = total_loss + total_aux_loss.to(loss_dtype)
                loss = total_loss if logits.dtype == torch.float64 else total_loss.to(torch.float32)

                self._last_loss_breakdown = {
                    "ce_loss": ce_loss_up.detach(),
                    "nll_sum": nll_sum.detach(),
                    "valid_tokens": valid_tokens.detach(),
                    "aux_loss": total_aux_loss.detach(),
                    "z_loss": z_loss_up.detach(),
                }
            else:
                self._last_loss_breakdown = None

        # Return format
        if not return_dict:
            output = (logits,)
            if use_cache:
                output = output + (present_key_values,)
            if loss is not None:
                output = (loss,) + output
            return output

        out_obj = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
            **{_CAUSAL_LM_CACHE_KEY: present_key_values},
        )
        out_obj.ce_loss = ce_loss_val.detach() if ce_loss_val is not None else None  # type: ignore[attr-defined]
        out_obj.aux_loss = total_aux_loss.detach() if has_moe else None  # type: ignore[attr-defined]
        return out_obj

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        **override_kwargs: Any,
    ) -> "KilatTransformer":
        """
        Instantiate a KilatTransformer from a canonical preset name, YAML preset, or file path.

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
            **override_kwargs: Hyperparameter overrides passed to KilatConfig or model transfer (.to()).
        """
        device = override_kwargs.pop("device", None)
        dtype = override_kwargs.pop("dtype", override_kwargs.pop("torch_dtype", None))
        cfg = KilatConfig.from_preset(preset_name, **override_kwargs)
        model = cls(cfg)
        if device is not None or dtype is not None:
            model = model.to(device=device, dtype=dtype)
        return model
