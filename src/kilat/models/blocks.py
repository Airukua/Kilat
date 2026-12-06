import torch
import torch.nn as nn
from typing import Any, Literal, Optional, Tuple
from .attention import KilatAttention, KilatAttentionRoPE
from .ffn import FeedForward
from .norm import RMSNorm

# RMSNorm is imported from .norm for modularity and re-exported here for compatibility
__all__ = ["RMSNorm", "Block"]


class Block(nn.Module):
    """
    Pre‑norm transformer block with fused attention and RMSNorm.

    This block creates a :class:`KilatAttention` or :class:`KilatAttentionRoPE`
    module internally and a :class:`FeedForward` module (dense SwiGLU or
    Mixture‑of‑Experts) and applies the standard residual scheme:

        x = x + attn(rms1(x))
        x = x + ffn(rms2(x))

    When the FFN is in MoE mode, an auxiliary load‑balancing loss is returned.

    Incremental Decoding Support
    ----------------------------
    The block acts as a pass-through for KV-cache: it receives cached states
    from previous steps via ``past_key_values`` and returns updated states
    via ``present_key_values``. The FFN path does NOT participate in caching
    because it's a position-wise operation with no inter-token dependencies.
    
    Cache flow through the block:
        Input:  x, past_key_values
        Step 1: norm_x = rms1(x)                           [stateless]
        Step 2: attn_out, present_kv = attn(norm_x, ...)   [stateful, produces cache]
        Step 3: x = x + attn_out                            [residual, stateless]
        Step 4: ffn_out, aux = mlp(rms2(x))                [stateless]
        Step 5: x = x + dropout(ffn_out)                   [residual, stateless]
        Output: x, aux_loss, present_key_values

    The auxiliary loss from MoE layers is accumulated across blocks during
    training. During incremental decoding, MoE routing operates independently
    on each token — no state tracking needed.

    Design Decisions
    ----------------
    1. **Pre-norm architecture**: Normalization BEFORE each sublayer (attention,
       FFN), NOT after. This is the modern standard (GPT-3+, LLaMA, Mistral)
       because:
       - More stable training: gradients flow through residual paths without
         normalization in the way
       - Allows larger learning rates without divergence
       - The identity-path gradient is unimpeded, preventing vanishing gradients

    2. **Separate RMSNorm per sublayer**: ``rms1`` for attention, ``rms2`` for
       FFN. Each sublayer gets its own learnable scale parameter, allowing the
       model to adjust the magnitude of inputs to attention vs. FFN independently.
       Shared RMSNorm would couple these two very different operations.

    3. **Residual dropout only on FFN branch**: Dropout is applied only after
       the FFN, not after attention. This follows the convention that attention
       benefits less from regularization (the softmax already provides implicit
       regularization via the attention distribution), while the larger-capacity
       FFN benefits more from dropout. If ``resid_drop=0``, this is a no-op
       (nn.Identity) to avoid unnecessary computation.

    4. **No dropout on attention residual**: The attention path already has
       ``attn_drop`` inside the module. Adding residual dropout would double-count
       regularization and potentially harm gradient flow through the critical
       attention pathway.

    5. **Auxiliary loss return**: For MoE FFNs, the block returns the auxiliary
       loss alongside the output. The loss is accumulated across all blocks in
       the main model's forward pass and added to the primary language modeling
       loss. For dense FFNs, returns ``None`` — the trainer can safely sum
       only non-None values. During incremental decoding, the auxiliary loss is
       ignored (MoE routing still operates but without loss computation).

    Normalization layers are **RMSNorm** (not LayerNorm), which is more
    memory‑efficient and widely adopted in recent LLMs.

    Example usage (dense FFN, training)::

        >>> block = Block(n_embd=512, n_head=8, ffn_mode='dense')
        >>> x = torch.randn(2, 128, 512)
        >>> out, aux_loss, cache = block(x)
        >>> print(out.shape)   # torch.Size([2, 128, 512])
        >>> print(aux_loss)    # None
        >>> print(cache)       # None (use_cache=False by default)

    Example usage (MoE FFN, incremental decoding)::

        >>> block = Block(n_embd=512, n_head=8, ffn_mode='moe',
        ...               num_experts=8, active_experts=2, aux_loss_coef=0.01)
        >>> x = torch.randn(2, 1, 512)  # Single new token
        >>> cache = load_cache()  # From previous step
        >>> out, aux_loss, new_cache = block(x, past_key_values=cache, use_cache=True)
        >>> print(out.shape)      # torch.Size([2, 1, 512])
        >>> print(new_cache)      # Updated cache for next step
    """

    def __init__(
        self,
        config: Optional[Any] = None,
        n_embd: Optional[int] = None,
        n_head: Optional[int] = None,
        # ---------- Attention parameters ----------
        recall_ratio: float = 0.5,
        latent_dim: Optional[int] = None,
        q_lora_rank: Optional[int] = None,
        use_fusion_gate: bool = False,
        attn_drop: float = 0.0,
        use_rope: bool = False,
        ffn_mode: Literal["dense", "moe"] = "dense",
        layer_recall_ratio: Optional[float] = None,
        **kwargs: Any,
    ):
        """
        Initialise Pre-Norm Transformer Block from either a full ``KilatConfig``
        (single-source-of-truth) or legacy keyword arguments.
        """
        super().__init__()

        rope_head_dim: Optional[int] = kwargs.pop("rope_head_dim", None)
        rope_base: float = kwargs.pop("rope_base", 10000.0)
        ff_mult: float = kwargs.pop("ff_mult", 8 / 3)
        ffn_dropout: float = kwargs.pop("ffn_dropout", 0.0)
        num_experts: int = kwargs.pop("num_experts", 8)
        active_experts: int = kwargs.pop("active_experts", 2)
        num_shared_experts: int = kwargs.pop("num_shared_experts", 2)
        fine_grained_factor: int = kwargs.pop("fine_grained_factor", 1)
        aux_loss_coef: float = kwargs.pop("aux_loss_coef", 0.01)
        device_balance_coef: float = kwargs.pop("device_balance_coef", 0.0)
        router_balance_mode: Literal["aux_loss", "bias_free"] = kwargs.pop("router_balance_mode", "aux_loss")
        bias_update_speed: float = kwargs.pop("bias_update_speed", 1e-3)
        resid_drop: float = kwargs.pop("resid_drop", 0.0)
        debug_nan_checks: bool = kwargs.pop("debug_nan_checks", False)

        yarn_scale = None
        yarn_base_seq_len = 4096
        if config is not None:
            n_embd = int(config.n_embd)
            n_head = int(config.n_head)
            recall_ratio = float(config.recall_ratio)
            latent_dim = config.latent_dim
            q_lora_rank = getattr(config, "q_lora_rank", None)
            use_fusion_gate = bool(getattr(config, "use_fusion_gate", False))
            attn_drop = float(config.attn_drop)
            use_rope = bool(getattr(config, "use_rope", False))
            rope_head_dim = getattr(config, "rope_head_dim", None)
            rope_base = float(getattr(config, "rope_base", 10000.0))
            yarn_scale = getattr(config, "yarn_scale", None)
            yarn_base_seq_len = int(getattr(config, "yarn_base_seq_len", 4096))
            ffn_mode = config.ffn_mode
            ff_mult = float(getattr(config, "ff_mult", 8 / 3))
            ffn_dropout = float(config.ffn_dropout)
            num_experts = int(config.num_experts)
            active_experts = int(config.active_experts)
            num_shared_experts = int(getattr(config, "num_shared_experts", 2))
            fine_grained_factor = int(getattr(config, "fine_grained_factor", 1))
            aux_loss_coef = float(config.aux_loss_coef)
            device_balance_coef = float(getattr(config, "device_balance_coef", 0.0))
            router_balance_mode = getattr(config, "router_balance_mode", "aux_loss")
            bias_update_speed = float(getattr(config, "bias_update_speed", 1e-3))
            resid_drop = float(config.resid_drop)
            debug_nan_checks = bool(getattr(config, "debug_nan_checks", False))

        if layer_recall_ratio is not None:
            recall_ratio = float(layer_recall_ratio)

        if n_embd is None or n_head is None:
            raise ValueError("Block requires either `config` or both `n_embd` and `n_head`.")

        self.rms1 = RMSNorm(n_embd)
        self.rms2 = RMSNorm(n_embd)

        if use_rope:
            self.attn: nn.Module = KilatAttentionRoPE(
                n_embd=n_embd,
                n_head=n_head,
                recall_ratio=recall_ratio,
                latent_dim=latent_dim,
                q_lora_rank=q_lora_rank,
                use_fusion_gate=use_fusion_gate,
                attn_drop=attn_drop,
                rope_head_dim=rope_head_dim,
                rope_base=rope_base,
                yarn_scale=yarn_scale,
                yarn_base_seq_len=yarn_base_seq_len,
            )
        else:
            self.attn = KilatAttention(
                n_embd=n_embd,
                n_head=n_head,
                recall_ratio=recall_ratio,
                latent_dim=latent_dim,
                q_lora_rank=q_lora_rank,
                use_fusion_gate=use_fusion_gate,
                attn_drop=attn_drop,
            )

        self.mlp = FeedForward(
            dim=n_embd,
            mode=ffn_mode,
            ff_mult=ff_mult,
            dropout=ffn_dropout,
            num_experts=num_experts,
            num_shared_experts=num_shared_experts,
            active_experts=active_experts,
            fine_grained_factor=fine_grained_factor,
            aux_loss_coef=aux_loss_coef,
            device_balance_coef=device_balance_coef,
            router_balance_mode=router_balance_mode,
            bias_update_speed=bias_update_speed,
            debug_nan_checks=debug_nan_checks,
        )

        self.resid_drop = nn.Dropout(resid_drop) if resid_drop > 0 else nn.Identity()
        self.use_rope = use_rope
        self.gradient_checkpointing: Any = False
        self.recompute_modules: set[str] = set()

    def forward(
        self,
        x: torch.Tensor,
        past_key_values: Optional[Tuple] = None,
        use_cache: bool = False,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple]]:
        """
        Forward pass with pre-norm, residual connections, and KV-cache support.

        The pre-norm pattern (norm before sublayer, add residual after)
        ensures that the residual stream carries "clean" representations
        while the sublayers work on normalized inputs. This is the reverse
        of the original Transformer's post-norm design and has become
        standard for large model training.

        Cache Management
        ---------------
        The block acts as a thin wrapper around KilatAttention for cache
        management. It does NOT modify or inspect the cache — it simply
        passes it through. This separation of concerns keeps the block
        focused on the residual structure while the attention module
        handles all cache logic.

        The FFN path produces an auxiliary loss in MoE mode. During
        incremental decoding, this loss is still produced but typically
        ignored by the caller (who only needs the output and cache).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, N, n_embd). For incremental decoding,
            N=1 (single new token).
        past_key_values : Optional[Tuple]
            Cached attention states from previous forward pass, or None
            for the first step or full-sequence processing.
        use_cache : bool
            If True, the attention module will return updated cache alongside
            its output. Should be False during training, True during generation.

        Returns
        -------
        Tuple containing:
            - **output**: Tensor of shape (B, N, n_embd). The transformed
              representation after attention, FFN, and residual connections.
            - **aux_loss**: Scalar tensor if FFN is MoE (routed experts active),
              else None. During generation, this is typically ignored.
            - **present_key_values**: Updated cache tuple if use_cache=True,
              else None. Contains the attention module's cache for the next
              incremental step.
        """
        # -----------------------------------------------------------------
        # ATTENTION RESIDUAL PATH
        # -----------------------------------------------------------------
        # The attention sublayer is the ONLY stateful component.
        # 1. Apply RMSNorm (pre-norm) — stateless, works on any sequence length
        # 2. Run attention with cache — produces output and optionally new cache
        # 3. Add to residual stream — preserves identity path for gradient flow
        #
        # The attention module returns either:
        # - use_cache=False: just the output tensor
        # - use_cache=True: (output, cache_tuple)
        def _run_attn(hidden: torch.Tensor) -> Any:
            normed = self.rms1(hidden)
            if rope_cos_sin is not None and self.use_rope:
                return self.attn(
                    normed,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    rope_cos_sin=rope_cos_sin,
                )
            return self.attn(
                normed,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )

        if self.training and torch.is_grad_enabled() and not use_cache and "attn" in self.recompute_modules:
            attn_out = torch.utils.checkpoint.checkpoint(_run_attn, x, use_reentrant=False)
        else:
            attn_out = _run_attn(x)
        
        # Unpack attention output based on whether caching is enabled.
        # This conditional maintains backward compatibility: existing training
        # code that doesn't pass use_cache will still work because the default
        # is False, and the attention module returns just the tensor.
        if use_cache:
            attn_output, present_key_values = attn_out
        else:
            attn_output = attn_out
            present_key_values = None
            
        # Residual connection: add attention output to the input.
        # The residual stream (x) accumulates information from all layers,
        # while the attention sublayer contributes context-dependent features.
        x = x + attn_output

        # -----------------------------------------------------------------
        # FFN RESIDUAL PATH
        # -----------------------------------------------------------------
        # The FFN sublayer is stateless — each position is processed
        # independently with no cross-position dependencies. This means:
        # - No cache is needed or produced
        # - Incremental decoding only processes the new token(s)
        # - MoE routing operates independently per token
        #
        # 1. Apply RMSNorm (separate from attention norm)
        # 2. Run feed-forward network (dense or MoE)
        # 3. Apply residual dropout (only during training)
        # 4. Add to residual stream
        if self.training and torch.is_grad_enabled() and "mlp" in self.recompute_modules:
            ffn_out, aux_loss = torch.utils.checkpoint.checkpoint(
                lambda hidden: self.mlp(self.rms2(hidden)), x, use_reentrant=False
            )
        else:
            ffn_out, aux_loss = self.mlp(self.rms2(x))
        x = x + self.resid_drop(ffn_out)

        # Return output, auxiliary loss, and optionally the updated cache.
        # The cache is None during training to avoid unnecessary memory usage.
        return x, aux_loss, present_key_values