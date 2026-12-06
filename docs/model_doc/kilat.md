# Kilat (`KilatTransformer`)

## Overview

`KilatTransformer` (`kilat.models.transformer.KilatTransformer`) is a causal language model designed for memory-efficient training from scratch and long-context inference. Each block combines:

- **Global Exponential Decay** — linear-time recurrent scan with constant inference state per layer (Triton chunked kernel on CUDA, exact PyTorch fallback on CPU).
- **Latent Multi-Head Attention (MLA)** — compresses keys and values into a shared low-rank latent (`latent_dim`, default `n_embd // 4`) with optional decoupled RoPE (`use_rope=True`, `rope_head_dim`).
- **Feed-Forward Networks (`ffn_mode`)** — supports `"dense"`, `"swiglu"`, or `"moe"` (DeepSeekMoE with routed experts, optional shared experts `num_shared_experts`, fine-grained segmentation `fine_grained_factor`, and auxiliary-loss-free bias balancing via `router_balance_mode="bias_free"`).

### Layer Routing Patterns (`recall_pattern`)

- `"macro_synergy"` (default): alternates full Global Decay layers and full Latent MLA layers across depth. Used in `configs/pretrain_moe_150m.yaml` and the released 150M model.
- `"uniform"`: splits heads within every layer according to `recall_ratio` (fraction of heads routed to MLA).
- `"custom"`: explicit per-layer MLA ratios supplied via `recall_ratios=[...]` (length must equal `n_layer`).

## Saving, Loading & Forward Pass

```python
import torch
from kilat import KilatConfig, KilatTransformer

config = KilatConfig(
    vocab_size=32000,
    n_embd=384,
    n_layer=12,
    n_head=6,
    recall_pattern="macro_synergy",
    use_rope=True,
    rope_head_dim=32,
    ffn_mode="moe",
    num_experts=8,
    active_experts=2,
    num_shared_experts=1,
    router_balance_mode="bias_free",
)

model = KilatTransformer(config)

# Save in Hugging Face layout (config.json + model.safetensors)
model.save_pretrained("./my_kilat_model")

# Reload from local directory (loads with weights_only=True / safetensors)
reloaded = KilatTransformer.from_pretrained("./my_kilat_model")

input_ids = torch.randint(0, config.vocab_size, (2, 64))
outputs = reloaded(input_ids=input_ids, labels=input_ids, return_logits=False)
print("Loss:", outputs.loss.item())
```

> [!TIP]
> Passing `return_logits=False` during training with `labels` avoids materializing the full `(B, N, V)` logits tensor by using Kilat's chunked linear cross-entropy path, substantially reducing peak VRAM.

## `KilatConfig`

`class kilat.configs.model_config.KilatConfig(...)`

Inherits from `BaseConfig` (`model_type = "kilat_transformer"`). Validates structural invariants at construction time (`n_embd % n_head == 0`, `active_experts <= num_experts`, even `rope_head_dim <= head_dim` when `use_rope=True`, and `tie_word_embeddings=False` when `init_scheme="width_scaled"`).

### Core Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `vocab_size` | `int` | `32000` | Vocabulary size. |
| `n_embd` | `int` | `768` | Embedding / hidden dimension (aliases: `d_model`, `hidden_size`). Must be divisible by `n_head`. |
| `n_layer` | `int` | `12` | Number of transformer blocks (aliases: `n_layers`, `num_hidden_layers`). |
| `n_head` | `int` | `12` | Number of attention heads (aliases: `n_heads`, `num_attention_heads`). |
| `recall_ratio` | `float` | `0.5` | Fraction of heads assigned to Latent MLA in `"uniform"` mode. |
| `recall_pattern` | `Literal["uniform", "macro_synergy", "custom"]` | `"macro_synergy"` | Routing strategy between Global Decay and Latent MLA. |
| `use_rope` | `bool` | `False` | Enables decoupled RoPE on the MLA recall path. |
| `ffn_mode` | `Literal["dense", "moe", "swiglu"]` | `"moe"` | Feed-forward block implementation. |
| `pad_token_id` | `int` | `0` | Padding token ID. |
| `bos_token_id` | `int` | `1` | Beginning-of-sequence token ID. |
| `eos_token_id` | `int` | `2` | End-of-sequence token ID. |

### Architecture, MoE & Initialization Options (`**kwargs`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `recall_ratios` | `Optional[list[float]]` | `None` | Per-layer MLA ratios when `recall_pattern="custom"`. |
| `latent_dim` | `Optional[int]` | `None` (`n_embd // 4`) | Compressed joint K/V latent dimension for MLA. |
| `q_lora_rank` | `Optional[int]` | `None` | Optional low-rank query compression rank for MLA. |
| `rope_head_dim` | `Optional[int]` | `None` (`head_dim // 2`) | Rotary head dimension when `use_rope=True` (must be even and `<= head_dim`). |
| `rope_base` | `float` | `10000.0` | Base frequency for RoPE. |
| `yarn_scale` | `Optional[float]` | `None` | Optional YaRN context-extension scaling factor. |
| `yarn_base_seq_len` | `int` | `4096` | Base context length for YaRN scaling. |
| `num_experts` | `int` | `8` | Total routed experts when `ffn_mode="moe"`. |
| `active_experts` | `int` | `2` | Top-k routed experts activated per token (`<= num_experts`). |
| `num_shared_experts` | `int` | `0` | Always-active shared experts (DeepSeekMoE). Only valid when `ffn_mode="moe"`. |
| `fine_grained_factor` | `int` | `1` | Fine-grained expert segmentation factor. |
| `router_balance_mode` | `Literal["aux_loss", "bias_free"]` | `"aux_loss"` | Load-balancing mode for MoE routing. |
| `aux_loss_coef` | `float` | `0.01` | Auxiliary load-balancing loss coefficient (`router_balance_mode="aux_loss"`). |
| `bias_update_speed` | `float` | `1e-3` | Dynamic bias update rate (`router_balance_mode="bias_free"`). |
| `tie_word_embeddings` | `bool` | `True` | Tie input embedding (`wte`) and output `lm_head` weights. |
| `init_scheme` | `Literal["gpt2", "width_scaled"]` | `"gpt2"` | Initialization scheme (`width_scaled` requires `tie_word_embeddings=False`). |
| `use_cache` | `bool` | `False` | Default `use_cache` behavior in `forward()`. |

## `KilatTransformer`

`class kilat.models.transformer.KilatTransformer(config: KilatConfig)`

Inherits from `KilatPreTrainedModel` and `GenerationMixin`.

### `forward`

```python
def forward(
    self,
    input_ids: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    return_dict: Optional[bool] = None,
    past_key_values: Optional[Tuple] = None,
    use_cache: Optional[bool] = None,
    return_logits: Optional[bool] = None,
    **kwargs,
) -> Union[Tuple[torch.Tensor, ...], CausalLMOutputWithPast]
```

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `input_ids` | `torch.Tensor` | `(batch_size, seq_len)` `LongTensor` of input token IDs (rank-2 validated). |
| `labels` | `Optional[torch.Tensor]` | `(batch_size, seq_len)` `LongTensor` for causal LM loss (`-100` masked out). |
| `return_dict` | `Optional[bool]` | If `True`, returns `CausalLMOutputWithPast`; otherwise a tuple. Defaults to `config.return_dict`. |
| `past_key_values` | `Optional[Tuple]` | Per-layer hybrid caches from previous decoding steps (length must equal `config.n_layer`). |
| `use_cache` | `Optional[bool]` | If `True`, returns updated `past_key_values` (automatically forced `False` when gradient checkpointing is active during training). |
| `return_logits` | `Optional[bool]` | Controls whether full `(B, N, V)` logits are materialized when `labels` is supplied. |

**Returns:** `CausalLMOutputWithPast` (or tuple) with `.loss` (when `labels` is provided), `.logits`, and `.past_key_values` (when `use_cache=True`).
