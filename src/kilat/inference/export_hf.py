#!/usr/bin/env python3
"""
Convert KilatTransformer checkpoint to Hugging Face compatible format.

WHY THIS CONVERTER EXISTS:
    KilatTrainer saves checkpoints in a custom format that includes:
    - Model weights (via save_pretrained for HF compatibility)
    - Training state (optimizer, scheduler, scaler, callback states)
    - Configuration (YAML or JSON)
    - Tokenizer files (for local/custom tokenizers)

    This converter extracts the pure model weights AND tokenizer, saving them
    in a format that Hugging Face's transformers library can load directly via
    `AutoModel.from_pretrained()` and `AutoTokenizer.from_pretrained()`.
    This eliminates the dependency on Kilat's training code for inference.

CONVERSION STRATEGY:
    The converter follows a priority-based approach to handle diverse checkpoint formats:

    Priority 1: Use user-provided config file (most reliable, user knows best)
    Priority 2: Infer config from checkpoint/config.yaml (human-readable)
    Priority 3: Infer config from checkpoint/config.json (HF standard)
    Priority 4: Infer config from training_args.json (may contain model hyperparams)
    Priority 5: Fall back to default KilatConfig (last resort, may not work)

    For weights:
    Priority 1: model.safetensors (recommended, secure, faster)
    Priority 2: pytorch_model.bin (standard HF format)
    Priority 3: training_state.pt (Kilat trainer format with model_state_dict)

    For tokenizer:
    Priority 1: tokenizer files in checkpoint directory (saved by KilatTrainer)
    Priority 2: tokenizer_config.json in checkpoint (reference to Hub tokenizer)
    Priority 3: Create from config.tokenizer_name_or_path (fallback)

ERROR HANDLING PHILOSOPHY:
    - Never crash silently: always provide actionable error messages
    - Fail gracefully: try all possible fallbacks before giving up
    - Provide troubleshooting guidance: tell users what to do when something fails
    - Use strict=False by default: allow conversion even with minor mismatches
    - Log warnings for suspicious but non-fatal issues

Assumptions:
    - The checkpoint directory contains at least one valid weight file
    - The model architecture matches the configuration (same vocab_size, n_embd, etc.)
    - For weight tying, lm_head.weight may be missing and should be copied from wte.weight
    - Tokenizer may be saved in checkpoint (spm.model, tokenizer_config.json, or HF files)

Edge Cases Handled:
    - DDP training prefixes ('module.') are automatically stripped
    - Tied weights (lm_head = wte) are resolved automatically
    - Missing config files fall back to defaults with warning
    - Corrupted weight files raise specific errors with recovery suggestions
    - CUDA memory errors suggest using CPU instead
    - Device-side assert errors point to vocabulary size mismatch
    - Tokenizer from Hub vs local tokenizer

Performance:
    - Model is loaded on CPU by default to avoid GPU memory issues
    - Validation forward pass uses small dummy input (10 tokens) for quick check
    - Safe tensors format is used when available for faster loading

Example Usage:
    # Basic conversion (infer config from checkpoint)
    python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model

    # With explicit config file (recommended for reproducibility)
    python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model --config ./configs/model.yaml

    # Debug mode with verbose logging
    python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model -v

    # Skip validation for faster conversion (trust that model works)
    python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model --skip-validation
"""

import argparse
import json
import logging
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Optional, Dict, Any, Union, Tuple

import torch
import yaml

from kilat.configs.model_config import KilatConfig
from kilat.models.transformer import KilatTransformer

logger = logging.getLogger(__name__)

TOKENIZER_CONFIG_NAME = "tokenizer_config.json"
END_OF_TEXT_TOKEN = "<|endoftext|>"  # noqa: S105
KEY_MISSING_KEYS = "missing_keys"
KEY_UNEXPECTED_KEYS = "unexpected_keys"
KEY_CONFIG_SOURCE = "config_source"
KEY_TOKENIZER_COPIED = "tokenizer_copied"
KEY_PAD_TOKEN_ID = "pad_token_id"  # noqa: S105
KEY_EOS_TOKEN_ID = "eos_token_id"  # noqa: S105
KEY_BOS_TOKEN_ID = "bos_token_id"  # noqa: S105
ACTION_STORE_TRUE = "store_true"


# ============================================================================
# Custom Exceptions
# ============================================================================


class ConversionError(Exception):
    """Base exception for conversion errors."""

    pass


class ConfigNotFoundError(ConversionError):
    """Raised when configuration file is not found."""

    pass


class WeightFileNotFoundError(ConversionError):
    """Raised when weight file is not found in checkpoint directory."""

    pass


class WeightLoadingError(ConversionError):
    """Raised when weight loading fails with specific details."""

    pass


class ValidationError(ConversionError):
    """Raised when model validation fails after loading."""

    pass


# ============================================================================
# Tokenizer Handling (NEW)
# ============================================================================


def copy_tokenizer_from_checkpoint(
    checkpoint_dir: Path,
    output_dir: Path,
    config: KilatConfig,
) -> bool:
    """
    Copy tokenizer files from checkpoint to output directory.

    WHY: When users save checkpoints with KilatTrainer, tokenizer files may be
    saved alongside the model (for local/custom tokenizers) or referenced via
    config (for Hub tokenizers). This function copies the tokenizer files to
    the output directory so the converted model is self-contained.

    Priority:
        1. If tokenizer files exist in checkpoint (spm.model, tokenizer.json, etc.)
        2. If tokenizer_config.json exists with reference to Hub tokenizer
        3. Skip (tokenizer will be loaded from Hub during inference)

    Returns:
        True if tokenizer was copied, False otherwise.
    """
    tokenizer_copied = False

    # Check for SentencePiece model file
    spm_path = checkpoint_dir / "spm.model"
    if spm_path.exists():
        shutil.copy2(spm_path, output_dir / "spm.model")
        logger.info(f"Copied SentencePiece tokenizer: {spm_path}")
        tokenizer_copied = True

    # Check for HuggingFace tokenizer files
    hf_tokenizer_files = [
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        TOKENIZER_CONFIG_NAME,
        "special_tokens_map.json",
        "added_tokens.json",
    ]
    for filename in hf_tokenizer_files:
        src = checkpoint_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / filename)
            logger.info(f"Copied tokenizer file: {filename}")
            tokenizer_copied = True

    # Check for tokenizer_config.json (reference to Hub tokenizer)
    tokenizer_config_path = checkpoint_dir / TOKENIZER_CONFIG_NAME
    if tokenizer_config_path.exists() and not tokenizer_copied:
        # This may contain reference to Hub tokenizer (e.g., "gpt2")
        # Copy it so inference can use the same config
        shutil.copy2(tokenizer_config_path, output_dir / TOKENIZER_CONFIG_NAME)
        logger.info(f"Copied {TOKENIZER_CONFIG_NAME} (Hub tokenizer reference)")
        tokenizer_copied = True

    return tokenizer_copied


def save_tokenizer_config(
    output_dir: Path,
    config: KilatConfig,
    checkpoint_dir: Path,
) -> None:
    """
    Save tokenizer configuration for inference.

    Creates a tokenizer_config.json file that can be used to load the tokenizer
    during inference with `AutoTokenizer.from_pretrained(output_dir)`.
    """
    # First try to copy existing tokenizer config from checkpoint
    existing_config = checkpoint_dir / TOKENIZER_CONFIG_NAME
    if existing_config.exists():
        shutil.copy2(existing_config, output_dir / TOKENIZER_CONFIG_NAME)
        logger.info(f"Using existing {TOKENIZER_CONFIG_NAME} from checkpoint")
        return

    # Otherwise create a new one from model config
    # This is a fallback for checkpoints without tokenizer files
    tokenizer_config = {
        "tokenizer_type": "auto",  # default to auto
        "tokenizer_name_or_path": getattr(config, "tokenizer_name_or_path", "gpt2"),
        "use_fast": True,
        "local_files_only": False,
        KEY_PAD_TOKEN_ID: getattr(config, KEY_PAD_TOKEN_ID, 0),
        KEY_EOS_TOKEN_ID: getattr(config, KEY_EOS_TOKEN_ID, 2),
        KEY_BOS_TOKEN_ID: getattr(config, KEY_BOS_TOKEN_ID, 1),
    }

    # Also save as YAML for human readability
    with open(output_dir / TOKENIZER_CONFIG_NAME, "w") as f:
        json.dump(tokenizer_config, f, indent=2)

    logger.info(f"Created {TOKENIZER_CONFIG_NAME} (from model config)")

    special_tokens_map_path = output_dir / "special_tokens_map.json"
    if not special_tokens_map_path.exists():
        special_tokens_map = {
            "bos_token": END_OF_TEXT_TOKEN,
            "eos_token": END_OF_TEXT_TOKEN,
            "pad_token": END_OF_TEXT_TOKEN,
            "unk_token": END_OF_TEXT_TOKEN,
        }
        with open(special_tokens_map_path, "w", encoding="utf-8") as f:
            json.dump(special_tokens_map, f, indent=2)
        logger.info("Created special_tokens_map.json fallback")


def copy_hf_adapter_files(output_dir: Path) -> None:
    """
    Deploy Hugging Face adapter files to output directory for Hub remote code execution.

    - configuration_kilat.py: copied from canonical in-tree integration.
    - modeling_kilat.py: deployed from standalone Hub distribution artifact template.
    """
    # 1. Config adapter
    cfg_src = Path(__file__).resolve().parent.parent / "integrations" / "huggingface" / "configuration_kilat.py"
    if cfg_src.exists():
        shutil.copy2(cfg_src, output_dir / "configuration_kilat.py")
        logger.info("Copied Hugging Face config: configuration_kilat.py")
    else:
        logger.warning(f"Config adapter not found at {cfg_src}")

    # 2. Standalone Hub remote code template
    template_src = Path(__file__).resolve().parent / "templates" / "modeling_kilat_hub.py"
    if template_src.exists():
        shutil.copy2(template_src, output_dir / "modeling_kilat.py")
        logger.info("Deployed standalone Hugging Face Hub modeling code: modeling_kilat.py")
    else:
        # Fallback to in-tree adapter if template missing
        fallback_src = Path(__file__).resolve().parent.parent / "integrations" / "huggingface" / "modeling_kilat.py"
        if fallback_src.exists():
            shutil.copy2(fallback_src, output_dir / "modeling_kilat.py")
            logger.info("Deployed in-tree modeling_kilat.py to output directory")


def inject_auto_map_metadata(output_dir: Path) -> None:
    """Inject auto_map and architecture metadata into config.json for remote code execution."""
    config_json_path = output_dir / "config.json"
    if not config_json_path.exists():
        logger.warning(f"config.json not found in {output_dir}")
        return

    with open(config_json_path, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    config_data["model_type"] = "kilat"
    config_data["architectures"] = ["KilatForCausalLM"]
    config_data["auto_map"] = {
        "AutoConfig": "configuration_kilat.KilatConfig",
        "AutoModel": "modeling_kilat.KilatModel",
        "AutoModelForCausalLM": "modeling_kilat.KilatForCausalLM",
    }
    config_data["num_hidden_layers"] = config_data.get("n_layer", config_data.get("num_hidden_layers", 12))
    config_data["hidden_size"] = config_data.get("n_embd", config_data.get("hidden_size", 768))
    config_data["num_attention_heads"] = config_data.get("n_head", config_data.get("num_attention_heads", 12))
    config_data["use_cache"] = False
    config_data["attribute_map"] = {
        "num_hidden_layers": "n_layer",
        "hidden_size": "n_embd",
        "num_attention_heads": "n_head",
    }

    with open(config_json_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2, ensure_ascii=False)
    logger.info("Injected auto_map and architecture metadata into config.json")


def save_generation_config(output_dir: Path, config: KilatConfig) -> None:
    """Save default generation_config.json with optimal sampling parameters."""
    gen_config_path = output_dir / "generation_config.json"
    gen_config = {
        KEY_BOS_TOKEN_ID: getattr(config, KEY_BOS_TOKEN_ID, 1),
        KEY_EOS_TOKEN_ID: getattr(config, KEY_EOS_TOKEN_ID, 2),
        KEY_PAD_TOKEN_ID: getattr(config, KEY_PAD_TOKEN_ID, 0),
        "use_cache": True,
        "transformers_version": "4.45.0",
    }
    with open(gen_config_path, "w", encoding="utf-8") as f:
        json.dump(gen_config, f, indent=2)
    logger.info("Saved default generation_config.json with use_cache=True")


# ============================================================================
# Configuration Loading
# ============================================================================


def _parse_kilat_config_file(cfg_file: Path) -> KilatConfig:
    """Load KilatConfig from either a flat model YAML/JSON or a nested MainConfig YAML/JSON."""
    if cfg_file.suffix in (".yaml", ".yml"):
        with open(cfg_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    else:
        with open(cfg_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {cfg_file}")
    if isinstance(raw.get("model"), dict):
        model_dict = dict(raw["model"])
    else:
        model_dict = dict(raw)
    model_dict.pop("_name_or_path", None)
    model_dict.pop("transformers_version", None)
    model_dict.pop("model_type", None)
    return KilatConfig(**model_dict)


def load_config_from_checkpoint(checkpoint_dir: Path) -> KilatConfig:
    """
    Load KilatConfig from checkpoint directory with priority ordering.

    Priority (highest to lowest):
        1. config.yaml - Human-readable YAML, preferred for manual inspection
        2. config.json - HF standard JSON format, used by save_pretrained
        3. training_args.json - May embed model config inside training args
        4. Default config - Last resort, may produce mismatched model

    Args:
        checkpoint_dir: Path to checkpoint directory

    Returns:
        KilatConfig instance
    """
    # Priority 1: config.yaml
    yaml_path = checkpoint_dir / "config.yaml"
    if yaml_path.exists():
        logger.info(f"Loading config from {yaml_path}")
        try:
            return _parse_kilat_config_file(yaml_path)
        except Exception as e:
            logger.warning(f"Failed to load config.yaml: {e}")

    # Priority 2: config.json
    json_path = checkpoint_dir / "config.json"
    if json_path.exists():
        logger.info(f"Loading config from {json_path}")
        try:
            with open(json_path, "r") as f:
                config_dict = json.load(f)
            config_dict.pop("_name_or_path", None)
            config_dict.pop("transformers_version", None)
            config_dict.pop("model_type", None)
            return KilatConfig(**config_dict)
        except (json.JSONDecodeError, TypeError, KeyError) as e:
            logger.warning(f"Failed to load config.json: {e}")

    # Priority 3: training_args.json
    training_args_path = checkpoint_dir / "training_args.json"
    if training_args_path.exists():
        logger.info(f"Attempting to load config from {training_args_path}")
        try:
            with open(training_args_path, "r") as f:
                args_dict = json.load(f)
            if "model_config" in args_dict:
                return KilatConfig(**args_dict["model_config"])
            model_keys = ["vocab_size", "n_embd", "n_head", "n_layer"]
            if any(k in args_dict for k in model_keys):
                logger.info("Found model parameters in training_args.json")
                config_dict = {k: v for k, v in args_dict.items() if k in model_keys}
                if config_dict:
                    return KilatConfig(**config_dict)
        except Exception as e:
            logger.warning(f"Failed to load training_args.json: {e}")

    # Fallback to defaults
    logger.warning(f"No valid config found in {checkpoint_dir}, using default KilatConfig")
    logger.warning("Model may not work correctly if default config doesn't match training")
    return KilatConfig()


# ============================================================================
# Weight Loading
# ============================================================================


def _clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Clean state dict by stripping DDP/torch.compile wrappers and restoring tied weights."""
    cleaned = {}

    for key, value in state_dict.items():
        new_key = key
        while new_key.startswith(("module.", "_orig_mod.")):
            if new_key.startswith("module."):
                new_key = new_key[len("module.") :]
            if new_key.startswith("_orig_mod."):
                new_key = new_key[len("_orig_mod.") :]
        if "._orig_mod." in new_key:
            new_key = new_key.replace("._orig_mod.", ".")
        cleaned[new_key] = value

    if "lm_head.weight" not in cleaned and "wte.weight" in cleaned:
        logger.info("  lm_head.weight not found, using wte.weight (weight tying)")
        cleaned["lm_head.weight"] = cleaned["wte.weight"]

    if "lm_head.weight" not in cleaned and "wte.weight" not in cleaned:
        logger.warning("  Neither lm_head.weight nor wte.weight found in checkpoint")

    return cleaned


def load_model_weights(
    model: KilatTransformer, checkpoint_dir: Path, device: str = "cpu", strict: bool = False
) -> Tuple[KilatTransformer, Dict[str, Union[list, str]]]:
    """Load model weights from checkpoint directory."""
    checkpoint_path = Path(checkpoint_dir)
    metadata = {"source": None, KEY_MISSING_KEYS: [], KEY_UNEXPECTED_KEYS: []}

    # Priority 1: safetensors
    safetensors_path = checkpoint_path / "model.safetensors"
    if safetensors_path.exists():
        logger.info(f"Loading weights from {safetensors_path}")
        try:
            from safetensors.torch import load_file

            state_dict = load_file(str(safetensors_path))
            metadata["source"] = "safetensors"
        except ImportError:
            raise WeightLoadingError("safetensors not installed. Run: pip install safetensors")
        except Exception as e:
            raise WeightLoadingError(f"Failed to load safetensors: {e}")

    # Priority 2: pytorch_model.bin
    elif (checkpoint_path / "pytorch_model.bin").exists():
        bin_path = checkpoint_path / "pytorch_model.bin"
        logger.info(f"Loading weights from {bin_path}")
        try:
            state_dict = torch.load(str(bin_path), map_location=device, weights_only=True)
            metadata["source"] = "pytorch_model.bin"
        except Exception as e:
            raise WeightLoadingError(f"Failed to load pytorch_model.bin: {e}")

    # Priority 3: training_state.pt
    elif (checkpoint_path / "training_state.pt").exists():
        training_state_path = checkpoint_path / "training_state.pt"
        logger.info(f"Loading weights from {training_state_path}")
        try:
            training_state = torch.load(str(training_state_path), map_location=device, weights_only=True)
            if "model_state_dict" in training_state:
                state_dict = training_state["model_state_dict"]
            elif "model" in training_state:
                state_dict = training_state["model"]
            else:
                state_dict = training_state
            metadata["source"] = "training_state.pt"
        except Exception as e:
            raise WeightLoadingError(f"Failed to load training_state.pt: {e}")

    else:
        raise WeightFileNotFoundError(
            f"No weight file found in {checkpoint_dir}. "
            f"Expected: model.safetensors, pytorch_model.bin, or training_state.pt"
        )

    state_dict = _clean_state_dict(state_dict)
    logger.info(f"Loaded state dict with {len(state_dict)} keys")

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    metadata[KEY_MISSING_KEYS] = missing_keys
    metadata[KEY_UNEXPECTED_KEYS] = unexpected_keys

    if missing_keys:
        logger.warning(f"Missing keys: {missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}")
    if unexpected_keys:
        logger.warning(f"Unexpected keys: {unexpected_keys[:10]}{'...' if len(unexpected_keys) > 10 else ''}")

    if strict and (missing_keys or unexpected_keys):
        raise WeightLoadingError(f"Strict loading failed. Missing: {missing_keys}")

    return model, metadata


# ============================================================================
# Model Validation
# ============================================================================


def validate_model(
    model: KilatTransformer, config: KilatConfig, device: str = "cpu", num_tokens: int = 10
) -> Dict[str, Any]:
    """Validate model with dummy input."""
    logger.info("Validating model with dummy input...")

    try:
        model.eval()
        with torch.no_grad():
            dummy_input = torch.randint(
                0, config.vocab_size, (1, min(num_tokens, config.vocab_size - 1)), device=device
            )
            output = model(dummy_input)

            expected_shape = (1, dummy_input.shape[1], config.vocab_size)
            if output.logits.shape != expected_shape:
                raise ValidationError(f"Shape mismatch. Expected {expected_shape}, got {output.logits.shape}")

            logger.info(f"Validation successful - logits shape: {output.logits.shape}")

            return {"success": True, "logits_shape": output.logits.shape, "has_loss": output.loss is not None}

    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            raise ValidationError("CUDA OOM. Try running on CPU with --device cpu")
        elif "device-side assert" in str(e):
            raise ValidationError(f"Vocab size mismatch. Model vocab: {config.vocab_size}")
        else:
            raise ValidationError(f"Validation failed: {e}")
    except Exception as e:
        raise ValidationError(f"Validation failed: {e}")


# ============================================================================
# Main Conversion Function
# ============================================================================


def convert_checkpoint_to_hf(
    checkpoint_dir: Union[str, Path],
    output_dir: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
    use_safetensors: bool = True,
    device: str = "cpu",
    strict: bool = False,
    skip_validation: bool = False,
    skip_tokenizer: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Convert KilatTransformer checkpoint to Hugging Face format.

    Now includes tokenizer copying alongside model conversion.

    Args:
        checkpoint_dir: Directory containing checkpoint files
        output_dir: Output directory for converted model
        config_path: Optional path to config file (overrides checkpoint config)
        use_safetensors: Whether to save in safetensors format
        device: Device to load model on ('cpu' recommended)
        strict: If True, fail on missing/unexpected keys
        skip_validation: If True, skip dummy forward pass validation
        skip_tokenizer: If True, skip copying tokenizer files
        verbose: If True, enable debug logging

    Returns:
        Dictionary with conversion metadata
    """
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    checkpoint_dir = Path(checkpoint_dir).resolve()
    output_dir = Path(output_dir).resolve()

    logger.info(f"Converting checkpoint from: {checkpoint_dir}")
    logger.info(f"Output directory: {output_dir}")

    results = {
        "success": False,
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        KEY_CONFIG_SOURCE: None,
        "weight_source": None,
        KEY_TOKENIZER_COPIED: False,
        KEY_MISSING_KEYS: [],
        KEY_UNEXPECTED_KEYS: [],
        "validation": None,
    }

    try:
        # Step 1: Load configuration
        if config_path:
            config_path = Path(config_path)
            logger.info(f"Using provided config from: {config_path}")
            config = _parse_kilat_config_file(config_path)
            results[KEY_CONFIG_SOURCE] = str(config_path)
        else:
            config = load_config_from_checkpoint(checkpoint_dir)
            results[KEY_CONFIG_SOURCE] = "inferred"

        logger.info(f"Model config: vocab_size={config.vocab_size}, n_embd={config.n_embd}, n_layer={config.n_layer}")

        # Step 2: Create model
        logger.info("Initializing model...")
        try:
            model = KilatTransformer(config)
            model = model.to(device)
            model.eval()
        except Exception as e:
            raise ConversionError(f"Failed to initialize model: {e}")

        # Step 3: Load weights
        logger.info("Loading weights...")
        try:
            model, weight_metadata = load_model_weights(model, checkpoint_dir, device, strict)
            results["weight_source"] = weight_metadata["source"]
            results[KEY_MISSING_KEYS] = weight_metadata[KEY_MISSING_KEYS]
            results[KEY_UNEXPECTED_KEYS] = weight_metadata[KEY_UNEXPECTED_KEYS]
        except (WeightFileNotFoundError, WeightLoadingError) as e:
            raise ConversionError(f"Weight loading failed: {e}")

        # Step 4: Validate model (optional)
        if not skip_validation:
            try:
                results["validation"] = validate_model(model, config, device)
            except ValidationError as e:
                logger.warning(f"Validation failed but continuing: {e}")
                results["validation"] = {"success": False, "error": str(e)}

        # Step 5: Save model
        logger.info(f"Saving model to {output_dir}...")
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            model.save_pretrained(
                str(output_dir),
                safe_serialization=use_safetensors,
            )
            config.to_yaml(output_dir / "config.yaml")
        except Exception as e:
            raise ConversionError(f"Failed to save model: {e}")

        # Step 5b: Copy standalone HF adapter files & inject auto_map metadata
        copy_hf_adapter_files(output_dir)
        inject_auto_map_metadata(output_dir)
        save_generation_config(output_dir, config)

        # Step 6: Copy tokenizer (NEW)
        if not skip_tokenizer:
            results[KEY_TOKENIZER_COPIED] = copy_tokenizer_from_checkpoint(checkpoint_dir, output_dir, config)
            if not results[KEY_TOKENIZER_COPIED]:
                # Create tokenizer config from model config
                save_tokenizer_config(output_dir, config, checkpoint_dir)
                logger.info("Created tokenizer config (fallback)")

            # Guarantee special_tokens_map.json is present in output_dir
            special_tokens_map_path = output_dir / "special_tokens_map.json"
            if not special_tokens_map_path.exists():
                special_tokens_map = {
                    "bos_token": END_OF_TEXT_TOKEN,
                    "eos_token": END_OF_TEXT_TOKEN,
                    "pad_token": END_OF_TEXT_TOKEN,
                    "unk_token": END_OF_TEXT_TOKEN,
                }
                with open(special_tokens_map_path, "w", encoding="utf-8") as f:
                    json.dump(special_tokens_map, f, indent=2)

            # Hub GPT-2 tokenizer ships model_max_length=1024; align to the trained context window.
            context_len = getattr(config, "max_position_embeddings", None)
            tokenizer_config_path = output_dir / TOKENIZER_CONFIG_NAME
            if context_len is not None and tokenizer_config_path.exists():
                tok_cfg = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
                tok_cfg["model_max_length"] = int(context_len)
                tokenizer_config_path.write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")

        # Step 7: Verify saved model
        logger.info("Verifying saved model...")
        try:
            # Reload through the first-party class instead of AutoModel(trust_remote_code=True):
            # remote-code loading executes any *.py present in output_dir (OWASP LLM03 / ML06).
            KilatTransformer.from_pretrained(str(output_dir))
            logger.info("Exported model reloads cleanly with KilatTransformer.from_pretrained")
            results["auto_model_verification"] = True
        except Exception as e:
            logger.warning(f"AutoModel verification failed: {e}")
            results["auto_model_verification"] = False

        # Log output structure
        logger.info("\n" + "=" * 60)
        logger.info("CONVERSION COMPLETED SUCCESSFULLY")
        logger.info(f"Model saved to: {output_dir}")
        logger.info("\nOutput structure:")
        total_size = 0
        for file in sorted(output_dir.iterdir()):
            if file.is_file():
                size = file.stat().st_size
                total_size += size
                size_mb = size / (1024 * 1024)
                logger.info(f"  - {file.name} ({size_mb:.2f} MB)")
        logger.info(f"Total size: {total_size / (1024 * 1024):.2f} MB")
        logger.info("=" * 60)

        results["success"] = True
        return results

    except ConversionError:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        logger.debug(traceback.format_exc())
        raise ConversionError(f"Conversion failed: {e}")


# ============================================================================
# CLI Entry Point
# ============================================================================


def main():
    """Command-line interface for checkpoint conversion."""
    parser = argparse.ArgumentParser(
        description="Convert KilatTransformer checkpoint to Hugging Face format",
        epilog="""
Examples:
  python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model
  python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model --config ./configs/model.yaml
  python convert_to_hf.py -c ./checkpoints/checkpoint-best -o ./converted_model --skip-tokenizer
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("-c", "--checkpoint_dir", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Output directory for converted model")
    parser.add_argument("--config", type=str, default=None, dest="config_path", help="Optional path to config file")
    parser.add_argument("--no_safetensors", action=ACTION_STORE_TRUE, help="Use pytorch_model.bin instead of safetensors")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to load model on")
    parser.add_argument("--strict", action=ACTION_STORE_TRUE, help="Fail on missing/unexpected keys")
    parser.add_argument("--skip-validation", action=ACTION_STORE_TRUE, help="Skip dummy forward pass validation")
    parser.add_argument("--skip-tokenizer", action=ACTION_STORE_TRUE, help="Skip copying tokenizer files")
    parser.add_argument("-v", "--verbose", action=ACTION_STORE_TRUE, help="Enable verbose logging")

    args = parser.parse_args()

    try:
        results = convert_checkpoint_to_hf(
            checkpoint_dir=args.checkpoint_dir,
            output_dir=args.output_dir,
            config_path=args.config_path,
            use_safetensors=not args.no_safetensors,
            device=args.device,
            strict=args.strict,
            skip_validation=args.skip_validation,
            skip_tokenizer=args.skip_tokenizer,
            verbose=args.verbose,
        )

        print("\n" + "=" * 60)
        print("CONVERSION SUMMARY")
        print("=" * 60)
        print(f"Checkpoint: {results['checkpoint_dir']}")
        print(f"Output: {results['output_dir']}")
        print(f"Config source: {results[KEY_CONFIG_SOURCE]}")
        print(f"Weight source: {results['weight_source']}")
        print(f"Tokenizer copied: {results.get(KEY_TOKENIZER_COPIED, False)}")
        if results.get(KEY_MISSING_KEYS):
            print(f"Missing keys: {len(results[KEY_MISSING_KEYS])}")
        print("=" * 60)

        sys.exit(0)

    except Exception as e:
        logger.error(f"Conversion failed: {e}")
        if args.verbose:
            traceback.print_exc()

        print("\n" + "=" * 60)
        print("TROUBLESHOOTING")
        print("=" * 60)
        print("If conversion failed, try the following:")
        print("  1. Check that all required files exist in checkpoint directory")
        print("  2. Verify config.yaml or config.json matches model architecture")
        print("  3. Try running with --device cpu if using GPU")
        print("  4. Use --skip-validation to bypass forward pass check")
        print("  5. Use --skip-tokenizer if tokenizer files are missing")
        print("=" * 60)

        sys.exit(1)


if __name__ == "__main__":
    main()
