from __future__ import annotations
from typing import Any, Optional, Literal, Union
import torch
PrecisionMode = Literal["fp32", "fp16", "bf16"]
TrainingMode = Literal["steps", "epochs"]

class TrainingArguments:
    """
    Training hyperparameter container for KilatTrainer.

    Design Philosophy
    -----------------
    Minimal container: only parameters the trainer actually consumes.
    Validated at construction (fail-fast) so errors surface before a long
    training run starts.

    Integration contracts
    ---------------------
    - optimizer_utils.create_optimizer       : learning_rate, weight_decay,
                                               beta1, beta2, epsilon
    - schedulers.get_scheduler               : scheduler_type, warmup_steps
                                               (total_steps computed at runtime)
    - training_utils.compute_total_steps     : training_mode, max_steps,
                                               num_train_epochs
    - training_utils.save_checkpoint         : output_dir, save_total_limit,
                                               atomic_checkpoint, save_checkpoints
    - training_utils.should_log/evaluate/save: logging_steps, eval_steps, save_steps
    - callbacks.EarlyStoppingCallback        : early_stopping_patience,
                                               early_stopping_threshold,
                                               metric_for_best_model,
                                               greater_is_better
    - integrations.get_reporting_integration_callbacks:
                                               report_to (str | list[str] | "all" | "none")
    - TrainingArguments.precision            : resolve_amp_dtype(precision)

    Parameters
    ----------
    output_dir : str
        Directory for checkpoints and artifacts.
    resume_from_checkpoint : Optional[str]
        Path to checkpoint directory to resume from. None = fresh start.
    save_checkpoints : bool
        Master switch for checkpoint writing. False = no files written
        (useful for dry-runs or evaluation-only loops).
    atomic_checkpoint : bool
        If True, write to a temp dir then rename (atomic on POSIX).
        Prevents corrupted checkpoints on crash. Default True.
    training_mode : TrainingMode
        "steps" → stop after max_steps optimizer steps.
        "epochs" → stop after num_train_epochs full passes.
    learning_rate : float
        Peak LR for AdamW.
    beta1, beta2, epsilon : float
        AdamW moment decay rates and numerical stability term.
        Passed directly to create_optimizer().
    per_device_train_batch_size : int
        Samples per training batch (per GPU).
    per_device_eval_batch_size : int
        Samples per evaluation batch (per GPU).
    gradient_accumulation_steps : int
        Forward/backward passes before one optimizer step.
        Effective batch = per_device_train_batch_size × gradient_accumulation_steps.
    weight_decay : float
        AdamW weight decay for non-bias/non-norm parameters.
    max_grad_norm : float
        L2-norm ceiling for gradient clipping.
    max_steps : int
        Optimizer-step budget for "steps" mode. Ignored otherwise.
        Sentinel -1 → not configured (raises if training_mode="steps").
    num_train_epochs : int
        Epoch budget for "epochs" mode. Ignored otherwise.
    warmup_steps : int
        Linear warmup steps passed to get_scheduler().
    scheduler_type : str
        Scheduler name understood by schedulers.get_scheduler() and
        the SchedulerType enum. Default "cosine".
        Valid built-ins: "linear", "cosine", "cosine_with_restarts",
        "cosine_with_min_lr", "polynomial", "constant",
        "constant_with_warmup", "inverse_sqrt", "wsdlr", "rex".
    scheduler_kwargs : dict
        Extra kwargs forwarded to the scheduler constructor
        (e.g. {"num_cycles": 4} for cosine_with_restarts,
              {"min_lr_ratio": 0.05} for cosine_with_min_lr,
              {"num_decay_steps": 1000} for wsdlr).
    logging_steps : int
        Optimizer-step interval for logging. ≤ 0 disables logging.
    eval_steps : int
        Optimizer-step interval for evaluation. ≤ 0 disables step-eval.
        Epoch-end evaluation is always performed in "epochs" mode.
    save_steps : int
        Optimizer-step interval for periodic checkpoints. ≤ 0 disables.
    save_total_limit : Optional[int]
        Max numbered checkpoints to keep. None = keep all.
        Tagged checkpoints ("best", "final", "epoch-N") are always kept.
        Passed to training_utils.prune_checkpoints().
    early_stopping_patience : int
        Consecutive non-improving evaluations before stopping.
        Passed to EarlyStoppingCallback.
    early_stopping_threshold : float
        Minimum improvement to reset patience counter.
        Passed to EarlyStoppingCallback.
    metric_for_best_model : str
        Metric key monitored by EarlyStoppingCallback and used to track
        best_model_checkpoint in TrainerState.
        Default "eval_loss" (lower is better unless overridden by
        greater_is_better).
    greater_is_better : Optional[bool]
        Override improvement direction for early stopping.
        None → auto-detect: "loss" in name → False, else True.
    precision : PrecisionMode
        "fp32" → no AMP; "fp16" → torch.float16 + GradScaler;
        "bf16" → torch.bfloat16, no GradScaler.
        resolve_amp_dtype(precision) maps this to Optional[torch.dtype].
    report_to : str | list[str]
        Logging backend(s) for integrations.get_reporting_integration_callbacks().
        Accepts "none", "all", "wandb", "tensorboard", "mlflow", "comet_ml",
        or a list of those strings.
    run_name : Optional[str]
        Run display name for W&B / MLflow / Comet.
    seed : int
        Random seed for reproducibility.

    Raises
    ------
    ValueError
        training_mode="steps" and max_steps <= 0.
        training_mode="epochs" and num_train_epochs < 1.
        precision not in ("fp32", "fp16", "bf16").
        precision="fp16" on a machine without CUDA.
    """

    def __init__(
        self,
        # Core hyperparameters (max <= 13 parameters to satisfy Sonar S107)
        output_dir: str = "./results",
        training_mode: TrainingMode = "epochs",
        learning_rate: float = 5e-5,
        per_device_train_batch_size: int = 8,
        per_device_eval_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        max_steps: int = -1,
        num_train_epochs: int = 3,
        precision: PrecisionMode = "fp32",
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        # I/O
        resume_from_checkpoint: Optional[str] = kwargs.pop("resume_from_checkpoint", None)
        reset_dataloader_on_resume: bool = kwargs.pop("reset_dataloader_on_resume", False)
        stop_at_data_end: bool = kwargs.pop("stop_at_data_end", False)
        auto_micro_batch: bool = kwargs.pop("auto_micro_batch", False)
        max_duration_hours: Optional[float] = kwargs.pop("max_duration_hours", None)
        save_checkpoints: bool = kwargs.pop("save_checkpoints", True)
        atomic_checkpoint: bool = kwargs.pop("atomic_checkpoint", True)
        if max_duration_hours is not None and float(max_duration_hours) <= 0.0:
            raise ValueError(
                f"max_duration_hours must be > 0 when set, got {max_duration_hours!r}."
            )

        # Optimisation
        beta1: float = kwargs.pop("beta1", 0.9)
        beta2: float = kwargs.pop("beta2", 0.95)
        epsilon: float = kwargs.pop("epsilon", 1e-8)
        max_grad_norm: float = kwargs.pop("max_grad_norm", 1.0)

        # Schedule
        warmup_steps: int = kwargs.pop("warmup_steps", 0)
        scheduler_type: str = kwargs.pop("scheduler_type", "cosine")
        scheduler_kwargs: Optional[dict] = kwargs.pop("scheduler_kwargs", None)

        # Logging & evaluation
        logging_steps: int = kwargs.pop("logging_steps", 100)
        eval_steps: int = kwargs.pop("eval_steps", 500)
        eval_max_batches: Optional[int] = kwargs.pop("eval_max_batches", None)
        save_steps: int = kwargs.pop("save_steps", 500)
        save_total_limit: Optional[int] = kwargs.pop("save_total_limit", 3)

        # Early stopping
        early_stopping_patience: Optional[int] = kwargs.pop("early_stopping_patience", 3)
        early_stopping_threshold: float = kwargs.pop("early_stopping_threshold", 0.0)
        metric_for_best_model: str = kwargs.pop("metric_for_best_model", "eval_loss")
        greater_is_better: Optional[bool] = kwargs.pop("greater_is_better", None)

        # Reporting & engine optimizations
        report_to: Union[str, list[str]] = kwargs.pop("report_to", "none")
        run_name: Optional[str] = kwargs.pop("run_name", None)
        torch_compile: bool = kwargs.pop("torch_compile", False)
        use_chunked_loss: Union[bool, Literal["auto"]] = kwargs.pop("use_chunked_loss", "auto")
        tf32: Optional[bool] = kwargs.pop("tf32", None)
        ddp_find_unused_parameters: Optional[bool] = kwargs.pop("ddp_find_unused_parameters", None)
        if use_chunked_loss not in ("auto", True, False):
            raise ValueError(
                f"use_chunked_loss must be 'auto', True, or False, got {use_chunked_loss!r}."
            )

        # ── training mode ────────────────────────────────────────────────
        if training_mode not in ("steps", "epochs"):
            raise ValueError(
                f"training_mode must be 'steps' or 'epochs', got '{training_mode}'."
            )
        if training_mode == "steps" and max_steps <= 0:
            raise ValueError(
                "training_mode='steps' requires max_steps > 0. "
                f"Got max_steps={max_steps}."
            )
        if training_mode == "epochs" and num_train_epochs < 1:
            raise ValueError(
                "training_mode='epochs' requires num_train_epochs >= 1. "
                f"Got num_train_epochs={num_train_epochs}."
            )

        # ── precision ────────────────────────────────────────────────────
        valid_precisions: tuple[str, ...] = ("fp32", "fp16", "bf16")
        if precision not in valid_precisions:
            raise ValueError(
                f"precision must be one of {valid_precisions}, got '{precision}'."
            )
        if precision == "fp16" and not torch.cuda.is_available():
            raise ValueError(
                "precision='fp16' requires CUDA. "
                "Use 'fp32' for CPU, or 'bf16' if your CPU supports BF16 "
                "(PyTorch >= 2.1 on AMX-capable hardware)."
            )

        self.output_dir = output_dir
        self.resume_from_checkpoint = resume_from_checkpoint
        self.reset_dataloader_on_resume = bool(reset_dataloader_on_resume)
        self.stop_at_data_end = bool(stop_at_data_end)  # save + exit when data runs out
        self.auto_micro_batch = bool(auto_micro_batch)  # largest micro batch that fits VRAM
        self.max_duration_hours: Optional[float] = (
            None if max_duration_hours is None else float(max_duration_hours)
        )
        self.save_checkpoints = save_checkpoints
        self.atomic_checkpoint = atomic_checkpoint

        self.training_mode: TrainingMode = training_mode
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.per_device_train_batch_size = per_device_train_batch_size
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm

        self.max_steps = max_steps
        self.num_train_epochs = num_train_epochs
        self.warmup_steps = warmup_steps
        self.scheduler_type = scheduler_type
        self.scheduler_kwargs: dict = scheduler_kwargs or {}

        self.logging_steps = logging_steps
        self.eval_steps = eval_steps
        self.eval_max_batches: Optional[int] = None if eval_max_batches is None else int(eval_max_batches)
        self.save_steps = save_steps
        self.save_total_limit = save_total_limit

        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_threshold = early_stopping_threshold
        self.metric_for_best_model = metric_for_best_model
        self.greater_is_better = greater_is_better

        self.precision: PrecisionMode = precision

        # Normalise to list so integrations module always gets the same type
        if isinstance(report_to, str):
            self.report_to: list[str] = [report_to]
        else:
            self.report_to = list(report_to)

        self.run_name = run_name
        self.torch_compile = bool(torch_compile)
        self.use_chunked_loss: Union[bool, Literal["auto"]] = use_chunked_loss
        self.tf32: Optional[bool] = None if tf32 is None else bool(tf32)
        self.ddp_find_unused_parameters: Optional[bool] = (
            None if ddp_find_unused_parameters is None else bool(ddp_find_unused_parameters)
        )
        self.seed = seed


    @property
    def use_amp(self) -> bool:
        """True if any AMP dtype is active (fp16 or bf16)."""
        return self.precision in ("fp16", "bf16")

    @property
    def use_grad_scaler(self) -> bool:
        """
        True iff GradScaler should be enabled.

        GradScaler is only needed for fp16; bf16 has the same exponent range
        as fp32 so overflow is not a concern.
        """
        return self.precision == "fp16"

    def get_warmup_steps(self, total_steps: int) -> int:
        """Return resolved warmup step count clipped to total_steps."""
        return min(self.warmup_steps, total_steps)

    def to_dict(self) -> dict[str, Any]:
        """Serialize TrainingArguments into a JSON-compatible dictionary."""
        return {
            "output_dir": self.output_dir,
            "resume_from_checkpoint": self.resume_from_checkpoint,
            "reset_dataloader_on_resume": self.reset_dataloader_on_resume,
            "stop_at_data_end": self.stop_at_data_end,
            "auto_micro_batch": self.auto_micro_batch,
            "max_duration_hours": self.max_duration_hours,
            "save_checkpoints": self.save_checkpoints,
            "atomic_checkpoint": self.atomic_checkpoint,
            "training_mode": self.training_mode,
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "per_device_eval_batch_size": self.per_device_eval_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "max_steps": self.max_steps,
            "num_train_epochs": self.num_train_epochs,
            "warmup_steps": self.warmup_steps,
            "scheduler_type": self.scheduler_type,
            "scheduler_kwargs": dict(self.scheduler_kwargs),
            "logging_steps": self.logging_steps,
            "eval_steps": self.eval_steps,
            "eval_max_batches": self.eval_max_batches,
            "save_steps": self.save_steps,
            "save_total_limit": self.save_total_limit,
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_threshold": self.early_stopping_threshold,
            "metric_for_best_model": self.metric_for_best_model,
            "greater_is_better": self.greater_is_better,
            "precision": self.precision,
            "report_to": list(self.report_to),
            "run_name": self.run_name,
            "torch_compile": self.torch_compile,
            "use_chunked_loss": self.use_chunked_loss,
            "tf32": self.tf32,
            "ddp_find_unused_parameters": self.ddp_find_unused_parameters,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingArguments:
        """Reconstruct a validated TrainingArguments instance from a dictionary."""
        clean_data = dict(data)
        clean_data.pop("self", None)
        return cls(**clean_data)
