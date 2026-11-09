"""Training loop and Hugging Face Trainer integration."""

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import Trainer, TrainingArguments

from vietnamese_dialect_classification.config.schema import ExperimentConfig
from vietnamese_dialect_classification.data.dataset import (
    AudioClassificationCollator,
    VietnameseDialectAudioDataset,
)
from vietnamese_dialect_classification.models.classifier import build_model_and_extractor
from vietnamese_dialect_classification.models.zipformer import ZipformerForAudioClassification
from vietnamese_dialect_classification.training.metrics import compute_dialect_metrics
from vietnamese_dialect_classification.utils.env import load_env_vars

logger = logging.getLogger(__name__)

_NO_DECAY_PATTERNS = (
    re.compile(r"bias"),
    re.compile(r"layernorm"),
    re.compile(r"rmsnorm"),
    re.compile(r"norm"),
)


class SafeAdamW(torch.optim.AdamW):
    """AdamW subclass that skips optimizer steps if any gradient contains NaN or Inf."""

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        """Perform a single optimization step if all gradients are finite.

        Args:
            closure: Optional closure that reevaluates the model and returns the loss.

        Returns:
            Optional loss value from closure, or None if step was skipped.
        """
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    logger.warning(
                        "Non-finite gradient (NaN/Inf) detected; skipping optimizer step."
                    )
                    self.zero_grad(set_to_none=True)
                    return None
        return super().step(closure=closure)


class DialectTrainer(Trainer):
    """Custom Hugging Face Trainer supporting TorchScript encoders and differential LRs."""

    def __init__(
        self,
        *args: Any,
        encoder_learning_rate: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize DialectTrainer.

        Args:
            *args: Positional arguments forwarded to `Trainer`.
            encoder_learning_rate: Optional distinct learning rate for `encoder.*` weights.
            **kwargs: Keyword arguments forwarded to `Trainer`.
        """
        super().__init__(*args, **kwargs)
        self.encoder_learning_rate = encoder_learning_rate

    def get_decay_parameter_names(self, model: nn.Module) -> list[str]:
        """Return parameter names eligible for weight decay.

        Overrides `Trainer.get_decay_parameter_names` because TorchScript
        `RecursiveScriptModule._parameters` does not support Python key iteration
        used by `transformers.trainer_pt_utils.get_parameter_names`.

        Args:
            model: PyTorch module being optimized.

        Returns:
            List of parameter names to apply weight decay to.
        """
        decay_names: list[str] = []
        for name, _ in model.named_parameters():
            lowered = name.lower()
            if not any(pattern.search(lowered) for pattern in _NO_DECAY_PATTERNS):
                decay_names.append(name)
        return decay_names

    def create_optimizer(self) -> torch.optim.Optimizer:
        """Create SafeAdamW optimizer with optional differential encoder/head learning rates.

        Returns:
            Configured PyTorch optimizer instance.
        """
        if self.optimizer is not None:
            return self.optimizer

        opt_model = self.model
        decay_parameters = set(self.get_decay_parameter_names(opt_model))
        head_lr = float(self.args.learning_rate)
        enc_lr = (
            float(self.encoder_learning_rate) if self.encoder_learning_rate is not None else head_lr
        )

        enc_decay: list[nn.Parameter] = []
        enc_nodecay: list[nn.Parameter] = []
        head_decay: list[nn.Parameter] = []
        head_nodecay: list[nn.Parameter] = []

        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            is_encoder = name.startswith("encoder.") or ".encoder." in name
            has_decay = name in decay_parameters

            if is_encoder and has_decay:
                enc_decay.append(param)
            elif is_encoder and not has_decay:
                enc_nodecay.append(param)
            elif not is_encoder and has_decay:
                head_decay.append(param)
            else:
                head_nodecay.append(param)

        param_groups: list[dict[str, Any]] = [
            {
                "params": enc_decay,
                "lr": enc_lr,
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": enc_nodecay,
                "lr": enc_lr,
                "weight_decay": 0.0,
            },
            {
                "params": head_decay,
                "lr": head_lr,
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": head_nodecay,
                "lr": head_lr,
                "weight_decay": 0.0,
            },
        ]
        param_groups = [group for group in param_groups if group["params"]]

        _, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = SafeAdamW(param_groups, lr=head_lr, **optimizer_kwargs)

        logger.info(
            "Initialized SafeAdamW optimizer "
            "(encoder_lr=%.2e [%d tensors], head_lr=%.2e [%d tensors]).",
            enc_lr,
            len(enc_decay) + len(enc_nodecay),
            head_lr,
            len(head_decay) + len(head_nodecay),
        )
        return self.optimizer


def train_dialect_model(config: ExperimentConfig) -> dict[str, Any]:
    """Execute model training and validation/test evaluation pipeline.

    Args:
        config: Master experiment configuration with data, model, and training params.

    Returns:
        Dictionary containing validation (and optional test) evaluation metrics.

    Raises:
        FileNotFoundError: If metadata parquet files are missing.
    """
    load_env_vars()

    if torch.get_num_threads() > 8:
        torch.set_num_threads(4)

    metadata_dir = Path(config.data.metadata_dir)
    train_parquet = metadata_dir / "train.parquet"
    val_parquet = metadata_dir / "val.parquet"
    test_parquet = metadata_dir / "test.parquet"

    if not train_parquet.exists() or not val_parquet.exists():
        raise FileNotFoundError(
            f"Metadata files missing in {metadata_dir}. Run metadata preparation first."
        )

    logger.info("Initializing datasets from %s...", metadata_dir)
    train_dataset = VietnameseDialectAudioDataset(
        data=train_parquet,
        audio_dir=config.data.audio_dir,
        sampling_rate=config.data.sampling_rate,
        max_duration_seconds=config.data.max_duration_seconds,
        use_dummy_audio=config.data.use_dummy_audio,
    )
    val_dataset = VietnameseDialectAudioDataset(
        data=val_parquet,
        audio_dir=config.data.audio_dir,
        sampling_rate=config.data.sampling_rate,
        max_duration_seconds=config.data.max_duration_seconds,
        use_dummy_audio=config.data.use_dummy_audio,
    )

    logger.info(
        "Training set size: %d, Validation set size: %d",
        len(train_dataset),
        len(val_dataset),
    )

    model, feature_extractor = build_model_and_extractor(config.model)
    data_collator = AudioClassificationCollator(
        feature_extractor=feature_extractor,
        sampling_rate=config.data.sampling_rate,
    )

    encoder_lr = config.training.encoder_learning_rate
    if encoder_lr is None and isinstance(model, ZipformerForAudioClassification):
        encoder_lr = min(config.training.learning_rate, 1.5e-5)

    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        learning_rate=config.training.learning_rate,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        num_train_epochs=config.training.num_train_epochs,
        warmup_steps=config.training.warmup_ratio,
        weight_decay=config.training.weight_decay,
        max_grad_norm=config.training.max_grad_norm,
        logging_steps=config.training.logging_steps,
        eval_strategy=config.training.eval_strategy,
        save_strategy=config.training.save_strategy,
        save_total_limit=config.training.save_total_limit,
        load_best_model_at_end=config.training.load_best_model_at_end,
        metric_for_best_model=config.training.metric_for_best_model,
        greater_is_better=config.training.greater_is_better,
        fp16=config.training.fp16,
        dataloader_num_workers=config.training.dataloader_num_workers,
        remove_unused_columns=False,
        seed=config.training.seed,
        report_to="none",
    )

    trainer = DialectTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=feature_extractor,
        data_collator=data_collator,
        compute_metrics=compute_dialect_metrics,
        encoder_learning_rate=encoder_lr,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Evaluating on validation set...")
    eval_results: dict[str, Any] = {"val": trainer.evaluate()}
    logger.info("Validation results: %s", eval_results["val"])

    if test_parquet.exists():
        logger.info("Evaluating on test set...")
        test_dataset = VietnameseDialectAudioDataset(
            data=test_parquet,
            audio_dir=config.data.audio_dir,
            sampling_rate=config.data.sampling_rate,
            max_duration_seconds=config.data.max_duration_seconds,
            use_dummy_audio=config.data.use_dummy_audio,
        )
        test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
        eval_results["test"] = test_metrics
        logger.info("Test results: %s", test_metrics)

    out_dir = Path(config.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving final model and feature extractor to %s...", out_dir)
    trainer.save_model(str(out_dir))
    feature_extractor.save_pretrained(out_dir)

    metrics_file = out_dir / "eval_results.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)

    return eval_results
