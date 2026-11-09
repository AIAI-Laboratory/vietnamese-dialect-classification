"""Training loop and Hugging Face Trainer integration."""

import logging
from pathlib import Path

from transformers import Trainer, TrainingArguments

from vietnamese_dialect_classification.config.schema import ExperimentConfig
from vietnamese_dialect_classification.data.dataset import (
    AudioClassificationCollator,
    VietnameseDialectAudioDataset,
)
from vietnamese_dialect_classification.models.classifier import build_model_and_extractor
from vietnamese_dialect_classification.training.metrics import compute_dialect_metrics

logger = logging.getLogger(__name__)


def train_dialect_model(config: ExperimentConfig) -> None:
    """Execute model training and validation pipeline.

    Args:
        config: Master experiment configuration with data, model, and training params.

    Raises:
        FileNotFoundError: If metadata parquet files are missing.
    """
    metadata_dir = Path(config.data.metadata_dir)
    train_parquet = metadata_dir / "train.parquet"
    val_parquet = metadata_dir / "val.parquet"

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

    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        learning_rate=config.training.learning_rate,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        num_train_epochs=config.training.num_train_epochs,
        warmup_ratio=config.training.warmup_ratio,
        weight_decay=config.training.weight_decay,
        logging_steps=config.training.logging_steps,
        eval_strategy=config.training.eval_strategy,
        save_strategy=config.training.save_strategy,
        save_total_limit=config.training.save_total_limit,
        load_best_model_at_end=config.training.load_best_model_at_end,
        metric_for_best_model=config.training.metric_for_best_model,
        greater_is_better=config.training.greater_is_better,
        fp16=config.training.fp16,
        seed=config.training.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=feature_extractor,
        data_collator=data_collator,
        compute_metrics=compute_dialect_metrics,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Evaluating on validation set...")
    eval_results = trainer.evaluate()
    logger.info("Validation results: %s", eval_results)

    logger.info("Saving final model and feature extractor to %s...", config.training.output_dir)
    trainer.save_model(config.training.output_dir)
    feature_extractor.save_pretrained(config.training.output_dir)
