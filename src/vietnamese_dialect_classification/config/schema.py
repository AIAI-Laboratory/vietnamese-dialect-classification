"""Configuration dataclasses for dataset, model, and training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing.

    Attributes:
        metadata_dir: Directory containing train.parquet, val.parquet, test.parquet.
        audio_dir: Directory containing audio files.
        sampling_rate: Target sampling rate for waveforms in Hz.
        max_duration_seconds: Maximum audio duration in seconds before truncation.
        use_dummy_audio: Whether to generate synthetic dummy waveforms for testing.
    """

    metadata_dir: str = "data/metadata"
    audio_dir: str = "data/dummy_audio"
    sampling_rate: int = 16000
    max_duration_seconds: float = 10.0
    use_dummy_audio: bool = False


@dataclass
class ModelConfig:
    """Configuration for the audio classification model architecture.

    Attributes:
        pretrained_model_name_or_path: Hugging Face model identifier or checkpoint path.
        num_labels: Number of output dialect classes (3 for North, Central, South).
        freeze_feature_encoder: Whether to freeze the feature encoder during fine-tuning.
    """

    pretrained_model_name_or_path: str = "facebook/wav2vec2-base"
    num_labels: int = 3
    freeze_feature_encoder: bool = True


@dataclass
class TrainConfig:
    """Configuration for model training and evaluation hyperparameters.

    Attributes:
        output_dir: Directory to save checkpoints and final model artifacts.
        learning_rate: Peak learning rate for AdamW optimizer.
        per_device_train_batch_size: Batch size per device during training.
        per_device_eval_batch_size: Batch size per device during evaluation.
        num_train_epochs: Number of total training epochs.
        warmup_ratio: Ratio of total steps for learning rate warmup.
        weight_decay: Weight decay coefficient.
        logging_steps: Frequency of logging training metrics.
        eval_strategy: Evaluation strategy ('epoch' or 'steps').
        save_strategy: Checkpoint save strategy ('epoch' or 'steps').
        save_total_limit: Maximum number of recent checkpoints to retain.
        load_best_model_at_end: Whether to load the best checkpoint at end of training.
        metric_for_best_model: Metric name used to identify the best checkpoint.
        greater_is_better: Whether higher metric value corresponds to better performance.
        fp16: Whether to use FP16 half precision training.
        seed: Random seed for reproducibility.
    """

    output_dir: str = "outputs/wav2vec2_dialect"
    learning_rate: float = 3e-5
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    num_train_epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    logging_steps: int = 10
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_macro_f1"
    greater_is_better: bool = True
    fp16: bool = False
    seed: int = 42


@dataclass
class ExperimentConfig:
    """Master experiment configuration uniting data, model, and training settings.

    Attributes:
        data: Data configuration.
        model: Model configuration.
        training: Training configuration.
    """

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load experiment configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            An instantiated ExperimentConfig object.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, encoding="utf-8") as file:
            payload: dict[str, Any] = yaml.safe_load(file) or {}

        data_kwargs = payload.get("data", {})
        model_kwargs = payload.get("model", {})
        training_kwargs = payload.get("training", {})

        return cls(
            data=DataConfig(**data_kwargs),
            model=ModelConfig(**model_kwargs),
            training=TrainConfig(**training_kwargs),
        )

