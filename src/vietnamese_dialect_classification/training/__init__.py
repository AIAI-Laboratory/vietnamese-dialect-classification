"""Training modules and metric evaluators."""

from vietnamese_dialect_classification.training.metrics import compute_dialect_metrics
from vietnamese_dialect_classification.training.trainer import train_dialect_model

__all__ = ["compute_dialect_metrics", "train_dialect_model"]

