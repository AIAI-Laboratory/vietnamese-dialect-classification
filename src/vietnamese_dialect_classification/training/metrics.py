"""Evaluation metrics for dialect classification."""

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_dialect_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute classification metrics from model predictions and ground truth labels.

    Args:
        eval_pred: An EvalPrediction named tuple or object with 'predictions' and 'label_ids'.

    Returns:
        Dictionary containing overall accuracy, macro F1, and per-region F1 scores.
    """
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    predictions = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, predictions, average="weighted", zero_division=0)

    per_class_f1 = f1_score(labels, predictions, average=None, zero_division=0)
    region_names = ["north", "central", "south"]

    metrics: dict[str, float] = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }

    for idx, name in enumerate(region_names):
        val = per_class_f1[idx] if idx < len(per_class_f1) else 0.0
        metrics[f"f1_{name}"] = float(val)

    return metrics

