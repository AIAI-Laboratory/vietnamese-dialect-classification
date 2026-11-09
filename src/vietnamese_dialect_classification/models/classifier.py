"""Model instantiation and feature extractor loading."""

import logging
from typing import Any

from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    PreTrainedModel,
)

from vietnamese_dialect_classification.config.schema import ModelConfig

logger = logging.getLogger(__name__)

ID2LABEL = {0: "North", 1: "Central", 2: "South"}
LABEL2ID = {"North": 0, "Central": 1, "South": 2}


def build_model_and_extractor(
    config: ModelConfig,
) -> tuple[PreTrainedModel, Any]:
    """Instantiate audio classification model and its feature extractor.

    Args:
        config: Model configuration specifying pretrained path and freezing options.

    Returns:
        Tuple of (model, feature_extractor).
    """
    model_name = config.pretrained_model_name_or_path
    logger.info("Loading feature extractor from %s...", model_name)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)

    logger.info(
        "Loading AutoModelForAudioClassification from %s with %d labels...",
        model_name,
        config.num_labels,
    )
    model = AutoModelForAudioClassification.from_pretrained(
        model_name,
        num_labels=config.num_labels,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
    )

    if config.freeze_feature_encoder and hasattr(model, "freeze_feature_encoder"):
        logger.info("Freezing feature encoder layers...")
        model.freeze_feature_encoder()

    return model, feature_extractor

