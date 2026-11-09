"""Model instantiation and feature extractor loading."""

import logging
from typing import Any

import torch.nn as nn
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
)

from vietnamese_dialect_classification.config.schema import ModelConfig
from vietnamese_dialect_classification.models.zipformer import (
    ZipformerFeatureExtractor,
    ZipformerForAudioClassification,
    load_zipformer_encoder,
)
from vietnamese_dialect_classification.utils.env import get_hf_token

logger = logging.getLogger(__name__)

ID2LABEL = {0: "North", 1: "Central", 2: "South"}
LABEL2ID = {"North": 0, "Central": 1, "South": 2}


def is_zipformer_model(config: ModelConfig) -> bool:
    """Determine whether the configuration specifies a VietASR / Zipformer model.

    Args:
        config: Model configuration object.

    Returns:
        True if the model should be loaded as a Zipformer encoder classifier.
    """
    model_type = config.model_type.strip().lower()
    if model_type == "zipformer":
        return True
    if model_type == "huggingface":
        return False

    name_lower = config.pretrained_model_name_or_path.lower()
    return "zipformer" in name_lower or "vietasr" in name_lower or name_lower.endswith(".pt")


def build_model_and_extractor(
    config: ModelConfig,
) -> tuple[nn.Module, Any]:
    """Instantiate audio classification model and its feature extractor.

    Supports both VietASR / Icefall Zipformer encoders and Hugging Face
    `AutoModelForAudioClassification` backbones.

    Args:
        config: Model configuration specifying pretrained path and freezing options.

    Returns:
        Tuple of (model, feature_extractor).
    """
    model_name = config.pretrained_model_name_or_path

    if is_zipformer_model(config):
        logger.info("Initializing ZipformerFeatureExtractor (%d mel bins)...", config.num_mel_bins)
        feature_extractor = ZipformerFeatureExtractor(
            num_mel_bins=config.num_mel_bins,
        )

        logger.info(
            "Loading Zipformer encoder from '%s' (checkpoint: '%s')...",
            model_name,
            config.checkpoint_filename,
        )
        encoder = load_zipformer_encoder(
            pretrained_model_name_or_path=model_name,
            checkpoint_filename=config.checkpoint_filename,
        )

        model: nn.Module = ZipformerForAudioClassification(
            encoder=encoder,
            num_labels=config.num_labels,
            num_mel_bins=config.num_mel_bins,
            classifier_dropout=config.classifier_dropout,
            pooling_mode=config.pooling_mode,
            label2id=LABEL2ID,
            id2label=ID2LABEL,
        )

        if config.freeze_feature_encoder:
            logger.info("Freezing Zipformer encoder parameters...")
            model.freeze_feature_encoder()
        else:
            logger.info("Fine-tuning full Zipformer encoder + classification head...")
            model.unfreeze_feature_encoder()

        return model, feature_extractor

    token = get_hf_token()
    logger.info("Loading feature extractor from %s...", model_name)
    hf_extractor = AutoFeatureExtractor.from_pretrained(model_name, token=token)

    logger.info(
        "Loading AutoModelForAudioClassification from %s with %d labels...",
        model_name,
        config.num_labels,
    )
    hf_model = AutoModelForAudioClassification.from_pretrained(
        model_name,
        num_labels=config.num_labels,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        token=token,
    )

    if config.freeze_feature_encoder and hasattr(hf_model, "freeze_feature_encoder"):
        logger.info("Freezing feature encoder layers...")
        hf_model.freeze_feature_encoder()

    return hf_model, hf_extractor
