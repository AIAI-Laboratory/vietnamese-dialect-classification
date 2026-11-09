"""Unit tests for VietASR / Zipformer feature extraction, encoder wrapper, and classifier."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import Tensor

from vietnamese_dialect_classification.config.schema import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from vietnamese_dialect_classification.data.dataset import AudioClassificationCollator
from vietnamese_dialect_classification.models.classifier import (
    build_model_and_extractor,
    is_zipformer_model,
)
from vietnamese_dialect_classification.models.zipformer import (
    ZipformerEncoderWrapper,
    ZipformerFeatureExtractor,
    ZipformerForAudioClassification,
    masked_mean_pooling,
)
from vietnamese_dialect_classification.training.trainer import (
    SafeAdamW,
    train_dialect_model,
)


class DummyScriptableEncoder(nn.Module):
    """Minimal scriptable encoder mimicking Icefall Zipformer EncoderModel."""

    def __init__(self, in_dim: int = 80, out_dim: int = 128) -> None:
        """Initialize dummy encoder."""
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, features: Tensor, feature_lengths: Tensor) -> tuple[Tensor, Tensor]:
        """Subsample time by 2 and project features."""
        encoded = self.proj(features[:, ::2, :])
        out_lengths = (feature_lengths + 1) // 2
        return encoded, out_lengths


class DummyAsrModelWithEncoder(nn.Module):
    """Minimal scriptable ASR container exposing `.encoder` like export.py."""

    def __init__(self, in_dim: int = 80, out_dim: int = 128) -> None:
        """Initialize dummy ASR model."""
        super().__init__()
        self.encoder = DummyScriptableEncoder(in_dim=in_dim, out_dim=out_dim)

    def forward(self, features: Tensor, feature_lengths: Tensor) -> tuple[Tensor, Tensor]:
        """Forward through encoder."""
        return self.encoder(features, feature_lengths)


def test_zipformer_feature_extractor_and_collator(tmp_path: Path) -> None:
    """Verify 80-dim Fbank extraction, variable-length padding, and save/load."""
    extractor = ZipformerFeatureExtractor(sampling_rate=16000, num_mel_bins=80)

    wav_1s = np.sin(np.linspace(0, 2 * np.pi * 440, 16000, dtype=np.float32))
    wav_2s = np.sin(np.linspace(0, 2 * np.pi * 440, 32000, dtype=np.float32))

    collator = AudioClassificationCollator(feature_extractor=extractor, sampling_rate=16000)
    batch = [
        {"input_values": wav_1s, "label": 0},
        {"input_values": wav_2s, "label": 2},
    ]

    features = collator(batch)
    assert "input_values" in features
    assert "feature_lengths" in features
    assert "labels" in features
    assert features["input_values"].shape[0] == 2
    assert features["input_values"].shape[2] == 80
    assert features["feature_lengths"][0] < features["feature_lengths"][1]
    assert list(features["labels"].tolist()) == [0, 2]

    # Verify save_pretrained and from_pretrained
    extractor.save_pretrained(tmp_path)
    loaded = ZipformerFeatureExtractor.from_pretrained(tmp_path)
    assert loaded.num_mel_bins == 80
    assert loaded.sampling_rate == 16000


def test_masked_mean_pooling_ignores_padding() -> None:
    """Verify that padded frames do not affect the pooled utterance vector."""
    # Sample 0 has valid length 2; frame 2 and 3 have huge garbage padding values
    hidden = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [999.0, -999.0], [500.0, 500.0]],
            [[2.0, 2.0], [4.0, 4.0], [6.0, 6.0], [0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    lengths = torch.tensor([2, 3], dtype=torch.long)

    pooled = masked_mean_pooling(hidden, lengths)
    expected = torch.tensor(
        [
            [2.0, 3.0],
            [4.0, 4.0],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(pooled, expected)


def test_zipformer_audio_classification_forward_and_freeze() -> None:
    """Verify forward pass, loss computation, and encoder freezing/unfreezing."""
    base_encoder = DummyScriptableEncoder(in_dim=80, out_dim=64)
    wrapper = ZipformerEncoderWrapper(encoder=base_encoder)
    model = ZipformerForAudioClassification(
        encoder=wrapper,
        num_labels=3,
        num_mel_bins=80,
        pooling_mode="mean",
    )
    assert model.encoder_dim == 64

    feats = torch.randn(4, 120, 80)
    feat_lens = torch.tensor([120, 90, 60, 100], dtype=torch.long)
    labels = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    out = model(input_values=feats, feature_lengths=feat_lens, labels=labels)
    assert out.loss is not None
    assert out.logits.shape == (4, 3)

    # Test freezing and unfreezing
    model.freeze_feature_encoder()
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    model.unfreeze_feature_encoder()
    assert all(p.requires_grad for p in model.encoder.parameters())


def test_build_model_and_extractor_from_torchscript_checkpoint(tmp_path: Path) -> None:
    """Verify end-to-end loading from a serialized TorchScript jit_script.pt file."""
    scripted_asr = torch.jit.script(DummyAsrModelWithEncoder(in_dim=80, out_dim=96))
    ckpt_file = tmp_path / "jit_script.pt"
    scripted_asr.save(str(ckpt_file))

    cfg = ModelConfig(
        pretrained_model_name_or_path=str(tmp_path),
        model_type="zipformer",
        checkpoint_filename="jit_script.pt",
        num_labels=3,
        freeze_feature_encoder=False,
    )
    assert is_zipformer_model(cfg)

    model, extractor = build_model_and_extractor(cfg)
    assert isinstance(model, ZipformerForAudioClassification)
    assert isinstance(extractor, ZipformerFeatureExtractor)
    assert model.encoder_dim == 96


def test_train_dialect_model_with_torchscript_zipformer(tmp_path: Path) -> None:
    """Verify full train_dialect_model loop with TorchScript Zipformer and Trainer."""
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    scripted_asr = torch.jit.script(DummyAsrModelWithEncoder(in_dim=80, out_dim=64))
    scripted_asr.save(str(ckpt_dir / "jit_script.pt"))

    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()
    rows = [
        {"filename": "s0.wav", "label": 0, "dialect_region": "North"},
        {"filename": "s1.wav", "label": 1, "dialect_region": "Central"},
        {"filename": "s2.wav", "label": 2, "dialect_region": "South"},
    ]
    for split in ["train", "val", "test"]:
        pd.DataFrame(rows).to_parquet(meta_dir / f"{split}.parquet", index=False)

    out_dir = tmp_path / "output"
    exp_cfg = ExperimentConfig(
        data=DataConfig(
            metadata_dir=str(meta_dir),
            audio_dir=str(tmp_path / "missing_audio"),
            sampling_rate=16000,
            max_duration_seconds=1.0,
            use_dummy_audio=True,
        ),
        model=ModelConfig(
            pretrained_model_name_or_path=str(ckpt_dir),
            model_type="zipformer",
            checkpoint_filename="jit_script.pt",
            num_labels=3,
        ),
        training=TrainConfig(
            output_dir=str(out_dir),
            learning_rate=1e-3,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            num_train_epochs=1,
            warmup_ratio=0.1,
            dataloader_num_workers=0,
        ),
    )

    results = train_dialect_model(exp_cfg)
    assert "val" in results
    assert "test" in results
    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "preprocessor_config.json").exists()
    assert (out_dir / "eval_results.json").exists()


def test_safe_adamw_skips_nan_gradients() -> None:
    """Verify SafeAdamW preserves finite weights if a batch produces NaN/Inf gradients."""
    layer = nn.Linear(4, 2)
    orig_weight = layer.weight.detach().clone()
    opt = SafeAdamW(layer.parameters(), lr=1e-2)

    # Inject NaN gradient
    layer.weight.grad = torch.full_like(layer.weight, float("nan"))
    layer.bias.grad = torch.ones_like(layer.bias)
    opt.step()

    assert torch.allclose(layer.weight, orig_weight)
    assert layer.weight.grad is None
