"""Unit tests for dummy audio generation, dataset loading, and metrics."""

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import soundfile as sf

from vietnamese_dialect_classification.data.dataset import VietnameseDialectAudioDataset
from vietnamese_dialect_classification.data.dummy_audio import (
    create_dummy_audio_subset,
    generate_dummy_wav,
)
from vietnamese_dialect_classification.data.vimd_audio import extract_audio_bytes_to_wav
from vietnamese_dialect_classification.training.metrics import compute_dialect_metrics


def test_generate_dummy_wav(tmp_path: Path) -> None:
    """Verify single WAV file generation attributes."""
    dest = tmp_path / "test.wav"
    out = generate_dummy_wav(dest, duration_seconds=0.5, sampling_rate=16000, frequency=440.0)

    assert out.exists()
    data, sr = sf.read(out)
    assert sr == 16000
    assert len(data) == 8000
    assert np.max(np.abs(data)) > 0.0


def test_extract_audio_bytes_to_wav(tmp_path: Path) -> None:
    """Verify conversion of 44.1kHz stereo WAV bytes to 16kHz mono PCM_16 WAV file."""
    src_sr = 44100
    t = np.linspace(0.0, 0.5, src_sr // 2, endpoint=False)
    stereo = np.stack([np.sin(2 * np.pi * 440.0 * t), np.cos(2 * np.pi * 440.0 * t)], axis=1)

    buf = io.BytesIO()
    sf.write(buf, stereo, src_sr, format="WAV", subtype="PCM_16")
    raw_bytes = buf.getvalue()

    dest = tmp_path / "extracted_16k.wav"
    out = extract_audio_bytes_to_wav(raw_bytes, dest, target_sr=16000)

    assert out.exists()
    info = sf.info(out)
    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert info.frames == 8000


def test_create_dummy_audio_subset(tmp_path: Path) -> None:
    """Verify subset dummy audio generation and manifest generation."""
    sample_df = pd.DataFrame(
        [
            {"filename": "hanoi_1.wav", "dialect_region": "North", "split": "train"},
            {"filename": "hanoi_2.wav", "dialect_region": "North", "split": "train"},
            {"filename": "hue_1.wav", "dialect_region": "Central", "split": "train"},
            {"filename": "sg_1.wav", "dialect_region": "South", "split": "train"},
        ]
    )

    dummy_dir = tmp_path / "dummy_audio"
    subset = create_dummy_audio_subset(
        sample_df,
        output_dir=dummy_dir,
        num_samples_per_region=1,
    )

    assert len(subset) == 3
    assert (dummy_dir / "sample_manifest.csv").exists()
    assert (dummy_dir / "sample_metadata.parquet").exists()


def test_vietnamese_dialect_audio_dataset(tmp_path: Path) -> None:
    """Verify loading dataset with dummy fallback and existing audio."""
    wav_path = tmp_path / "test_01.wav"
    generate_dummy_wav(wav_path, duration_seconds=1.0, sampling_rate=16000)

    df = pd.DataFrame(
        [
            {"filename": "test_01.wav", "label": 0, "dialect_region": "North"},
            {"filename": "missing.wav", "label": 1, "dialect_region": "Central"},
        ]
    )

    # Test with use_dummy_audio=True for missing audio fallback
    ds = VietnameseDialectAudioDataset(
        data=df,
        audio_dir=tmp_path,
        sampling_rate=16000,
        max_duration_seconds=5.0,
        use_dummy_audio=True,
    )

    assert len(ds) == 2
    item0 = ds[0]
    assert item0["label"] == 0
    assert len(item0["input_values"]) == 16000

    item1 = ds[1]
    assert item1["label"] == 1
    assert len(item1["input_values"]) == 16000


def test_compute_dialect_metrics() -> None:
    """Verify calculation of accuracy, macro F1, and per-class F1."""
    # 3 classes: [North, Central, South]
    logits = np.array(
        [
            [2.0, 0.5, 0.1],  # Pred 0
            [0.2, 3.0, 0.5],  # Pred 1
            [0.1, 0.2, 2.5],  # Pred 2
            [2.0, 0.1, 0.5],  # Pred 0
        ]
    )
    labels = np.array([0, 1, 2, 0])

    eval_pred = SimpleNamespace(predictions=logits, label_ids=labels)
    metrics = compute_dialect_metrics(eval_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["f1_north"] == 1.0
    assert metrics["f1_central"] == 1.0
    assert metrics["f1_south"] == 1.0
