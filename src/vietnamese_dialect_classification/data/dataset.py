"""PyTorch Dataset and DataCollator for dialect audio classification."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset
from transformers import BatchFeature

logger = logging.getLogger(__name__)


class VietnameseDialectAudioDataset(Dataset):
    """PyTorch Dataset for Vietnamese audio clips and 3-region dialect labels.

    Attributes:
        data: DataFrame containing sample rows with 'filename' and 'label'.
        audio_dir: Path to directory containing audio files.
        sampling_rate: Expected audio sampling rate in Hz.
        max_duration_seconds: Maximum allowed audio length before clipping.
        use_dummy_audio: If True, generate synthetic waveform when audio file is missing.
    """

    def __init__(
        self,
        data: pd.DataFrame | str | Path,
        audio_dir: str | Path = "data/dummy_audio",
        sampling_rate: int = 16000,
        max_duration_seconds: float = 10.0,
        use_dummy_audio: bool = False,
    ) -> None:
        """Initialize dataset.

        Args:
            data: DataFrame or path to parquet/csv file.
            audio_dir: Directory containing .wav audio files.
            sampling_rate: Target sampling rate in Hz.
            max_duration_seconds: Maximum duration in seconds.
            use_dummy_audio: Whether to synthesize waveforms if audio files are missing.
        """
        if isinstance(data, (str, Path)):
            path = Path(data)
            if path.suffix == ".parquet":
                self.data = pd.read_parquet(path)
            else:
                self.data = pd.read_csv(path)
        else:
            self.data = data.reset_index(drop=True)

        self.audio_dir = Path(audio_dir)
        self.sampling_rate = sampling_rate
        self.max_duration_seconds = max_duration_seconds
        self.max_samples = int(max_duration_seconds * sampling_rate)
        self.use_dummy_audio = use_dummy_audio

    def __len__(self) -> int:
        """Get total number of samples in the dataset."""
        return len(self.data)

    def _load_or_generate_audio(self, filename: str, label: int) -> np.ndarray:
        """Load audio file or synthesize dummy audio if file is missing.

        Args:
            filename: Audio file name (e.g. '11_0274.wav').
            label: Numeric region label (0, 1, or 2).

        Returns:
            Mono floating point audio waveform as numpy array.

        Raises:
            FileNotFoundError: If audio file is missing and use_dummy_audio is False.
        """
        if not filename.endswith(".wav"):
            filename = f"{filename}.wav"

        audio_path = self.audio_dir / filename
        if audio_path.exists():
            waveform, sr = sf.read(audio_path, dtype="float32")
            if waveform.ndim > 1:
                waveform = np.mean(waveform, axis=1)
            # If sampling rate differs, simple linear interpolation resample
            if sr != self.sampling_rate:
                new_len = int(len(waveform) * (self.sampling_rate / sr))
                waveform = np.interp(
                    np.linspace(0, len(waveform), new_len, endpoint=False),
                    np.arange(len(waveform)),
                    waveform,
                ).astype(np.float32)
            return waveform

        if self.use_dummy_audio:
            # Generate deterministic tone based on label
            frequencies = [440.0, 554.37, 659.25]
            freq = frequencies[label % len(frequencies)]
            num_samples = int(1.0 * self.sampling_rate)
            time_steps = np.linspace(0.0, 1.0, num_samples, endpoint=False)
            waveform = (np.sin(2.0 * np.pi * freq * time_steps) * 0.4).astype(np.float32)
            return waveform

        raise FileNotFoundError(
            f"Audio file '{audio_path}' does not exist and use_dummy_audio is set to False."
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Fetch sample item by index.

        Args:
            index: Row index.

        Returns:
            Dictionary with 'input_values' (raw waveform array) and 'label' (int).
        """
        row = self.data.iloc[index]
        filename = str(row["filename"])
        label = int(row["label"])

        waveform = self._load_or_generate_audio(filename, label)

        # Truncate if exceeds max_samples
        if len(waveform) > self.max_samples:
            waveform = waveform[: self.max_samples]

        return {
            "input_values": waveform,
            "label": label,
            "filename": filename,
            "dialect_region": str(row.get("dialect_region", "")),
        }


class AudioClassificationCollator:
    """Collator that pads audio waveforms and gathers batch tensors.

    Attributes:
        feature_extractor: Hugging Face FeatureExtractor (e.g. AutoFeatureExtractor).
        sampling_rate: Audio sampling rate in Hz.
        padding: Padding strategy ('longest' or 'max_length').
        max_length: Maximum sequence length for padding if specified.
    """

    def __init__(
        self,
        feature_extractor: Any,
        sampling_rate: int = 16000,
        padding: str = "longest",
        max_length: int | None = None,
    ) -> None:
        """Initialize collator.

        Args:
            feature_extractor: Hugging Face AutoFeatureExtractor instance.
            sampling_rate: Expected audio sampling rate.
            padding: Padding mode.
            max_length: Optional max sequence length.
        """
        self.feature_extractor = feature_extractor
        self.sampling_rate = sampling_rate
        self.padding = padding
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, Any]]) -> BatchFeature:
        """Process batch of items into model input tensors.

        Args:
            batch: List of dataset output dictionaries.

        Returns:
            BatchFeature containing input_values tensor and labels tensor.
        """
        raw_audios = [item["input_values"] for item in batch]
        labels = [item["label"] for item in batch]

        features: BatchFeature = self.feature_extractor(
            raw_audios,
            sampling_rate=self.sampling_rate,
            padding=self.padding,
            max_length=self.max_length,
            return_tensors="pt",
        )

        features["labels"] = torch.tensor(labels, dtype=torch.long)
        return features

