"""Dummy audio file generator for local testing and pipeline validation."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

logger = logging.getLogger(__name__)


def generate_dummy_wav(
    output_path: str | Path,
    duration_seconds: float = 1.0,
    sampling_rate: int = 16000,
    frequency: float = 440.0,
) -> Path:
    """Generate a synthetic 16kHz mono WAV file containing a gentle sine wave tone.

    Args:
        output_path: Path to the target .wav file.
        duration_seconds: Audio duration in seconds. Defaults to 1.0.
        sampling_rate: Audio sampling rate in Hz. Defaults to 16000.
        frequency: Fundamental frequency in Hz of the sine wave. Defaults to 440.0.

    Returns:
        Path to the written .wav file.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    num_samples = int(duration_seconds * sampling_rate)
    time_steps = np.linspace(0.0, duration_seconds, num_samples, endpoint=False)
    # Generate pure tone with Hann window envelope to prevent clicks
    waveform = np.sin(2.0 * np.pi * frequency * time_steps) * 0.5
    window = np.hanning(num_samples)
    waveform = (waveform * window).astype(np.float32)

    sf.write(dest, waveform, sampling_rate, subtype="PCM_16")
    return dest


def create_dummy_audio_subset(
    metadata_df: pd.DataFrame,
    output_dir: str | Path,
    num_samples_per_region: int = 2,
    sampling_rate: int = 16000,
) -> pd.DataFrame:
    """Extract sample rows from metadata and generate matching dummy WAV files.

    Args:
        metadata_df: DataFrame with 'filename', 'dialect_region', and 'split' columns.
        output_dir: Directory where .wav files will be saved.
        num_samples_per_region: Number of audio samples to generate per dialect region.
        sampling_rate: Audio sampling rate in Hz.

    Returns:
        DataFrame containing the subset of rows with an added 'audio_path' column.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_dfs: list[pd.DataFrame] = []
    # Sample balanced across splits and regions
    group_cols = ["split", "dialect_region"]
    for _, group in metadata_df.groupby(group_cols):
        take = min(num_samples_per_region, len(group))
        selected_dfs.append(group.head(take))

    subset_df = pd.concat(selected_dfs, ignore_index=True)
    audio_paths: list[str] = []

    frequencies = {"North": 440.0, "Central": 554.37, "South": 659.25}

    for idx, row in subset_df.iterrows():
        fname = row["filename"]
        if not fname.endswith(".wav"):
            fname = f"{fname}.wav"
        file_path = out_dir / fname
        region = row.get("dialect_region", "North")
        freq = frequencies.get(region, 440.0)

        # Generate varying tone length (1.0 to 1.5s)
        duration = 1.0 + (idx % 3) * 0.25
        generate_dummy_wav(
            output_path=file_path,
            duration_seconds=duration,
            sampling_rate=sampling_rate,
            frequency=freq,
        )
        audio_paths.append(str(file_path.resolve()))

    subset_df["audio_path"] = audio_paths

    manifest_csv = out_dir / "sample_manifest.csv"
    manifest_parquet = out_dir / "sample_metadata.parquet"
    subset_df.to_csv(manifest_csv, index=False)
    subset_df.to_parquet(manifest_parquet, index=False)

    logger.info(
        "Generated %d dummy audio files in %s (manifests saved).",
        len(subset_df),
        out_dir,
    )
    return subset_df

