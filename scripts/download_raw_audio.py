#!/usr/bin/env python3
"""Script to download and extract raw audio clips from nguyendv02/ViMD_Dataset."""

import argparse
import sys
from pathlib import Path

# Add src to path so script can be run directly
root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir / "src"))

from vietnamese_dialect_classification.cli import download_audio_cmd  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for raw audio download script.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Download and extract raw audio from nguyendv02/ViMD_Dataset as 16kHz Mono WAV."
    )
    parser.add_argument(
        "--source-repo",
        type=str,
        default="nguyendv02/ViMD_Dataset",
        help="Source ViMD dataset repo on Hugging Face",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw_audio",
        help="Directory to save extracted 16kHz Mono WAV files",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=None,
        help="Optional subset of splits to extract (default: all splits)",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=16000,
        help="Target sampling rate in Hz (default: 16000)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Number of concurrent workers for shard download and audio extraction",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading and re-extracting shards even if already completed",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_audio_cmd(args)
