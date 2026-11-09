#!/usr/bin/env python3
"""Script to download ViMD metadata, map 3 regions, create dummy audio, and push to HF."""

import argparse
import sys
from pathlib import Path

# Add src to path so script can be run directly
root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir / "src"))

from vietnamese_dialect_classification.cli import prepare_metadata_cmd  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for metadata preparation script.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Prepare Vietnamese Dialect Metadata and upload to Hugging Face Hub."
    )
    parser.add_argument(
        "--source-repo",
        type=str,
        default="nguyendv02/ViMD_Dataset",
        help="Source ViMD dataset repo on Hugging Face",
    )
    parser.add_argument(
        "--target-repo",
        type=str,
        default="aiai-laboratory/vietnamese-dialect-metadata",
        help="Target metadata repo on Hugging Face",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/metadata",
        help="Directory to save local parquet files",
    )
    parser.add_argument(
        "--dummy-dir",
        type=str,
        default="data/dummy_audio",
        help="Directory to save dummy audio WAVs",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading remote shards even if local parquet files exist",
    )
    parser.add_argument(
        "--generate-dummy-audio",
        action="store_true",
        default=True,
        help="Generate synthetic dummy audio files for testing",
    )
    parser.add_argument(
        "--num-dummy-per-region",
        type=int,
        default=2,
        help="Number of dummy audio clips to generate per region",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Number of concurrent workers for shard downloading",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push metadata DatasetDict to Hugging Face Hub",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Publish to Hugging Face as public repo instead of private",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_metadata_cmd(args)
