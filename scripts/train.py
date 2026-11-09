#!/usr/bin/env python3
"""Script to run dialect classification training."""

import argparse
import sys
from pathlib import Path

# Add src to path so script can be run directly
root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir / "src"))

from vietnamese_dialect_classification.cli import train_cmd  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for training script.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Train Vietnamese Dialect Classifier.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to YAML training configuration file",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_cmd(args)

