#!/usr/bin/env python3
"""Generate dynamic Model Card README.md for Hugging Face Hub upload."""

import argparse
import sys
from pathlib import Path

# Add src to path so script can be run directly
root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir / "src"))

from huggingface_hub import HfApi  # noqa: E402

from vietnamese_dialect_classification.config.schema import ExperimentConfig  # noqa: E402
from vietnamese_dialect_classification.models.model_card import (  # noqa: E402
    DEFAULT_GITHUB_URL,
    DEFAULT_TARGET_REPO,
    generate_and_save_model_card,
)
from vietnamese_dialect_classification.utils.env import get_hf_token  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model card generation.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Generate dynamic README.md model card for Hugging Face Hub."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/zipformer_dialect",
        help="Directory containing trained model weights and evaluation results",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to training YAML configuration file",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_TARGET_REPO,
        help="Target Hugging Face repository ID",
    )
    parser.add_argument(
        "--github-url",
        type=str,
        default=DEFAULT_GITHUB_URL,
        help="GitHub repository reference URL",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload model folder (weights, config, README) to Hugging Face Hub",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create private repo on Hugging Face if it does not exist",
    )
    return parser.parse_args()


def main() -> None:
    """Execute model card generation and optional upload to Hugging Face Hub."""
    args = parse_args()
    config = ExperimentConfig.from_yaml(args.config) if Path(args.config).exists() else None

    readme_path = generate_and_save_model_card(
        output_dir=args.output_dir,
        config=config,
        repo_id=args.repo_id,
        github_url=args.github_url,
    )
    print(f"Generated dynamic Model Card README at: {readme_path}")

    if args.push_to_hub:
        token = get_hf_token()
        if not token:
            print("Error: HF_TOKEN not found in environment or .env file.")
            sys.exit(1)

        print(f"Pushing model folder '{args.output_dir}' to Hugging Face Hub '{args.repo_id}'...")
        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=args.output_dir,
            repo_id=args.repo_id,
            repo_type="model",
            ignore_patterns=["checkpoint-*", "*.pth", "*.pt", "*.bin"],
        )
        print(f"Model successfully published to: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
