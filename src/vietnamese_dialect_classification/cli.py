"""Main Command Line Interface for vietnamese-dialect-classification."""

import argparse
from pathlib import Path

from vietnamese_dialect_classification.config.schema import ExperimentConfig
from vietnamese_dialect_classification.data.dummy_audio import create_dummy_audio_subset
from vietnamese_dialect_classification.data.hf_publisher import push_metadata_to_hub
from vietnamese_dialect_classification.data.vimd_audio import download_and_extract_vimd_audio
from vietnamese_dialect_classification.data.vimd_metadata import download_all_vimd_metadata
from vietnamese_dialect_classification.models.model_card import (
    DEFAULT_GITHUB_URL,
    DEFAULT_TARGET_REPO,
    generate_and_save_model_card,
)
from vietnamese_dialect_classification.training.trainer import train_dialect_model
from vietnamese_dialect_classification.utils.env import setup_logging


def prepare_metadata_cmd(args: argparse.Namespace) -> None:
    """Run metadata download, region enrichment, dummy audio generation, and HF upload.

    Args:
        args: Parsed CLI arguments.
    """
    setup_logging()

    print(f"Downloading metadata from {args.source_repo}...")
    splits_dfs = download_all_vimd_metadata(
        output_dir=args.output_dir,
        source_repo=args.source_repo,
        max_workers=args.max_workers,
        force_download=args.force_download,
    )

    if args.generate_dummy_audio:
        print(f"Generating dummy audio in {args.dummy_dir}...")
        # Concatenate samples from all splits for dummy audio coverage
        all_df = splits_dfs["train"]
        create_dummy_audio_subset(
            metadata_df=all_df,
            output_dir=args.dummy_dir,
            num_samples_per_region=args.num_dummy_per_region,
        )

    if args.push_to_hub:
        print(f"Pushing metadata DatasetDict to Hugging Face ({args.target_repo})...")
        repo_url = push_metadata_to_hub(
            splits_dfs=splits_dfs,
            target_repo=args.target_repo,
            private=not args.public,
        )
        print(f"Metadata published successfully: {repo_url}")


def download_audio_cmd(args: argparse.Namespace) -> None:
    """Download and extract raw ViMD audio clips to local WAV directory.

    Args:
        args: Parsed CLI arguments.
    """
    setup_logging()
    splits = args.splits if getattr(args, "splits", None) else None
    stats = download_and_extract_vimd_audio(
        output_dir=args.output_dir,
        source_repo=args.source_repo,
        splits=splits,
        target_sr=args.sampling_rate,
        max_workers=args.max_workers,
        skip_existing=not args.force_download,
    )
    print(
        f"Audio extraction complete: {stats['total_wav_files']} WAV files in {stats['output_dir']}"
    )


def train_cmd(args: argparse.Namespace) -> None:
    """Run model training using configuration file.

    Args:
        args: Parsed CLI arguments.
    """
    setup_logging()
    config = ExperimentConfig.from_yaml(args.config)
    train_dialect_model(config)


def generate_card_cmd(args: argparse.Namespace) -> None:
    """Generate dynamic Hugging Face Model Card README.

    Args:
        args: Parsed CLI arguments.
    """
    setup_logging()
    config = ExperimentConfig.from_yaml(args.config) if Path(args.config).exists() else None
    readme_path = generate_and_save_model_card(
        output_dir=args.output_dir,
        config=config,
        repo_id=args.repo_id,
        github_url=args.github_url,
    )
    print(f"Model Card generated successfully at: {readme_path}")


def main() -> None:
    """Entry point for CLI commands."""
    parser = argparse.ArgumentParser(
        prog="vietnamese-dialect-classification",
        description="Vietnamese 3-Region Dialect Classification Toolkit",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: prepare-data
    prep_parser = subparsers.add_parser("prepare-data", help="Download metadata & prepare dataset")
    prep_parser.add_argument(
        "--source-repo",
        type=str,
        default="nguyendv02/ViMD_Dataset",
        help="Source dataset repo on Hugging Face",
    )
    prep_parser.add_argument(
        "--target-repo",
        type=str,
        default="aiai-laboratory/vietnamese-dialect-metadata",
        help="Target metadata repo on Hugging Face",
    )
    prep_parser.add_argument(
        "--output-dir",
        type=str,
        default="data/metadata",
        help="Directory to save local parquet splits",
    )
    prep_parser.add_argument(
        "--dummy-dir",
        type=str,
        default="data/dummy_audio",
        help="Directory to save dummy audio WAVs",
    )
    prep_parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading remote shards even if local parquet files exist",
    )
    prep_parser.add_argument(
        "--generate-dummy-audio",
        action="store_true",
        default=True,
        help="Generate synthetic dummy audio files for testing",
    )
    prep_parser.add_argument(
        "--num-dummy-per-region",
        type=int,
        default=2,
        help="Number of dummy audio clips to generate per region",
    )
    prep_parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Number of concurrent workers for shard downloading",
    )
    prep_parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push metadata DatasetDict to Hugging Face Hub",
    )
    prep_parser.add_argument(
        "--public",
        action="store_true",
        help="Publish to Hugging Face as public repo instead of private",
    )
    prep_parser.set_defaults(func=prepare_metadata_cmd)

    # Subcommand: download-audio
    audio_parser = subparsers.add_parser(
        "download-audio", help="Download and extract raw ViMD audio clips as 16kHz Mono WAV"
    )
    audio_parser.add_argument(
        "--source-repo",
        type=str,
        default="nguyendv02/ViMD_Dataset",
        help="Source dataset repo on Hugging Face",
    )
    audio_parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw_audio",
        help="Directory to save extracted .wav files",
    )
    audio_parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=None,
        help="Optional subset of splits to download (default: all splits)",
    )
    audio_parser.add_argument(
        "--sampling-rate",
        type=int,
        default=16000,
        help="Target audio sampling rate in Hz (default: 16000)",
    )
    audio_parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Number of concurrent workers for shard downloading and extraction",
    )
    audio_parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading and re-extracting even if WAV files exist",
    )
    audio_parser.set_defaults(func=download_audio_cmd)

    # Subcommand: train
    train_parser = subparsers.add_parser("train", help="Train dialect classification model")
    train_parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to YAML training configuration file",
    )
    train_parser.set_defaults(func=train_cmd)

    # Subcommand: generate-card
    card_parser = subparsers.add_parser(
        "generate-card", help="Generate dynamic Hugging Face Model Card README"
    )
    card_parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/zipformer_dialect",
        help="Directory containing model checkpoints and metrics",
    )
    card_parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to YAML training configuration file",
    )
    card_parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_TARGET_REPO,
        help="Target Hugging Face repository ID",
    )
    card_parser.add_argument(
        "--github-url",
        type=str,
        default=DEFAULT_GITHUB_URL,
        help="GitHub repository reference URL",
    )
    card_parser.set_defaults(func=generate_card_cmd)

    parsed_args = parser.parse_args()
    parsed_args.func(parsed_args)


if __name__ == "__main__":
    main()
