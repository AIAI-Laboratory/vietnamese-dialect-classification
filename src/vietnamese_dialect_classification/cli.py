"""Main Command Line Interface for vietnamese-dialect-classification."""

import argparse

from vietnamese_dialect_classification.config.schema import ExperimentConfig
from vietnamese_dialect_classification.data.dummy_audio import create_dummy_audio_subset
from vietnamese_dialect_classification.data.hf_publisher import push_metadata_to_hub
from vietnamese_dialect_classification.data.vimd_metadata import download_all_vimd_metadata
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


def train_cmd(args: argparse.Namespace) -> None:
    """Run model training using configuration file.

    Args:
        args: Parsed CLI arguments.
    """
    setup_logging()
    config = ExperimentConfig.from_yaml(args.config)
    train_dialect_model(config)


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

    # Subcommand: train
    train_parser = subparsers.add_parser("train", help="Train dialect classification model")
    train_parser.add_argument(
        "--config",
        type=str,
        default="configs/default_train.yaml",
        help="Path to YAML training configuration file",
    )
    train_parser.set_defaults(func=train_cmd)

    parsed_args = parser.parse_args()
    parsed_args.func(parsed_args)


if __name__ == "__main__":
    main()
