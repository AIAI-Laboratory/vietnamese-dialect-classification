"""Download and enrich metadata from nguyendv02/ViMD_Dataset without raw audio."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from vietnamese_dialect_classification.data.province_mapping import ProvinceMapper
from vietnamese_dialect_classification.utils.env import get_hf_token

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_REPO = "nguyendv02/ViMD_Dataset"
METADATA_COLUMNS = [
    "region",
    "province_code",
    "province_name",
    "filename",
    "text",
    "speakerID",
    "gender",
]
SPLIT_MAPPING = {
    "train": "train",
    "valid": "val",
    "test": "test",
}


def _read_parquet_metadata(
    fs: HfFileSystem,
    remote_path: str,
    columns: list[str],
) -> pd.DataFrame:
    """Read specific metadata columns from a remote Parquet file via HTTP range requests.

    Args:
        fs: Hugging Face filesystem instance.
        remote_path: Remote path in HF filesystem.
        columns: List of column names to project and read.

    Returns:
        Pandas DataFrame containing the projected columns.
    """
    with fs.open(remote_path, "rb") as file_obj:
        parquet_file = pq.ParquetFile(file_obj)
        table = parquet_file.read(columns=columns)
        return table.to_pandas()


def fetch_vimd_metadata_split(
    split_prefix: str,
    source_repo: str = DEFAULT_SOURCE_REPO,
    max_workers: int = 16,
    fs: HfFileSystem | None = None,
) -> pd.DataFrame:
    """Fetch all metadata shards for a given split prefix ('train', 'valid', or 'test').

    Args:
        split_prefix: Name of split file prefix (e.g., 'train', 'valid', 'test').
        source_repo: Hugging Face dataset identifier.
        max_workers: Number of concurrent worker threads.
        fs: Optional pre-configured HfFileSystem instance.

    Returns:
        Combined pandas DataFrame for the specified split.

    Raises:
        FileNotFoundError: If no parquet shards match the split prefix.
    """
    if fs is None:
        token = get_hf_token()
        fs = HfFileSystem(token=token)

    glob_pattern = f"datasets/{source_repo}/data/{split_prefix}*.parquet"
    matching_files = sorted(fs.glob(glob_pattern))
    if not matching_files:
        raise FileNotFoundError(f"No parquet shards found matching pattern: {glob_pattern}")

    logger.info(
        "Fetching %d shards for split '%s' from %s with %d workers...",
        len(matching_files),
        split_prefix,
        source_repo,
        max_workers,
    )

    def _worker(file_path: str) -> pd.DataFrame:
        return _read_parquet_metadata(fs, file_path, METADATA_COLUMNS)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        dataframes = list(executor.map(_worker, matching_files))

    combined = pd.concat(dataframes, ignore_index=True)
    logger.info("Loaded %d rows for split '%s'.", len(combined), split_prefix)
    return combined


def enrich_metadata_with_regions(
    df: pd.DataFrame,
    split_name: str,
    mapper: ProvinceMapper | None = None,
) -> pd.DataFrame:
    """Add 3-region dialect classification columns and standard split names.

    Args:
        df: Raw DataFrame containing 'province_name'.
        split_name: Normalized split name ('train', 'val', or 'test').
        mapper: Optional ProvinceMapper instance.

    Returns:
        Enriched DataFrame with dialect_region, dialect_name_vi, label, and split columns.
    """
    if mapper is None:
        mapper = ProvinceMapper()

    enriched = df.copy()

    canonical_names: list[str] = []
    regions: list[str] = []
    names_vi: list[str] = []
    labels: list[int] = []

    for prov in enriched["province_name"]:
        canonical, region_en, name_vi, region_id = mapper.map_province(prov)
        canonical_names.append(canonical)
        regions.append(region_en)
        names_vi.append(name_vi)
        labels.append(region_id)

    enriched["province_canonical"] = canonical_names
    enriched["dialect_region"] = regions
    enriched["dialect_name_vi"] = names_vi
    enriched["label"] = labels
    enriched["split"] = split_name

    # Order columns logically
    ordered_columns = [
        "filename",
        "split",
        "label",
        "dialect_region",
        "dialect_name_vi",
        "province_name",
        "province_canonical",
        "province_code",
        "speakerID",
        "gender",
        "text",
    ]
    remaining = [col for col in enriched.columns if col not in ordered_columns]
    return enriched[ordered_columns + remaining]


def download_all_vimd_metadata(
    output_dir: str | Path,
    source_repo: str = DEFAULT_SOURCE_REPO,
    max_workers: int = 16,
    force_download: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download all splits metadata, enrich with regions, and save to local directory.

    Args:
        output_dir: Directory to save train.parquet, val.parquet, test.parquet, stats.json.
        source_repo: Source Hugging Face repository.
        max_workers: Concurrency level for shard downloads.
        force_download: Whether to re-download shards if local parquets already exist.

    Returns:
        Dictionary mapping normalized split names ('train', 'val', 'test') to DataFrames.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    expected_files = [out_path / f"{s}.parquet" for s in ["train", "val", "test"]]
    if not force_download and all(p.exists() for p in expected_files):
        logger.info("Found existing metadata parquet files in %s. Loading from local...", out_path)
        return {s: pd.read_parquet(out_path / f"{s}.parquet") for s in ["train", "val", "test"]}

    token = get_hf_token()
    fs = HfFileSystem(token=token)
    mapper = ProvinceMapper()

    result_dfs: dict[str, pd.DataFrame] = {}
    stats: dict[str, Any] = {
        "source_repo": source_repo,
        "splits": {},
        "regions_distribution": {},
    }

    for raw_split, norm_split in SPLIT_MAPPING.items():
        raw_df = fetch_vimd_metadata_split(
            split_prefix=raw_split,
            source_repo=source_repo,
            max_workers=max_workers,
            fs=fs,
        )
        enriched_df = enrich_metadata_with_regions(raw_df, split_name=norm_split, mapper=mapper)
        result_dfs[norm_split] = enriched_df

        parquet_file = out_path / f"{norm_split}.parquet"
        enriched_df.to_parquet(parquet_file, index=False)
        logger.info("Saved %s to %s", norm_split, parquet_file)

        split_counts = enriched_df["dialect_region"].value_counts().to_dict()
        stats["splits"][norm_split] = {
            "total_samples": len(enriched_df),
            "num_provinces": int(enriched_df["province_name"].nunique()),
            "num_speakers": int(enriched_df["speakerID"].nunique()),
            "region_counts": split_counts,
        }

    # Combined stats across all splits
    all_df = pd.concat(list(result_dfs.values()), ignore_index=True)
    stats["total_samples"] = len(all_df)
    stats["regions_distribution"] = all_df["dialect_region"].value_counts().to_dict()
    stats["provinces_count"] = int(all_df["province_name"].nunique())

    stats_file = out_path / "stats.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    logger.info("Dataset statistics saved to %s", stats_file)

    return result_dfs
