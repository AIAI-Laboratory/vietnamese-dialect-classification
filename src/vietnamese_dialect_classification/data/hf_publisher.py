"""Publisher module for pushing metadata DatasetDict to Hugging Face Hub."""

import logging

import pandas as pd
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
from huggingface_hub import HfApi

from vietnamese_dialect_classification.utils.env import get_hf_token

logger = logging.getLogger(__name__)

DEFAULT_TARGET_REPO = "aiai-laboratory/vietnamese-dialect-metadata"

DATASET_README_TEMPLATE = """---
annotations_creators:
- machine-derived
language:
- vi
language_creators:
- found
license: cc-by-nc-nd-4.0
multilinguality:
- monolingual
pretty_name: Vietnamese 3-Region Dialect Metadata (ViMD)
size_categories:
- 10K<n<100K
source_datasets:
- nguyendv02/ViMD_Dataset
tags:
- audio
- dialect-classification
- vietnamese
- speech
task_categories:
- audio-classification
task_ids:
- dialect-identification
---

# Vietnamese 3-Region Dialect Metadata

This repository hosts standardized 3-region (**North / Central / South**) metadata
derived from **ViMD_Dataset** ([nguyendv02/ViMD_Dataset](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset)).

## Dataset Summary
- **Original Source**: *Multi-Dialect Vietnamese* (EMNLP 2024, Nguyen et al.).
- **Task**: 3-Region Vietnamese Dialect Identification (Bắc - Trung - Nam).
- **Provinces Covered**: All 63 provinces and cities of Vietnam mapped to broad regions.
- **Labels**:
  - `0`: `North` (Bắc Bộ - 25 tỉnh/thành)
  - `1`: `Central` (Trung Bộ & Tây Nguyên - 19 tỉnh/thành)
  - `2`: `South` (Nam Bộ - 19 tỉnh/thành)

## Split Statistics
| Split | Total Samples | North | Central | South |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | {train_total} | {train_north} | {train_central} | {train_south} |
| **Val** | {val_total} | {val_north} | {val_central} | {val_south} |
| **Test** | {test_total} | {test_north} | {test_central} | {test_south} |
| **Total** | {total_all} | {total_north} | {total_central} | {total_south} |

## Usage
```python
from datasets import load_dataset

dataset = load_dataset("{target_repo}")
print(dataset)
print("Sample row:", dataset["train"][0])
```
"""


def build_dataset_dict(splits_dfs: dict[str, pd.DataFrame]) -> DatasetDict:
    """Build a Hugging Face DatasetDict with typed schema and ClassLabel.

    Args:
        splits_dfs: Dictionary mapping split names ('train', 'val', 'test') to DataFrames.

    Returns:
        DatasetDict ready for push to Hub.
    """
    class_label = ClassLabel(names=["North", "Central", "South"])

    features = Features(
        {
            "filename": Value("string"),
            "split": Value("string"),
            "label": class_label,
            "dialect_region": Value("string"),
            "dialect_name_vi": Value("string"),
            "region": Value("string"),
            "province_name": Value("string"),
            "province_canonical": Value("string"),
            "province_code": Value("int64"),
            "speakerID": Value("string"),
            "gender": Value("int64"),
            "text": Value("string"),
        }
    )

    dataset_dict = DatasetDict()
    for split_name, df in splits_dfs.items():
        dataset_dict[split_name] = Dataset.from_pandas(df, features=features, preserve_index=False)

    return dataset_dict


def push_metadata_to_hub(
    splits_dfs: dict[str, pd.DataFrame],
    target_repo: str = DEFAULT_TARGET_REPO,
    private: bool = True,
    token: str | None = None,
) -> str:
    """Push enriched metadata DatasetDict to Hugging Face Hub.

    Args:
        splits_dfs: Dictionary mapping split names ('train', 'val', 'test') to DataFrames.
        target_repo: Target Hugging Face dataset identifier.
        private: Whether to set the dataset repository visibility to private.
        token: Optional Hugging Face API token. If None, reads from environment.

    Returns:
        Hugging Face Hub repository URL.

    Raises:
        ValueError: If HF token is not provided or found in environment.
    """
    hf_token = token or get_hf_token()
    if not hf_token:
        raise ValueError(
            "Hugging Face token not found. Please set HF_TOKEN in .env or provide it directly."
        )

    api = HfApi(token=hf_token)

    logger.info("Ensuring target repository '%s' exists (private=%s)...", target_repo, private)
    api.create_repo(
        repo_id=target_repo,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    ds_dict = build_dataset_dict(splits_dfs)
    logger.info("Pushing DatasetDict to %s ...", target_repo)
    ds_dict.push_to_hub(
        repo_id=target_repo,
        token=hf_token,
        private=private,
    )

    # Compute statistics for README
    def _counts(split: str, region: str) -> int:
        if split not in splits_dfs:
            return 0
        return int((splits_dfs[split]["dialect_region"] == region).sum())

    train_n = _counts("train", "North")
    train_c = _counts("train", "Central")
    train_s = _counts("train", "South")
    train_tot = len(splits_dfs.get("train", []))

    val_n = _counts("val", "North")
    val_c = _counts("val", "Central")
    val_s = _counts("val", "South")
    val_tot = len(splits_dfs.get("val", []))

    test_n = _counts("test", "North")
    test_c = _counts("test", "Central")
    test_s = _counts("test", "South")
    test_tot = len(splits_dfs.get("test", []))

    readme_content = DATASET_README_TEMPLATE.format(
        target_repo=target_repo,
        train_total=train_tot,
        train_north=train_n,
        train_central=train_c,
        train_south=train_s,
        val_total=val_tot,
        val_north=val_n,
        val_central=val_c,
        val_south=val_s,
        test_total=test_tot,
        test_north=test_n,
        test_central=test_c,
        test_south=test_s,
        total_all=train_tot + val_tot + test_tot,
        total_north=train_n + val_n + test_n,
        total_central=train_c + val_c + test_c,
        total_south=train_s + val_s + test_s,
    )

    # Upload README.md card
    api.upload_file(
        path_or_fileobj=readme_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=target_repo,
        repo_type="dataset",
        commit_message="Update dataset card with 3-region statistics",
    )

    repo_url = f"https://huggingface.co/datasets/{target_repo}"
    logger.info("Successfully pushed metadata dataset to %s", repo_url)
    return repo_url
