"""Data processing, mapping, and dataset loaders."""

from vietnamese_dialect_classification.data.dataset import (
    AudioClassificationCollator,
    VietnameseDialectAudioDataset,
)
from vietnamese_dialect_classification.data.dummy_audio import (
    create_dummy_audio_subset,
    generate_dummy_wav,
)
from vietnamese_dialect_classification.data.hf_publisher import (
    build_dataset_dict,
    push_metadata_to_hub,
)
from vietnamese_dialect_classification.data.province_mapping import (
    ProvinceMapper,
    normalize_province_key,
    strip_accents,
)
from vietnamese_dialect_classification.data.vimd_audio import (
    download_and_extract_vimd_audio,
    extract_audio_bytes_to_wav,
    list_vimd_parquet_shards,
)
from vietnamese_dialect_classification.data.vimd_metadata import (
    download_all_vimd_metadata,
    enrich_metadata_with_regions,
    fetch_vimd_metadata_split,
)

__all__ = [
    "AudioClassificationCollator",
    "ProvinceMapper",
    "VietnameseDialectAudioDataset",
    "build_dataset_dict",
    "create_dummy_audio_subset",
    "download_all_vimd_metadata",
    "download_and_extract_vimd_audio",
    "enrich_metadata_with_regions",
    "extract_audio_bytes_to_wav",
    "fetch_vimd_metadata_split",
    "generate_dummy_wav",
    "list_vimd_parquet_shards",
    "normalize_province_key",
    "push_metadata_to_hub",
    "strip_accents",
]
