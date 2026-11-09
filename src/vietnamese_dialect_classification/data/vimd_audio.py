"""Download and extract raw audio from nguyendv02/ViMD_Dataset to local WAV files."""

import io
import json
import logging
import math
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

from vietnamese_dialect_classification.data.vimd_metadata import (
    DEFAULT_SOURCE_REPO,
    SPLIT_MAPPING,
)
from vietnamese_dialect_classification.utils.env import get_hf_token

logger = logging.getLogger(__name__)


def extract_audio_bytes_to_wav(
    audio_bytes: bytes,
    output_path: str | Path,
    target_sr: int = 16000,
) -> Path:
    """Decode raw audio bytes, convert to mono at target_sr, and save as PCM_16 WAV.

    Args:
        audio_bytes: Raw WAV/audio bytes from Parquet struct.
        output_path: Destination file path for the .wav file.
        target_sr: Target sampling rate in Hz (default 16000).

    Returns:
        Path to the written WAV file.
    """
    dest = Path(output_path)
    waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    # Convert stereo/multi-channel to mono
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1, dtype=np.float32)

    # High-quality polyphase resampling if sampling rate differs
    if sr != target_sr:
        gcd = math.gcd(target_sr, sr)
        up = target_sr // gcd
        down = sr // gcd
        waveform = resample_poly(waveform, up, down).astype(np.float32)

    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, waveform, target_sr, subtype="PCM_16")
    return dest


def process_vimd_parquet_shard(
    shard_filename: str,
    output_dir: Path,
    source_repo: str = DEFAULT_SOURCE_REPO,
    target_sr: int = 16000,
    skip_existing: bool = True,
    token: str | None = None,
    max_retries: int = 3,
) -> int:
    """Download a single Parquet shard to a temporary directory, extract WAVs, and clean up.

    Args:
        shard_filename: Relative path of shard in dataset repo
            (e.g. 'data/test-00000-of-00014.parquet').
        output_dir: Directory where extracted .wav files are stored.
        source_repo: Hugging Face dataset repository ID.
        target_sr: Target audio sampling rate in Hz.
        skip_existing: If True, skip writing WAV files that already exist and are non-empty.
        token: Optional Hugging Face authentication token.
        max_retries: Maximum number of download/process retry attempts on transient errors.

    Returns:
        Number of audio samples processed from the shard.
    """
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with tempfile.TemporaryDirectory(prefix="vimd_shard_") as tmp_dir:
                local_parquet = hf_hub_download(
                    repo_id=source_repo,
                    filename=shard_filename,
                    repo_type="dataset",
                    token=token,
                    local_dir=tmp_dir,
                )

                parquet_file = pq.ParquetFile(local_parquet)
                processed_count = 0

                for batch in parquet_file.iter_batches(
                    batch_size=32,
                    columns=["filename", "audio"],
                ):
                    batch_dict = batch.to_pydict()
                    filenames = batch_dict["filename"]
                    audios = batch_dict["audio"]

                    for raw_fname, audio_struct in zip(filenames, audios, strict=True):
                        fname = str(raw_fname)
                        if not fname.endswith(".wav"):
                            fname = f"{fname}.wav"

                        wav_path = output_dir / fname
                        if skip_existing and wav_path.exists() and wav_path.stat().st_size > 44:
                            processed_count += 1
                            continue

                        audio_bytes = audio_struct["bytes"]
                        extract_audio_bytes_to_wav(
                            audio_bytes=audio_bytes,
                            output_path=wav_path,
                            target_sr=target_sr,
                        )
                        processed_count += 1

                return processed_count
        except Exception as err:
            last_err = err
            logger.warning(
                "Attempt %d/%d failed for shard %s: %s",
                attempt,
                max_retries,
                shard_filename,
                err,
            )
            if attempt < max_retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(
        f"Failed to process shard {shard_filename} after {max_retries} attempts"
    ) from last_err


def list_vimd_parquet_shards(
    source_repo: str = DEFAULT_SOURCE_REPO,
    splits: list[str] | None = None,
    token: str | None = None,
) -> dict[str, list[str]]:
    """List remote Parquet shard filenames grouped by normalized split name.

    Args:
        source_repo: Hugging Face dataset repository ID.
        splits: Optional list of normalized split names ('train', 'val', 'test') to filter.
        token: Optional Hugging Face authentication token.

    Returns:
        Dictionary mapping normalized split name ('train', 'val', 'test') to list of shard paths.
    """
    api = HfApi(token=token)
    repo_files = api.list_repo_files(repo_id=source_repo, repo_type="dataset")

    shards_by_split: dict[str, list[str]] = {}
    for raw_split, norm_split in SPLIT_MAPPING.items():
        if splits is not None and norm_split not in splits:
            continue
        prefix = f"data/{raw_split}-"
        matching = sorted(f for f in repo_files if f.startswith(prefix) and f.endswith(".parquet"))
        shards_by_split[norm_split] = matching

    return shards_by_split


def download_and_extract_vimd_audio(
    output_dir: str | Path = "data/raw_audio",
    source_repo: str = DEFAULT_SOURCE_REPO,
    splits: list[str] | None = None,
    target_sr: int = 16000,
    max_workers: int = 8,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Download all Parquet shards from ViMD_Dataset and extract 16kHz Mono WAV files.

    Uses temporary shard storage per worker so disk space never balloons with raw Parquet files,
    and tracks completed shards in `.completed_shards.txt` for fast resume capability.

    Args:
        output_dir: Destination directory for extracted .wav files.
        source_repo: Source Hugging Face dataset repository.
        splits: Optional subset of splits ('train', 'val', 'test'). Defaults to all splits.
        target_sr: Target sampling rate in Hz (default 16000).
        max_workers: Number of concurrent shard download/extraction workers.
        skip_existing: Whether to skip already completed shards and existing WAV files.

    Returns:
        Summary dictionary containing counts per split and total extracted WAV files.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    completed_marker = out_path / ".completed_shards.txt"
    lock = threading.Lock()

    completed_shards: set[str] = set()
    if skip_existing and completed_marker.exists():
        completed_shards = {
            line.strip()
            for line in completed_marker.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    token = get_hf_token()
    shards_by_split = list_vimd_parquet_shards(
        source_repo=source_repo,
        splits=splits,
        token=token,
    )

    all_tasks: list[tuple[str, str]] = []
    for norm_split, shard_list in shards_by_split.items():
        for shard_file in shard_list:
            all_tasks.append((norm_split, shard_file))

    total_shards = len(all_tasks)
    pending_tasks = [(split, shard) for split, shard in all_tasks if shard not in completed_shards]

    logger.info(
        "ViMD audio extraction to %s (%d Hz mono PCM_16): "
        "%d total shards (%d completed, %d pending) using %d workers.",
        out_path,
        target_sr,
        total_shards,
        len(all_tasks) - len(pending_tasks),
        len(pending_tasks),
        max_workers,
    )

    start_time = time.time()
    split_sample_counts: dict[str, int] = {s: 0 for s in shards_by_split}
    done_shards_count = total_shards - len(pending_tasks)

    def _worker(task: tuple[str, str]) -> tuple[str, str, int]:
        norm_split, shard_file = task
        count = process_vimd_parquet_shard(
            shard_filename=shard_file,
            output_dir=out_path,
            source_repo=source_repo,
            target_sr=target_sr,
            skip_existing=skip_existing,
            token=token,
        )
        with lock:
            with open(completed_marker, "a", encoding="utf-8") as f:
                f.write(f"{shard_file}\n")
        return norm_split, shard_file, count

    if pending_tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {executor.submit(_worker, t): t for t in pending_tasks}
            for future in as_completed(future_to_task):
                norm_split, shard_file, count = future.result()
                done_shards_count += 1
                split_sample_counts[norm_split] = split_sample_counts.get(norm_split, 0) + count
                elapsed = time.time() - start_time
                logger.info(
                    "[%d/%d shards] Extracted %s (%s): %d clips (elapsed: %.1fs)",
                    done_shards_count,
                    total_shards,
                    shard_file,
                    norm_split,
                    count,
                    elapsed,
                )

    total_wav_files = sum(1 for _ in out_path.glob("*.wav"))
    stats: dict[str, Any] = {
        "source_repo": source_repo,
        "output_dir": str(out_path),
        "target_sampling_rate": target_sr,
        "channels": 1,
        "subtype": "PCM_16",
        "total_shards": total_shards,
        "total_wav_files": total_wav_files,
        "newly_extracted_by_split": split_sample_counts,
        "elapsed_seconds": round(time.time() - start_time, 2),
    }

    stats_path = out_path / "extraction_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info(
        "Completed ViMD raw audio extraction: %d WAV files available in %s.",
        total_wav_files,
        out_path,
    )
    return stats
