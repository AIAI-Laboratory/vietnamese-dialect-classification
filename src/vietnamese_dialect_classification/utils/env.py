"""Environment and logging utility functions."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv


def setup_logging(level: int = logging.INFO) -> None:
    """Configure standard logging format across the project.

    Args:
        level: Logging verbosity level. Defaults to logging.INFO.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def load_env_vars() -> None:
    """Load environment variables from the repository's .env file."""
    root_dir = Path(__file__).resolve().parents[3]
    env_path = root_dir / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)


def get_hf_token() -> str | None:
    """Retrieve Hugging Face token from environment variables.

    Returns:
        The HF token if found, otherwise None.
    """
    load_env_vars()
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
