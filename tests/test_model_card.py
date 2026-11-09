"""Unit tests for dynamic Model Card generation."""

from pathlib import Path

from vietnamese_dialect_classification.config.schema import ExperimentConfig
from vietnamese_dialect_classification.models.model_card import (
    DEFAULT_GITHUB_URL,
    DEFAULT_TARGET_REPO,
    build_model_card_markdown,
    format_metric_pct,
    generate_and_save_model_card,
)


def test_format_metric_pct() -> None:
    """Verify numeric metric formatting to percentage strings."""
    assert format_metric_pct(0.9347) == "93.47%"
    assert format_metric_pct("0.852") == "85.20%"
    assert format_metric_pct(None) == "N/A"


def test_build_model_card_markdown() -> None:
    """Verify dynamic Markdown structure, metadata YAML header, and metric substitution."""
    eval_results = {
        "val": {
            "eval_accuracy": 0.935,
            "eval_macro_f1": 0.931,
            "eval_loss": 0.25,
            "eval_f1_north": 0.96,
            "eval_f1_central": 0.91,
            "eval_f1_south": 0.93,
        },
        "test": {
            "test_accuracy": 0.942,
            "test_macro_f1": 0.938,
            "test_loss": 0.22,
            "test_f1_north": 0.97,
            "test_f1_central": 0.92,
            "test_f1_south": 0.94,
        },
    }

    card = build_model_card_markdown(
        repo_id="aiai-laboratory/vietnamese-dialect-zipformer",
        github_url="https://github.com/AIAI-Laboratory/vietnamese-dialect-classification.git",
        config=ExperimentConfig(),
        eval_results=eval_results,
    )

    assert "pipeline_tag: audio-classification" in card
    assert "93.50%" in card
    assert "94.20%" in card
    assert "https://github.com/AIAI-Laboratory/vietnamese-dialect-classification.git" in card
    assert "aiai-laboratory/vietnamese-dialect-zipformer" in card
    assert "22.056.854" in card


def test_generate_and_save_model_card(tmp_path: Path) -> None:
    """Verify writing README.md to destination directory."""
    readme = generate_and_save_model_card(
        output_dir=tmp_path,
        repo_id=DEFAULT_TARGET_REPO,
        github_url=DEFAULT_GITHUB_URL,
    )
    assert readme.exists()
    assert readme.name == "README.md"
    assert "Vietnamese Dialect Classification" in readme.read_text(encoding="utf-8")

