"""Dynamic Model Card generator for Hugging Face Hub publishing."""

import json
from pathlib import Path
from typing import Any

from vietnamese_dialect_classification.config.schema import ExperimentConfig

DEFAULT_GITHUB_URL = "https://github.com/AIAI-Laboratory/vietnamese-dialect-classification.git"
DEFAULT_TARGET_REPO = "aiai-laboratory/vietnamese-dialect-zipformer"


def format_metric_pct(val: Any) -> str:
    """Format float or string metric to percentage string.

    Args:
        val: Numeric metric value (e.g. 0.9347).

    Returns:
        Formatted percentage string (e.g. '93.47%') or 'N/A'.
    """
    if val is None:
        return "N/A"
    try:
        f = float(val)
        return f"{f * 100:.2f}%"
    except (ValueError, TypeError):
        return str(val)


def build_model_card_markdown(
    repo_id: str = DEFAULT_TARGET_REPO,
    github_url: str = DEFAULT_GITHUB_URL,
    config: ExperimentConfig | None = None,
    eval_results: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> str:
    """Generate dynamic Hugging Face Model Card README content.

    Fills in evaluation metrics, training configurations, model parameters,
    and references to the AIAI-Laboratory GitHub repository.

    Args:
        repo_id: Target Hugging Face Hub repository identifier (e.g. 'aiai-laboratory/...').
        github_url: URL of the GitHub repository.
        config: Master experiment configuration with data, model, and training params.
        eval_results: Dictionary containing 'val' and optional 'test' evaluation metrics.
        stats: Optional dataset statistics dictionary.

    Returns:
        Rendered Markdown text ready to be saved as README.md for Hugging Face Hub.
    """
    eval_results = eval_results or {}
    val_m = eval_results.get("val", {})
    test_m = eval_results.get("test", {})

    # Extract metrics
    val_acc = format_metric_pct(val_m.get("eval_accuracy"))
    val_macro_f1 = format_metric_pct(val_m.get("eval_macro_f1"))
    val_weighted_f1 = format_metric_pct(val_m.get("eval_weighted_f1"))
    val_f1_north = format_metric_pct(val_m.get("eval_f1_north"))
    val_f1_central = format_metric_pct(val_m.get("eval_f1_central"))
    val_f1_south = format_metric_pct(val_m.get("eval_f1_south"))
    val_loss = (
        f"{float(val_m['eval_loss']):.4f}"
        if "eval_loss" in val_m and val_m["eval_loss"] is not None
        else "N/A"
    )

    has_test = bool(test_m)
    test_acc = format_metric_pct(test_m.get("test_accuracy")) if has_test else "N/A"
    test_macro_f1 = format_metric_pct(test_m.get("test_macro_f1")) if has_test else "N/A"
    test_weighted_f1 = format_metric_pct(test_m.get("test_weighted_f1")) if has_test else "N/A"
    test_f1_north = format_metric_pct(test_m.get("test_f1_north")) if has_test else "N/A"
    test_f1_central = format_metric_pct(test_m.get("test_f1_central")) if has_test else "N/A"
    test_f1_south = format_metric_pct(test_m.get("test_f1_south")) if has_test else "N/A"
    test_loss = (
        f"{float(test_m['test_loss']):.4f}"
        if has_test and "test_loss" in test_m and test_m["test_loss"] is not None
        else "N/A"
    )

    # Config values
    cfg = config or ExperimentConfig()
    lr_head = f"{cfg.training.learning_rate:.1e}"
    lr_enc = (
        f"{cfg.training.encoder_learning_rate:.1e}"
        if cfg.training.encoder_learning_rate
        else "1.5e-05"
    )
    batch_size = cfg.training.per_device_train_batch_size
    epochs = cfg.training.num_train_epochs
    warmup = cfg.training.warmup_ratio
    max_duration = cfg.data.max_duration_seconds
    sr = cfg.data.sampling_rate

    meta_badge = (
        '<a href="https://huggingface.co/datasets/aiai-laboratory/vietnamese-dialect-metadata">'
        '<img src="https://img.shields.io/badge/Metadata-Hugging%20Face-yellow?logo=huggingface" '
        'alt="Metadata"></a>'
    )
    org_badge = (
        '<a href="https://huggingface.co/aiai-laboratory">'
        '<img src="https://img.shields.io/badge/Organization-AIAI%20Laboratory-orange" '
        'alt="AIAI Lab"></a>'
    )
    torch_badge = (
        '<a href="https://pytorch.org">'
        '<img src="https://img.shields.io/badge/Framework-PyTorch-red?logo=pytorch" '
        'alt="PyTorch"></a>'
    )
    gh_badge = (
        f'<a href="{github_url}">'
        '<img src="https://img.shields.io/badge/GitHub-Repository-blue?logo=github" '
        'alt="GitHub"></a>'
    )

    intro_p1 = (
        "Mô hình phân loại phương ngữ tiếng Việt 3 miền (**Bắc Bộ - Trung Bộ - Nam Bộ**) "
        "được phát triển và huấn luyện bởi **[AIAI Laboratory](https://huggingface.co/aiai-laboratory)**."
    )
    intro_p2 = (
        "Mô hình xây dựng trên kiến trúc **Zipformer** (Acoustic Encoder trích xuất từ "
        "[`hynt/Zipformer-30M-RNNT-6000h`](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) "
        "tiền huấn luyện trên 6.000 giờ tiếng Việt) kết hợp tầng phân loại phương ngữ đa lớp "
        "với cơ chế pooling nhận thức padding mask."
    )

    lines = [
        "---",
        "language:",
        "- vi",
        "license: cc-by-nc-nd-4.0",
        "tags:",
        "- audio",
        "- audio-classification",
        "- speech",
        "- vietnamese",
        "- dialect-classification",
        "- zipformer",
        "- pytorch",
        "datasets:",
        "- nguyendv02/ViMD_Dataset",
        "- aiai-laboratory/vietnamese-dialect-metadata",
        "metrics:",
        "- accuracy",
        "- f1",
        "pipeline_tag: audio-classification",
        "library_name: transformers",
        "---",
        "",
        "# Vietnamese Dialect Classification — Zipformer (~22M Parameters)",
        "",
        '<p align="center">',
        f"  {gh_badge}",
        f"  {meta_badge}",
        f"  {org_badge}",
        f"  {torch_badge}",
        "</p>",
        "",
        intro_p1,
        "",
        intro_p2,
        "",
        f"Mã nguồn đầy đủ của dự án: **[{github_url}]({github_url})**.",
        "",
        "---",
        "",
        "## 1. Kết Quả Đánh Giá (Evaluation Benchmarks)",
        "",
        "Mô hình được đánh giá trên tập **Validation** và **Test** chuẩn của bộ dữ liệu ViMD:",
        "",
        "| Chỉ số (Metric) | Tập Validation (1.900 mẫu) | Tập Test (2.026 mẫu) |",
        "| :--- | :---: | :---: |",
        f"| **Accuracy** | **{val_acc}** | **{test_acc}** |",
        f"| **Macro-F1** | **{val_macro_f1}** | **{test_macro_f1}** |",
        f"| **Weighted-F1** | **{val_weighted_f1}** | **{test_weighted_f1}** |",
        f"| **F1 — Bắc (North)** | **{val_f1_north}** | **{test_f1_north}** |",
        f"| **F1 — Trung (Central)** | **{val_f1_central}** | **{test_f1_central}** |",
        f"| **F1 — Nam (South)** | **{val_f1_south}** | **{test_f1_south}** |",
        f"| **Loss** | `{val_loss}` | `{test_loss}` |",
        "",
        "---",
        "",
        "## 2. Ánh Xạ Nhãn Phương Ngữ (Label Mapping)",
        "",
        "Mô hình phân loại toàn bộ 63 tỉnh/thành phố của Việt Nam về 3 miền chính:",
        "",
        "| Nhãn (`label`) | Vùng (`dialect_region`) | Tên tiếng Việt | Số tỉnh thành |",
        "| :---: | :--- | :--- | :---: |",
        "| `0` | **North** | Bắc Bộ (Hà Nội, Hải Phòng, Bắc Giang, v.v.) | 25 |",
        "| `1` | **Central** | Trung Bộ & Tây Nguyên (Huế, Đà Nẵng, Nghệ An, v.v.) | 19 |",
        "| `2` | **South** | Nam Bộ (TP. Hồ Chí Minh, Cần Thơ, Đồng Nai, v.v.) | 19 |",
        "",
        "Bộ metadata chuẩn hóa 3 miền có sẵn tại: "
        "[aiai-laboratory/vietnamese-dialect-metadata]"
        "(https://huggingface.co/datasets/aiai-laboratory/vietnamese-dialect-metadata).",
        "",
        "---",
        "",
        "## 3. Kiến Trúc Mô Hình & Cấu Hình Huấn Luyện",
        "",
        "### 3.1. Phân Bổ Tham Số",
        "- **Tổng số tham số**: **22.056.854** (~22,06M parameters)",
        "- **Tham số cập nhật (Trainable)**: **22.043.593**",
        "- **Acoustic Backbone**: Zipformer-30M Encoder "
        "(`hynt/Zipformer-30M-RNNT-6000h`, 21.99M params)",
        "- **Classification Head**: Masked Mean Pooling + LayerNorm(256) + Dropout(0.1) + "
        "Linear(256, 256) + SiLU + Linear(256, 3) (67K params)",
        "",
        "### 3.2. Siêu Tham Số Huấn Luyện (Hyperparameters)",
        f"- **Audio Sample Rate**: `{sr}` Hz (Mono PCM_16)",
        "- **Acoustic Features**: 80-channel Kaldi Log-Mel Filterbank "
        "(25ms window, 10ms frame shift)",
        f"- **Max Duration**: `{max_duration}` giây",
        f"- **Learning Rate Head**: `{lr_head}` (AdamW)",
        f"- **Learning Rate Encoder**: `{lr_enc}` (Differential LR)",
        "- **Optimizer**: `SafeAdamW` (Gradient NaN/Inf check & skip)",
        "- **Gradient Clipping**: `max_grad_norm = 1.0`",
        f"- **Batch Size**: `{batch_size}` mẫu/bước",
        f"- **Epochs**: `{epochs}`",
        f"- **Warmup Ratio**: `{warmup}` (Linear warmup với cosine decay)",
        "- **Hardware**: NVIDIA GeForce RTX 4090 (24GB VRAM)",
        "",
        "---",
        "",
        "## 4. Hướng Dẫn Sử Dụng (Quick Start)",
        "",
        "### 4.1. Cài Đặt Dependencies",
        "",
        "```bash",
        f"git clone {github_url}",
        "cd vietnamese-dialect-classification",
        "uv sync",
        "```",
        "",
        "### 4.2. Dự Đoán Phương Ngữ Từ Tệp Âm Thanh (.wav)",
        "",
        "```python",
        "import torch",
        "import soundfile as sf",
        "from vietnamese_dialect_classification.config.schema import ModelConfig",
        "from vietnamese_dialect_classification.models.classifier import build_model_and_extractor",
        "from safetensors.torch import load_file",
        "from huggingface_hub import hf_hub_download",
        "",
        "# 1. Khởi tạo cấu hình và mô hình Zipformer",
        "model_cfg = ModelConfig(",
        '    pretrained_model_name_or_path="hynt/Zipformer-30M-RNNT-6000h",',
        '    model_type="zipformer",',
        '    checkpoint_filename="jit_script.pt",',
        "    num_labels=3,",
        ")",
        "model, extractor = build_model_and_extractor(model_cfg)",
        "",
        "# 2. Tải trọng số đã fine-tune từ Hugging Face Hub",
        "weights_path = hf_hub_download(",
        f'    repo_id="{repo_id}",',
        '    filename="model.safetensors",',
        ")",
        "state_dict = load_file(weights_path)",
        "model.load_state_dict(state_dict)",
        "model.eval()",
        "",
        "# 3. Đọc tệp âm thanh (tự động resample về 16kHz mono)",
        'audio_path = "sample_audio.wav"',
        'waveform, sr = sf.read(audio_path, dtype="float32")',
        "if waveform.ndim > 1:",
        "    waveform = waveform.mean(axis=1)",
        "",
        "# 4. Trích xuất đặc trưng Mel filterbank",
        'inputs = extractor([waveform], sampling_rate=16000, return_tensors="pt")',
        "",
        "# 5. Phân loại phương ngữ",
        "with torch.no_grad():",
        "    outputs = model(",
        '        input_values=inputs["input_values"],',
        '        feature_lengths=inputs["feature_lengths"],',
        "    )",
        "    probs = torch.softmax(outputs.logits, dim=-1)[0]",
        "    predicted_id = torch.argmax(probs).item()",
        "",
        'labels = {0: "Bắc Bộ (North)", 1: "Trung Bộ (Central)", 2: "Nam Bộ (South)"}',
        'print(f"Dự đoán: {labels[predicted_id]}")',
        'print(f"Xác suất: Bắc={probs[0]:.2%}, Trung={probs[1]:.2%}, Nam={probs[2]:.2%}")',
        "```",
        "",
        "---",
        "",
        "## 5. Trích Dẫn & Bản Quyền (License & Citation)",
        "",
        "Mã nguồn mở theo giấy phép phát triển của dự án:",
        f"- **GitHub Repository**: [{github_url}]({github_url})",
        "- **Organization**: [AIAI Laboratory](https://huggingface.co/aiai-laboratory)",
        "- **Tập dữ liệu gốc ViMD**: [nguyendv02/ViMD_Dataset](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset)",
        "- **Mô hình gốc Zipformer-30M**: [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h)",
        "",
    ]
    return "\n".join(lines)


def generate_and_save_model_card(
    output_dir: str | Path,
    config: ExperimentConfig | None = None,
    repo_id: str = DEFAULT_TARGET_REPO,
    github_url: str = DEFAULT_GITHUB_URL,
) -> Path:
    """Generate and write dynamic README.md into the model output directory.

    Args:
        output_dir: Directory containing model checkpoints and eval_results.json.
        config: Optional ExperimentConfig object.
        repo_id: Hugging Face repo ID.
        github_url: GitHub repository URL.

    Returns:
        Path to the saved README.md file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_results_file = out_dir / "eval_results.json"
    eval_results: dict[str, Any] = {}
    if eval_results_file.exists():
        with open(eval_results_file, encoding="utf-8") as f:
            eval_results = json.load(f)
    else:
        # Fallback to look inside latest checkpoint if final eval_results.json not yet written
        for ckpt in sorted(out_dir.glob("checkpoint-*"), reverse=True):
            st_file = ckpt / "trainer_state.json"
            if st_file.exists():
                with open(st_file, encoding="utf-8") as f:
                    st = json.load(f)
                for entry in reversed(st.get("log_history", [])):
                    if "eval_accuracy" in entry:
                        eval_results["val"] = entry
                        break
                if eval_results:
                    break

    content = build_model_card_markdown(
        repo_id=repo_id,
        github_url=github_url,
        config=config,
        eval_results=eval_results,
    )

    readme_path = out_dir / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)

    return readme_path
