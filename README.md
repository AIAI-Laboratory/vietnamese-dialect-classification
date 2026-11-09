# Vietnamese Dialect Classification (Phân Loại Phương Ngữ 3 Miền)

Dự án nghiên cứu và huấn luyện mô hình phân loại phương ngữ 3 miền Việt Nam (**Bắc - Trung - Nam**) sử dụng dữ liệu từ bộ dữ liệu **ViMD (Vietnamese Multi-Dialect Dataset)** ([nguyendv02/ViMD_Dataset](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset)).

Bộ metadata đã được chuẩn hóa và phát hành trên Hugging Face Hub tại [aiai-laboratory/vietnamese-dialect-metadata](https://huggingface.co/datasets/aiai-laboratory/vietnamese-dialect-metadata).

---

## 1. Tổng Quan Dữ Liệu & Phân Vùng

Toàn bộ 63 tỉnh/thành phố của Việt Nam trong ViMD được ánh xạ chính xác về 3 miền phương ngữ:

| Miền Phương Ngữ | Tên Tiếng Việt | Nhãn Số (`label`) | Số Tỉnh / Thành Phố | Số Lượng Mẫu |
| :--- | :--- | :---: | :---: | :---: |
| **North** | Bắc Bộ | `0` | 25 | 7.448 |
| **Central** | Trung Bộ & Tây Nguyên | `1` | 19 | 5.930 |
| **South** | Nam Bộ | `2` | 19 | 5.571 |
| **Tổng cộng** | | | **63** | **18.949** |

### Thống Kê Theo Tập Dữ Liệu (Splits)
- **`train`**: 15.023 mẫu (North: 5.913, Central: 4.705, South: 4.405) từ 10.291 speakers.
- **`val`**: 1.900 mẫu (North: 752, Central: 602, South: 546) từ 1.320 speakers.
- **`test`**: 2.026 mẫu (North: 783, Central: 623, South: 620) từ 1.344 speakers.

---

## 2. Cài Đặt Môi Trường

Dự án được quản lý hoàn toàn bằng **`uv`**:

```bash
# Cài đặt môi trường ảo và đồng bộ toàn bộ dependencies
uv sync

# Kích hoạt pre-commit hooks (tùy chọn)
uv run pre-commit install
```

Tạo file `.env` tại thư mục gốc và cung cấp `HF_TOKEN`:
```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxx
```

---

## 3. Cấu Trúc Thư Mục Dự Án

```text
vietnamese-dialect-classification/
├── configs/
│   ├── default_train.yaml             # Cấu hình huấn luyện Zipformer (hynt/Zipformer-30M-RNNT-6000h)
│   ├── zipformer_train.yaml           # Cấu hình chi tiết cho VietASR / Zipformer encoder
│   └── province_to_region.json        # Bản đồ ánh xạ 63 tỉnh thành sang 3 miền
├── data/
│   ├── metadata/                      # train.parquet, val.parquet, test.parquet, stats.json
│   ├── raw_audio/                     # 18.949 file âm thanh gốc (.wav, 16kHz Mono PCM_16)
│   └── dummy_audio/                   # Các file .wav dummy mẫu để test pipeline local
├── scripts/
│   ├── prepare_metadata.py            # CLI tải metadata, map 3 miền, tạo dummy audio & push HF
│   ├── download_raw_audio.py          # CLI tải và giải nén toàn bộ 18.949 file âm thanh gốc
│   └── train.py                       # CLI huấn luyện mô hình âm thanh
├── src/
│   └── vietnamese_dialect_classification/
│       ├── cli.py                     # Entrypoint CLI
│       ├── config/schema.py           # Dataclasses cấu hình (DataConfig, ModelConfig, TrainConfig)
│       ├── data/
│       │   ├── province_mapping.py    # Ánh xạ 63 tỉnh thành & kiểm tra chuẩn hóa
│       │   ├── vimd_metadata.py       # Tải metadata qua Parquet HTTP Range Requests
│       │   ├── vimd_audio.py          # Tải & giải nén 130 Parquet shards sang 16kHz Mono WAV
│       │   ├── dummy_audio.py         # Trích xuất sample và sinh audio .wav giả lập
│       │   ├── hf_publisher.py        # Đóng gói DatasetDict và push lên Hub
│       │   └── dataset.py             # PyTorch Dataset & AudioClassificationCollator
│       ├── models/
│       │   ├── classifier.py          # Khởi tạo mô hình Zipformer hoặc Hugging Face AutoModel
│       │   └── zipformer.py           # ZipformerEncoderWrapper, Fbank Extractor & Classification Head
│       ├── training/
│       │   ├── metrics.py             # Tính Accuracy, Macro-F1, Per-class F1
│       │   └── trainer.py             # Training loop với Hugging Face Trainer
│       └── utils/env.py               # Quản lý .env và logging
└── tests/
    ├── test_province_mapping.py       # Kiểm thử mapping 63 tỉnh thành & aliases
    ├── test_dummy_audio_and_dataset.py# Kiểm thử tạo dummy audio, dataset và metrics
    └── test_zipformer_classifier.py   # Kiểm thử VietASR / Zipformer encoder & classification head
```

---

## 4. Hướng Dẫn Sử Dụng

### 4.1. Tải Metadata & Sinh Dummy Audio & Push HF

```bash
# Chạy script tải metadata, sinh dummy audio và push lên aiai-laboratory
uv run python scripts/prepare_metadata.py --push-to-hub

# Hoặc dùng command line của package:
uv run vietnamese-dialect-classification prepare-data --push-to-hub
```

### 4.2. Tải Toàn Bộ Âm Thanh Gốc (`nguyendv02/ViMD_Dataset`)

```bash
# Tải và giải nén toàn bộ 18.949 mẫu âm thanh sang 16kHz Mono WAV tại data/raw_audio/
uv run python scripts/download_raw_audio.py --max-workers 10

# Hoặc dùng CLI entrypoint:
uv run vietnamese-dialect-classification download-audio --max-workers 10
```

### 4.3. Đọc Trực Tiếp Dataset từ Hugging Face Hub

```python
from datasets import load_dataset

dataset = load_dataset("aiai-laboratory/vietnamese-dialect-metadata")
print(dataset)
print(dataset["train"][0])
```

### 4.4. Huấn Luyện Mô Hình Phân Loại Âm Thanh

```bash
# Huấn luyện mô hình dựa trên cấu hình configs/default_train.yaml
uv run python scripts/train.py --config configs/default_train.yaml
```

---

## 5. Kiểm Thử & Kiểm Tra Chất Lượng Code

```bash
# Chạy bộ test tự động
uv run pytest -v

# Kiểm tra linting và formatting với Ruff
uv run ruff check .
uv run ruff format --check .
```

