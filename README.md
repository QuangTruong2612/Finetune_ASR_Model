# Finetune ASR Model (Qwen3-ASR 1.7B & 0.6B)

Repository mã nguồn chuẩn trọn quy trình (**Data Prep → Train → Eval**) cho 2 dòng mô hình **Qwen3-ASR-1.7B** và **Qwen3-ASR-0.6B** tiếng Việt đa phương ngữ (đặc biệt giọng Miền Trung) và tiếng Anh, kèm báo cáo kết quả thực nghiệm chính thức của **Qwen3-ASR-1.7B v4.0**.

> **Lưu ý:** Toàn bộ dữ liệu âm thanh (`data/`) và trọng số mô hình (`.safetensors`, `.zip`, `model_qwen3_asr_*/`, `qwen3asr_*_results/`) được loại trừ qua `.gitignore`.

---

## 1. Cấu Trúc Thư Mục

```text
Finetune_ASR_Model/
├── data_prep/                      # Chuẩn bị dữ liệu chuẩn Qwen3-ASR (dùng chung 1.7B & 0.6B)
│   ├── generate_negatives.py       # Tạo mẫu im lặng / nhiễu nền chống ảo giác (language None<asr_text>)
│   ├── split_dataset.py            # Chia train / validation / test theo group_id (chống rò rỉ speaker) + data_audit.json
│   ├── augment_dataset.py          # Tăng cường dữ liệu train (giả lập giọng trẻ em, mic IoT, nhiễu SNR)
│   └── README.md
├── finetune_LoRa/                  # Train LoRA (hỗ trợ cả Pure LoRA lẫn Full-tune 100% Audio Encoder + LoRA Decoder)
│   ├── train_lora.py
│   ├── merge_lora.py
│   ├── run_train_1.7b.sh
│   ├── requirements.txt
│   └── README.md
├── full_finetune/                  # Train Full Fine-tune 100% tham số không LoRA (tối ưu cho Qwen3-ASR-0.6B)
│   ├── train_full_sft.py
│   ├── run_train_0.6b.sh
│   ├── requirements.txt
│   └── README.md
├── evaluation/                     # Đánh giá dùng chung cho Base / LoRA / Full SFT (Offline & Streaming)
│   ├── evaluate_jsonl.py           # Đánh giá tập test JSONL (sort theo duration, WER/CER theo ngôn ngữ & vùng miền)
│   ├── evaluate_files.py           # Đánh giá từng file batch_size=1 cho audio thực địa IoT
│   └── evaluate_streaming.py       # Đánh giá Streaming qua vLLM (WER/CER, transient/final hallucination, RTF)
├── reports/                        # Báo cáo & số liệu benchmark thực nghiệm của Qwen3-ASR-1.7B v4.0
│   ├── bao_cao_finetune_asr_v4.0.md
│   ├── Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf
│   ├── head_to_head_benchmark_results.json
│   ├── eval_results_v40.json
│   ├── quang_tri_eval_v40.json
│   └── experiment_manifest_v40.json
├── .gitignore
└── README.md
```

---

## 2. Quy Trình End-to-End (Data → Train → Eval)

### Bước 1: Chuẩn bị dữ liệu (`data_prep/`)
```bash
# Tạo tập negative chống ảo giác
python3 data_prep/generate_negatives.py --count 200

# Chia tập train / validation / test chống rò rỉ speaker
python3 data_prep/split_dataset.py \
  --input data/manifest.jsonl data/synthetic_negatives.jsonl \
  --output_dir data/splits --val_ratio 0.10 --test_ratio 0.10

# (Tùy chọn) Augment tập train (cần: pip install audiomentations)
python3 data_prep/augment_dataset.py \
  --input_train data/splits/train.jsonl \
  --output_train data/splits/train_augmented.jsonl
```

### Bước 2A: Fine-tune với LoRA — `Qwen3-ASR-1.7B` (`finetune_LoRa/`)
Mặc định bật sẵn chế độ **mở khóa 100% Audio Encoder + LoRA Decoder** (`--unfreeze_audio_tower --lora_scope decoder`):
```bash
pip install -r finetune_LoRa/requirements.txt

TRAIN_FILE=data/splits/train.jsonl EVAL_FILE=data/splits/validation.jsonl \
  bash finetune_LoRa/run_train_1.7b.sh

# Gộp adapter + audio_tower.safetensors thành standalone model
python3 finetune_LoRa/merge_lora.py \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --adapter_dir outputs/lora_1.7b/final_adapter \
  --output_dir outputs/lora_1.7b/merged_model
```

### Bước 2B: Full Fine-tune 100% không LoRA — `Qwen3-ASR-0.6B` (`full_finetune/`)
```bash
pip install -r full_finetune/requirements.txt

MODEL_PATH=./model_qwen3_asr_0.6b \
TRAIN_FILE=data/splits/train.jsonl EVAL_FILE=data/splits/validation.jsonl \
  bash full_finetune/run_train_0.6b.sh
```

### Bước 3: Đánh giá Offline & Streaming (`evaluation/`)
```bash
# 1. Offline benchmark trên tập test JSONL (sort theo duration)
python3 evaluation/evaluate_jsonl.py \
  --model_path outputs/full_sft_0.6b/final_model \
  --test_file data/splits/test.jsonl \
  --output_json eval_0.6b.json

# 2. Thực địa từng file (batch_size=1)
python3 evaluation/evaluate_files.py \
  --model_path outputs/full_sft_0.6b/final_model \
  --audio_dir data/test_quang_tri \
  --gt_jsonl data/test_quang_tri/ground_truth.jsonl

# 3. Streaming benchmark + Real-Time Factor (yêu cầu vLLM + model standalone/merged)
python3 evaluation/evaluate_streaming.py \
  --test_file data/splits/test.jsonl \
  --model Qwen/Qwen3-ASR-0.6B \
  --model outputs/full_sft_0.6b/final_model \
  --output streaming_0.6b.json
```

---

## 3. Tóm Tắt Kết Quả Benchmark Đã Đạt Được (`Qwen3-ASR-1.7B v4.0`)

Kết quả đo đối đầu trực tiếp (Head-to-Head trên RTX 5090, `jiwer 4.0.0`):

| Chỉ số đánh giá | Base Model (1.7B) | Model v3.6 (LoRA) | Model v4.0 (Audio Tower + LoRA) | v4.0 vs v3.6 |
| :--- | :---: | :---: | :---: | :---: |
| **Quảng Trị WER (10 file IoT, 84 từ)** | 64.29% | 38.10% | **32.14%** *(30.95% ở `batch=1`)* | **-5.96 điểm %** |
| **Tổng thể Test Suite WER (2,702 mẫu)** | 15.08% | 13.84% | **12.37%** | **-1.47 điểm %** |
| **Tiếng Việt tổng thể WER (1,566 mẫu)** | 14.99% | 14.17% | **12.30%** | **-1.87 điểm %** |
| — *Phương ngữ Miền Trung (830 mẫu)* | 16.92% | 15.77% | **13.54%** | **-2.23 điểm %** |
| — *Giọng Miền Bắc (126) / Nam (124)* | 10.71% / 9.40% | 10.60% / 10.68% | **9.13% / 8.93%** | **-1.47% / -1.75%** |
| **Tiếng Anh WER (1,136 mẫu)** | 15.44% | **12.54%** | 12.61% *(Zero-forgetting)* | +0.07 điểm % |
| **Ảo giác âm tĩnh (Negative 10 mẫu)** | 0.00% | 0.00% | **0.00%** | 0.00% |

Chi tiết xem tại [reports/bao_cao_finetune_asr_v4.0.md](reports/bao_cao_finetune_asr_v4.0.md) và [reports/Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf](reports/Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf).
