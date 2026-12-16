# Finetune ASR Model (Qwen3-ASR 1.7B & 0.6B)

Repository mã nguồn chuẩn để huấn luyện và đánh giá 2 dòng mô hình **Qwen3-ASR-1.7B** và **Qwen3-ASR-0.6B** cho tiếng Việt đa phương ngữ (đặc biệt giọng Miền Trung) và tiếng Anh, kèm báo cáo kết quả thực nghiệm chính thức của phiên bản **Qwen3-ASR-1.7B v4.0**.

> **Lưu ý:** Toàn bộ dữ liệu âm thanh (`data/`) và trọng số mô hình (`.safetensors`, `.zip`, `model_qwen3_asr_*/`, `qwen3asr_*_results/`) được loại trừ qua `.gitignore`.

---

## 1. Cấu Trúc Thư Mục

```text
Finetune_ASR_Model/
├── finetune_LoRa/                  # Code chung train LoRA (Qwen3-ASR-1.7B / 0.6B; Pure LoRA hoặc Unfrozen Audio Tower + LoRA)
│   ├── train_lora.py
│   ├── merge_lora.py
│   ├── run_train_1.7b.sh
│   ├── requirements.txt
│   └── README.md
├── full_finetune/                  # Code chung Full Fine-tune 100% tham số (tối ưu cho Qwen3-ASR-0.6B, hỗ trợ cả 1.7B)
│   ├── train_full_sft.py
│   ├── run_train_0.6b.sh
│   ├── requirements.txt
│   └── README.md
├── evaluation/                     # Script đánh giá dùng chung cho mọi model (Base / LoRA / Full SFT)
│   ├── evaluate_jsonl.py           # Đánh giá tập test JSONL (sort theo duration, báo cáo WER/CER theo ngôn ngữ & vùng miền)
│   └── evaluate_files.py           # Đánh giá từng file batch_size=1 cho audio thực địa IoT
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

## 2. Hướng Dẫn Sử Dụng Nhanh

### A. Fine-tune với LoRA (khuyến nghị cho `Qwen3-ASR-1.7B`)
```bash
pip install -r finetune_LoRa/requirements.txt

TRAIN_FILE=data/train.jsonl EVAL_FILE=data/validation.jsonl \
  bash finetune_LoRa/run_train_1.7b.sh
```
Gộp adapter thành model độc lập sau khi train:
```bash
python3 finetune_LoRa/merge_lora.py \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --adapter_dir outputs/lora_1.7b/final_adapter \
  --output_dir outputs/lora_1.7b/merged_model
```

### B. Full Fine-tune không LoRA (khuyến nghị cho `Qwen3-ASR-0.6B`)
```bash
pip install -r full_finetune/requirements.txt

MODEL_PATH=./model_qwen3_asr_0.6b \
TRAIN_FILE=data/train.jsonl EVAL_FILE=data/validation.jsonl \
  bash full_finetune/run_train_0.6b.sh
```

### C. Đánh giá mô hình (dùng chung cho Base, LoRA và Full SFT)
```bash
# Đánh giá trên tập test JSONL (tự động sort theo duration)
python3 evaluation/evaluate_jsonl.py \
  --model_path outputs/full_sft_0.6b/final_model \
  --test_file data/test.jsonl \
  --output_json eval_0.6b.json

# Đánh giá từng file (batch_size=1) trên audio thực địa
python3 evaluation/evaluate_files.py \
  --model_path outputs/full_sft_0.6b/final_model \
  --audio_dir data/test_quang_tri \
  --gt_jsonl data/test_quang_tri/metadata.jsonl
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
