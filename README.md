# Qwen3-ASR Vietnamese Regional Dialect Fine-Tuning

Repository mã nguồn huấn luyện, chuẩn hóa dữ liệu, đánh giá đối đầu (Head-to-Head Benchmark) và báo cáo kết quả của mô hình **Qwen3-ASR-1.7B v4.0** cho tiếng Việt đa vùng miền — đặc biệt tối ưu phương ngữ **Miền Trung** (Nghệ An, Hà Tĩnh, Quảng Bình, Quảng Trị, Thừa Thiên Huế, Quảng Nam, Đà Nẵng, Bình Định...).

> **Lưu ý:** Repository này chỉ chứa **mã nguồn fine-tune** và **báo cáo/kết quả đánh giá của Qwen3-ASR-1.7B v4.0**. Toàn bộ dữ liệu âm thanh (`data/`) và trọng số mô hình (`.safetensors`, `.zip`) được loại trừ qua `.gitignore`.

---

## 1. Cấu Trúc Thư Mục

```text
Finetune_ASR_Model/
├── finetune_asr_model/
│   ├── asr-LoRA-finetune-scripts/      # Core training/inference/eval scripts (Unfrozen Audio Tower & LoRA SFT)
│   └── finetune_guide_v3.6.md          # Tài liệu quy trình & cấu hình baseline v3.6
├── scripts/
│   ├── training/                       # Script khởi chạy huấn luyện (.sh) cho v3.8 / v3.9 / v4.0
│   ├── data_prep/                      # Script phân tầng & chuẩn hóa Super Dataset v4.0
│   ├── evaluation/                     # Script đánh giá tập test, 10 file Quảng Trị & Head-to-Head benchmark
│   ├── diagnostics/                    # Script kiểm tra schema, audio path và unfreeze Audio Tower
│   └── reports/                        # Script kết xuất báo cáo PDF so sánh v4.0
├── reports/                            # Báo cáo & số liệu thực nghiệm chính thức của Qwen3-ASR-1.7B v4.0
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

## 2. Tóm Tắt Kết Quả Qwen3-ASR-1.7B v4.0 (Head-to-Head Benchmark)

* **Kiến trúc v4.0 (Phương án 1A):**
  * **Audio Tower:** Full-tune **100% Unfrozen** (`397 tensors` / `317.48M` tham số, `audio_tower_lr = 1.5e-5`).
  * **LLM Decoder:** **LoRA rank 16, alpha 32** (`17.43M` tham số, `lr = 2e-5`).
  * **Tổng tham số huấn luyện:** `334.91M / 2,055.49M` (`16.29%`), `bfloat16`, 2 epochs trên Super Dataset v4.0 (`20,230` mẫu train / `53.33` giờ).

### Bảng so sánh đối đầu trực tiếp trên cùng tập dữ liệu (RTX 5090, `jiwer 4.0.0`)

| Chỉ số đánh giá | Base Model (Qwen3-ASR) | Model v3.6 (LoRA `both`) | Model v4.0 (100% Audio Tower + LoRA) | v4.0 vs v3.6 |
| :--- | :---: | :---: | :---: | :---: |
| **Quảng Trị WER (10 file IoT, 84 từ)** | 64.29% | 38.10% | **32.14%** *(30.95% ở `batch=1`)* | **-5.96 điểm %** |
| **Quảng Trị CER (10 file IoT)** | 36.39% | 23.50% | **19.48%** *(19.20% ở `batch=1`)* | **-4.02 điểm %** |
| **Tổng thể Test Suite WER (2,702 mẫu)** | 15.08% | 13.84% | **12.37%** | **-1.47 điểm %** |
| **Tiếng Việt tổng thể WER (1,566 mẫu)** | 14.99% | 14.17% | **12.30%** | **-1.87 điểm %** |
| — *Phương ngữ Miền Trung (830 mẫu)* | 16.92% | 15.77% | **13.54%** | **-2.23 điểm %** |
| — *Giọng Miền Bắc (126 mẫu)* | 10.71% | 10.60% | **9.13%** | **-1.47 điểm %** |
| — *Giọng Miền Nam (124 mẫu)* | 9.40% | 10.68% | **8.93%** | **-1.75 điểm %** |
| **Tiếng Anh WER (1,136 mẫu)** | 15.44% | **12.54%** | 12.61% *(Zero-forgetting)* | +0.07 điểm % |
| **Ảo giác âm tĩnh (Negative 10 mẫu)** | 0.00% | 0.00% | **0.00%** | 0.00% |

Chi tiết xem tại [reports/bao_cao_finetune_asr_v4.0.md](reports/bao_cao_finetune_asr_v4.0.md) và [reports/Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf](reports/Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf).

---

## 3. Hướng Dẫn Sử Dụng (Quick Start)

### Huấn luyện mô hình v4.0 (GPU)
```bash
bash scripts/training/start_v40_training.sh
```

### Đánh giá đối đầu (Base vs v3.6 vs v4.0)
```bash
python scripts/evaluation/run_head_to_head_benchmark.py \
    --base_model "Qwen/Qwen3-ASR-1.7B" \
    --v36_adapter "checkpoints/v36_adapter" \
    --v40_adapter "qwen3asr_v40_results/final_adapter" \
    --quang_tri_dir "data/test_quang_tri" \
    --test_file "qwen3asr_v40_results/data/test_v40.jsonl" \
    --project_root "." \
    --output_json "reports/head_to_head_benchmark_results.json"
```

### Hiển thị bảng tổng hợp & kết xuất báo cáo PDF
```bash
python scripts/evaluation/display_benchmark_report.py
python scripts/reports/generate_v40_comparison_pdf.py
```
