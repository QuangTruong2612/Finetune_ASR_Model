# Chuẩn Bị Dữ Liệu (`data_prep`)

Bộ 3 công cụ chuẩn hóa dữ liệu dùng chung cho cả **Qwen3-ASR-1.7B** (`finetune_LoRa/`) và **Qwen3-ASR-0.6B** (`full_finetune/`):

1. **[generate_negatives.py](generate_negatives.py):** Tạo các clip âm thanh tĩnh/nhiễu nền (16kHz Mono WAV) với nhãn `language None<asr_text>` để chống ảo giác (anti-hallucination).
2. **[split_dataset.py](split_dataset.py):** Hợp nhất nhiều file CSV/JSONL, chuẩn hóa định dạng nhãn Qwen3-ASR và chia tập `train.jsonl` / `validation.jsonl` / `test.jsonl` theo nhóm `group_id`/`speaker_id` (chống rò rỉ dữ liệu tuyệt đối) kèm báo cáo `data_audit.json`.
3. **[augment_dataset.py](augment_dataset.py):** Tăng cường dữ liệu **chỉ trên tập train** (giả lập giọng cao/trẻ em, mic thiết bị IoT, nhiễu SNR; cần cài thêm `pip install audiomentations`).

## Quy trình chạy chuẩn
```bash
# 1. Tạo tập mẫu negative (im lặng / nhiễu nền)
python3 data_prep/generate_negatives.py \
  --output_audio_dir data/audio/synthetic_negatives \
  --output_jsonl data/synthetic_negatives.jsonl \
  --count 200

# 2. Chia tập train / validation / test chống rò rỉ speaker
python3 data_prep/split_dataset.py \
  --input data/manifest.jsonl data/synthetic_negatives.jsonl \
  --output_dir data/splits \
  --val_ratio 0.10 --test_ratio 0.10

# 3. (Tùy chọn) Augment tập train để tăng sức chịu nhiễu IoT
python3 data_prep/augment_dataset.py \
  --input_train data/splits/train.jsonl \
  --output_train data/splits/train_augmented.jsonl \
  --output_audio_dir data/audio/augmented
```
