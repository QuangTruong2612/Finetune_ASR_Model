# Full Fine-Tune Qwen3-ASR (`full_finetune`)

Bộ script **Full SFT (không dùng LoRA)** để tinh chỉnh toàn bộ tham số cho **Qwen3-ASR-0.6B** (và hỗ trợ cả **Qwen3-ASR-1.7B** trên GPU 40GB/80GB).

- Hỗ trợ cả HuggingFace repo ID (`Qwen/Qwen3-ASR-0.6B`) lẫn thư mục cục bộ (`./model_qwen3_asr_0.6b`).
- Hỗ trợ learning rate riêng cho Audio Tower (`--audio_tower_lr`) và LLM Decoder (`--lr`).
- Hỗ trợ `--freeze_embeddings` (tùy chọn đóng băng embedding chia sẻ khi tập train nhỏ để tránh quên ngôn ngữ) và `--use_8bit_adam` (giảm VRAM cho GPU 16–24GB).
- Xuất thẳng thư mục model độc lập (`final_model/`), dùng trực tiếp với `Qwen3ASRModel.from_pretrained()` mà không cần bước merge.

## Cài đặt môi trường
```bash
pip install -r full_finetune/requirements.txt
```

## Chạy Full SFT cho Qwen3-ASR-0.6B
```bash
MODEL_PATH=./model_qwen3_asr_0.6b \
TRAIN_FILE=data/train.jsonl \
EVAL_FILE=data/validation.jsonl \
  bash full_finetune/run_train_0.6b.sh
```
