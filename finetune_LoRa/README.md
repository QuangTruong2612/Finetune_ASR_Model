# Fine-tune Qwen3-ASR với LoRA (`finetune_LoRa`)

Bộ script tổng quát để tinh chỉnh **Qwen3-ASR-1.7B** (hoặc **Qwen3-ASR-0.6B**) bằng LoRA, hỗ trợ 2 chế độ:
1. **Pure LoRA (`--lora_scope both` hoặc `decoder`):** Tiết kiệm VRAM tối đa, chỉ lưu adapter nhẹ.
2. **Unfrozen Audio Tower + LoRA Decoder (`--unfreeze_audio_tower --lora_scope decoder`):** Mở khóa 100% Audio Tower kết hợp LoRA trên LLM Decoder (phù hợp khi học phương ngữ nặng như giọng Miền Trung trên bản `1.7B`).

## Cài đặt môi trường
```bash
pip install -r finetune_LoRa/requirements.txt
```

## Chạy huấn luyện
```bash
TRAIN_FILE=data/train.jsonl EVAL_FILE=data/validation.jsonl \
  bash finetune_LoRa/run_train_1.7b.sh
```

## Gộp trọng số (Merge thành model độc lập để deploy)
```bash
python3 finetune_LoRa/merge_lora.py \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --adapter_dir outputs/lora_1.7b/final_adapter \
  --output_dir outputs/lora_1.7b/merged_model
```
