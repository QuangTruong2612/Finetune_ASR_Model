#!/usr/bin/env bash
set -euo pipefail

# Template: Fine-tune Qwen3-ASR-1.7B with LoRA (or Unfrozen Audio Tower + LoRA Decoder)
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-ASR-1.7B}"
PROJECT_ROOT="${PROJECT_ROOT:-.}"
TRAIN_FILE="${TRAIN_FILE:-data/train.jsonl}"
EVAL_FILE="${EVAL_FILE:-data/validation.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/lora_1.7b/checkpoints}"
FINAL_DIR="${FINAL_DIR:-outputs/lora_1.7b/final_adapter}"

# Add --unfreeze_audio_tower for 100% Audio Tower full-tune + LoRA Decoder
# Or change --lora_scope to "both" (without --unfreeze_audio_tower) for pure LoRA
python3 finetune_LoRa/train_lora.py \
    --model_path "$MODEL_PATH" \
    --project_root "$PROJECT_ROOT" \
    --train_file "$TRAIN_FILE" \
    --eval_file "$EVAL_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --final_adapter_dir "$FINAL_DIR" \
    --lora_scope "decoder" \
    --unfreeze_audio_tower \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --batch_size 1 \
    --grad_acc 16 \
    --lr 2e-5 \
    --audio_tower_lr 1.5e-5 \
    --epochs 2.0 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.03 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --save_steps 500 \
    --eval_steps 500 \
    --save_total_limit 2 \
    --seed 42
