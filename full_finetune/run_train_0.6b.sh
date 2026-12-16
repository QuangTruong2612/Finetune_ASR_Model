#!/usr/bin/env bash
set -euo pipefail

# Template: Full Fine-Tuning (Full SFT, no LoRA) for Qwen3-ASR-0.6B
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-ASR-0.6B}"
PROJECT_ROOT="${PROJECT_ROOT:-.}"
TRAIN_FILE="${TRAIN_FILE:-data/train.jsonl}"
EVAL_FILE="${EVAL_FILE:-data/validation.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/full_sft_0.6b/checkpoints}"
FINAL_DIR="${FINAL_DIR:-outputs/full_sft_0.6b/final_model}"

# Tip: add --freeze_embeddings if training on a small dataset to protect tied embeddings
# Tip: add --use_8bit_adam on 16GB-24GB GPUs to reduce optimizer VRAM
python3 full_finetune/train_full_sft.py \
    --model_path "$MODEL_PATH" \
    --project_root "$PROJECT_ROOT" \
    --train_file "$TRAIN_FILE" \
    --eval_file "$EVAL_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --final_model_dir "$FINAL_DIR" \
    --batch_size 2 \
    --grad_acc 8 \
    --lr 1e-5 \
    --audio_tower_lr 1e-5 \
    --epochs 2.0 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --gradient_checkpointing 1 \
    --save_steps 250 \
    --eval_steps 250 \
    --save_total_limit 2 \
    --load_best_model_at_end \
    --seed 42
