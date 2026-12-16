#!/bin/bash
set -e

mkdir -p /workspace/Finetune_ASR/continued_finetune_v38/checkpoints
mkdir -p /workspace/Finetune_ASR/continued_finetune_v38/final_adapter
mkdir -p /workspace/Finetune_ASR/continued_finetune_v38/configs
mkdir -p /workspace/Finetune_ASR/continued_finetune_v38/logs

echo "Starting Continued Fine-Tuning v3.8 with Data Augmentation on RTX 5090..."
/venv/main/bin/python /workspace/Finetune_ASR/finetune_asr_model/asr-LoRA-finetune-scripts/run_continued_finetune.py \
    --project_root /workspace/Finetune_ASR \
    --model_path Qwen/Qwen3-ASR-1.7B \
    --model_revision 7278e1e70fe206f11671096ffdd38061171dd6e5 \
    --init_adapter /workspace/Finetune_ASR/continued_finetune_v37/final_adapter \
    --train_file /workspace/Finetune_ASR/continued_finetune_v38/data/train_augmented.jsonl \
    --eval_file /workspace/Finetune_ASR/continued_finetune_v37/data/validation.jsonl \
    --output_dir /workspace/Finetune_ASR/continued_finetune_v38/checkpoints \
    --final_adapter_dir /workspace/Finetune_ASR/continued_finetune_v38/final_adapter \
    --config_dir /workspace/Finetune_ASR/continued_finetune_v38/configs \
    --lora_scope both \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --batch_size 1 \
    --grad_acc 16 \
    --lr 1.0e-5 \
    --epochs 1.0 \
    --warmup_ratio 0.03 \
    --weight_decay 0.01 \
    --save_steps 100 \
    --eval_steps 100 \
    --num_workers 4 \
    --seed 42 2>&1 | tee /workspace/Finetune_ASR/continued_finetune_v38/logs/training.log
