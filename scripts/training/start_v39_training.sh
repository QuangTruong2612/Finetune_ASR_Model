#!/bin/bash
set -e
cd /workspace/Finetune_ASR
source /venv/main/bin/activate

mkdir -p /workspace/Finetune_ASR/continued_finetune_v39/checkpoints
mkdir -p /workspace/Finetune_ASR/continued_finetune_v39/final_adapter
mkdir -p /workspace/Finetune_ASR/continued_finetune_v39/configs
mkdir -p /workspace/Finetune_ASR/continued_finetune_v39/eval_results
mkdir -p /workspace/Finetune_ASR/continued_finetune_v39/logs

LOG_FILE="/workspace/Finetune_ASR/continued_finetune_v39/logs/training.log"

echo "=======================================================" | tee -a "$LOG_FILE"
echo "  STARTING CONTINUED LORA TRAINING v3.9                " | tee -a "$LOG_FILE"
echo "  Adapter Source: continued_finetune_v38/final_adapter  " | tee -a "$LOG_FILE"
echo "  LoRA Rank: 16 | LoRA Alpha: 32 (Standard Architecture)" | tee -a "$LOG_FILE"
echo "  Dataset: train_v39.jsonl (16,296 samples - 48.4% short)"| tee -a "$LOG_FILE"
echo "  Epochs: 2.0 | LR: 8.0e-6 | Scheduler: Cosine          " | tee -a "$LOG_FILE"
echo "=======================================================" | tee -a "$LOG_FILE"

python /workspace/Finetune_ASR/finetune_asr_model/asr-LoRA-finetune-scripts/qwen3_asr_lora_sft.py \
    --project_root /workspace/Finetune_ASR \
    --model_path Qwen/Qwen3-ASR-1.7B \
    --model_revision 7278e1e70fe206f11671096ffdd38061171dd6e5 \
    --init_adapter /workspace/Finetune_ASR/continued_finetune_v38/final_adapter \
    --train_file /workspace/Finetune_ASR/continued_finetune_v39/data/train_v39.jsonl \
    --eval_file /workspace/Finetune_ASR/continued_finetune_v37/data/validation.jsonl \
    --output_dir /workspace/Finetune_ASR/continued_finetune_v39/checkpoints \
    --final_adapter_dir /workspace/Finetune_ASR/continued_finetune_v39/final_adapter \
    --config_dir /workspace/Finetune_ASR/continued_finetune_v39/configs \
    --lora_scope both \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --batch_size 1 \
    --grad_acc 16 \
    --lr 8.0e-6 \
    --lr_scheduler_type cosine \
    --epochs 2.0 \
    --warmup_ratio 0.03 \
    --weight_decay 0.01 \
    --save_steps 250 \
    --eval_steps 250 \
    --save_total_limit 1 \
    --num_workers 4 \
    --seed 42 2>&1 | tee -a "$LOG_FILE"

echo "=======================================================" | tee -a "$LOG_FILE"
echo "  EVALUATING v3.9 ON 10 QUANG TRI SAMPLES               " | tee -a "$LOG_FILE"
echo "=======================================================" | tee -a "$LOG_FILE"

python /workspace/Finetune_ASR/eval_quang_tri_v39.py 2>&1 | tee -a "$LOG_FILE"

echo "=======================================================" | tee -a "$LOG_FILE"
echo "  TRAINING v3.9 COMPLETE!                              " | tee -a "$LOG_FILE"
echo "=======================================================" | tee -a "$LOG_FILE"
