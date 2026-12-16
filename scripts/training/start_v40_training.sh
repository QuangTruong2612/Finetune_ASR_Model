#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="/dev/shm/.hf_home"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

cd /workspace/Finetune_ASR

LOG_DIR="/workspace/Finetune_ASR/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
TRAIN_LOG="$LOG_DIR/train_v40_${TIMESTAMP}.log"

echo "=========================================================="
echo "Starting Phương án 1A Training: Qwen3-ASR-1.7B"
echo "Audio Tower: 100% UNFROZEN (317.5M parameters)"
echo "LLM Decoder: LoRA rank 16 (17.4M parameters)"
echo "Base Checkpoint: Qwen/Qwen3-ASR-1.7B (revision 7278e1e70fe206f11671096ffdd38061171dd6e5)"
echo "Dataset: Super Dataset v4.0 (20,230 train samples, 53.3 hours)"
echo "Log file: $TRAIN_LOG"
echo "=========================================================="

/venv/main/bin/python /workspace/Finetune_ASR/finetune_asr_model/asr-LoRA-finetune-scripts/qwen3_asr_unfrozen_audio_sft.py \
    --model_path "Qwen/Qwen3-ASR-1.7B" \
    --model_revision "7278e1e70fe206f11671096ffdd38061171dd6e5" \
    --init_adapter "" \
    --init_audio_tower "" \
    --project_root "/workspace/Finetune_ASR" \
    --train_file "/workspace/Finetune_ASR/continued_finetune_v40/data/train_v40.jsonl" \
    --eval_file "/workspace/Finetune_ASR/continued_finetune_v40/data/validation_v40.jsonl" \
    --output_dir "/workspace/Finetune_ASR/checkpoints" \
    --final_adapter_dir "/workspace/Finetune_ASR/final_adapter" \
    --config_dir "/workspace/Finetune_ASR/configs" \
    --lora_scope "decoder" \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --unfreeze_audio_tower \
    --batch_size 1 \
    --grad_acc 16 \
    --lr 2e-5 \
    --audio_tower_lr 1.5e-5 \
    --epochs 2.0 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.03 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --log_steps 10 \
    --save_steps 500 \
    --eval_steps 500 \
    --save_total_limit 1 \
    --seed 42 \
    --num_workers 4 2>&1 | tee "$TRAIN_LOG"

echo "Training finished! Running automatic post-training evaluations..."

# Run test set evaluation
/venv/main/bin/python /workspace/Finetune_ASR/scripts/evaluation/eval_test_v40.py \
    --base_model "Qwen/Qwen3-ASR-1.7B" \
    --revision "7278e1e70fe206f11671096ffdd38061171dd6e5" \
    --adapter_dir "/workspace/Finetune_ASR/final_adapter" \
    --test_file "/workspace/Finetune_ASR/continued_finetune_v40/data/test_v40.jsonl" \
    --project_root "/workspace/Finetune_ASR" \
    --output_report "/workspace/Finetune_ASR/eval_results_v40.json" 2>&1 | tee -a "$TRAIN_LOG"

# Run 10 Quang Tri real-world audio evaluation
/venv/main/bin/python /workspace/Finetune_ASR/scripts/evaluation/eval_quang_tri_v40.py \
    --base_model "Qwen/Qwen3-ASR-1.7B" \
    --revision "7278e1e70fe206f11671096ffdd38061171dd6e5" \
    --adapter_dir "/workspace/Finetune_ASR/final_adapter" \
    --test_dir "/workspace/Finetune_ASR/data/test_quang_tri" \
    --output_report "/workspace/Finetune_ASR/quang_tri_eval_v40.json" 2>&1 | tee -a "$TRAIN_LOG"

echo "All evaluations completed! Results saved to eval_results_v40.json and quang_tri_eval_v40.json"
