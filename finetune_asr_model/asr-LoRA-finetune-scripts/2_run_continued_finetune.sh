#!/usr/bin/env bash
# coding: utf-8
set -euo pipefail

# -----------------------------------------------------------------------------
# Qwen3-ASR Continued LoRA Fine-Tuning Pipeline (v3.7)
# Reuses existing v3.6 LoRA checkpoint / merged model with new Vietnamese data.
# -----------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"

echo "=== Continued Fine-Tuning Qwen3-ASR v3.7 ==="
echo "Project Root: $PROJECT_ROOT"
echo "Script Dir:   $SCRIPT_DIR"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-ASR-1.7B}"
BASE_REVISION="${BASE_REVISION:-7278e1e70fe206f11671096ffdd38061171dd6e5}"
INIT_ADAPTER="${INIT_ADAPTER:-$PROJECT_ROOT/lora_qwen3asr_v36/final_adapter}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/continued_finetune_v37}"

BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACC="${GRAD_ACC:-16}"
LR="${LR:-1.5e-5}"
EPOCHS="${EPOCHS:-1.0}"
MAX_STEPS="${MAX_STEPS:--1}"

echo "Base Model:   $BASE_MODEL (revision: $BASE_REVISION)"
echo "Init Adapter: $INIT_ADAPTER"
echo "Output Dir:   $OUTPUT_DIR"
echo "Effective BS: $(( BATCH_SIZE * GRAD_ACC ))"
echo "Learning Rate: $LR"

# Step 0: Ensure synthetic negatives exist to safeguard anti-hallucination
if [ ! -f "data/synthetic_negatives.jsonl" ]; then
  echo "--- Generating 100 synthetic negative samples for anti-hallucination guard ---"
  python3 "$SCRIPT_DIR/generate_synthetic_negatives.py" --count 100
fi

# Step 1: Split and prepare dataset according to exact policy:
# - NewsASR test split 50/50 for val and test
# - VietMed split 8/1/1
# - ViMD 3 splits kept as-is
# - v3.1 old data: take 10%, split 8/1/1
V31_DIR="${V31_DIR:-$PROJECT_ROOT/data-for-Qwen3-ASR-v3.1}"
echo "--- Running custom split_and_prepare_dataset ---"
python3 "$SCRIPT_DIR/split_and_prepare_dataset.py" \
  --project_root "$PROJECT_ROOT" \
  --train_csv data/train_only.csv \
  --eval_csv data/eval_only.csv \
  --v31_dir "$V31_DIR" \
  --syn_neg_file data/synthetic_negatives.jsonl \
  --output_dir "$OUTPUT_DIR/data" \
  --seed 42

# Step 2: Smoke test
echo "--- Running 5-step smoke test ---"
python3 "$SCRIPT_DIR/qwen3_asr_lora_sft.py" \
  --project_root "$PROJECT_ROOT" \
  --model_path "$BASE_MODEL" \
  --model_revision "$BASE_REVISION" \
  --init_adapter "$INIT_ADAPTER" \
  --train_file "$OUTPUT_DIR/data/train.jsonl" \
  --eval_file "$OUTPUT_DIR/data/validation.jsonl" \
  --output_dir "$OUTPUT_DIR/checkpoints-smoke" \
  --final_adapter_dir "$OUTPUT_DIR/adapter-smoke" \
  --config_dir "$OUTPUT_DIR/configs-smoke" \
  --max_train_samples 64 \
  --max_eval_samples 32 \
  --max_steps 5 \
  --save_steps 5 \
  --eval_steps 5 \
  --batch_size "$BATCH_SIZE" \
  --grad_acc 2 \
  --seed 42

# Step 3: Full training
echo "--- Running full continued fine-tuning ---"
python3 "$SCRIPT_DIR/qwen3_asr_lora_sft.py" \
  --project_root "$PROJECT_ROOT" \
  --model_path "$BASE_MODEL" \
  --model_revision "$BASE_REVISION" \
  --init_adapter "$INIT_ADAPTER" \
  --train_file "$OUTPUT_DIR/data/train.jsonl" \
  --eval_file "$OUTPUT_DIR/data/validation.jsonl" \
  --output_dir "$OUTPUT_DIR/checkpoints" \
  --final_adapter_dir "$OUTPUT_DIR/final_adapter" \
  --config_dir "$OUTPUT_DIR/configs" \
  --batch_size "$BATCH_SIZE" \
  --grad_acc "$GRAD_ACC" \
  --lr "$LR" \
  --epochs "$EPOCHS" \
  --max_steps "$MAX_STEPS" \
  --save_steps 400 \
  --eval_steps 400 \
  --seed 42 \
  2>&1 | tee "$OUTPUT_DIR/logs/train_full.log"

# Step 4: Merge adapter
echo "--- Merging adapter into standalone model ---"
python3 "$SCRIPT_DIR/4_inference.py" \
  --base_model "$BASE_MODEL" \
  --base_revision "$BASE_REVISION" \
  --adapter "$OUTPUT_DIR/final_adapter" \
  --merged_model "$OUTPUT_DIR/merged_model"

# Step 5: Offline evaluation with regional breakdown
echo "--- Running offline evaluation ---"
python3 "$SCRIPT_DIR/5_evaluate.py" \
  --project_root "$PROJECT_ROOT" \
  --test_file "$OUTPUT_DIR/data/test.jsonl" \
  --base_model "$BASE_MODEL" \
  --base_revision "$BASE_REVISION" \
  --tuned_model "$OUTPUT_DIR/merged_model" \
  --output "$OUTPUT_DIR/eval_results/offline_comparison.json" \
  --batch_size 4

echo "=== Continued Fine-Tuning Complete! Artifacts in $OUTPUT_DIR ==="

