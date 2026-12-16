#!/bin/bash
# Usage: bash 0_survey.sh /workspace/datasets/train_extracted
set -u

DATA_ROOT="${1:-/workspace/datasets/train_extracted}"

echo "=============================="
echo "=== [1] GPU & CUDA Info ==="
echo "=============================="
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null || echo "nvidia-smi not found"
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
" 2>/dev/null || echo "PyTorch not installed yet"

echo ""
echo "=============================="
echo "=== [2] Dataset Structure: $DATA_ROOT ==="
echo "=============================="
echo "--- Subdirectories ---"
ls "$DATA_ROOT" 2>/dev/null || echo "PATH NOT FOUND: $DATA_ROOT"

echo ""
echo "--- All JSONL files ---"
find "$DATA_ROOT" -name "*.jsonl" 2>/dev/null | sort

echo ""
echo "--- Line counts per JSONL ---"
find "$DATA_ROOT" -name "*.jsonl" -print0 2>/dev/null | sort -z | xargs -0 -r wc -l

echo ""
echo "--- First 2 lines of each JSONL (audio path format) ---"
find "$DATA_ROOT" -name "*.jsonl" 2>/dev/null | sort | while IFS= read -r f; do
    echo "=== $f ==="
    head -2 "$f"
done

echo ""
echo "--- raw_audio folder check (first 3 datasets) ---"
find "$DATA_ROOT" \( -name "raw_audio" -o -name "raw_audios" \) -type d 2>/dev/null | head -3 | while IFS= read -r d; do
    echo "raw_audio: $d"
    ls "$d" | head -3
done

echo ""
echo "=============================="
echo "=== [3] Audio inventory ==="
echo "=============================="
find "$DATA_ROOT" -type f \( -iname "*.wav" -o -iname "*.flac" -o -iname "*.mp3" \) 2>/dev/null | awk -F. '{print tolower($NF)}' | sort | uniq -c

echo ""
echo "=============================="
echo "=== [4] Disk Space ==="
echo "=============================="
df -h /workspace/

echo ""
echo "=============================="
echo "=== [5] Installed packages ==="
echo "=============================="
pip list 2>/dev/null | grep -iE "qwen|peft|transformers|torch|librosa|jiwer|datasets|accelerate|flash"

echo ""
echo "=== SURVEY DONE ==="
