#!/usr/bin/env python3
# coding: utf-8
"""
Prepare Super Dataset v4.0:
1. Split all 5 sub-datasets in data-for-Qwen3-ASR-v3.1 into 80% train / 10% val / 10% test.
2. Standardize all audio paths relative to project root.
3. Align schema (12 standard keys) across all datasets.
4. Merge with existing train, validation, and test datasets.
"""

import json
import random
import re
from pathlib import Path

random.seed(42)

PROJECT_ROOT = Path("E:/Finetune_ASR")
V31_ROOT = PROJECT_ROOT / "data-for-Qwen3-ASR-v3.1"
OUTPUT_DIR = PROJECT_ROOT / "continued_finetune_v40" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 5 sub-datasets in v3.1
DATASETS_INFO = [
    {
        "name": "English_Everyday_Conversation",
        "jsonl": V31_ROOT / "English_Everyday_Conversation-20260731T044201Z-1-001" / "English_Everyday_Conversation" / "English_Everyday_Conversation.jsonl",
        "audio_dir": "data-for-Qwen3-ASR-v3.1/English_Everyday_Conversation-20260731T044201Z-1-001/English_Everyday_Conversation/raw_audio",
        "language": "English",
        "region": "standard",
    },
    {
        "name": "Short_En_Elevenlabs",
        "jsonl": V31_ROOT / "Short_En_Elevenlabs" / "Short_En_Elevenlabs.jsonl",
        "audio_dir": "data-for-Qwen3-ASR-v3.1/Short_En_Elevenlabs/raw_audio",
        "language": "English",
        "region": "standard",
    },
    {
        "name": "Short_Mix_Elevenlabs",
        "jsonl": V31_ROOT / "Short_Mix_Elevenlabs" / "Short_Mix_Elevenlabs.jsonl",
        "audio_dir": "data-for-Qwen3-ASR-v3.1/Short_Mix_Elevenlabs/raw_audio",
        "language": "Vietnamese",
        "region": "standard",
    },
    {
        "name": "Short_Vi_Elevenlabs",
        "jsonl": V31_ROOT / "Short_Vi_Elevenlabs" / "Short_Vi_Elevenlabs.jsonl",
        "audio_dir": "data-for-Qwen3-ASR-v3.1/Short_Vi_Elevenlabs/raw_audio",
        "language": "Vietnamese",
        "region": "standard",
    },
    {
        "name": "vlsp2020_vinai",
        "jsonl": V31_ROOT / "vlsp2020_vinai" / "vlsp2020_vinai.jsonl",
        "audio_dir": "data-for-Qwen3-ASR-v3.1/vlsp2020_vinai/raw_audio",
        "language": "Vietnamese",
        "region": "North",
    },
]

v31_train = []
v31_val = []
v31_test = []

print("=== 1. SPLITTING OLD DATA (80% / 10% / 10%) ===")
for info in DATASETS_INFO:
    jf = info["jsonl"]
    if not jf.is_file():
        print(f"Warning: {jf} not found!")
        continue
    
    rows = [json.loads(line) for line in jf.open(encoding="utf-8") if line.strip()]
    random.shuffle(rows)
    
    n = len(rows)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    
    train_slice = rows[:n_train]
    val_slice = rows[n_train:n_train + n_val]
    test_slice = rows[n_train + n_val:]
    
    print(f"Dataset: {info['name']:<30} Total: {n:<6} | Train: {len(train_slice):<6} | Val: {len(val_slice):<5} | Test: {len(test_slice):<5}")
    
    def format_row(r, split_name):
        raw_audio = r.get("audio") or r.get("path")
        audio_path = f"{info['audio_dir']}/{Path(raw_audio).name}"
        text = r.get("text") or r.get("transcript") or ""
        # Clean text target
        if not text.startswith("language "):
            text = f"language {info['language']}<asr_text>{text}"
        if text.endswith("</asr_text>"):
            text = text[:-len("</asr_text>")].strip()
        
        return {
            "audio": audio_path,
            "text": text,
            "dataset": info["name"],
            "language": info["language"],
            "sample_type": "speech",
            "group_id": f"{info['name']}:{Path(raw_audio).stem}",
            "negative_type": "",
            "duration": r.get("duration", 0.0),
            "audio_sha256": "",
            "source_split": "v3.1_80_10_10",
            "region": info["region"],
            "split": split_name,
        }
    
    for r in train_slice:
        v31_train.append(format_row(r, "train"))
    for r in val_slice:
        v31_val.append(format_row(r, "val"))
    for r in test_slice:
        v31_test.append(format_row(r, "test"))

print(f"\nOld data splits summary:")
print(f"  v3.1 Train: {len(v31_train):,} rows")
print(f"  v3.1 Val:   {len(v31_val):,} rows")
print(f"  v3.1 Test:  {len(v31_test):,} rows")

# Save the old split data independently as well
with open(OUTPUT_DIR / "v31_split_train.jsonl", "w", encoding="utf-8") as f:
    for r in v31_train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(OUTPUT_DIR / "v31_split_val.jsonl", "w", encoding="utf-8") as f:
    for r in v31_val:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(OUTPUT_DIR / "v31_split_test.jsonl", "w", encoding="utf-8") as f:
    for r in v31_test:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"\nSaved v3.1 splits to {OUTPUT_DIR}")
