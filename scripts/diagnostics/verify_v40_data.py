#!/usr/bin/env python3
import os
import json

project_root = "/workspace/Finetune_ASR"

all_good = True
for split in ["train", "validation", "test"]:
    p = f"{project_root}/continued_finetune_v40/data/{split}_v40.jsonl"
    missing = 0
    total = 0
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            total += 1
            item = json.loads(line)
            audio = item["audio"]
            full = os.path.join(project_root, audio)
            if not os.path.exists(full):
                missing += 1
    print(f"{split}: {total} rows, {missing} missing files")
    if missing > 0:
        all_good = False

print(f"\nVerification Result: {'ALL PASS (100% audio files verified)' if all_good else 'FAIL'}")
