import json
from pathlib import Path

train_path = Path(r"E:\Finetune_ASR\continued_finetune_v39\data\train_v39.jsonl")
if train_path.is_file():
    with open(train_path, encoding="utf-8") as f:
        row = json.loads(f.readline())
        print("train_v39.jsonl keys:", list(row.keys()))
        print("Sample row:", row)
else:
    print("train_v39.jsonl not found locally, checking continued_finetune_v38...")
    v38_path = Path(r"E:\Finetune_ASR\continued_finetune_v38\data\train_augmented.jsonl")
    if v38_path.is_file():
        with open(v38_path, encoding="utf-8") as f:
            row = json.loads(f.readline())
            print("train_augmented.jsonl keys:", list(row.keys()))
    else:
        print("Not found, checking data...")
