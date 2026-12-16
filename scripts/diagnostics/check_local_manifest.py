import json
from pathlib import Path

for name in ["replay_v31_train.jsonl", "manifest.jsonl", "synthetic_negatives.jsonl"]:
    p = Path(r"E:\Finetune_ASR\data") / name
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            row = json.loads(f.readline())
            print(f"=== {name} ===")
            print("Keys:", list(row.keys()))
            print("Sample row:", row)
