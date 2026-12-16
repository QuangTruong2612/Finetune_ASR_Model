import json
from pathlib import Path

data_dir = Path(r"E:\Finetune_ASR\data-for-Qwen3-ASR-v3.1")
jsonl_files = list(data_dir.rglob("*.jsonl"))

for jf in jsonl_files:
    lines = [json.loads(l) for l in jf.open(encoding="utf-8") if l.strip()]
    first = lines[0]
    print(f"File: {jf.relative_to(data_dir)}")
    print(f"  Count: {len(lines)}")
    print(f"  Keys: {list(first.keys())}")
    audio_val = first.get("audio") or first.get("path")
    text_val = first.get("text") or first.get("transcript")
    print(f"  Sample audio: {audio_val}")
    print(f"  Sample text: {str(text_val)[:80]}")
    print("-" * 50)
