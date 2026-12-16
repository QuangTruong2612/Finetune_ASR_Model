import json
from pathlib import Path

data_dir = Path(r"E:\Finetune_ASR\data-for-Qwen3-ASR-v3.1")
jsonl_files = list(data_dir.rglob("*.jsonl"))

for jf in jsonl_files:
    lines = [json.loads(l) for l in jf.open(encoding="utf-8") if l.strip()]
    first_audio = lines[0]["audio"]
    # Check possible locations
    cand1 = jf.parent / "raw_audio" / first_audio
    cand2 = jf.parent / first_audio
    print(f"Dataset: {jf.name}")
    print(f"  raw_audio exists? {cand1.is_file()} -> {cand1}")
    print(f"  parent exists?    {cand2.is_file()} -> {cand2}")
