#!/usr/bin/env python3
import json
import gc
import re
import unicodedata
from pathlib import Path
import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from jiwer import wer, cer
from tqdm import tqdm

base_model_name = "Qwen/Qwen3-ASR-1.7B"
revision = "7278e1e70fe206f11671096ffdd38061171dd6e5"
test_file = Path("/workspace/Finetune_ASR/continued_finetune_v37/data/test.jsonl")
v39_adapter = Path("/workspace/Finetune_ASR/continued_finetune_v39/final_adapter")
project_root = Path("/workspace/Finetune_ASR")

TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)

def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().strip()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())

def parse_reference(target: str):
    m = TARGET_RE.fullmatch(target.strip())
    if not m:
        return "Vietnamese", target.strip()
    return m.group(1), m.group(2).strip()

def resolve_path(p: str) -> str:
    if Path(p).is_file():
        return p
    cand = project_root / p
    if cand.is_file():
        return str(cand.resolve())
    return p

rows = [json.loads(line) for line in test_file.open(encoding="utf-8") if line.strip()]
print(f"Loaded {len(rows)} test samples from {test_file}")

device = "cuda:0"
print(f"Loading Base Model + v3.9 Adapter into {device}...")
model_wrapper = Qwen3ASRModel.from_pretrained(
    base_model_name,
    revision=revision,
    dtype=torch.bfloat16,
    device_map=device,
    max_inference_batch_size=8,
    max_new_tokens=256,
)
model_wrapper.model = PeftModel.from_pretrained(
    model_wrapper.model, str(v39_adapter), is_trainable=False
).merge_and_unload()
print("Model loaded and merged in memory!")

batch_size = 8
results = []
for start in tqdm(range(0, len(rows), batch_size), desc="Evaluating v3.9"):
    batch = rows[start:start + batch_size]
    audio_paths = [resolve_path(r["audio"]) for r in batch]
    outputs = model_wrapper.transcribe(audio=audio_paths, language=None)
    for row, out in zip(batch, outputs):
        ref_lang, ref_text = parse_reference(row["text"])
        results.append({
            "audio": row["audio"],
            "dataset": row.get("dataset", "unknown"),
            "region": row.get("region", "unknown"),
            "ref_lang": ref_lang,
            "ref_norm": normalize_text(ref_text),
            "pred_norm": normalize_text(out.text or ""),
            "pred_lang": out.language or "",
        })

del model_wrapper
gc.collect()
torch.cuda.empty_cache()

# Compute metrics
speech_rows = [r for r in results if r["ref_lang"] != "None"]
neg_rows = [r for r in results if r["ref_lang"] == "None"]

vi_rows = [r for r in speech_rows if r["ref_lang"] == "Vietnamese"]
en_rows = [r for r in speech_rows if r["ref_lang"] == "English"]
central_rows = [r for r in vi_rows if r["region"] == "Central"]
north_rows = [r for r in vi_rows if r["region"] == "North"]
south_rows = [r for r in vi_rows if r["region"] == "South"]

def calc(sub):
    if not sub:
        return {"wer": 0.0, "cer": 0.0, "count": 0}
    r = [x["ref_norm"] for x in sub]
    p = [x["pred_norm"] for x in sub]
    return {"wer": wer(r, p) * 100, "cer": cer(r, p) * 100, "count": len(sub)}

summary = {
    "total_samples": len(results),
    "all_speech": calc(speech_rows),
    "vietnamese": calc(vi_rows),
    "english": calc(en_rows),
    "central_vietnamese": calc(central_rows),
    "north_vietnamese": calc(north_rows),
    "south_vietnamese": calc(south_rows),
    "negative_hallucination_rate": sum(1 for r in neg_rows if r["pred_norm"]) / len(neg_rows) * 100 if neg_rows else 0.0,
}

print("\n" + "="*60)
print("=== v3.9 FULL TEST SET (1,252 SAMPLES) RESULTS ===")
print("="*60)
print(f"Total Samples: {summary['total_samples']}")
print(f"Vietnamese Overall: WER = {summary['vietnamese']['wer']:.2f}%, CER = {summary['vietnamese']['cer']:.2f}% (n={summary['vietnamese']['count']})")
print(f"Central Dialect:    WER = {summary['central_vietnamese']['wer']:.2f}%, CER = {summary['central_vietnamese']['cer']:.2f}% (n={summary['central_vietnamese']['count']})")
print(f"North Dialect:      WER = {summary['north_vietnamese']['wer']:.2f}%, CER = {summary['north_vietnamese']['cer']:.2f}% (n={summary['north_vietnamese']['count']})")
print(f"South Dialect:      WER = {summary['south_vietnamese']['wer']:.2f}%, CER = {summary['south_vietnamese']['cer']:.2f}% (n={summary['south_vietnamese']['count']})")
print(f"English:            WER = {summary['english']['wer']:.2f}%, CER = {summary['english']['cer']:.2f}% (n={summary['english']['count']})")
print(f"Anti-hallucination: Hallucination Rate = {summary['negative_hallucination_rate']:.2f}% (n={len(neg_rows)})")
print("="*60)

out_file = Path("/workspace/Finetune_ASR/continued_finetune_v39/eval_results/offline_comparison_v39.json")
out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Saved full test metrics to {out_file}")
