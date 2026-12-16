#!/usr/bin/env python3
import json, os, torch
from pathlib import Path
from peft import PeftModel
from qwen_asr import Qwen3ASRModel

ground_truth = {
    "007_user.wav": "quả táo tiếng anh là gì quả táo tiếng anh là gì quả táo tiếng anh là gì",
    "010_user.wav": "quả táo trong tiếng anh là gì",
    "016_user.wav": "quả táo trong tiếng anh là gì",
    "025_user.wav": "quả táo trong tiếng anh là gì",
    "028_user.wav": "cái bàn trong tiếng anh là gì",
    "029_user.wav": "cây xanh giúp ích gì cho môi trường",
    "031_user.wav": "cái bàn trong tiếng anh là gì",
    "034_user.wav": "cái bàn trong tiếng anh là gì",
    "035_user.wav": "hôm nay tôi muốn học về môi trường",
    "069_user.wav": "cây xanh giúp ích gì cho môi trường",
}

device = "cuda:0"
base_model_name = "Qwen/Qwen3-ASR-1.7B"
revision = "7278e1e70fe206f11671096ffdd38061171dd6e5"

data_dir = Path("/workspace/Finetune_ASR/data/test_quang_tri")
wav_files = sorted(data_dir.glob("*.wav"))
audio_strs = [str(p) for p in wav_files]

print("=== Evaluating 10 Quang Tri Files across 4 Generations ===")

# Base
print("\n--- 1. Evaluating Base Model ---")
base_asr = Qwen3ASRModel.from_pretrained(
    base_model_name, revision=revision, dtype=torch.bfloat16, device_map=device
)
base_outs = [out.text.strip() for out in base_asr.transcribe(audio=audio_strs, language=None)]
del base_asr
torch.cuda.empty_cache()

# v3.7
print("\n--- 2. Evaluating v3.7 Adapter ---")
v37_w = Qwen3ASRModel.from_pretrained(
    base_model_name, revision=revision, dtype=torch.bfloat16, device_map=device
)
v37_w.model = PeftModel.from_pretrained(
    v37_w.model, "/workspace/Finetune_ASR/continued_finetune_v37/final_adapter", is_trainable=False
).merge_and_unload()
v37_outs = [out.text.strip() for out in v37_w.transcribe(audio=audio_strs, language=None)]
del v37_w
torch.cuda.empty_cache()

# v3.8
print("\n--- 3. Evaluating v3.8 Adapter ---")
v38_w = Qwen3ASRModel.from_pretrained(
    base_model_name, revision=revision, dtype=torch.bfloat16, device_map=device
)
v38_w.model = PeftModel.from_pretrained(
    v38_w.model, "/workspace/Finetune_ASR/continued_finetune_v38/final_adapter", is_trainable=False
).merge_and_unload()
v38_outs = [out.text.strip() for out in v38_w.transcribe(audio=audio_strs, language=None)]
del v38_w
torch.cuda.empty_cache()

# v3.9
print("\n--- 4. Evaluating v3.9 Adapter ---")
v39_adapter = Path("/workspace/Finetune_ASR/continued_finetune_v39/final_adapter")
if v39_adapter.is_dir():
    v39_w = Qwen3ASRModel.from_pretrained(
        base_model_name, revision=revision, dtype=torch.bfloat16, device_map=device
    )
    v39_w.model = PeftModel.from_pretrained(
        v39_w.model, str(v39_adapter), is_trainable=False
    ).merge_and_unload()
    v39_outs = [out.text.strip() for out in v39_w.transcribe(audio=audio_strs, language=None)]
    del v39_w
    torch.cuda.empty_cache()
else:
    v39_outs = ["N/A"] * len(wav_files)

# Build comparison
results = []
print("\n" + "="*140)
header = f"{'FILE':<13} | {'GROUND TRUTH':<32} | {'BASE MODEL':<20} | {'v3.7':<20} | {'v3.8':<20} | {'v3.9':<20}"
print(header)
print("="*140)

for p, b, v7, v8, v9 in zip(wav_files, base_outs, v37_outs, v38_outs, v39_outs):
    fname = p.name
    gt = ground_truth.get(fname, "")
    results.append({
        "file": fname,
        "ground_truth": gt,
        "base_model": b,
        "v37_model": v7,
        "v38_model": v8,
        "v39_model": v9,
    })
    line = f"{fname:<13} | {gt[:32]:<32} | {b[:20]:<20} | {v7[:20]:<20} | {v8[:20]:<20} | {v9[:20]:<20}"
    print(line)

print("="*140)

out_path = Path("/workspace/Finetune_ASR/continued_finetune_v39/eval_results/quang_tri_v39_comparison.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved evaluation to {out_path}")
