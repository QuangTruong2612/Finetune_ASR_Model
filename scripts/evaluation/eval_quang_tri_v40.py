#!/usr/bin/env python3
# coding: utf-8
"""Evaluate v4.0 model against Base and previous checkpoints on 10 Quang Tri real-world audio samples."""

import argparse
import json
import re
import unicodedata
from pathlib import Path
import torch
from jiwer import cer, wer
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from safetensors.torch import load_file


GROUND_TRUTH = {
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


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().strip()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def load_v40_model(base_model_name: str, revision: str, adapter_dir: str, device: str = "cuda:0"):
    wrapper = Qwen3ASRModel.from_pretrained(
        base_model_name,
        revision=revision,
        dtype=torch.bfloat16,
        device_map=device,
    )
    model = wrapper.model

    adapter_path = Path(adapter_dir)
    audio_tower_file = adapter_path / "audio_tower.safetensors"
    if audio_tower_file.is_file():
        audio_state = load_file(str(audio_tower_file))
        model_state = model.state_dict()
        for k, v in audio_state.items():
            target_key = k
            if not target_key.startswith("thinker.") and f"thinker.{k}" in model_state:
                target_key = f"thinker.{k}"
            if target_key in model_state:
                model_state[target_key].copy_(v.to(torch.bfloat16).to(device))

    if (adapter_path / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(model, str(adapter_path))

    wrapper.model = model
    return wrapper


def eval_quang_tri(
    base_model_name: str,
    revision: str,
    adapter_dir: str,
    test_dir: str = "/workspace/Finetune_ASR/data/test_quang_tri",
    output_report: str = "/workspace/Finetune_ASR/quang_tri_eval_v40.json",
):
    print("=== Evaluating 10 Quang Tri Files on v4.0 (Unfrozen Audio Tower + LoRA) ===")
    model = load_v40_model(base_model_name, revision, adapter_dir)

    test_path = Path(test_dir)
    wav_files = sorted(test_path.glob("*.wav"))

    details = []
    refs = []
    preds = []

    for wav in wav_files:
        fn = wav.name
        ref_text = GROUND_TRUTH.get(fn, "")
        try:
            res = model.transcribe(str(wav))
            raw_pred = res[0].text if res and hasattr(res[0], "text") else ""
        except Exception as e:
            raw_pred = f"ERROR: {e}"

        pred_clean = raw_pred
        if "<asr_text>" in pred_clean:
            pred_clean = pred_clean.split("<asr_text>", 1)[-1].strip()

        norm_ref = normalize_text(ref_text)
        norm_pred = normalize_text(pred_clean)

        refs.append(norm_ref)
        preds.append(norm_pred)

        file_wer = round(wer(norm_ref, norm_pred) * 100, 2)
        file_cer = round(cer(norm_ref, norm_pred) * 100, 2)

        details.append({
            "file": fn,
            "reference": ref_text,
            "prediction": pred_clean,
            "wer": file_wer,
            "cer": file_cer,
        })
        print(f"[{fn}] WER: {file_wer}% | CER: {file_cer}%")
        print(f"  Ref : {ref_text}")
        print(f"  Pred: {pred_clean}")

    total_wer = round(wer(refs, preds) * 100, 2)
    total_cer = round(cer(refs, preds) * 100, 2)

    summary = {
        "overall_wer": total_wer,
        "overall_cer": total_cer,
        "details": details,
    }

    out_file = Path(output_report)
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n==========================================")
    print(f"Quang Tri 10-File Overall: WER={total_wer}%, CER={total_cer}%")
    print(f"==========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--revision", default="7278e1e70fe206f11671096ffdd38061171dd6e5")
    parser.add_argument("--adapter_dir", default="/workspace/Finetune_ASR/final_adapter")
    parser.add_argument("--test_dir", default="/workspace/Finetune_ASR/data/test_quang_tri")
    parser.add_argument("--output_report", default="/workspace/Finetune_ASR/quang_tri_eval_v40.json")
    args = parser.parse_args()

    eval_quang_tri(
        base_model_name=args.base_model,
        revision=args.revision,
        adapter_dir=args.adapter_dir,
        test_dir=args.test_dir,
        output_report=args.output_report,
    )
