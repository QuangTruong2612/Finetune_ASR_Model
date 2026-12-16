#!/usr/bin/env python3
# coding: utf-8
"""Evaluate v4.0 model (Audio Tower + LoRA) on test_v40.jsonl (2,712 samples)."""

import argparse
import gc
import json
import re
import unicodedata
from pathlib import Path
import torch
from jiwer import cer, wer
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from safetensors.torch import load_file
from tqdm import tqdm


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


def resolve_path(p: str, project_root: str = "/workspace/Finetune_ASR") -> str:
    if Path(p).is_file():
        return str(Path(p).resolve())
    cand = Path(project_root) / p
    if cand.is_file():
        return str(cand.resolve())
    return p


def load_v40_model(base_model_name: str, revision: str, adapter_dir: str, device: str = "cuda:0"):
    print(f"Loading base model: {base_model_name}...")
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
        print(f"Loading unfrozen Audio Tower weights from {audio_tower_file}...")
        audio_state = load_file(str(audio_tower_file))
        model_state = model.state_dict()
        applied = 0
        for k, v in audio_state.items():
            target_key = k
            if not target_key.startswith("thinker.") and f"thinker.{k}" in model_state:
                target_key = f"thinker.{k}"
            if target_key in model_state:
                model_state[target_key].copy_(v.to(torch.bfloat16).to(device))
                applied += 1
        print(f"Successfully applied {applied}/{len(audio_state)} Audio Tower tensors.")

    if (adapter_path / "adapter_config.json").is_file():
        print(f"Loading LoRA adapter from {adapter_dir}...")
        model = PeftModel.from_pretrained(model, str(adapter_path))

    wrapper.model = model
    return wrapper


def run_evaluation(
    base_model_name: str,
    revision: str,
    adapter_dir: str,
    test_file: str,
    project_root: str,
    output_report: str,
):
    test_path = Path(test_file)
    with test_path.open("r", encoding="utf-8") as f:
        test_samples = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(test_samples)} test samples from {test_file}")

    model = load_v40_model(base_model_name, revision, adapter_dir)

    results = []
    print("Running inference across test set...")
    for item in tqdm(test_samples, desc="Evaluating v4.0"):
        audio_path = resolve_path(item["audio"], project_root)
        lang_ref, text_ref = parse_reference(item["text"])
        sample_type = item.get("sample_type", "speech")
        region = item.get("region", "unknown")
        dataset = item.get("dataset", "unknown")

        try:
            preds = model.transcribe(audio_path)
            raw_pred = preds[0].text if preds and hasattr(preds[0], "text") else ""
        except Exception as e:
            print(f"Error transcribing {audio_path}: {e}")
            raw_pred = ""

        lang_pred, text_pred = parse_reference(raw_pred) if "<asr_text>" in raw_pred else (lang_ref, raw_pred)

        ref_norm = normalize_text(text_ref)
        pred_norm = normalize_text(text_pred)

        results.append({
            "audio": item["audio"],
            "dataset": dataset,
            "region": region,
            "sample_type": sample_type,
            "ref_lang": lang_ref,
            "pred_lang": lang_pred,
            "ref_raw": text_ref,
            "pred_raw": text_pred,
            "ref_norm": ref_norm,
            "pred_norm": pred_norm,
            "is_empty_pred": len(pred_norm) == 0,
        })

    # Metrics calculation
    speech_results = [r for r in results if r["sample_type"] == "speech"]
    negative_results = [r for r in results if r["sample_type"] == "negative"]

    def compute_wer_cer(samples):
        if not samples:
            return 0.0, 0.0
        refs = [s["ref_norm"] for s in samples]
        preds = [s["pred_norm"] for s in samples]
        # Avoid jiwer zero-division error on empty ref
        valid = [(r, p) for r, p in zip(refs, preds) if len(r) > 0]
        if not valid:
            return 0.0, 0.0
        v_refs, v_preds = zip(*valid)
        w = wer(list(v_refs), list(v_preds)) * 100
        c = cer(list(v_refs), list(v_preds)) * 100
        return round(w, 2), round(c, 2)

    total_wer, total_cer = compute_wer_cer(speech_results)

    # Subsets
    vi_samples = [s for s in speech_results if s["ref_lang"] == "Vietnamese"]
    en_samples = [s for s in speech_results if s["ref_lang"] == "English"]
    central_samples = [s for s in speech_results if s["region"] == "Central"]
    north_samples = [s for s in speech_results if s["region"] == "North"]
    south_samples = [s for s in speech_results if s["region"] == "South"]

    vi_wer, vi_cer = compute_wer_cer(vi_samples)
    en_wer, en_cer = compute_wer_cer(en_samples)
    central_wer, central_cer = compute_wer_cer(central_samples)
    north_wer, north_cer = compute_wer_cer(north_samples)
    south_wer, south_cer = compute_wer_cer(south_samples)

    # Anti-hallucination metric
    neg_total = len(negative_results)
    neg_clean = sum(1 for r in negative_results if r["is_empty_pred"])
    hallucination_rate = round(100.0 * (1.0 - (neg_clean / neg_total)), 2) if neg_total > 0 else 0.0

    report = {
        "overall_speech_samples": len(speech_results),
        "overall_wer": total_wer,
        "overall_cer": total_cer,
        "vietnamese": {
            "samples": len(vi_samples),
            "wer": vi_wer,
            "cer": vi_cer,
        },
        "english": {
            "samples": len(en_samples),
            "wer": en_wer,
            "cer": en_cer,
        },
        "dialect_breakdown": {
            "central": {"samples": len(central_samples), "wer": central_wer, "cer": central_cer},
            "north": {"samples": len(north_samples), "wer": north_wer, "cer": north_cer},
            "south": {"samples": len(south_samples), "wer": south_wer, "cer": south_cer},
        },
        "negative_samples": neg_total,
        "hallucination_rate": hallucination_rate,
    }

    out_file = Path(output_report)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n===== EVALUATION REPORT (v4.0 Super Dataset) =====")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--revision", default="7278e1e70fe206f11671096ffdd38061171dd6e5")
    parser.add_argument("--adapter_dir", default="/workspace/Finetune_ASR/final_adapter")
    parser.add_argument("--test_file", default="/workspace/Finetune_ASR/continued_finetune_v40/data/test_v40.jsonl")
    parser.add_argument("--project_root", default="/workspace/Finetune_ASR")
    parser.add_argument("--output_report", default="/workspace/Finetune_ASR/eval_results_v40.json")
    args = parser.parse_args()

    run_evaluation(
        base_model_name=args.base_model,
        revision=args.revision,
        adapter_dir=args.adapter_dir,
        test_file=args.test_file,
        project_root=args.project_root,
        output_report=args.output_report,
    )
