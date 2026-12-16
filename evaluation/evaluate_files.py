#!/usr/bin/env python3
# coding: utf-8
"""Single-file (batch_size=1) evaluator for real-world utterance folders (e.g. IoT recordings).

Always evaluates one audio file at a time to eliminate batch-padding drift and
mirror production single-utterance inference. Supports Base, Full SFT, and LoRA models.
"""

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Dict

from evaluate_jsonl import compute_wer_cer, load_model, normalize_text
from jiwer import cer, wer


def load_ground_truth_map(gt_jsonl: str) -> Dict[str, str]:
    gt_map: Dict[str, str] = {}
    for line in Path(gt_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fname = Path(row.get("audio", row.get("file", ""))).name
        text = row.get("text", row.get("reference", row.get("transcript", "")))
        if "<asr_text>" in text:
            text = text.split("<asr_text>", 1)[-1].strip()
        if fname:
            gt_map[fname] = text.strip()
    return gt_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True, help="HF repo ID or local Full-SFT model directory")
    parser.add_argument("--adapter_dir", default="", help="Optional LoRA (+ audio_tower.safetensors) directory")
    parser.add_argument("--revision", default="")
    parser.add_argument("--audio_dir", required=True, help="Directory containing .wav/.flac/.mp3 test files")
    parser.add_argument("--gt_jsonl", required=True, help="JSONL mapping audio filename to ground truth text")
    parser.add_argument("--output_json", default="./single_files_eval.json")
    args = parser.parse_args()

    gt_map = load_ground_truth_map(args.gt_jsonl)
    audio_dir = Path(args.audio_dir)
    audio_files = sorted(
        p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".mp3", ".m4a"}
    )

    model = load_model(args.model_path, args.adapter_dir, args.revision)

    details = []
    refs = []
    preds = []
    for f in audio_files:
        ref = gt_map.get(f.name, "")
        if not ref:
            continue
        out = model.transcribe(audio=str(f), language=None)
        pred = out[0].text.strip() if out else ""
        if "<asr_text>" in pred:
            pred = pred.split("<asr_text>", 1)[-1].strip()

        r_norm = normalize_text(ref)
        p_norm = normalize_text(pred)
        file_wer = round(wer(r_norm, p_norm) * 100, 2) if r_norm else 0.0
        file_cer = round(cer(r_norm, p_norm) * 100, 2) if r_norm else 0.0
        refs.append(ref)
        preds.append(pred)
        details.append({"file": f.name, "reference": ref, "prediction": pred, "wer": file_wer, "cer": file_cer})
        print(f"[{f.name}] WER={file_wer}% | CER={file_cer}% | Pred: {pred}")

    overall_wer, overall_cer = compute_wer_cer(refs, preds)
    summary = {
        "model_path": args.model_path,
        "adapter_dir": args.adapter_dir or None,
        "batch_size": 1,
        "num_files": len(details),
        "overall_wer": overall_wer,
        "overall_cer": overall_cer,
        "zero_wer_count": sum(1 for d in details if d["wer"] == 0.0),
        "details": details,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nOverall (N={len(details)}): WER={overall_wer}% | CER={overall_cer}% | 0% WER={summary['zero_wer_count']}/{len(details)}")


if __name__ == "__main__":
    main()
