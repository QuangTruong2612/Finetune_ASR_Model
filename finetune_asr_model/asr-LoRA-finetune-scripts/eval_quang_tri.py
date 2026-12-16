#!/usr/bin/env python3
"""Evaluate Quang Tri dialect test set comparing Base Model, v3.6, and newly trained v3.7."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--data_dir", default="data/test_quang_tri")
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--base_revision", default="7278e1e70fe206f11671096ffdd38061171dd6e5")
    parser.add_argument("--v36_adapter", default="lora_qwen3asr_v36/final_adapter")
    parser.add_argument("--v37_model", default="continued_finetune_v37/merged_model")
    parser.add_argument("--output", default="continued_finetune_v37/eval_results/quang_tri_final_comparison.json")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def transcribe_batch(model: Qwen3ASRModel, wav_paths: list[Path]) -> list[dict]:
    audio_strs = [str(p) for p in wav_paths]
    outputs = model.transcribe(audio=audio_strs, language=None)
    return [{"text": out.text.strip(), "language": out.language} for out in outputs]


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    data_path = (root / args.data_dir).resolve()
    meta_path = data_path / "metadata.jsonl"
    meta_dict = {}
    if meta_path.is_file():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                meta_dict[row.get("file", "")] = row.get("text", "")

    wav_files = sorted(data_path.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files found in {data_path}")

    print(f"\nFound {len(wav_files)} WAV files in {data_path}")

    # Check for existing baseline results
    base_results = {}
    baseline_json = root / "continued_finetune_v37" / "eval_results" / "quang_tri_baseline.json"
    if baseline_json.is_file():
        base_data = json.loads(baseline_json.read_text(encoding="utf-8"))
        base_results = {r["file"]: r["base_model"] for r in base_data}

    # Check for existing v3.6 results
    v36_results = {}
    v36_json = root / "continued_finetune_v37" / "eval_results" / "quang_tri_v36.json"
    if v36_json.is_file():
        v36_data = json.loads(v36_json.read_text(encoding="utf-8"))
        v36_results = {r["file"]: r["v36_model"] for r in v36_data}

    # If baseline or v3.6 missing, transcribe them
    if len(base_results) < len(wav_files):
        print(f"\n--- Loading Base Model on {args.device} ---")
        base_asr = Qwen3ASRModel.from_pretrained(
            args.base_model,
            revision=args.base_revision,
            dtype=torch.bfloat16,
            device_map=args.device,
            max_new_tokens=128,
        )
        base_outs = transcribe_batch(base_asr, wav_files)
        for w, out in zip(wav_files, base_outs):
            base_results[w.name] = out["text"]
        del base_asr
        torch.cuda.empty_cache()

    if len(v36_results) < len(wav_files) and (root / args.v36_adapter).is_dir():
        print(f"\n--- Loading v3.6 Model on {args.device} ---")
        wrapper = Qwen3ASRModel.from_pretrained(
            args.base_model,
            revision=args.base_revision,
            dtype=torch.bfloat16,
            device_map=args.device,
            max_new_tokens=128,
        )
        wrapper.model = PeftModel.from_pretrained(wrapper.model, str(root / args.v36_adapter), is_trainable=False)
        wrapper.model = wrapper.model.merge_and_unload()
        v36_outs = transcribe_batch(wrapper, wav_files)
        for w, out in zip(wav_files, v36_outs):
            v36_results[w.name] = out["text"]
        del wrapper
        torch.cuda.empty_cache()

    # Transcribe with newly trained v3.7 model
    v37_path = (root / args.v37_model).resolve()
    v37_results = {}
    v37_langs = {}
    if v37_path.is_dir():
        print(f"\n--- Loading Newly Trained v3.7 Merged Model from {v37_path} ---")
        v37_asr = Qwen3ASRModel.from_pretrained(
            str(v37_path),
            dtype=torch.bfloat16,
            device_map=args.device,
            max_new_tokens=128,
        )
        v37_outs = transcribe_batch(v37_asr, wav_files)
        for w, out in zip(wav_files, v37_outs):
            v37_results[w.name] = out["text"]
            v37_langs[w.name] = out["language"]
        del v37_asr
        torch.cuda.empty_cache()
    else:
        # Fallback to adapter if merged_model not yet generated
        v37_adapter = root / "continued_finetune_v37" / "final_adapter"
        if v37_adapter.is_dir():
            print(f"\n--- Loading Base + v3.7 Adapter from {v37_adapter} ---")
            wrapper = Qwen3ASRModel.from_pretrained(
                args.base_model,
                revision=args.base_revision,
                dtype=torch.bfloat16,
                device_map=args.device,
                max_new_tokens=128,
            )
            wrapper.model = PeftModel.from_pretrained(wrapper.model, str(v37_adapter), is_trainable=False)
            wrapper.model = wrapper.model.merge_and_unload()
            v37_outs = transcribe_batch(wrapper, wav_files)
            for w, out in zip(wav_files, v37_outs):
                v37_results[w.name] = out["text"]
                v37_langs[w.name] = out["language"]
            del wrapper
            torch.cuda.empty_cache()

    # Build final comparative report
    report_rows = []
    print("\n" + "="*110)
    print(f"{'FILE':<14} | {'METADATA REF':<26} | {'BASE MODEL':<24} | {'V3.6 ADAPTER':<24} | {'V3.7 CONTINUED MODEL':<24}")
    print("="*110)

    for w in wav_files:
        fname = w.name
        ref = meta_dict.get(fname, "")
        b_txt = base_results.get(fname, "")
        v36_txt = v36_results.get(fname, "")
        v37_txt = v37_results.get(fname, "")
        v37_lang = v37_langs.get(fname, "")

        report_rows.append({
            "file": fname,
            "metadata_ref": ref,
            "base_model": b_txt,
            "v36_model": v36_txt,
            "v37_model": v37_txt,
            "v37_lang": v37_lang,
        })
        print(f"{fname:<14} | {ref[:26]:<26} | {b_txt[:24]:<24} | {v36_txt[:24]:<24} | {v37_txt[:24]:<24}")

    out_file = (root / args.output).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "="*110)
    print(f"Final 3-way comparative evaluation saved to: {out_file}")
    print("="*110 + "\n")


if __name__ == "__main__":
    main()
