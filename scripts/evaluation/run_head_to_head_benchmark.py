#!/usr/bin/env python3
# coding: utf-8
"""
Head-to-head comprehensive benchmark:
Evaluates Base Model vs Model v3.6 vs Model v4.0 on the same test sets:
1. 10 real-world Quang Tri audio files
2. test_v40.jsonl (2,712 multi-region speech & negative samples)
"""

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
    if not text:
        return ""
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


def compute_metrics(references, predictions):
    valid = []
    for r, p in zip(references, predictions):
        r_norm = normalize_text(r)
        p_norm = normalize_text(p)
        if r_norm:
            valid.append((r_norm, p_norm))
    if not valid:
        return 0.0, 0.0
    v_refs, v_preds = zip(*valid)
    w = wer(list(v_refs), list(v_preds)) * 100
    c = cer(list(v_refs), list(v_preds)) * 100
    return round(w, 2), round(c, 2)


def evaluate_quang_tri(model_wrapper, quang_tri_dir: str):
    qt_path = Path(quang_tri_dir)
    wav_files = sorted(qt_path.glob("*.wav"))
    
    # Ground truth mapping
    gt_map = {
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
    
    audio_paths = [str(f) for f in wav_files]
    refs = [gt_map.get(f.name, "") for f in wav_files]
    
    # Run batch transcription
    outs = [out.text.strip() for out in model_wrapper.transcribe(audio=audio_paths, language=None)]
    
    details = []
    for f, r, p in zip(wav_files, refs, outs):
        r_norm = normalize_text(r)
        p_norm = normalize_text(p)
        item_wer = round(wer(r_norm, p_norm) * 100, 2) if r_norm else 0.0
        item_cer = round(cer(r_norm, p_norm) * 100, 2) if r_norm else 0.0
        details.append({
            "file": f.name,
            "reference": r,
            "prediction": p,
            "wer": item_wer,
            "cer": item_cer,
        })
    
    w, c = compute_metrics(refs, outs)
    zero_wer_count = sum(1 for d in details if d["wer"] == 0.0)
    high_error_count = sum(1 for d in details if d["wer"] > 50.0)
    
    return {
        "wer": w,
        "cer": c,
        "zero_wer_count": zero_wer_count,
        "high_error_count": high_error_count,
        "details": details,
    }


def evaluate_test_jsonl(model_wrapper, test_file: str, project_root: str):
    items = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
                
    audio_paths = []
    valid_items = []
    for item in items:
        p = resolve_path(item["audio"], project_root)
        if Path(p).is_file():
            audio_paths.append(p)
            valid_items.append(item)
            
    print(f"Transcribing {len(audio_paths)} samples...")
    # Process in batches to avoid GPU OOM
    batch_size = 16
    preds = []
    for i in tqdm(range(0, len(audio_paths), batch_size), desc="Evaluating"):
        chunk = audio_paths[i:i+batch_size]
        outs = model_wrapper.transcribe(audio=chunk, language=None)
        preds.extend([out.text.strip() for out in outs])
        
    speech_results = []
    neg_results = []
    
    for item, pred in zip(valid_items, preds):
        raw_text = item.get("text", item.get("target", ""))
        ref_lang, clean_ref = parse_reference(raw_text)
        region = item.get("region", "unknown")
        sample_type = item.get("sample_type", "")
        
        if sample_type == "negative" or ref_lang == "None":
            is_empty = (pred.strip() == "")
            neg_results.append({
                "audio": item["audio"],
                "pred": pred,
                "is_empty": is_empty
            })
        else:
            speech_results.append({
                "audio": item["audio"],
                "ref_lang": ref_lang,
                "region": region,
                "ref": clean_ref,
                "pred": pred
            })
            
    # Metrics
    total_refs = [s["ref"] for s in speech_results]
    total_preds = [s["pred"] for s in speech_results]
    total_wer, total_cer = compute_metrics(total_refs, total_preds)
    
    vi_speech = [s for s in speech_results if s["ref_lang"] == "Vietnamese"]
    en_speech = [s for s in speech_results if s["ref_lang"] == "English"]
    
    vi_wer, vi_cer = compute_metrics([s["ref"] for s in vi_speech], [s["pred"] for s in vi_speech])
    en_wer, en_cer = compute_metrics([s["ref"] for s in en_speech], [s["pred"] for s in en_speech])
    
    central_speech = [s for s in vi_speech if s["region"] == "Central"]
    north_speech = [s for s in vi_speech if s["region"] == "North"]
    south_speech = [s for s in vi_speech if s["region"] == "South"]
    
    cen_wer, cen_cer = compute_metrics([s["ref"] for s in central_speech], [s["pred"] for s in central_speech])
    nor_wer, nor_cer = compute_metrics([s["ref"] for s in north_speech], [s["pred"] for s in north_speech])
    sou_wer, sou_cer = compute_metrics([s["ref"] for s in south_speech], [s["pred"] for s in south_speech])
    
    neg_total = len(neg_results)
    neg_clean = sum(1 for r in neg_results if r["is_empty"])
    hallucination_rate = round(100.0 * (1.0 - (neg_clean / neg_total)), 2) if neg_total > 0 else 0.0
    
    return {
        "overall_speech_samples": len(speech_results),
        "overall_wer": total_wer,
        "overall_cer": total_cer,
        "vietnamese": {
            "samples": len(vi_speech),
            "wer": vi_wer,
            "cer": vi_cer,
        },
        "english": {
            "samples": len(en_speech),
            "wer": en_wer,
            "cer": en_cer,
        },
        "dialect_breakdown": {
            "central": {"samples": len(central_speech), "wer": cen_wer, "cer": cen_cer},
            "north": {"samples": len(north_speech), "wer": nor_wer, "cer": nor_cer},
            "south": {"samples": len(south_speech), "wer": sou_wer, "cer": sou_cer},
        },
        "negative_samples": neg_total,
        "hallucination_rate": hallucination_rate,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--revision", default="7278e1e70fe206f11671096ffdd38061171dd6e5")
    parser.add_argument("--v36_adapter", default="/workspace/Finetune_ASR/checkpoints/v36_adapter")
    parser.add_argument("--v40_adapter", default="/workspace/Finetune_ASR/checkpoints/v40_adapter")
    parser.add_argument("--quang_tri_dir", default="/workspace/Finetune_ASR/data/test_quang_tri")
    parser.add_argument("--test_file", default="/workspace/Finetune_ASR/data/test_v40.jsonl")
    parser.add_argument("--project_root", default="/workspace/Finetune_ASR")
    parser.add_argument("--output_json", default="/workspace/Finetune_ASR/head_to_head_benchmark_results.json")
    args = parser.parse_args()

    out_file = Path(args.output_json)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.is_file():
        try:
            benchmark_summary = json.loads(out_file.read_text(encoding="utf-8"))
            print(f"Loaded existing results from {out_file}: {list(benchmark_summary.keys())}")
        except Exception:
            benchmark_summary = {}
    else:
        benchmark_summary = {}

    def print_model_summary(name, data):
        qt = data.get("quang_tri", {})
        test = data.get("test_dataset", {})
        print(f"\n--- SUMMARY FOR {name} ---")
        print(f"  Quang Tri Real-World (10 files): WER={qt.get('wer', 0.0)}%, CER={qt.get('cer', 0.0)}% | 0% WER files: {qt.get('zero_wer_count', 0)}/10")
        print(f"  Test Dataset (Overall): WER={test.get('overall_wer', 0.0)}%, CER={test.get('overall_cer', 0.0)}% (N={test.get('overall_speech_samples', 0)})")
        vi = test.get("vietnamese", {})
        print(f"    Vietnamese: WER={vi.get('wer', 0.0)}%, CER={vi.get('cer', 0.0)}% (N={vi.get('samples', 0)})")
        dia = test.get("dialect_breakdown", {})
        print(f"      - Central: WER={dia.get('central', {}).get('wer', 0.0)}%, CER={dia.get('central', {}).get('cer', 0.0)}%")
        print(f"      - North:   WER={dia.get('north', {}).get('wer', 0.0)}%, CER={dia.get('north', {}).get('cer', 0.0)}%")
        print(f"      - South:   WER={dia.get('south', {}).get('wer', 0.0)}%, CER={dia.get('south', {}).get('cer', 0.0)}%")
        en = test.get("english", {})
        print(f"    English:    WER={en.get('wer', 0.0)}%, CER={en.get('cer', 0.0)}% (N={en.get('samples', 0)})")
        print(f"    Negative Hallucination Rate: {test.get('hallucination_rate', 0.0)}% (N={test.get('negative_samples', 0)})")
        print("-" * 50)

    # ==========================================
    # 1. EVALUATE BASE MODEL
    # ==========================================
    if "base_model" in benchmark_summary:
        print("Base model already evaluated, skipping...")
        print_model_summary("Base Model", benchmark_summary["base_model"])
    else:
        print("\n" + "="*80)
        print(">>> 1/3: EVALUATING BASE MODEL (Qwen3-ASR-1.7B)...")
        print("="*80)
        base_wrapper = Qwen3ASRModel.from_pretrained(
            args.base_model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda:0"
        )
        print("Running Base on 10 Quang Tri files...")
        base_qt = evaluate_quang_tri(base_wrapper, args.quang_tri_dir)
        print("Running Base on test_v40.jsonl...")
        base_test = evaluate_test_jsonl(base_wrapper, args.test_file, args.project_root)
        
        benchmark_summary["base_model"] = {
            "quang_tri": base_qt,
            "test_dataset": base_test
        }
        out_file.write_text(json.dumps(benchmark_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print_model_summary("Base Model", benchmark_summary["base_model"])
        
        del base_wrapper
        gc.collect()
        torch.cuda.empty_cache()

    # ==========================================
    # 2. EVALUATE MODEL V3.6
    # ==========================================
    if "v36_model" in benchmark_summary:
        print("v3.6 model already evaluated, skipping...")
        print_model_summary("Model v3.6", benchmark_summary["v36_model"])
    else:
        print("\n" + "="*80)
        print(">>> 2/3: EVALUATING MODEL V3.6 (LoRA Adapter)...")
        print("="*80)
        v36_wrapper = Qwen3ASRModel.from_pretrained(
            args.base_model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda:0"
        )
        v36_wrapper.model = PeftModel.from_pretrained(
            v36_wrapper.model, args.v36_adapter, is_trainable=False
        ).merge_and_unload()
        
        print("Running v3.6 on 10 Quang Tri files...")
        v36_qt = evaluate_quang_tri(v36_wrapper, args.quang_tri_dir)
        print("Running v3.6 on test_v40.jsonl...")
        v36_test = evaluate_test_jsonl(v36_wrapper, args.test_file, args.project_root)
        
        benchmark_summary["v36_model"] = {
            "quang_tri": v36_qt,
            "test_dataset": v36_test
        }
        out_file.write_text(json.dumps(benchmark_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print_model_summary("Model v3.6", benchmark_summary["v36_model"])
        
        del v36_wrapper
        gc.collect()
        torch.cuda.empty_cache()

    # ==========================================
    # 3. EVALUATE MODEL V4.0
    # ==========================================
    if "v40_model" in benchmark_summary:
        print("v4.0 model already evaluated, skipping...")
        print_model_summary("Model v4.0", benchmark_summary["v40_model"])
    else:
        print("\n" + "="*80)
        print(">>> 3/3: EVALUATING MODEL V4.0 (Unfrozen Audio Tower + LoRA)...")
        print("="*80)
        v40_wrapper = Qwen3ASRModel.from_pretrained(
            args.base_model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda:0"
        )
        # Load unfrozen audio tower
        audio_tower_path = Path(args.v40_adapter) / "audio_tower.safetensors"
        if audio_tower_path.is_file():
            print(f"Loading unfrozen Audio Tower from {audio_tower_path}...")
            audio_state = load_file(str(audio_tower_path))
            model_state = v40_wrapper.model.state_dict()
            applied = 0
            for k, v in audio_state.items():
                tk = k if k.startswith("thinker.") else f"thinker.{k}"
                if tk in model_state:
                    model_state[tk].copy_(v.to(torch.bfloat16))
                    applied += 1
            print(f"Successfully applied {applied}/{len(audio_state)} Audio Tower tensors.")
            
        v40_wrapper.model = PeftModel.from_pretrained(
            v40_wrapper.model, args.v40_adapter, is_trainable=False
        ).merge_and_unload()
        
        print("Running v4.0 on 10 Quang Tri files...")
        v40_qt = evaluate_quang_tri(v40_wrapper, args.quang_tri_dir)
        print("Running v4.0 on test_v40.jsonl...")
        v40_test = evaluate_test_jsonl(v40_wrapper, args.test_file, args.project_root)
        
        benchmark_summary["v40_model"] = {
            "quang_tri": v40_qt,
            "test_dataset": v40_test
        }
        out_file.write_text(json.dumps(benchmark_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print_model_summary("Model v4.0", benchmark_summary["v40_model"])
        
        del v40_wrapper
        gc.collect()
        torch.cuda.empty_cache()
    
    # Save output
    out_file = Path(args.output_json)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(benchmark_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    
    print("\n" + "="*80)
    print(f"ALL EVALUATIONS COMPLETE! Saved to {out_file}")
    print("="*80)


if __name__ == "__main__":
    main()
