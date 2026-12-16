#!/usr/bin/env python3
# coding: utf-8
"""Universal evaluator for Qwen3-ASR models (Base, Full SFT, or LoRA + optional Audio Tower)
on any JSONL test set with duration-sorted batching to minimize padding artifacts."""

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from jiwer import cer, wer
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).casefold().strip()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def parse_reference(target: str) -> Tuple[str, str]:
    m = TARGET_RE.fullmatch(target.strip())
    if not m:
        return "Vietnamese", target.strip()
    return m.group(1), m.group(2).strip()


def resolve_path(p: str, project_root: str = ".") -> str:
    if Path(p).is_file():
        return str(Path(p).resolve())
    cand = Path(project_root) / p
    if cand.is_file():
        return str(cand.resolve())
    return p


def load_model(
    model_path: str,
    adapter_dir: str = "",
    revision: str = "",
    device: str = "cuda:0",
) -> Qwen3ASRModel:
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    load_kwargs: Dict[str, Any] = {"dtype": dtype, "device_map": device}
    if revision.strip() and not Path(model_path).is_dir():
        load_kwargs["revision"] = revision.strip()

    wrapper = Qwen3ASRModel.from_pretrained(model_path, **load_kwargs)

    if adapter_dir.strip():
        from peft import PeftModel
        from safetensors.torch import load_file

        adapter_path = Path(adapter_dir)
        audio_tower_file = adapter_path / "audio_tower.safetensors"
        if audio_tower_file.is_file():
            audio_state = load_file(str(audio_tower_file))
            model_state = wrapper.model.state_dict()
            for k, v in audio_state.items():
                tk = k if k.startswith("thinker.") or k in model_state else f"thinker.{k}"
                if tk in model_state:
                    model_state[tk].copy_(v.to(dtype).to(device))
        if (adapter_path / "adapter_config.json").is_file():
            wrapper.model = PeftModel.from_pretrained(
                wrapper.model, str(adapter_path), is_trainable=False
            ).merge_and_unload()

    return wrapper


def compute_wer_cer(refs: List[str], preds: List[str]) -> Tuple[float, float]:
    valid = [(normalize_text(r), normalize_text(p)) for r, p in zip(refs, preds) if normalize_text(r)]
    if not valid:
        return 0.0, 0.0
    v_refs, v_preds = zip(*valid)
    return round(wer(list(v_refs), list(v_preds)) * 100, 2), round(cer(list(v_refs), list(v_preds)) * 100, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True, help="HF repo ID or local standalone/Full-SFT model dir")
    parser.add_argument("--adapter_dir", default="", help="Optional LoRA (+ audio_tower.safetensors) directory")
    parser.add_argument("--revision", default="")
    parser.add_argument("--test_file", required=True, help="Path to test JSONL file")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_json", default="./eval_summary.json")
    args = parser.parse_args()

    items = [json.loads(line) for line in Path(args.test_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_items = []
    for item in items:
        p = resolve_path(item["audio"], args.project_root)
        if Path(p).is_file():
            entry = dict(item)
            entry["_resolved_audio"] = p
            valid_items.append(entry)

    # Sort by duration to minimize padding length differences inside each batch
    valid_items.sort(key=lambda x: float(x.get("duration", 0.0)))
    audio_paths = [x["_resolved_audio"] for x in valid_items]

    print(f"Loading model: {args.model_path} (adapter={args.adapter_dir or 'none'})")
    model = load_model(args.model_path, args.adapter_dir, args.revision)

    preds: List[str] = []
    for i in tqdm(range(0, len(audio_paths), args.batch_size), desc="Evaluating"):
        chunk = audio_paths[i : i + args.batch_size]
        outs = model.transcribe(audio=chunk, language=None)
        preds.extend([out.text.strip() for out in outs])

    speech_rows = []
    neg_rows = []
    for item, pred in zip(valid_items, preds):
        raw_text = item.get("text", item.get("target", ""))
        ref_lang, clean_ref = parse_reference(raw_text)
        sample_type = item.get("sample_type", "")
        if sample_type == "negative" or ref_lang == "None":
            neg_rows.append({"audio": item["audio"], "pred": pred, "is_empty": pred.strip() == ""})
        else:
            speech_rows.append(
                {
                    "audio": item["audio"],
                    "ref_lang": ref_lang,
                    "region": item.get("region", "unknown"),
                    "ref": clean_ref,
                    "pred": pred,
                }
            )

    overall_wer, overall_cer = compute_wer_cer([r["ref"] for r in speech_rows], [r["pred"] for r in speech_rows])
    vi_rows = [r for r in speech_rows if r["ref_lang"] == "Vietnamese"]
    en_rows = [r for r in speech_rows if r["ref_lang"] == "English"]
    vi_wer, vi_cer = compute_wer_cer([r["ref"] for r in vi_rows], [r["pred"] for r in vi_rows])
    en_wer, en_cer = compute_wer_cer([r["ref"] for r in en_rows], [r["pred"] for r in en_rows])

    dialects = {}
    for region in ("Central", "North", "South"):
        subset = [r for r in vi_rows if r["region"] == region]
        w, c = compute_wer_cer([r["ref"] for r in subset], [r["pred"] for r in subset])
        dialects[region.lower()] = {"samples": len(subset), "wer": w, "cer": c}

    neg_total = len(neg_rows)
    neg_clean = sum(1 for r in neg_rows if r["is_empty"])
    halluc_rate = round(100.0 * (1.0 - neg_clean / neg_total), 2) if neg_total else 0.0

    summary = {
        "model_path": args.model_path,
        "adapter_dir": args.adapter_dir or None,
        "batch_size": args.batch_size,
        "overall_speech_samples": len(speech_rows),
        "overall_wer": overall_wer,
        "overall_cer": overall_cer,
        "vietnamese": {"samples": len(vi_rows), "wer": vi_wer, "cer": vi_cer},
        "english": {"samples": len(en_rows), "wer": en_wer, "cer": en_cer},
        "dialect_breakdown": dialects,
        "negative_samples": neg_total,
        "hallucination_rate": halluc_rate,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
