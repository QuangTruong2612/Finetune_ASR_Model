#!/usr/bin/env python3
"""Evaluate final streaming behavior with Qwen3-ASR's vLLM-only API."""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import librosa
import torch
from jiwer import cer, wer
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().strip()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def parse_reference(target: str) -> tuple[str, str]:
    match = TARGET_RE.fullmatch(target.strip())
    if not match:
        raise ValueError(f"Invalid target: {target[:80]!r}")
    return match.group(1), match.group(2).strip()


def resolve_path(p: str, project_root: str = "") -> str:
    if Path(p).is_file():
        return p
    if project_root and (Path(project_root) / p).is_file():
        return str((Path(project_root) / p).resolve())
    for candidate in [Path("..") / p, Path("../..") / p]:
        if candidate.is_file():
            return str(candidate.resolve())
    return p


def summarize(details: list[dict]) -> dict:
    report = {}
    for language in ("English", "Vietnamese"):
        rows = [row for row in details if row["reference_language"] == language]
        if rows:
            refs = [row["reference_norm"] for row in rows]
            hyps = [row["prediction_norm"] for row in rows]
            report[language] = {
                "samples": len(rows),
                "wer": wer(refs, hyps),
                "cer": cer(refs, hyps),
                "language_detection_accuracy": sum(row["predicted_language"] == language for row in rows) / len(rows),
            }
    negatives = [row for row in details if row["reference_language"] == "None"]
    if negatives:
        report["negative"] = {
            "samples": len(negatives),
            "final_hallucination_rate": sum(bool(row["prediction_norm"]) for row in negatives) / len(negatives),
            "transient_hallucination_rate": sum(row["had_transient_text"] for row in negatives) / len(negatives),
        }
        report["negative_by_type"] = {}
        for negative_type in sorted({row["negative_type"] for row in negatives}):
            typed = [row for row in negatives if row["negative_type"] == negative_type]
            report["negative_by_type"][negative_type] = {
                "samples": len(typed),
                "final_hallucination_rate": sum(bool(row["prediction_norm"]) for row in typed) / len(typed),
                "transient_hallucination_rate": sum(row["had_transient_text"] for row in typed) / len(typed),
            }

    by_region = {}
    regions = sorted({row.get("region") or "unknown" for row in details})
    for region in regions:
        sub_rows = [row for row in details if (row.get("region") or "unknown") == region]
        reg_rep = {}
        for language in ("English", "Vietnamese"):
            rows = [row for row in sub_rows if row["reference_language"] == language]
            if rows:
                refs = [row["reference_norm"] for row in rows]
                hyps = [row["prediction_norm"] for row in rows]
                reg_rep[language] = {
                    "samples": len(rows),
                    "wer": wer(refs, hyps),
                    "cer": cer(refs, hyps),
                }
        by_region[region] = reg_rep
    report["by_region"] = by_region

    total_audio = sum(row["audio_seconds"] for row in details)
    total_compute = sum(row["compute_seconds"] for row in details)
    report["runtime"] = {
        "audio_seconds": total_audio,
        "compute_seconds": total_compute,
        "real_time_factor": total_compute / total_audio if total_audio else None,
    }
    return report


def evaluate(model_path: str, rows: list[dict], args: argparse.Namespace) -> dict:
    asr = Qwen3ASRModel.LLM(
        model=model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_new_tokens=args.max_new_tokens,
    )
    details = []
    input_step = max(1, round(args.input_step_ms * 16))
    for row in tqdm(rows, desc=Path(model_path).name):
        audio_file = resolve_path(row["audio"], args.project_root)
        waveform, _ = librosa.load(audio_file, sr=16000, mono=True)
        state = asr.init_streaming_state(
            language=None,
            unfixed_chunk_num=args.unfixed_chunk_num,
            unfixed_token_num=args.unfixed_token_num,
            chunk_size_sec=args.chunk_size_sec,
        )
        transient_text = False
        started = time.perf_counter()
        for start in range(0, len(waveform), input_step):
            asr.streaming_transcribe(waveform[start:start + input_step], state)
            transient_text = transient_text or bool((state.text or "").strip())
        asr.finish_streaming_transcribe(state)
        elapsed = time.perf_counter() - started
        reference_language, reference = parse_reference(row["text"])
        details.append({
            "audio": row["audio"],
            "dataset": row.get("dataset", "unknown"),
            "region": row.get("region", "unknown"),
            "speaker_id": row.get("speaker_id", ""),
            "negative_type": row.get("negative_type", "other"),
            "reference_language": reference_language,
            "predicted_language": state.language or "",
            "reference": reference,
            "prediction": state.text or "",
            "reference_norm": normalize(reference),
            "prediction_norm": normalize(state.text or ""),
            "had_transient_text": transient_text,
            "audio_seconds": len(waveform) / 16000,
            "compute_seconds": elapsed,
        })
    result = {"model": model_path, "summary": summarize(details), "details": details}
    shutdown = getattr(asr.model, "shutdown", None)
    if callable(shutdown):
        shutdown()
    del asr
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_file", default="/workspace/lora_qwen3asr/data/test.jsonl")
    parser.add_argument("--project_root", default=".", help="Root directory to resolve relative audio paths")
    parser.add_argument("--model", action="append", required=True, help="Repeat for base and tuned model paths")
    parser.add_argument("--output", default="/workspace/lora_qwen3asr/eval_results/streaming_comparison.json")
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input_step_ms", type=int, default=500)
    parser.add_argument("--chunk_size_sec", type=float, default=2.0)
    parser.add_argument("--unfixed_chunk_num", type=int, default=2)
    parser.add_argument("--unfixed_token_num", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [json.loads(line) for line in Path(args.test_file).open(encoding="utf-8") if line.strip()]
    if args.max_samples > 0 and len(rows) > args.max_samples:
        # Keep all rare negative rows when possible, then sample speech.
        negatives = [row for row in rows if row.get("sample_type") == "negative"]
        speech = [row for row in rows if row.get("sample_type") != "negative"]
        keep_speech = max(0, args.max_samples - len(negatives))
        rows = negatives[:args.max_samples] + random.Random(args.seed).sample(speech, min(keep_speech, len(speech)))
        random.Random(args.seed).shuffle(rows)
    report = {
        "test_file": str(Path(args.test_file).resolve()),
        "streaming_config": {
            "input_step_ms": args.input_step_ms,
            "chunk_size_sec": args.chunk_size_sec,
            "unfixed_chunk_num": args.unfixed_chunk_num,
            "unfixed_token_num": args.unfixed_token_num,
        },
        "results": [evaluate(model, rows, args) for model in args.model],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps([result["summary"] for result in report["results"]], ensure_ascii=False, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
