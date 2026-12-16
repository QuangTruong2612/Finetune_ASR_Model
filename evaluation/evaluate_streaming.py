#!/usr/bin/env python3
# coding: utf-8
"""Streaming evaluation (WER/CER, transient/final hallucination, and Real-Time Factor)
for standalone or merged Qwen3-ASR models (0.6B / 1.7B) via vLLM streaming API."""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import torch
from jiwer import cer, wer
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold().strip()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def parse_reference(target: str) -> Tuple[str, str]:
    match = TARGET_RE.fullmatch(target.strip())
    if not match:
        return "Vietnamese", target.strip()
    return match.group(1), match.group(2).strip()


def resolve_path(p: str, project_root: str = ".") -> str:
    if Path(p).is_file():
        return p
    cand = Path(project_root) / p
    if cand.is_file():
        return str(cand.resolve())
    return p


def summarize(details: List[Dict[str, Any]]) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for language in ("English", "Vietnamese"):
        rows = [r for r in details if r["reference_language"] == language and r["reference_norm"]]
        if rows:
            refs = [r["reference_norm"] for r in rows]
            hyps = [r["prediction_norm"] for r in rows]
            report[language] = {
                "samples": len(rows),
                "wer": round(wer(refs, hyps) * 100, 2),
                "cer": round(cer(refs, hyps) * 100, 2),
                "language_detection_accuracy": round(
                    100.0 * sum(r["predicted_language"] == language for r in rows) / len(rows), 2
                ),
            }

    negatives = [r for r in details if r["reference_language"] == "None"]
    if negatives:
        report["negative"] = {
            "samples": len(negatives),
            "final_hallucination_rate": round(100.0 * sum(bool(r["prediction_norm"]) for r in negatives) / len(negatives), 2),
            "transient_hallucination_rate": round(100.0 * sum(r["had_transient_text"] for r in negatives) / len(negatives), 2),
        }

    by_region: Dict[str, Any] = {}
    for region in sorted({r.get("region") or "unknown" for r in details}):
        sub_rows = [r for r in details if (r.get("region") or "unknown") == region]
        reg_rep: Dict[str, Any] = {}
        for language in ("English", "Vietnamese"):
            rows = [r for r in sub_rows if r["reference_language"] == language and r["reference_norm"]]
            if rows:
                refs = [r["reference_norm"] for r in rows]
                hyps = [r["prediction_norm"] for r in rows]
                reg_rep[language] = {
                    "samples": len(rows),
                    "wer": round(wer(refs, hyps) * 100, 2),
                    "cer": round(cer(refs, hyps) * 100, 2),
                }
        if reg_rep:
            by_region[region] = reg_rep
    report["by_region"] = by_region

    total_audio = sum(r["audio_seconds"] for r in details)
    total_compute = sum(r["compute_seconds"] for r in details)
    report["runtime"] = {
        "audio_seconds": round(total_audio, 2),
        "compute_seconds": round(total_compute, 2),
        "real_time_factor": round(total_compute / total_audio, 5) if total_audio else None,
    }
    return report


def evaluate_model(model_path: str, rows: List[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    asr = Qwen3ASRModel.LLM(
        model=model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_new_tokens=args.max_new_tokens,
    )
    details = []
    input_step = max(1, round(args.input_step_ms * 16))
    for row in tqdm(rows, desc=Path(model_path).name):
        audio_file = resolve_path(row["audio"], args.project_root)
        if not Path(audio_file).is_file():
            continue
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
            asr.streaming_transcribe(waveform[start : start + input_step], state)
            transient_text = transient_text or bool((state.text or "").strip())
        asr.finish_streaming_transcribe(state)
        elapsed = time.perf_counter() - started

        ref_lang, ref_text = parse_reference(row["text"])
        details.append(
            {
                "audio": row["audio"],
                "dataset": row.get("dataset", "unknown"),
                "region": row.get("region", "unknown"),
                "negative_type": row.get("negative_type", "other"),
                "reference_language": ref_lang,
                "predicted_language": state.language or "",
                "reference": ref_text,
                "prediction": state.text or "",
                "reference_norm": normalize(ref_text),
                "prediction_norm": normalize(state.text or ""),
                "had_transient_text": transient_text,
                "audio_seconds": len(waveform) / 16000.0,
                "compute_seconds": elapsed,
            }
        )

    result = {"model": model_path, "summary": summarize(details), "details": details}
    shutdown = getattr(asr.model, "shutdown", None)
    if callable(shutdown):
        shutdown()
    del asr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_file", required=True, help="Path to test JSONL file")
    parser.add_argument("--project_root", default=".", help="Root directory for relative audio paths")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Repeat --model for each standalone/merged model path (Base, Full SFT, or merged LoRA)",
    )
    parser.add_argument("--output", default="./streaming_eval_results.json")
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input_step_ms", type=int, default=500)
    parser.add_argument("--chunk_size_sec", type=float, default=2.0)
    parser.add_argument("--unfixed_chunk_num", type=int, default=2)
    parser.add_argument("--unfixed_token_num", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.test_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_samples > 0 and len(rows) > args.max_samples:
        negatives = [r for r in rows if r.get("sample_type") == "negative"]
        speech = [r for r in rows if r.get("sample_type") != "negative"]
        keep_speech = max(0, args.max_samples - len(negatives))
        rows = negatives[: args.max_samples] + random.Random(args.seed).sample(speech, min(keep_speech, len(speech)))
        random.Random(args.seed).shuffle(rows)

    report = {
        "test_file": str(Path(args.test_file).resolve()),
        "streaming_config": {
            "input_step_ms": args.input_step_ms,
            "chunk_size_sec": args.chunk_size_sec,
            "unfixed_chunk_num": args.unfixed_chunk_num,
            "unfixed_token_num": args.unfixed_token_num,
        },
        "results": [evaluate_model(m, rows, args) for m in args.model],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps([r["summary"] for r in report["results"]], ensure_ascii=False, indent=2))
    print(f"Saved streaming report to {output}")


if __name__ == "__main__":
    main()
