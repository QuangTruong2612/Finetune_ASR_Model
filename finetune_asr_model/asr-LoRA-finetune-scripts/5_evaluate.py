#!/usr/bin/env python3
"""Compare base and tuned Qwen3-ASR on the immutable prepared test JSONL."""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from jiwer import cer, wer
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().strip()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def parse_reference(target: str) -> tuple[str, str]:
    match = TARGET_RE.fullmatch(target.strip())
    if not match:
        raise ValueError(f"Invalid Qwen ASR target: {target[:100]!r}")
    return match.group(1), match.group(2).strip()


def bootstrap_mean_ci(values: list[float], seed: int, repetitions: int) -> list[float] | None:
    if not values or repetitions <= 0:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(repetitions):
        means.append(statistics.fmean(rng.choice(values) for _ in values))
    means.sort()
    return [means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]]


def speech_metrics(rows: list[dict[str, Any]], language: str, seed: int, bootstrap: int) -> dict[str, Any]:
    references = [row["reference_norm"] for row in rows]
    hypotheses = [row["prediction_norm"] for row in rows]
    corpus_wer = wer(references, hypotheses)
    corpus_cer = cer(references, hypotheses)
    per_utterance_wer = [wer(ref, hyp) for ref, hyp in zip(references, hypotheses)]
    per_utterance_cer = [cer(ref, hyp) for ref, hyp in zip(references, hypotheses)]
    return {
        "samples": len(rows),
        "wer": corpus_wer,
        "cer": corpus_cer,
        "mean_utterance_wer": statistics.fmean(per_utterance_wer),
        "mean_utterance_cer": statistics.fmean(per_utterance_cer),
        "mean_utterance_wer_95pct_bootstrap_ci": bootstrap_mean_ci(
            per_utterance_wer, seed, bootstrap
        ),
        "mean_utterance_cer_95pct_bootstrap_ci": bootstrap_mean_ci(
            per_utterance_cer, seed, bootstrap
        ),
        "language_detection_accuracy": sum(
            row["predicted_language"] == language for row in rows
        ) / len(rows) if rows else None,
    }


def negative_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    false_positives = [row for row in rows if row["prediction_norm"]]
    language_false_positives = [row for row in rows if row["predicted_language"]]
    return {
        "samples": len(rows),
        "hallucination_rate": len(false_positives) / len(rows) if rows else None,
        "language_false_positive_rate": len(language_false_positives) / len(rows) if rows else None,
        "mean_hallucinated_characters": statistics.fmean(
            len(row["prediction_norm"]) for row in rows
        ) if rows else None,
    }


def summarize(rows: list[dict[str, Any]], seed: int, bootstrap: int) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    speech = [row for row in rows if row["reference_language"] != "None"]
    negatives = [row for row in rows if row["reference_language"] == "None"]
    for language in ("English", "Vietnamese"):
        subset = [row for row in speech if row["reference_language"] == language]
        if subset:
            summary[language] = speech_metrics(subset, language, seed, bootstrap)
    if negatives:
        summary["negative"] = negative_metrics(negatives)
        summary["negative_by_type"] = {
            negative_type: negative_metrics([
                row for row in negatives if row["negative_type"] == negative_type
            ])
            for negative_type in sorted({row["negative_type"] for row in negatives})
        }

    by_dataset = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        dataset_metrics = {}
        for language in ("English", "Vietnamese"):
            language_rows = [row for row in subset if row["reference_language"] == language]
            if language_rows:
                dataset_metrics[language] = speech_metrics(language_rows, language, seed, bootstrap)
        negative_rows = [row for row in subset if row["reference_language"] == "None"]
        if negative_rows:
            dataset_metrics["negative"] = negative_metrics(negative_rows)
        by_dataset[dataset] = dataset_metrics
    summary["by_dataset"] = by_dataset

    by_region = {}
    regions = sorted({row.get("region") or "unknown" for row in rows})
    for region in regions:
        subset = [row for row in rows if (row.get("region") or "unknown") == region]
        region_metrics = {}
        for language in ("English", "Vietnamese"):
            language_rows = [row for row in subset if row["reference_language"] == language]
            if language_rows:
                region_metrics[language] = speech_metrics(language_rows, language, seed, bootstrap)
        by_region[region] = region_metrics
    summary["by_region"] = by_region
    return summary


def evaluate_model(model_path: str, rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    print(f"Loading {model_path}")
    load_kwargs = {}
    if model_path == args.base_model and args.base_revision:
        load_kwargs["revision"] = args.base_revision
    asr = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=args.device,
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        **load_kwargs,
    )
    def resolve_path(p: str) -> str:
        if Path(p).is_file():
            return p
        if args.project_root and (Path(args.project_root) / p).is_file():
            return str((Path(args.project_root) / p).resolve())
        for candidate in [Path("..") / p, Path("../..") / p]:
            if candidate.is_file():
                return str(candidate.resolve())
        return p

    results = []
    for start in tqdm(range(0, len(rows), args.batch_size), desc=Path(model_path).name):
        batch = rows[start:start + args.batch_size]
        outputs = asr.transcribe(
            audio=[resolve_path(row["audio"]) for row in batch],
            language=None,
        )
        for row, output in zip(batch, outputs):
            reference_language, reference = parse_reference(row["text"])
            results.append({
                "audio": row["audio"],
                "dataset": row.get("dataset", "unknown"),
                "region": row.get("region", "unknown"),
                "speaker_id": row.get("speaker_id", ""),
                "sample_type": row.get("sample_type", "unknown"),
                "negative_type": row.get("negative_type", "other"),
                "reference_language": reference_language,
                "predicted_language": output.language or "",
                "reference": reference,
                "prediction": output.text or "",
                "reference_norm": normalize_text(reference),
                "prediction_norm": normalize_text(output.text or ""),
            })
    summary = summarize(results, args.seed, args.bootstrap_repetitions)
    del asr
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": model_path, "summary": summary, "details": results}


def metric_deltas(base: dict[str, Any], tuned: dict[str, Any]) -> dict[str, float]:
    deltas = {}
    for language in ("English", "Vietnamese"):
        if language in base and language in tuned:
            for metric in ("wer", "cer"):
                if metric in base[language] and metric in tuned[language]:
                    deltas[f"{language}_{metric}_tuned_minus_base"] = (
                        tuned[language][metric] - base[language][metric]
                    )
    if "negative" in base and "negative" in tuned:
        deltas["negative_hallucination_rate_tuned_minus_base"] = (
            tuned["negative"]["hallucination_rate"] - base["negative"]["hallucination_rate"]
        )
    return deltas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_file", default="/workspace/lora_qwen3asr/data/test.jsonl")
    parser.add_argument("--project_root", default=".", help="Root directory to resolve relative audio paths")
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--base_revision", default="", help="Exact revision used for training")
    parser.add_argument("--base_only", action="store_true", help="Evaluate only the unchanged base model")
    parser.add_argument("--tuned_model", default="/workspace/lora_qwen3asr/merged_model")
    parser.add_argument("--output", default="/workspace/lora_qwen3asr/eval_results/offline_comparison.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--bootstrap_repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.bootstrap_repetitions < 0:
        raise ValueError("--bootstrap_repetitions cannot be negative")
    test_path = Path(args.test_file)
    rows = [json.loads(line) for line in test_path.open(encoding="utf-8") if line.strip()]
    if 0 < args.max_samples < len(rows):
        # Negative rows are rare and are a primary acceptance slice, so retain
        # all of them when the requested sample size permits it.
        negatives = [row for row in rows if row.get("sample_type") == "negative"]
        speech = [row for row in rows if row.get("sample_type") != "negative"]
        rng = random.Random(args.seed)
        kept_negatives = rng.sample(negatives, min(len(negatives), args.max_samples))
        speech_slots = args.max_samples - len(kept_negatives)
        rows = kept_negatives + rng.sample(speech, min(speech_slots, len(speech)))
        rng.shuffle(rows)
    if not rows:
        raise ValueError("Test set is empty")

    base = evaluate_model(args.base_model, rows, args)
    tuned = None if args.base_only else evaluate_model(args.tuned_model, rows, args)
    report = {
        "test_file": str(test_path.resolve()),
        "samples": len(rows),
        "decoding": {"language": None, "max_new_tokens": args.max_new_tokens},
        "base_revision": args.base_revision or None,
        "base": base,
        "tuned": tuned,
        "deltas": metric_deltas(base["summary"], tuned["summary"]) if tuned else None,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "base": base["summary"],
        "tuned": tuned["summary"] if tuned else None,
        "deltas": report["deltas"],
    }, ensure_ascii=False, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
