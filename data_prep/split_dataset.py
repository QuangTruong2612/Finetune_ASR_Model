#!/usr/bin/env python3
# coding: utf-8
"""Group-aware stratified dataset splitter for Qwen3-ASR (0.6B & 1.7B).

Reads one or more JSONL/CSV manifests, normalizes targets to the Qwen3-ASR
contract (`language <Vietnamese|English|None><asr_text>...`), verifies audio
files exist, splits strictly by group_id/speaker_id (zero speaker leakage),
and writes train.jsonl, validation.jsonl, test.jsonl + data_audit.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_transcript(text: str) -> str:
    return " ".join((text or "").strip().split())


def format_target(raw_text: str, language: str, sample_type: str) -> Tuple[str, str]:
    text = clean_transcript(raw_text)
    if sample_type == "negative" or language == "None":
        return "None", "language None<asr_text>"
    m = TARGET_RE.fullmatch(text)
    if m:
        return m.group(1), text
    lang = language if language in ("English", "Vietnamese") else "Vietnamese"
    return lang, f"language {lang}<asr_text>{text}"


def resolve_audio(audio_path: str, project_root: Path) -> Path:
    p = Path(audio_path)
    if p.is_file():
        return p
    cand = project_root / audio_path
    if cand.is_file():
        return cand
    return p


def load_rows(input_paths: List[str], project_root: Path, verify_audio: bool) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    missing_audio = 0

    for src in input_paths:
        path = Path(src)
        if not path.is_file():
            raise FileNotFoundError(f"Input manifest not found: {src}")

        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                raw_items = list(csv.DictReader(f))
        else:
            with path.open("r", encoding="utf-8") as f:
                raw_items = [json.loads(line) for line in f if line.strip()]

        for item in raw_items:
            audio = (item.get("audio") or item.get("audio_path") or "").strip().replace("\\", "/")
            if not audio:
                continue
            if verify_audio and not resolve_audio(audio, project_root).is_file():
                missing_audio += 1
                continue

            sample_type = (item.get("sample_type") or "speech").strip()
            raw_lang = (item.get("language") or "Vietnamese").strip()
            raw_text = item.get("text") or item.get("transcript") or ""
            lang, formatted_text = format_target(raw_text, raw_lang, sample_type)
            if sample_type != "negative" and formatted_text.endswith("<asr_text>"):
                continue

            dataset = (item.get("dataset") or path.stem).strip()
            region = (item.get("region") or ("None" if lang == "None" else "unknown")).strip()
            group_id = (
                item.get("group_id")
                or item.get("speaker_id")
                or item.get("video_id")
                or item.get("sample_id")
                or f"{dataset}:{audio}"
            )
            duration = float(item.get("duration") or item.get("duration_sec") or 0.0)

            rows.append(
                {
                    "audio": audio,
                    "text": formatted_text,
                    "dataset": dataset,
                    "language": lang,
                    "sample_type": "negative" if lang == "None" else sample_type,
                    "group_id": str(group_id).strip(),
                    "negative_type": (item.get("negative_type") or "").strip(),
                    "duration": round(duration, 4),
                    "audio_sha256": (item.get("audio_sha256") or "").strip(),
                    "region": region,
                    "source_split": (item.get("source_split") or "").strip(),
                }
            )

    if missing_audio:
        print(f"[Warn] Skipped {missing_audio} rows whose audio files were not found.")
    return rows


def group_stratified_split(
    rows: List[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)

    # Group rows by group_id to guarantee zero speaker/video leakage across splits
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)

    # Bucket groups by their dominant (sample_type, language, region) stratum
    strata: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for gid, g_rows in groups.items():
        top_stratum = Counter((r["sample_type"], r["language"], r["region"]) for r in g_rows).most_common(1)[0][0]
        strata[top_stratum].append(gid)

    train_rows, val_rows, test_rows = [], [], []
    for stratum_key in sorted(strata.keys()):
        gids = list(strata[stratum_key])
        rng.shuffle(gids)
        total_items = sum(len(groups[g]) for g in gids)
        target_val = round(total_items * val_ratio)
        target_test = round(total_items * test_ratio)

        cur_val = 0
        cur_test = 0
        for gid in gids:
            g_rows = groups[gid]
            if cur_test < target_test and len(gids) >= 3:
                for r in g_rows:
                    r["split"] = "test"
                test_rows.extend(g_rows)
                cur_test += len(g_rows)
            elif cur_val < target_val and len(gids) >= 2:
                for r in g_rows:
                    r["split"] = "validation"
                val_rows.extend(g_rows)
                cur_val += len(g_rows)
            else:
                for r in g_rows:
                    r["split"] = "train"
                train_rows.extend(g_rows)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return train_rows, val_rows, test_rows


def summarize_split(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "rows": len(rows),
        "hours": round(sum(float(r.get("duration", 0.0)) for r in rows) / 3600.0, 4),
        "unique_groups": len({r["group_id"] for r in rows}),
        "datasets": dict(sorted(Counter(r["dataset"] for r in rows).items())),
        "languages": dict(sorted(Counter(r["language"] for r in rows).items())),
        "regions": dict(sorted(Counter(r["region"] for r in rows).items())),
        "sample_types": dict(sorted(Counter(r["sample_type"] for r in rows).items())),
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="One or more input JSONL or CSV manifest files")
    parser.add_argument("--output_dir", default="data/splits", help="Output directory for train/validation/test JSONL")
    parser.add_argument("--project_root", default=".", help="Root directory for resolving relative audio paths")
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.10)
    parser.add_argument("--skip_audio_check", action="store_true", help="Do not verify audio files exist on disk")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.val_ratio < 0 or args.test_ratio < 0 or (args.val_ratio + args.test_ratio) >= 0.8:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to < 0.8")

    project_root = Path(args.project_root).resolve()
    rows = load_rows(args.input, project_root, verify_audio=not args.skip_audio_check)
    if not rows:
        raise RuntimeError("No valid rows loaded from input manifests.")

    train_rows, val_rows, test_rows = group_stratified_split(rows, args.val_ratio, args.test_ratio, args.seed)

    # Leakage verification
    g_train = {r["group_id"] for r in train_rows}
    g_val = {r["group_id"] for r in val_rows}
    g_test = {r["group_id"] for r in test_rows}
    assert not (g_train & g_val) and not (g_train & g_test) and not (g_val & g_test), "Group leakage detected!"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "validation.jsonl"
    test_path = out_dir / "test.jsonl"

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    write_jsonl(test_path, test_rows)

    sha_map = {
        "train": sha256_file(train_path),
        "validation": sha256_file(val_path),
        "test": sha256_file(test_path),
    }
    fingerprint = hashlib.sha256("".join(sha_map.values()).encode("utf-8")).hexdigest()

    audit = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "splits": {
            "train": summarize_split(train_rows),
            "validation": summarize_split(val_rows),
            "test": summarize_split(test_rows),
        },
        "sha256": sha_map,
        "dataset_fingerprint_sha256": fingerprint,
    }
    audit_path = out_dir / "data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"\nSaved splits & audit to {out_dir}")


if __name__ == "__main__":
    main()
