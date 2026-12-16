#!/usr/bin/env python3
# coding: utf-8
"""Custom dataset split and preparation according to user specifications:

1. Old data (data-for-Qwen3-ASR-v3.1): Take 10%, then split 8:1:1 (train:val:test).
2. NewsASR: train -> train; test -> split 50/50 for val and test.
3. VietMed: train pool -> split 8:1:1 (train:val:test).
4. ViMD: retain existing 3 splits (train, validation, test).
5. Synthetic negatives: split 8:1:1 (80 train, 10 val, 10 test).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


LANG_PREFIX = "language Vietnamese<asr_text>"
TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--train_csv", default="data/train_only.csv")
    parser.add_argument("--eval_csv", default="data/eval_only.csv")
    parser.add_argument("--v31_dir", default="data-for-Qwen3-ASR-v3.1")
    parser.add_argument("--syn_neg_file", default="data/synthetic_negatives.jsonl")
    parser.add_argument("--output_dir", default="continued_finetune_v37/data")
    parser.add_argument("--audio_prefix", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_audio_path(audio_path: str, prefix: str = "") -> str:
    value = audio_path.replace("\\", "/").lstrip("/")
    if not value.startswith("data/") and not value.startswith("data-for-Qwen3-ASR-v3.1/"):
        value = f"data/{value}"
    if prefix:
        normalized_prefix = prefix.replace("\\", "/").rstrip("/") + "/"
        return normalized_prefix + value
    return str(PurePosixPath(value))


def clean_transcript(text: str) -> str:
    cleaned = text.strip()
    if cleaned.endswith("</asr_text>"):
        cleaned = cleaned[:-len("</asr_text>")].strip()
    return cleaned


def convert_csv_row(row: dict[str, str], assigned_split: str, audio_prefix: str = "") -> dict:
    raw_transcript = (row.get("text") or "").strip()
    if not raw_transcript:
        raise ValueError(f"Empty transcript for {row.get('sample_id')}")
    cleaned = clean_transcript(raw_transcript)
    target = cleaned if cleaned.startswith("language ") else LANG_PREFIX + cleaned
    duration = float(row.get("duration_sec") or row.get("source_duration_sec") or 0.0)

    return {
        "audio": normalize_audio_path(row["audio_path"], audio_prefix),
        "text": target,
        "dataset": row.get("dataset") or "unknown",
        "language": "Vietnamese",
        "sample_type": "speech",
        "group_id": ":".join(
            filter(None, [row.get("dataset"), row.get("speaker_id") or row.get("video_id") or row.get("source_sha"), row.get("sample_id")])
        ),
        "negative_type": "",
        "duration": duration,
        "audio_sha256": row.get("file_sha256") or "",
        "source_split": row.get("source_split") or "",
        "split": assigned_split,
        "region": row.get("region") or "",
        "speaker_id": row.get("speaker_id") or "",
        "province_name": row.get("province_name") or "",
        "sample_id": row.get("sample_id") or "",
    }


def split_8_1_1(items: list, rng: random.Random) -> tuple[list, list, list]:
    """Split items into exactly 8:1:1 proportions (80% train, 10% val, 10% test)."""
    shuffled = list(items)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n == 0:
        return [], [], []
    if n == 1:
        return shuffled, [], []
    if n == 2:
        return [shuffled[0]], [shuffled[1]], []

    n_val = round(n * 0.10)
    n_test = round(n * 0.10)
    # Ensure at least 1 in val and test if n >= 10
    if n >= 10 and n_val == 0:
        n_val = 1
    if n >= 10 and n_test == 0:
        n_test = 1
    n_train = n - n_val - n_test

    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]
    return train, val, test


def split_50_50(items: list, rng: random.Random) -> tuple[list, list]:
    """Split items into 1:1 proportions for val and test."""
    shuffled = list(items)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_val = n // 2
    return shuffled[:n_val], shuffled[n_val:]


def get_audio_duration_and_sha(wav_path: Path) -> tuple[float, str]:
    digest = hashlib.sha256()
    with wav_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    duration = 0.0
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration = round(frames / float(rate), 3) if rate > 0 else 0.0
    except Exception:
        pass
    return duration, digest.hexdigest()


def process_v31_dataset(
    jsonl_path: Path,
    dataset_name: str,
    project_root: Path,
    audio_prefix: str,
    rng: random.Random,
) -> tuple[list[dict], list[dict], list[dict]]:
    raw_dir = jsonl_path.parent / "raw_audio"
    if not raw_dir.is_dir():
        print(f"Warning: raw_audio not found under {jsonl_path.parent}")
        return [], [], []

    valid_rows = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            audio_name = entry.get("audio", "").strip()
            wav_file = raw_dir / audio_name
            if not wav_file.is_file():
                continue

            cleaned_text = clean_transcript(entry.get("text", ""))
            if not cleaned_text:
                continue

            match = TARGET_RE.match(cleaned_text)
            lang = match.group(1) if match else "Vietnamese"
            valid_rows.append((entry, wav_file, cleaned_text, lang))

    # Take 10% of total rows in this dataset
    n_total = len(valid_rows)
    sample_10pct = round(n_total * 0.10)
    rng.shuffle(valid_rows)
    selected_10pct = valid_rows[:sample_10pct]

    # Split that 10% into 8:1:1
    train_sel, val_sel, test_sel = split_8_1_1(selected_10pct, rng)

    def to_row(item, split_name):
        orig, wav_file, text, lang = item
        duration, sha = get_audio_duration_and_sha(wav_file)
        try:
            rel_path = wav_file.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            rel_path = wav_file.as_posix()
        final_audio = normalize_audio_path(rel_path, audio_prefix)
        return {
            "audio": final_audio,
            "text": text,
            "dataset": dataset_name,
            "language": lang,
            "sample_type": "speech",
            "group_id": f"{dataset_name}:{sha[:16]}",
            "negative_type": "",
            "duration": duration,
            "audio_sha256": sha,
            "source_split": "v3.1_10pct",
            "split": split_name,
            "region": "standard" if lang == "Vietnamese" else "general_en",
        }

    train_rows = [to_row(x, "train") for x in train_sel]
    val_rows = [to_row(x, "validation") for x in val_sel]
    test_rows = [to_row(x, "test") for x in test_sel]

    print(f"Dataset {dataset_name} (Total: {n_total}) -> 10%: {len(selected_10pct)} | Train(8): {len(train_rows)} | Val(1): {len(val_rows)} | Test(1): {len(test_rows)}")
    return train_rows, val_rows, test_rows


def write_jsonl(path: Path, rows: list[dict]) -> str:
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def summarize(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "hours": round(sum(float(row.get("duration") or 0.0) for row in rows) / 3600, 4),
        "datasets": dict(sorted(Counter(row.get("dataset") or "unknown" for row in rows).items())),
        "languages": dict(sorted(Counter(row.get("language") or "unknown" for row in rows).items())),
        "regions": dict(sorted(Counter(row.get("region") or "unknown" for row in rows).items())),
        "sample_types": dict(sorted(Counter(row.get("sample_type") or "unknown" for row in rows).items())),
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    root = Path(args.project_root).resolve()
    out_dir = (root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = (root / args.train_csv).resolve()
    eval_csv = (root / args.eval_csv).resolve()

    train_csv_rows = read_csv(train_csv)
    eval_csv_rows = read_csv(eval_csv)

    final_train: list[dict] = []
    final_val: list[dict] = []
    final_test: list[dict] = []

    # -------------------------------------------------------------------------
    # 1. ViMD: Retain all 3 splits as-is
    # -------------------------------------------------------------------------
    vimd_train = [r for r in train_csv_rows if r.get("dataset") == "ViMD"]
    vimd_val = [r for r in eval_csv_rows if r.get("dataset") == "ViMD" and r.get("split") == "validation"]
    vimd_test = [r for r in eval_csv_rows if r.get("dataset") == "ViMD" and r.get("split") == "test"]

    final_train.extend([convert_csv_row(r, "train", args.audio_prefix) for r in vimd_train])
    final_val.extend([convert_csv_row(r, "validation", args.audio_prefix) for r in vimd_val])
    final_test.extend([convert_csv_row(r, "test", args.audio_prefix) for r in vimd_test])
    print(f"ViMD: {len(vimd_train)} train, {len(vimd_val)} val, {len(vimd_test)} test (kept as-is).")

    # -------------------------------------------------------------------------
    # 2. NewsASR: train -> train; test (from eval_only) -> split 50/50 for val and test
    # -------------------------------------------------------------------------
    news_train = [r for r in train_csv_rows if r.get("dataset") == "NewsASR"]
    final_train.extend([convert_csv_row(r, "train", args.audio_prefix) for r in news_train])

    news_test_pool = [r for r in eval_csv_rows if r.get("dataset") == "NewsASR"]
    # Stratify by region
    news_by_reg = defaultdict(list)
    for r in news_test_pool:
        news_by_reg[r.get("region") or "unknown"].append(r)

    news_val_rows = []
    news_test_rows = []
    for reg, rows in sorted(news_by_reg.items()):
        val_sub, test_sub = split_50_50(rows, rng)
        news_val_rows.extend(val_sub)
        news_test_rows.extend(test_sub)

    final_val.extend([convert_csv_row(r, "validation", args.audio_prefix) for r in news_val_rows])
    final_test.extend([convert_csv_row(r, "test", args.audio_prefix) for r in news_test_rows])
    print(f"NewsASR: {len(news_train)} train | test pool ({len(news_test_pool)}) -> {len(news_val_rows)} val, {len(news_test_rows)} test.")

    # -------------------------------------------------------------------------
    # 3. VietMed: train pool -> split 8:1:1 (train:val:test), stratified by region
    # -------------------------------------------------------------------------
    vietmed_pool = [r for r in train_csv_rows if r.get("dataset") == "VietMed"]
    vm_by_reg = defaultdict(list)
    for r in vietmed_pool:
        vm_by_reg[r.get("region") or "unknown"].append(r)

    vm_train = []
    vm_val = []
    vm_test = []
    for reg, rows in sorted(vm_by_reg.items()):
        t_sub, v_sub, te_sub = split_8_1_1(rows, rng)
        vm_train.extend(t_sub)
        vm_val.extend(v_sub)
        vm_test.extend(te_sub)

    final_train.extend([convert_csv_row(r, "train", args.audio_prefix) for r in vm_train])
    final_val.extend([convert_csv_row(r, "validation", args.audio_prefix) for r in vm_val])
    final_test.extend([convert_csv_row(r, "test", args.audio_prefix) for r in vm_test])
    print(f"VietMed (Total {len(vietmed_pool)}): split 8:1:1 -> {len(vm_train)} train, {len(vm_val)} val, {len(vm_test)} test.")

    # -------------------------------------------------------------------------
    # 4. Old data (data-for-Qwen3-ASR-v3.1): take 10%, split 8:1:1
    # -------------------------------------------------------------------------
    v31_dir = (root / args.v31_dir).resolve()
    if v31_dir.is_dir():
        v31_files = [
            ("English_Everyday_Conversation.jsonl", "English_Everyday_Conversation"),
            ("Short_En_Elevenlabs.jsonl", "Short_En_Elevenlabs"),
            ("Short_Mix_Elevenlabs.jsonl", "Short_Mix_Elevenlabs"),
            ("Short_Vi_Elevenlabs.jsonl", "Short_Vi_Elevenlabs"),
            ("vlsp2020_vinai.jsonl", "vlsp2020_vinai"),
        ]
        for fname, dname in v31_files:
            matches = list(v31_dir.rglob(fname))
            if not matches:
                continue
            tr, va, te = process_v31_dataset(matches[0], dname, root, args.audio_prefix, rng)
            final_train.extend(tr)
            final_val.extend(va)
            final_test.extend(te)

    # -------------------------------------------------------------------------
    # 5. Synthetic negatives: split 8:1:1
    # -------------------------------------------------------------------------
    syn_file = (root / args.syn_neg_file).resolve()
    if syn_file.is_file():
        syn_rows = [json.loads(line) for line in syn_file.open(encoding="utf-8") if line.strip()]
        s_tr, s_va, s_te = split_8_1_1(syn_rows, rng)
        for r in s_tr:
            r["split"] = "train"
        for r in s_va:
            r["split"] = "validation"
        for r in s_te:
            r["split"] = "test"
        final_train.extend(s_tr)
        final_val.extend(s_va)
        final_test.extend(s_te)
        print(f"Synthetic Negatives (Total {len(syn_rows)}): split 8:1:1 -> {len(s_tr)} train, {len(s_va)} val, {len(s_te)} test.")

    # Shuffle each split
    rng.shuffle(final_train)
    rng.shuffle(final_val)
    rng.shuffle(final_test)

    # Verify audio existence
    all_rows = final_train + final_val + final_test
    missing = []
    for r in all_rows:
        audio_p = root / r["audio"]
        if not audio_p.is_file():
            missing.append(r["audio"])
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} audio files! Examples: {missing[:5]}")

    # Write files
    outputs = {
        "train": (out_dir / "train.jsonl", final_train),
        "validation": (out_dir / "validation.jsonl", final_val),
        "test": (out_dir / "test.jsonl", final_test),
    }
    hashes = {name: write_jsonl(path, rows) for name, (path, rows) in outputs.items()}
    fingerprint = hashlib.sha256("".join(hashes[name] for name in sorted(hashes)).encode()).hexdigest()

    audit = {
        "seed": args.seed,
        "splits": {name: summarize(rows) for name, (_, rows) in outputs.items()},
        "sha256": hashes,
        "dataset_fingerprint_sha256": fingerprint,
    }
    audit_file = out_dir / "data_audit.json"
    audit_file.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=======================================================")
    print("  NEW CUSTOM SPLIT SUMMARY")
    print("=======================================================")
    for name, (_, rows) in outputs.items():
        summary = summarize(rows)
        print(f"\n--- {name.upper()} ({summary['rows']} rows, {summary['hours']} hours) ---")
        print("  Datasets:", summary["datasets"])
        print("  Languages:", summary["languages"])
        print("  Regions:", summary["regions"])
        print("  Sample Types:", summary["sample_types"])
    print(f"\nFingerprint: {fingerprint}")
    print(f"Audit saved to: {audit_file}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
