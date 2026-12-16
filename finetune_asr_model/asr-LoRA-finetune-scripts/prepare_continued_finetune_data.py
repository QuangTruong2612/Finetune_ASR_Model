#!/usr/bin/env python3
# coding: utf-8
"""Build portable JSONL files for continued Qwen3-ASR LoRA training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path, PurePosixPath


LANG_PREFIX = "language Vietnamese<asr_text>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--train_csv", default="data/train_only.csv")
    parser.add_argument("--eval_csv", default="data/eval_only.csv")
    parser.add_argument("--output_dir", default="continued_finetune_v37/data")
    parser.add_argument("--replay_jsonl", default="")
    parser.add_argument("--replay_ratio", type=float, default=0.10)
    parser.add_argument(
        "--portable_workspace_prefix",
        default="/workspace/",
        help="Strip this prefix from replay audio paths so JSONL stays project-relative.",
    )
    parser.add_argument(
        "--audio_prefix",
        default="",
        help="Optional prefix to prepend to audio paths (e.g., '/workspace/' or '').",
    )
    parser.add_argument(
        "--extra_train_jsonl",
        action="append",
        default=[],
        help="Optional extra JSONL files (e.g. synthetic negatives or English replay) to merge into train.jsonl.",
    )
    parser.add_argument(
        "--extra_val_jsonl",
        action="append",
        default=[],
        help="Optional extra JSONL files (e.g. English/benchmark validation replay) to merge into validation.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_audio_check", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_audio_path(audio_path: str, prefix: str = "") -> str:
    value = audio_path.replace("\\", "/").lstrip("/")
    if not value.startswith("data/"):
        value = f"data/{value}"
    if prefix:
        normalized_prefix = prefix.replace("\\", "/").rstrip("/") + "/"
        return normalized_prefix + value
    return str(PurePosixPath(value))


def convert_row(row: dict[str, str], audio_prefix: str = "") -> dict:
    transcript = (row.get("text") or "").strip()
    if not transcript:
        raise ValueError(f"Empty transcript for {row.get('sample_id')}")
    target = transcript if transcript.startswith("language ") else LANG_PREFIX + transcript
    duration = float(row.get("duration_sec") or row.get("source_duration_sec") or 0.0)
    return {
        "audio": normalize_audio_path(row["audio_path"], audio_prefix),
        "text": target,
        "dataset": row.get("dataset") or "unknown",
        "language": "Vietnamese",
        "sample_type": "speech",
        "group_id": ":".join(
            filter(None, [row.get("dataset"), row.get("source_sha"), row.get("sample_id")])
        ),
        "negative_type": "",
        "duration": duration,
        "audio_sha256": row.get("file_sha256") or "",
        "source_split": row.get("source_split") or "",
        "split": row.get("split") or "",
        "region": row.get("region") or "",
        "speaker_id": row.get("speaker_id") or "",
        "province_name": row.get("province_name") or "",
        "sample_id": row.get("sample_id") or "",
    }


def portable_replay_row(row: dict, prefix: str) -> dict:
    result = dict(row)
    audio = str(result.get("audio") or "").replace("\\", "/")
    normalized_prefix = prefix.replace("\\", "/")
    if normalized_prefix and audio.startswith(normalized_prefix):
        audio = audio[len(normalized_prefix):]
    result["audio"] = audio.lstrip("/")
    return result


def select_replay(
    replay_path: Path,
    count: int,
    seed: int,
    excluded_hashes: set[str],
    portable_prefix: str,
) -> list[dict]:
    candidates = []
    with replay_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            audio_hash = row.get("audio_sha256") or ""
            if audio_hash and audio_hash in excluded_hashes:
                continue
            candidates.append(portable_replay_row(row, portable_prefix))
    if count > len(candidates):
        raise ValueError(f"Requested {count} replay rows, only {len(candidates)} available")
    rng = random.Random(seed)
    selected = rng.sample(candidates, count)
    # Ensure every available negative type survives the small replay sample.
    required = {}
    for row in candidates:
        if row.get("sample_type") == "negative":
            required.setdefault(row.get("negative_type") or "other", row)
    present = {
        row.get("negative_type") or "other"
        for row in selected
        if row.get("sample_type") == "negative"
    }
    replacement = len(selected) - 1
    for negative_type, row in sorted(required.items()):
        if negative_type in present:
            continue
        while replacement >= 0 and selected[replacement].get("sample_type") == "negative":
            replacement -= 1
        if replacement < 0:
            break
        selected[replacement] = row
        replacement -= 1
    return selected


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
        "sample_types": dict(sorted(Counter(row.get("sample_type") or "unknown" for row in rows).items())),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.replay_ratio <= 1.0:
        raise ValueError("--replay_ratio must be between 0 and 1")
    root = Path(args.project_root).resolve()
    train_csv = (root / args.train_csv).resolve()
    eval_csv = (root / args.eval_csv).resolve()
    output = (root / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    train_rows = [convert_row(row, args.audio_prefix) for row in read_csv(train_csv)]
    heldout_rows = [convert_row(row, args.audio_prefix) for row in read_csv(eval_csv)]
    validation_rows = [row for row in heldout_rows if row["split"] == "validation"]
    test_rows = [row for row in heldout_rows if row["split"] == "test"]
    other_eval = [row for row in heldout_rows if row["split"] not in {"validation", "test"}]
    if other_eval:
        raise ValueError(f"Unexpected eval split values: {Counter(row['split'] for row in other_eval)}")

    if not args.skip_audio_check:
        missing = []
        for row in train_rows + heldout_rows:
            audio_path = row["audio"]
            if (root / audio_path).is_file():
                continue
            if args.audio_prefix and audio_path.startswith(args.audio_prefix):
                stripped = audio_path[len(args.audio_prefix):].lstrip("/")
                if (root / stripped).is_file():
                    continue
            missing.append(audio_path)
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} audio files; examples: {missing[:5]}")

    extra_rows = []
    for extra_arg in args.extra_train_jsonl:
        extra_file = (root / extra_arg).resolve()
        if not extra_file.is_file():
            raise FileNotFoundError(f"Extra train JSONL not found: {extra_file}")
        with extra_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    extra_rows.append(json.loads(line))
        print(f"Loaded {len(extra_rows)} rows from {extra_file}")
    if extra_rows:
        train_rows.extend(extra_rows)
        random.Random(args.seed).shuffle(train_rows)

    extra_val_rows = []
    for extra_val_arg in args.extra_val_jsonl:
        extra_val_file = (root / extra_val_arg).resolve()
        if not extra_val_file.is_file():
            raise FileNotFoundError(f"Extra val JSONL not found: {extra_val_file}")
        with extra_val_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    extra_val_rows.append(json.loads(line))
        print(f"Loaded {len(extra_val_rows)} rows from {extra_val_file}")
    if extra_val_rows:
        validation_rows.extend(extra_val_rows)
        random.Random(args.seed).shuffle(validation_rows)

    replay_rows = []
    if args.replay_jsonl and args.replay_ratio > 0:
        replay_path = (root / args.replay_jsonl).resolve()
        replay_count = round(len(train_rows) * args.replay_ratio)
        excluded_hashes = {row["audio_sha256"] for row in train_rows if row["audio_sha256"]}
        replay_rows = select_replay(
            replay_path,
            replay_count,
            args.seed,
            excluded_hashes,
            args.portable_workspace_prefix,
        )
        train_rows.extend(replay_rows)
        random.Random(args.seed).shuffle(train_rows)

    outputs = {
        "train": (output / "train.jsonl", train_rows),
        "validation": (output / "validation.jsonl", validation_rows),
        "test": (output / "test.jsonl", test_rows),
    }
    hashes = {name: write_jsonl(path, rows) for name, (path, rows) in outputs.items()}
    fingerprint = hashlib.sha256("".join(hashes[name] for name in sorted(hashes)).encode()).hexdigest()
    audit = {
        "seed": args.seed,
        "source_train_csv": str(train_csv),
        "source_eval_csv": str(eval_csv),
        "replay_jsonl": args.replay_jsonl or None,
        "replay_ratio": args.replay_ratio if args.replay_jsonl else 0.0,
        "replay_rows": len(replay_rows),
        "splits": {name: summarize(rows) for name, (_, rows) in outputs.items()},
        "sha256": hashes,
        "dataset_fingerprint_sha256": fingerprint,
    }
    (output / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
