#!/usr/bin/env python3
# coding: utf-8
"""Validate, deduplicate, fingerprint, and split Qwen3-ASR JSONL data.

The output keeps Qwen's required target format:
    language English<asr_text>Transcript
    language Vietnamese<asr_text>Transcript
    language None<asr_text>                 # non-speech only

Splits are group-aware whenever source metadata or a speaker-like filename is
available. A manifest may pin a row with ``split: train|validation|test``;
otherwise the configured ratios are used. Exact audio duplicates can never
cross splits.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


TARGET_RE = re.compile(
    r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL
)
GROUP_FIELDS = (
    "speaker_id", "speaker", "video_id", "source_id", "session_id",
    "recording_id", "conversation_id",
)
VALID_SPLITS = {"train", "validation", "test"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_audio(audio_value: str, dataset_dir: Path) -> Path | None:
    audio = Path(audio_value)
    candidates = []
    if audio.is_absolute():
        candidates.append(audio)
    else:
        candidates.extend((dataset_dir / audio, dataset_dir / "raw_audio" / audio))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def read_wav_metadata(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
    if sample_rate <= 0 or frames <= 0:
        raise ValueError("zero sample rate or zero frames")
    return {
        "duration": frames / sample_rate,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width": sample_width,
    }


def parse_target(text: Any) -> tuple[str, str, str]:
    if not isinstance(text, str):
        raise ValueError("text is missing or is not a string")
    match = TARGET_RE.fullmatch(text.strip())
    if not match:
        raise ValueError("text does not match Qwen ASR output format")
    language, transcript = match.groups()
    transcript = transcript.strip()
    if language == "None" and transcript:
        raise ValueError("language None must have an empty transcript")
    if language != "None" and not transcript:
        raise ValueError("speech sample has an empty transcript")
    sample_type = "negative" if language == "None" else "speech"
    canonical = f"language {language}<asr_text>{transcript}"
    return language, sample_type, canonical


def infer_negative_type(obj: dict[str, Any], audio_name: str, sample_type: str) -> str:
    if sample_type != "negative":
        return ""
    explicit = obj.get("negative_type")
    if explicit is not None and str(explicit).strip():
        return re.sub(r"[^a-z0-9]+", "_", str(explicit).casefold()).strip("_")
    stem = Path(audio_name).stem.casefold()
    for negative_type, pattern in (
        ("silence", r"silence|silent|digital_zero"),
        ("crowd", r"crowd|babble"),
        ("music", r"music"),
        ("room_tone", r"room[_ -]?tone|roomtone"),
        ("noise", r"noise|ambient"),
    ):
        if re.search(pattern, stem):
            return negative_type
    return "other"


def infer_group(dataset: str, obj: dict[str, Any], audio_name: str, digest: str) -> tuple[str, str]:
    for field in GROUP_FIELDS:
        value = obj.get(field)
        if value is not None and str(value).strip():
            return f"{dataset}:{field}:{value}", field

    # audio_MDD filenames commonly contain a speaker ID such as S0003.
    if dataset == "audio_MDD":
        speaker = re.search(r"(?:^|_)S(\d+)(?:_|$)", Path(audio_name).stem, re.I)
        if speaker:
            normalized_speaker = f"S{int(speaker.group(1)):04d}"
            return f"{dataset}:speaker:{normalized_speaker}", "filename_speaker"
        prefix = re.match(r"[A-Za-zÀ-ỹ]+", Path(audio_name).stem)
        if prefix:
            return f"{dataset}:speaker:{prefix.group(0).casefold()}", "filename_prefix"

    # No trustworthy source identity is available. The hash still guarantees
    # that exact duplicate audio cannot leak across splits.
    return f"{dataset}:row:{digest}", "row_fallback"


def stable_split(records: list[dict[str, Any]], val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Assign each source group once while approximating ratios per dataset."""
    result = {"train": [], "validation": [], "test": []}
    datasets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        datasets[row["dataset"]].append(row)
    for dataset_name, dataset_rows in sorted(datasets.items()):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in dataset_rows:
            groups[row["group_id"]].append(row)
        grouped = list(groups.values())
        salt = int(hashlib.sha256(dataset_name.encode()).hexdigest()[:8], 16)
        random.Random(seed ^ salt).shuffle(grouped)
        targets = {
            "test": round(len(dataset_rows) * test_ratio),
            "validation": round(len(dataset_rows) * val_ratio),
        }
        counts = Counter()
        for group_rows in grouped:
            if targets["test"] and counts["test"] < targets["test"]:
                split = "test"
            elif targets["validation"] and counts["validation"] < targets["validation"]:
                split = "validation"
            else:
                split = "train"
            result[split].extend(group_rows)
            counts[split] += len(group_rows)

    for index, split in enumerate(("train", "validation", "test")):
        random.Random(seed + index).shuffle(result[split])
    return result


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    exported_fields = (
        "audio", "text", "dataset", "language", "sample_type", "group_id",
        "negative_type", "duration", "audio_sha256",
    )
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(
                {field: row[field] for field in exported_fields},
                ensure_ascii=False,
            ) + "\n")


def distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "hours": round(sum(row["duration"] for row in rows) / 3600, 4),
        "languages": dict(Counter(row["language"] for row in rows)),
        "sample_types": dict(Counter(row["sample_type"] for row in rows)),
        "negative_types": dict(Counter(
            row["negative_type"] for row in rows if row["sample_type"] == "negative"
        )),
        "datasets": dict(Counter(row["dataset"] for row in rows)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_dir", default="/workspace/datasets/train_extracted")
    parser.add_argument("--output_dir", default="/workspace/lora_qwen3asr/data")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--test_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_duration", type=float, default=0.25)
    parser.add_argument("--max_duration", type=float, default=30.0)
    parser.add_argument(
        "--exclude_jsonl_regex",
        default=r"(?i)(don't use|draff|test_data|(?:^|/)englishcorpus/meta\.jsonl$)",
        help="JSONL path regex excluded from labeled training data",
    )
    parser.add_argument(
        "--exclude_audio_regex", default="",
        help="Optional audio path regex; e.g. '(?i)ambient_crowd' until manually reviewed",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1")
    root = Path(args.train_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    exclude_jsonl = re.compile(args.exclude_jsonl_regex) if args.exclude_jsonl_regex else None
    exclude_audio = re.compile(args.exclude_audio_regex) if args.exclude_audio_regex else None

    jsonl_files = [
        path for path in sorted(root.rglob("*.jsonl"))
        if not exclude_jsonl or not exclude_jsonl.search(str(path.relative_to(root)))
    ]
    if not jsonl_files:
        raise FileNotFoundError(f"No eligible JSONL files found under {root}")

    candidates: list[dict[str, Any]] = []
    issues = Counter()
    issue_examples: dict[str, list[str]] = defaultdict(list)
    per_dataset: dict[str, Counter] = defaultdict(Counter)
    audio_formats: dict[str, Counter] = defaultdict(Counter)
    group_methods = Counter()

    def reject(kind: str, detail: str, dataset: str) -> None:
        issues[kind] += 1
        per_dataset[dataset][f"rejected_{kind}"] += 1
        if len(issue_examples[kind]) < 5:
            issue_examples[kind].append(detail)

    print(f"Auditing {len(jsonl_files)} JSONL files under {root} ...")
    for jsonl_path in jsonl_files:
        dataset = jsonl_path.parent.name
        with jsonl_path.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                per_dataset[dataset]["rows_seen"] += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    reject("malformed_json", f"{jsonl_path}:{line_number}: {exc}", dataset)
                    continue
                audio_value = obj.get("audio")
                if not isinstance(audio_value, str) or not audio_value.strip():
                    reject("missing_audio_field", f"{jsonl_path}:{line_number}", dataset)
                    continue
                audio_path = resolve_audio(audio_value.strip(), jsonl_path.parent)
                if audio_path is None:
                    reject("missing_audio_file", f"{jsonl_path}:{line_number}: {audio_value}", dataset)
                    continue
                if exclude_audio and exclude_audio.search(str(audio_path)):
                    reject("excluded_audio_regex", str(audio_path), dataset)
                    continue
                try:
                    language, sample_type, target = parse_target(obj.get("text"))
                except ValueError as exc:
                    reject("invalid_target", f"{jsonl_path}:{line_number}: {exc}", dataset)
                    continue
                fixed_split = obj.get("split")
                if fixed_split is not None:
                    fixed_split = str(fixed_split).strip().casefold()
                    if fixed_split == "val":
                        fixed_split = "validation"
                    if fixed_split not in VALID_SPLITS:
                        reject(
                            "invalid_split",
                            f"{jsonl_path}:{line_number}: {obj.get('split')!r}",
                            dataset,
                        )
                        continue
                try:
                    wav_meta = read_wav_metadata(audio_path)
                except (wave.Error, EOFError, ValueError) as exc:
                    reject("invalid_wav", f"{audio_path}: {exc}", dataset)
                    continue
                if not args.min_duration <= wav_meta["duration"] <= args.max_duration:
                    reject(
                        "duration_out_of_range",
                        f"{audio_path}: {wav_meta['duration']:.3f}s",
                        dataset,
                    )
                    continue

                digest = sha256_file(audio_path)
                group_id, group_method = infer_group(dataset, obj, audio_value, digest)
                negative_type = infer_negative_type(obj, audio_value, sample_type)
                group_methods[group_method] += 1
                audio_formats[dataset][
                    f"{wav_meta['sample_rate']}Hz/{wav_meta['channels']}ch/{wav_meta['sample_width'] * 8}bit"
                ] += 1
                candidates.append({
                    "audio": str(audio_path),
                    "text": target,
                    "dataset": dataset,
                    "language": language,
                    "sample_type": sample_type,
                    "negative_type": negative_type,
                    "group_id": group_id,
                    "duration": round(wav_meta["duration"], 6),
                    "audio_sha256": digest,
                    "source_jsonl": str(jsonl_path.relative_to(root)),
                    "fixed_split": fixed_split,
                })
                per_dataset[dataset]["valid_before_dedup"] += 1

    # Deduplicate by actual bytes, not filename. If one waveform has conflicting
    # labels, discard the whole hash group rather than arbitrarily choosing one.
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_hash[row["audio_sha256"]].append(row)
    records: list[dict[str, Any]] = []
    for duplicates in by_hash.values():
        labels = {row["text"] for row in duplicates}
        if len(labels) > 1:
            issues["conflicting_duplicate_audio"] += len(duplicates)
            if len(issue_examples["conflicting_duplicate_audio"]) < 5:
                issue_examples["conflicting_duplicate_audio"].append(
                    ", ".join(row["audio"] for row in duplicates[:3])
                )
            for row in duplicates:
                per_dataset[row["dataset"]]["rejected_conflicting_duplicate_audio"] += 1
            continue
        fixed_splits = {
            row["fixed_split"] for row in duplicates if row["fixed_split"] is not None
        }
        if len(fixed_splits) > 1:
            issues["conflicting_fixed_split_duplicate_audio"] += len(duplicates)
            if len(issue_examples["conflicting_fixed_split_duplicate_audio"]) < 5:
                issue_examples["conflicting_fixed_split_duplicate_audio"].append(
                    ", ".join(row["audio"] for row in duplicates[:3])
                )
            for row in duplicates:
                per_dataset[row["dataset"]][
                    "rejected_conflicting_fixed_split_duplicate_audio"
                ] += 1
            continue
        representative = next(
            (row for row in duplicates if row["fixed_split"] is not None),
            duplicates[0],
        )
        records.append(representative)
        for duplicate in duplicates:
            if duplicate is representative:
                continue
            issues["exact_duplicate_audio"] += 1
            per_dataset[duplicate["dataset"]]["rejected_exact_duplicate_audio"] += 1

    # A fixed assignment applies to the entire source group. This prevents an
    # unpinned derivative of a pinned parent/speaker from crossing the boundary.
    group_fixed_splits: dict[str, set[str]] = defaultdict(set)
    for row in records:
        if row["fixed_split"] is not None:
            group_fixed_splits[row["group_id"]].add(row["fixed_split"])
    conflicting_groups = {
        group_id: fixed for group_id, fixed in group_fixed_splits.items()
        if len(fixed) > 1
    }
    if conflicting_groups:
        examples = list(conflicting_groups.items())[:5]
        raise ValueError(f"Source groups pinned to multiple splits: {examples}")
    for row in records:
        inherited = group_fixed_splits.get(row["group_id"])
        if row["fixed_split"] is None and inherited:
            row["fixed_split"] = next(iter(inherited))

    fixed_records = [row for row in records if row["fixed_split"] is not None]
    ratio_records = [row for row in records if row["fixed_split"] is None]
    splits = stable_split(ratio_records, args.val_ratio, args.test_ratio, args.seed)
    for row in fixed_records:
        splits[row["fixed_split"]].append(row)
    for index, split_name in enumerate(("train", "validation", "test")):
        random.Random(args.seed + 100 + index).shuffle(splits[split_name])
    for split_name, rows in splits.items():
        write_jsonl(rows, output / f"{split_name}.jsonl")

    fingerprint = hashlib.sha256()
    for row in sorted(records, key=lambda item: (item["audio_sha256"], item["text"])):
        fingerprint.update(f"{row['audio_sha256']}\t{row['text']}\n".encode("utf-8"))

    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_fingerprint_sha256": fingerprint.hexdigest(),
        "config": vars(args),
        "source_jsonl_files": [str(path.relative_to(root)) for path in jsonl_files],
        "accepted_before_dedup": len(candidates),
        "accepted_after_dedup": len(records),
        "issues": dict(issues),
        "issue_examples": dict(issue_examples),
        "group_method_counts": dict(group_methods),
        "fixed_split_counts": dict(Counter(
            row["fixed_split"] for row in fixed_records
        )),
        "audio_formats": {key: dict(value) for key, value in audio_formats.items()},
        "per_dataset": {key: dict(value) for key, value in per_dataset.items()},
        "splits": {key: distribution(value) for key, value in splits.items()},
        "representative_examples": [],
    }
    represented = set()
    for row in splits["train"]:
        key = (row["dataset"], row["language"], row["negative_type"])
        if key in represented:
            continue
        represented.add(key)
        report["representative_examples"].append({
            "dataset": row["dataset"],
            "language": row["language"],
            "negative_type": row["negative_type"],
            "audio": row["audio"],
            "duration": row["duration"],
            "rendered_target": row["text"][:300],
        })
    report_path = output / "data_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "fingerprint": report["dataset_fingerprint_sha256"],
        "accepted_after_dedup": len(records),
        "issues": report["issues"],
        "splits": report["splits"],
    }, ensure_ascii=False, indent=2))
    print(f"Wrote train/validation/test JSONL and {report_path}")


if __name__ == "__main__":
    main()
