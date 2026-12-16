#!/usr/bin/env python3
# coding: utf-8
"""Curate balanced experience replay data from data-for-Qwen3-ASR-v3.1.

This safeguards English recognition, bilingual code-switching, and prior
Vietnamese benchmarks against catastrophic forgetting during continued fine-tuning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import wave
from pathlib import Path, PurePosixPath


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v31_dir",
        default="data-for-Qwen3-ASR-v3.1",
        help="Path to the v3.1 dataset root directory.",
    )
    parser.add_argument(
        "--project_root",
        default=".",
        help="Root directory to make audio paths relative to.",
    )
    parser.add_argument(
        "--output_train_jsonl",
        default="data/replay_v31_train.jsonl",
        help="Output train replay JSONL.",
    )
    parser.add_argument(
        "--output_val_jsonl",
        default="data/replay_v31_val.jsonl",
        help="Output validation replay JSONL for tracking English/Benchmark metrics.",
    )
    parser.add_argument("--n_en_everyday", type=int, default=1000, help="Number of English conversation samples")
    parser.add_argument("--n_short_en", type=int, default=300, help="Number of short English samples")
    parser.add_argument("--n_short_mix", type=int, default=500, help="Number of code-mix English-Vietnamese samples")
    parser.add_argument("--n_short_vi", type=int, default=200, help="Number of short Vietnamese samples")
    parser.add_argument("--n_vlsp", type=int, default=400, help="Number of VLSP standard Vietnamese samples")
    parser.add_argument("--val_ratio", type=float, default=0.10, help="Ratio for validation holdout")
    parser.add_argument("--audio_prefix", default="", help="Optional prefix for audio paths")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def clean_target_text(text: str) -> str:
    cleaned = text.strip()
    if cleaned.endswith("</asr_text>"):
        cleaned = cleaned[:-len("</asr_text>")].strip()
    return cleaned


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


def process_dataset(
    jsonl_path: Path,
    dataset_name: str,
    target_count: int,
    project_root: Path,
    audio_prefix: str,
    rng: random.Random,
) -> list[dict]:
    raw_dir = jsonl_path.parent / "raw_audio"
    if not raw_dir.is_dir():
        print(f"Warning: raw_audio not found under {jsonl_path.parent}")
        return []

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

            cleaned_text = clean_target_text(entry.get("text", ""))
            if not cleaned_text:
                continue

            match = TARGET_RE.match(cleaned_text)
            lang = match.group(1) if match else "Vietnamese"

            valid_rows.append((entry, wav_file, cleaned_text, lang))

    if not valid_rows:
        print(f"Dataset {dataset_name}: 0 valid rows found.")
        return []

    sample_size = min(len(valid_rows), target_count) if target_count > 0 else len(valid_rows)
    selected = rng.sample(valid_rows, sample_size)

    results = []
    for orig, wav_file, cleaned_text, lang in selected:
        duration, sha = get_audio_duration_and_sha(wav_file)

        # Build portable project-relative path
        try:
            rel_path = wav_file.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            rel_path = wav_file.as_posix()

        if audio_prefix:
            normalized_prefix = audio_prefix.replace("\\", "/").rstrip("/") + "/"
            final_audio = normalized_prefix + rel_path.lstrip("/")
        else:
            final_audio = str(PurePosixPath(rel_path))

        results.append({
            "audio": final_audio,
            "text": cleaned_text,
            "dataset": dataset_name,
            "language": lang,
            "sample_type": "speech",
            "group_id": f"{dataset_name}:{sha[:16]}",
            "negative_type": "",
            "duration": duration,
            "audio_sha256": sha,
            "source_split": "v3.1_replay",
            "region": "standard" if lang == "Vietnamese" else "general_en",
        })

    print(f"Curated {len(results)}/{len(valid_rows)} samples from {dataset_name}")
    return results


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    root = Path(args.project_root).resolve()
    v31 = (root / args.v31_dir).resolve()

    if not v31.is_dir():
        raise FileNotFoundError(f"Directory v3.1 not found: {v31}")

    specs = [
        ("English_Everyday_Conversation.jsonl", "English_Everyday_Conversation", args.n_en_everyday),
        ("Short_En_Elevenlabs.jsonl", "Short_En_Elevenlabs", args.n_short_en),
        ("Short_Mix_Elevenlabs.jsonl", "Short_Mix_Elevenlabs", args.n_short_mix),
        ("Short_Vi_Elevenlabs.jsonl", "Short_Vi_Elevenlabs", args.n_short_vi),
        ("vlsp2020_vinai.jsonl", "vlsp2020_vinai", args.n_vlsp),
    ]

    all_curated = []
    for fname, dname, count in specs:
        matches = list(v31.rglob(fname))
        if not matches:
            print(f"Skipping {fname}: file not found under {v31}")
            continue
        curated = process_dataset(matches[0], dname, count, root, args.audio_prefix, rng)
        all_curated.extend(curated)

    rng.shuffle(all_curated)
    n_val = round(len(all_curated) * args.val_ratio) if args.val_ratio > 0 else 0
    val_rows = all_curated[:n_val]
    train_rows = all_curated[n_val:]

    out_train = (root / args.output_train_jsonl).resolve()
    out_val = (root / args.output_val_jsonl).resolve()
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    with out_train.open("w", encoding="utf-8") as handle:
        for r in train_rows:
            r["split"] = "train"
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    with out_val.open("w", encoding="utf-8") as handle:
        for r in val_rows:
            r["split"] = "validation"
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_hours = sum(r["duration"] for r in all_curated) / 3600.0
    en_count = sum(1 for r in all_curated if r["language"] == "English")
    vi_count = sum(1 for r in all_curated if r["language"] == "Vietnamese")

    print("\n=======================================================")
    print("  V3.1 REPLAY CURATION SUMMARY")
    print("=======================================================")
    print(f"Total samples curated: {len(all_curated)} ({total_hours:.2f} hours)")
    print(f"  - Train replay:      {len(train_rows)} samples -> {out_train}")
    print(f"  - Val replay:        {len(val_rows)} samples -> {out_val}")
    print(f"  - English samples:   {en_count}")
    print(f"  - Vietnamese samples:{vi_count}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
