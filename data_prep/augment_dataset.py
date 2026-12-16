#!/usr/bin/env python3
# coding: utf-8
"""Audio Data Augmentation Pipeline for Qwen3-ASR training sets.

Applies acoustic perturbations ONLY to training splits (never validation/test),
preserving group_id so augmented samples stay strictly inside train:
1. child_voice: PitchShift (+3.5..+6.5 semitones) + TimeStretch + Gain
2. iot_acoustic: Gaussian SNR (18..32 dB) + HighPass/LowPass mic filtering + Gain
3. child_iot: Hybrid high-pitch + IoT microphone acoustics
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

try:
    import audiomentations as A
except ImportError:
    print("Error: audiomentations is required. Install via: pip install audiomentations")
    sys.exit(1)


def build_augmentation_pipelines() -> Dict[str, Any]:
    return {
        "child_voice": A.Compose(
            [
                A.PitchShift(min_semitones=3.5, max_semitones=6.5, p=1.0),
                A.TimeStretch(min_rate=0.90, max_rate=1.10, p=0.75),
                A.Gain(min_gain_db=-4.0, max_gain_db=3.0, p=0.5),
            ]
        ),
        "iot_acoustic": A.Compose(
            [
                A.AddGaussianSNR(min_snr_db=18.0, max_snr_db=32.0, p=0.85),
                A.HighPassFilter(min_cutoff_freq=120, max_cutoff_freq=250, p=0.75),
                A.LowPassFilter(min_cutoff_freq=6500, max_cutoff_freq=7500, p=0.5),
                A.Gain(min_gain_db=-6.0, max_gain_db=2.0, p=0.5),
            ]
        ),
        "child_iot": A.Compose(
            [
                A.PitchShift(min_semitones=3.0, max_semitones=6.0, p=1.0),
                A.TimeStretch(min_rate=0.92, max_rate=1.08, p=0.6),
                A.AddGaussianSNR(min_snr_db=20.0, max_snr_db=35.0, p=0.7),
                A.HighPassFilter(min_cutoff_freq=100, max_cutoff_freq=220, p=0.6),
                A.Gain(min_gain_db=-5.0, max_gain_db=2.0, p=0.5),
            ]
        ),
    }


def resolve_audio(audio_path: str, project_root: str) -> str:
    for c in (
        audio_path,
        os.path.join(project_root, audio_path),
        os.path.join(project_root, audio_path.replace("\\", "/")),
        os.path.abspath(audio_path),
    ):
        if os.path.isfile(c):
            return c
    return audio_path


def process_single_audio(task: tuple) -> Dict[str, Any] | None:
    row, profile_name, out_dir, project_root, seed = task
    np.random.seed(seed)
    random.seed(seed)

    input_audio_path = resolve_audio(row["audio"], project_root)
    if not os.path.isfile(input_audio_path):
        return None

    try:
        y, sr = sf.read(input_audio_path)
    except Exception:
        return None

    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)

    pipeline = build_augmentation_pipelines().get(profile_name)
    if pipeline is None:
        return None

    try:
        y_aug = pipeline(samples=y, sample_rate=sr)
    except Exception:
        return None

    max_val = float(np.max(np.abs(y_aug))) if y_aug.size else 0.0
    if max_val > 0.99:
        y_aug = y_aug / max_val * 0.95

    orig_name = Path(row["audio"]).stem
    out_filename = f"{orig_name}_aug_{profile_name}_{seed}.flac"
    out_path = os.path.join(out_dir, out_filename)
    sf.write(out_path, y_aug, sr, format="FLAC")

    duration = float(len(y_aug) / sr)
    with open(out_path, "rb") as f:
        file_sha256 = hashlib.sha256(f.read()).hexdigest()

    rel_audio_path = os.path.relpath(out_path, project_root).replace("\\", "/")
    new_row = dict(row)
    new_row["audio"] = rel_audio_path
    new_row["duration"] = round(duration, 4)
    new_row["audio_sha256"] = file_sha256
    new_row["sample_type"] = f"speech_augmented_{profile_name}"
    return new_row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--input_train", required=True, help="Input train JSONL manifest")
    parser.add_argument("--output_train", required=True, help="Output augmented train JSONL manifest")
    parser.add_argument("--output_audio_dir", default="data/audio/augmented")
    parser.add_argument("--num_child_voice", type=int, default=1000)
    parser.add_argument("--num_iot_acoustic", type=int, default=1000)
    parser.add_argument("--num_child_iot", type=int, default=1000)
    parser.add_argument("--max_duration", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    project_root = os.path.abspath(args.project_root)
    input_path = args.input_train if os.path.isabs(args.input_train) else os.path.join(project_root, args.input_train)
    output_train_path = args.output_train if os.path.isabs(args.output_train) else os.path.join(project_root, args.output_train)
    output_audio_dir = args.output_audio_dir if os.path.isabs(args.output_audio_dir) else os.path.join(project_root, args.output_audio_dir)

    os.makedirs(os.path.dirname(output_train_path) or ".", exist_ok=True)
    os.makedirs(output_audio_dir, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        base_rows = [json.loads(line) for line in f if line.strip()]

    candidates_central = [
        r for r in base_rows
        if r.get("sample_type") == "speech"
        and r.get("language") == "Vietnamese"
        and r.get("region") == "Central"
        and float(r.get("duration", 0)) <= args.max_duration
    ]
    candidates_other = [
        r for r in base_rows
        if r.get("sample_type") == "speech"
        and not (r.get("language") == "Vietnamese" and r.get("region") == "Central")
        and float(r.get("duration", 0)) <= args.max_duration
    ]
    pool = candidates_central if candidates_central else candidates_other
    if not pool:
        raise RuntimeError("No eligible speech candidates found for augmentation.")

    def sample_rows(n: int) -> List[Dict[str, Any]]:
        if n <= 0:
            return []
        # Prioritize Central dialect (70%) when available, remaining from other speech (30%)
        if candidates_central and candidates_other:
            n_cen = round(n * 0.7)
            n_oth = n - n_cen
            return rng.choices(candidates_central, k=n_cen) + rng.choices(candidates_other, k=n_oth)
        return rng.choices(pool, k=n)

    tasks = []
    seed_counter = args.seed
    for profile, count in (
        ("child_voice", args.num_child_voice),
        ("iot_acoustic", args.num_iot_acoustic),
        ("child_iot", args.num_child_iot),
    ):
        for row in sample_rows(count):
            seed_counter += 1
            tasks.append((row, profile, output_audio_dir, project_root, seed_counter))

    print(f"Running {len(tasks)} augmentation tasks with {args.workers} workers...")
    augmented_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for res in executor.map(process_single_audio, tasks):
            if res is not None:
                augmented_rows.append(res)

    merged = list(base_rows) + augmented_rows
    rng.shuffle(merged)
    with open(output_train_path, "w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Base rows: {len(base_rows)} | Augmented: {len(augmented_rows)} | Total written: {len(merged)} -> {output_train_path}")


if __name__ == "__main__":
    main()
