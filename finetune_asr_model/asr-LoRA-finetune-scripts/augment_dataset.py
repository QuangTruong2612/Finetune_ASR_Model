#!/usr/bin/env python3
# coding: utf-8
"""Data Augmentation Pipeline for Vietnamese ASR (Qwen3-ASR v3.8).

Targets key failure modes identified in v3.7:
1. Child Speech / High-Pitch Domain Shift (PitchShift +3.5 to +6.5 semitones).
2. Edge Device / IoT Microphone Acoustics (HighPass filtering, Room SNR 18-32dB).
3. Tempo variations (TimeStretch 0.9x to 1.1x).
4. Volume & Distance Dynamics (Gain -6dB to +3dB).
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


def build_augmentation_pipelines():
    """Build distinct augmentation profiles."""
    child_voice_pipe = A.Compose([
        A.PitchShift(min_semitones=3.5, max_semitones=6.5, p=1.0),
        A.TimeStretch(min_rate=0.90, max_rate=1.10, p=0.75),
        A.Gain(min_gain_db=-4.0, max_gain_db=3.0, p=0.5),
    ])

    iot_acoustic_pipe = A.Compose([
        A.AddGaussianSNR(min_snr_db=18.0, max_snr_db=32.0, p=0.85),
        A.HighPassFilter(min_cutoff_freq=120, max_cutoff_freq=250, p=0.75),
        A.LowPassFilter(min_cutoff_freq=6500, max_cutoff_freq=7500, p=0.5),
        A.Gain(min_gain_db=-6.0, max_gain_db=2.0, p=0.5),
    ])

    child_iot_pipe = A.Compose([
        A.PitchShift(min_semitones=3.0, max_semitones=6.0, p=1.0),
        A.TimeStretch(min_rate=0.92, max_rate=1.08, p=0.6),
        A.AddGaussianSNR(min_snr_db=20.0, max_snr_db=35.0, p=0.7),
        A.HighPassFilter(min_cutoff_freq=100, max_cutoff_freq=220, p=0.6),
        A.Gain(min_gain_db=-5.0, max_gain_db=2.0, p=0.5),
    ])

    return {
        "child_voice": child_voice_pipe,
        "iot_acoustic": iot_acoustic_pipe,
        "child_iot": child_iot_pipe,
    }


def resolve_audio(audio_path: str, project_root: str) -> str:
    candidates = [
        audio_path,
        os.path.join(project_root, audio_path),
        os.path.join(project_root, audio_path.replace("\\", "/")),
        os.path.abspath(audio_path),
    ]
    for c in candidates:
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
    except Exception as e:
        return None

    if len(y.shape) > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)

    pipelines = build_augmentation_pipelines()
    pipeline = pipelines.get(profile_name)
    if not pipeline:
        return None

    try:
        y_aug = pipeline(samples=y, sample_rate=sr)
    except Exception:
        return None

    # Normalization to avoid clipping
    max_val = np.max(np.abs(y_aug))
    if max_val > 0.99:
        y_aug = y_aug / max_val * 0.95

    # Generate unique output filename
    orig_name = Path(row["audio"]).stem
    out_filename = f"{orig_name}_aug_{profile_name}.flac"
    out_path = os.path.join(out_dir, out_filename)

    sf.write(out_path, y_aug, sr, format="FLAC")

    # Calculate duration & hash
    duration = float(len(y_aug) / sr)
    with open(out_path, "rb") as f:
        file_sha256 = hashlib.sha256(f.read()).hexdigest()

    rel_audio_path = os.path.relpath(out_path, project_root).replace("\\", "/")

    new_row = dict(row)
    new_row["audio"] = rel_audio_path
    new_row["duration"] = round(duration, 4)
    new_row["audio_sha256"] = file_sha256
    new_row["sample_type"] = f"speech_augmented_{profile_name}"
    standard_keys = [
        "audio", "text", "dataset", "language", "sample_type", "group_id", 
        "negative_type", "duration", "audio_sha256", "source_split", 
        "split", "region", "speaker_id", "province_name", "sample_id"
    ]
    return {k: new_row.get(k, "") for k in standard_keys if k in new_row}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--input_train", default="continued_finetune_v37/data/train.jsonl")
    parser.add_argument("--output_train", default="continued_finetune_v38/data/train_augmented.jsonl")
    parser.add_argument("--output_audio_dir", default="continued_finetune_v38/data/augmented_audio")
    parser.add_argument("--num_child_voice", type=int, default=2000, help="Number of child-voice samples")
    parser.add_argument("--num_iot_acoustic", type=int, default=1500, help="Number of IoT acoustic samples")
    parser.add_argument("--num_child_iot", type=int, default=1500, help="Number of child+IoT hybrid samples")
    parser.add_argument("--max_duration", type=float, default=12.0, help="Only augment clips shorter than this")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    project_root = os.path.abspath(args.project_root)
    input_path = os.path.join(project_root, args.input_train) if not os.path.isabs(args.input_train) else args.input_train
    output_train_path = os.path.join(project_root, args.output_train) if not os.path.isabs(args.output_train) else args.output_train
    output_audio_dir = os.path.join(project_root, args.output_audio_dir) if not os.path.isabs(args.output_audio_dir) else args.output_audio_dir

    os.makedirs(os.path.dirname(output_train_path), exist_ok=True)
    os.makedirs(output_audio_dir, exist_ok=True)

    print(f"Loading base train data from: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        base_rows = [json.loads(line) for line in f if line.strip()]

    print(f"Total base training samples: {len(base_rows)}")

    # Filter candidate speech samples (focusing on Vietnamese & Central dialect <= max_duration)
    candidates_central = [
        r for r in base_rows 
        if r.get("sample_type") == "speech" 
        and r.get("language") == "Vietnamese" 
        and r.get("region") == "Central"
        and float(r.get("duration", 0)) <= args.max_duration
    ]

    candidates_other_vi = [
        r for r in base_rows 
        if r.get("sample_type") == "speech" 
        and r.get("language") == "Vietnamese" 
        and r.get("region") != "Central"
        and float(r.get("duration", 0)) <= args.max_duration
    ]

    candidates_en = [
        r for r in base_rows 
        if r.get("sample_type") == "speech" 
        and r.get("language") == "English"
        and float(r.get("duration", 0)) <= args.max_duration
    ]

    print(f"Found {len(candidates_central)} Central Vietnamese candidates (<= {args.max_duration}s)")
    print(f"Found {len(candidates_other_vi)} Other Vietnamese candidates (<= {args.max_duration}s)")
    print(f"Found {len(candidates_en)} English candidates (<= {args.max_duration}s)")

    # Prepare augmentation tasks
    tasks = []
    task_seed = args.seed

    # 1. Child voice: 70% Central, 20% Other Vi, 10% English
    n_child = args.num_child_voice
    pool_child = (
        random.sample(candidates_central, min(int(n_child * 0.70), len(candidates_central))) +
        random.sample(candidates_other_vi, min(int(n_child * 0.20), len(candidates_other_vi))) +
        random.sample(candidates_en, min(int(n_child * 0.10), len(candidates_en)))
    )
    for row in pool_child:
        tasks.append((row, "child_voice", output_audio_dir, project_root, task_seed))
        task_seed += 1

    # 2. IoT Acoustic: 60% Central, 25% Other Vi, 15% English
    n_iot = args.num_iot_acoustic
    pool_iot = (
        random.sample(candidates_central, min(int(n_iot * 0.60), len(candidates_central))) +
        random.sample(candidates_other_vi, min(int(n_iot * 0.25), len(candidates_other_vi))) +
        random.sample(candidates_en, min(int(n_iot * 0.15), len(candidates_en)))
    )
    for row in pool_iot:
        tasks.append((row, "iot_acoustic", output_audio_dir, project_root, task_seed))
        task_seed += 1

    # 3. Child + IoT Hybrid: 75% Central, 20% Other Vi, 5% English
    n_hybrid = args.num_child_iot
    pool_hybrid = (
        random.sample(candidates_central, min(int(n_hybrid * 0.75), len(candidates_central))) +
        random.sample(candidates_other_vi, min(int(n_hybrid * 0.20), len(candidates_other_vi))) +
        random.sample(candidates_en, min(int(n_hybrid * 0.05), len(candidates_en)))
    )
    for row in pool_hybrid:
        tasks.append((row, "child_iot", output_audio_dir, project_root, task_seed))
        task_seed += 1

    print(f"Total augmentation tasks scheduled: {len(tasks)}")
    print(f"Processing in parallel using {args.workers} workers...")

    augmented_rows = []
    success_count = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for res in executor.map(process_single_audio, tasks):
            if res is not None:
                augmented_rows.append(res)
                success_count += 1
                if success_count % 500 == 0 or success_count == len(tasks):
                    print(f"  [Progress] {success_count}/{len(tasks)} files augmented successfully.")

    print(f"\nAugmentation completed! Successfully generated: {len(augmented_rows)} samples.")

    # Combine original + augmented rows
    combined_rows = list(base_rows) + augmented_rows
    random.shuffle(combined_rows)

    print(f"Writing combined dataset to: {output_train_path}")
    with open(output_train_path, "w", encoding="utf-8") as f:
        for row in combined_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Generate summary audit
    audit = {
        "base_rows": len(base_rows),
        "augmented_rows": len(augmented_rows),
        "total_train_rows": len(combined_rows),
        "profiles": {
            "child_voice": sum(1 for r in augmented_rows if r.get("augmentation_profile") == "child_voice"),
            "iot_acoustic": sum(1 for r in augmented_rows if r.get("augmentation_profile") == "iot_acoustic"),
            "child_iot": sum(1 for r in augmented_rows if r.get("augmentation_profile") == "child_iot"),
        },
        "target_file": output_train_path,
        "seed": args.seed,
    }
    audit_path = output_train_path.replace(".jsonl", "_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("Summary Audit:")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"Audit written to: {audit_path}")


if __name__ == "__main__":
    main()
