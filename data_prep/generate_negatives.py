#!/usr/bin/env python3
# coding: utf-8
"""Generate synthetic non-speech / silence / noise WAV files and manifest.

Helps Qwen3-ASR models preserve anti-hallucination behavior (returning empty
text with `language None<asr_text>` on non-speech audio) without external
noise downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import wave
from pathlib import Path


def generate_wav(path: Path, samples: list[int], sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_audio_samples(neg_type: str, num_samples: int, sr: int = 16000, rng: random.Random | None = None) -> list[int]:
    if rng is None:
        rng = random.Random()

    samples = [0] * num_samples
    if neg_type == "digital_zero":
        return samples

    if neg_type == "room_tone_hum":
        freq = rng.choice([50.0, 60.0, 100.0, 120.0])
        amp = rng.uniform(80.0, 250.0)
        for i in range(num_samples):
            t = i / sr
            val = amp * math.sin(2.0 * math.pi * freq * t)
            val += (amp * 0.3) * math.sin(4.0 * math.pi * freq * t)
            val += rng.gauss(0, amp * 0.15)
            samples[i] = int(max(-32767, min(32767, val)))

    elif neg_type == "ambient_thermal_noise":
        amp = rng.uniform(40.0, 180.0)
        for i in range(num_samples):
            samples[i] = int(max(-32767, min(32767, rng.gauss(0, amp))))

    elif neg_type == "fan_hvac_pink":
        b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
        amp = rng.uniform(100.0, 350.0)
        for i in range(num_samples):
            white = rng.gauss(0, 1.0)
            b0 = 0.99886 * b0 + white * 0.0555179
            b1 = 0.99332 * b1 + white * 0.0750759
            b2 = 0.96900 * b2 + white * 0.1538520
            b3 = 0.86650 * b3 + white * 0.3104856
            b4 = 0.55000 * b4 + white * 0.5329522
            b5 = -0.7616 * b5 - white * 0.0168980
            pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362
            b6 = white * 0.115926
            samples[i] = int(max(-32767, min(32767, pink * amp * 0.1)))

    elif neg_type == "transient_clicks":
        amp = rng.uniform(30.0, 90.0)
        for i in range(num_samples):
            val = rng.gauss(0, amp)
            if rng.random() < 0.0003:
                val += rng.choice([-1, 1]) * rng.uniform(800.0, 2500.0)
            samples[i] = int(max(-32767, min(32767, val)))

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_audio_dir", default="data/audio/synthetic_negatives")
    parser.add_argument("--output_jsonl", default="data/synthetic_negatives.jsonl")
    parser.add_argument("--project_root", default=".", help="Root directory for relative audio paths in JSONL")
    parser.add_argument("--count", type=int, default=200, help="Number of negative clips to generate")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    project_root = Path(args.project_root).resolve()
    audio_dir = Path(args.output_audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(args.output_jsonl)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    types = [
        ("digital_zero", 0.20),
        ("room_tone_hum", 0.25),
        ("ambient_thermal_noise", 0.25),
        ("fan_hvac_pink", 0.20),
        ("transient_clicks", 0.10),
    ]

    type_counts = {}
    remaining = args.count
    for t_name, ratio in types[:-1]:
        c = round(args.count * ratio)
        type_counts[t_name] = c
        remaining -= c
    type_counts[types[-1][0]] = remaining

    rows = []
    sample_idx = 0
    for neg_type, n in type_counts.items():
        for _ in range(n):
            duration = rng.uniform(1.5, 6.0)
            n_samples = int(duration * args.sr)
            samples = generate_audio_samples(neg_type, n_samples, args.sr, rng)

            wav_name = f"neg_{neg_type}_{sample_idx:04d}.wav"
            wav_path = audio_dir / wav_name
            generate_wav(wav_path, samples, args.sr)

            try:
                rel_audio = wav_path.resolve().relative_to(project_root).as_posix()
            except ValueError:
                rel_audio = wav_path.as_posix()

            rows.append(
                {
                    "audio": rel_audio,
                    "text": "language None<asr_text>",
                    "dataset": "synthetic_negatives",
                    "language": "None",
                    "sample_type": "negative",
                    "group_id": f"synthetic:{neg_type}:{sample_idx:04d}",
                    "negative_type": neg_type,
                    "duration": round(duration, 3),
                    "audio_sha256": compute_sha256(wav_path),
                    "region": "None",
                    "source_split": "synthetic",
                }
            )
            sample_idx += 1

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Generated {len(rows)} synthetic negative clips in {audio_dir} and wrote {jsonl_path}")


if __name__ == "__main__":
    main()
