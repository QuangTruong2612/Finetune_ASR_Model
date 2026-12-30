#!/usr/bin/env python3
# coding: utf-8
"""Extract clean 6-12s reference voice clips from REAL heavy Central Vietnamese speakers
in `data/manifest.jsonl` (STRICTLY from training split to prevent test speaker leakage).

Use these reference clips to:
1. Upload to VieNeu Studio (https://vieneu.io) -> Instant Voice Cloning -> get `clone_...` IDs
   for `vieneu_api`, OR
2. Feed directly into `VieNeuLocalCloneProvider` (`--provider vieneu_local`) for free local
   heavy-dialect zero-shot voice cloning!
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import soundfile as sf


HEAVY_CENTRAL_PROVINCES = [
    "QuangTri",
    "QuangBinh",
    "HaTinh",
    "NgheAn",
    "ThuaThienHue",
    "QuangNam",
    "QuangNgai",
    "BinhDinh",
    "PhuYen",
    "ThanhHoa",
    "DaNang",
]


def measure_audio_quality(audio_path: Path) -> Dict[str, float]:
    y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    dur = len(y) / max(1, sr)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    # Active speech ratio using 20ms windows
    win = max(1, int(sr * 0.02))
    n_win = len(y) // win
    if n_win > 0:
        frames = y[: n_win * win].reshape(n_win, win)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active_ratio = float(np.mean(frame_rms > max(0.008, rms * 0.35)))
    else:
        active_ratio = 0.0
    return {"duration_sec": dur, "sr": float(sr), "rms": rms, "peak": peak, "active_ratio": active_ratio}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="../data/manifest.jsonl", help="Đường dẫn manifest.jsonl gốc")
    parser.add_argument("--data_root", default="../data", help="Thư mục gốc chứa audio_path trong manifest")
    parser.add_argument("--out_dir", default="ref_voices", help="Thư mục lưu các giọng mẫu để clone")
    parser.add_argument(
        "--provinces",
        nargs="+",
        default=HEAVY_CENTRAL_PROVINCES,
        help="Danh sách tỉnh Miền Trung ưu tiên trích xuất giọng mẫu",
    )
    parser.add_argument("--per_province", type=int, default=4, help="Số giọng mẫu (khác speaker) mỗi tỉnh")
    parser.add_argument("--min_dur", type=float, default=6.0, help="Thời lượng tối thiểu (giây) cho Voice Cloning")
    parser.add_argument("--max_dur", type=float, default=12.0, help="Thời lượng tối đa (giây) cho Voice Cloning")
    parser.add_argument("--target_sr", type=int, default=24000, help="Sample rate đầu ra cho file mẫu (24kHz tốt cho VieNeu)")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = (here / manifest_path).resolve()
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = (here / data_root).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (here / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    target_provs = set(args.provinces)
    by_province: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # STRICT LEAKAGE GUARD: ONLY select from train split!
            if str(r.get("split", "")).lower() != "train":
                continue
            if str(r.get("region", "")) != "Central":
                continue
            prov = str(r.get("province_name", "")).strip()
            if prov not in target_provs:
                continue
            dur = float(r.get("duration_sec", 0.0) or 0.0)
            if not (args.min_dur <= dur <= args.max_dur):
                continue
            rel = str(r.get("audio_path", "")).strip()
            if not rel:
                continue
            abs_p = data_root / rel
            if not abs_p.is_file():
                continue
            by_province[prov].append({**r, "_abs_audio": abs_p})

    selected_refs: List[Dict[str, Any]] = []
    for prov in args.provinces:
        candidates = by_province.get(prov, [])
        scored = []
        seen_speakers = set()
        for c in candidates:
            spk = str(c.get("speaker_id") or c.get("video_id") or c.get("sample_id"))
            if spk in seen_speakers:
                continue
            try:
                q = measure_audio_quality(c["_abs_audio"])
            except Exception:
                continue
            # Prefer clean, non-clipping, active speech clips ideal for voice cloning
            if q["rms"] < 0.015 or q["peak"] > 0.98 or q["active_ratio"] < 0.55:
                continue
            # Score balances active speech density and ideal ~8.5s duration
            score = q["active_ratio"] - 0.05 * abs(q["duration_sec"] - 8.5)
            scored.append((score, spk, c, q))
            seen_speakers.add(spk)
            if len(scored) >= args.per_province * 4:
                break

        scored.sort(key=lambda x: x[0], reverse=True)
        for idx, (score, spk, c, q) in enumerate(scored[: args.per_province], start=1):
            y, sr = sf.read(str(c["_abs_audio"]), dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            # Light peak normalization (-3 dBFS) for stable voice cloning
            peak = float(np.max(np.abs(y)))
            if peak > 1e-6:
                y = y * (0.7079 / peak)
            if sr != args.target_sr:
                y = librosa.resample(y, orig_sr=sr, target_sr=args.target_sr).astype(np.float32)

            voice_id = f"central_{prov.lower()}_{idx:02d}"
            out_wav = out_dir / f"{voice_id}.wav"
            sf.write(str(out_wav), y, args.target_sr, subtype="PCM_16")
            try:
                ref_audio_str = str(out_wav.relative_to(here)).replace("\\", "/")
            except ValueError:
                ref_audio_str = str(out_wav).replace("\\", "/")
            selected_refs.append(
                {
                    "voice_id": voice_id,
                    "province_name": prov,
                    "source_dataset": c.get("dataset", ""),
                    "source_speaker_id": spk,
                    "source_sample_id": c.get("sample_id", ""),
                    "gender": c.get("gender", ""),
                    "duration_sec": round(q["duration_sec"], 2),
                    "active_ratio": round(q["active_ratio"], 3),
                    "ref_audio": ref_audio_str,
                    "ref_text": c.get("text", ""),
                    "vieneu_cloud_voice_id": "",
                }
            )

    manifest_out = out_dir / "ref_voices_manifest.json"
    manifest_out.write_text(json.dumps(selected_refs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã trích xuất {len(selected_refs)} giọng mẫu Miền Trung (chỉ từ tập train) vào: {out_dir}")
    print(f"Manifest giọng mẫu: {manifest_out}")


if __name__ == "__main__":
    main()
