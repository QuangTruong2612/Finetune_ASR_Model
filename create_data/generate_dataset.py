#!/usr/bin/env python3
# coding: utf-8
"""Strict 1-to-1-to-1 Central Vietnamese ASR Synthetic Data Generator.

Exact workflow:
  1. Đọc file danh sách câu (`.txt`, `.jsonl`, hoặc `.csv`).
  2. Duyệt từng câu -> lấy ĐÚNG 1 ref voice duy nhất (1 ref CHỈ DÙNG ĐỂ TẠO 1 FILE WAVE).
  3. Gọi TTS API / SDK (`vieneu_api`, `vieneu_local`, hoặc `vbee`) tạo audio trong RAM
     (KHÔNG lưu bản thô trùng lặp ra thư mục đầu ra).
  4. Xử lý ngay qua `augment_audio.py` (kéo ngắn-dài Praat + méo giọng + 0..4 lớp tạp âm thật
     với tỷ lệ giọng/noise chuẩn ghi âm đời thực).
  5. Xuất ĐÚNG 1 FILE `wave_final` DUY NHẤT cho mỗi câu (`<out_dir>/<sample_id>.wav`) +
     ghi 1 dòng vào `<out_dir>/manifest.jsonl` chuẩn tương thích `data_prep/`.

LƯU Ý BẤT BIẾN:
  - 1 câu  -> ĐÚNG 1 file `wave_final` (không bao giờ có 2 file).
  - 1 ref  -> TỐI ĐA 1 file `wave_final` (không dùng lại ref).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
from tqdm import tqdm

from augment_audio import AUDIO_EXTS, AmbientBank, augment_waveform
from tts_providers import create_provider


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    """Load prompts from `.txt` (1 sentence/line), `.jsonl`, or `.csv`."""
    prompts: List[Dict[str, Any]] = []
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        for idx, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row.get("text") or row.get("sentence") or row.get("transcript") or "").strip()
            if not text:
                continue
            prompts.append(
                {
                    "id": str(row.get("id") or f"utt_{idx:05d}"),
                    "text": text,
                    "tts_text": str(row.get("tts_text") or text).strip(),
                    "province_name": str(row.get("province_name") or "Central").strip(),
                }
            )
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and any(
                k.lower() in ("text", "sentence", "transcript") for k in reader.fieldnames
            ):
                text_col = next(
                    k for k in reader.fieldnames if k.lower() in ("text", "sentence", "transcript")
                )
                id_col = next((k for k in reader.fieldnames if k.lower() == "id"), None)
                prov_col = next(
                    (k for k in reader.fieldnames if k.lower() in ("province", "province_name")), None
                )
                for idx, row in enumerate(reader, start=1):
                    text = str(row.get(text_col, "")).strip()
                    if not text:
                        continue
                    prompts.append(
                        {
                            "id": str(row.get(id_col) or f"utt_{idx:05d}") if id_col else f"utt_{idx:05d}",
                            "text": text,
                            "tts_text": text,
                            "province_name": str(row.get(prov_col) or "Central").strip() if prov_col else "Central",
                        }
                    )
            else:
                f.seek(0)
                for idx, row_list in enumerate(csv.reader(f), start=1):
                    text = row_list[0].strip() if row_list else ""
                    if not text or (idx == 1 and text.lower() in ("text", "sentence", "cau")):
                        continue
                    prompts.append(
                        {
                            "id": f"utt_{idx:05d}",
                            "text": text,
                            "tts_text": text,
                            "province_name": "Central",
                        }
                    )
    else:
        num_pattern = re.compile(r"^\s*(\d+)\s*[\.\)\:\-]\s+(.+)$")
        seen_ids = set()
        seq = 0
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            seq += 1
            m = num_pattern.match(line)
            if m:
                num = int(m.group(1))
                text = m.group(2).strip()
                cand_id = f"utt_{num:05d}"
                sample_id = cand_id if cand_id not in seen_ids else f"utt_{seq:05d}"
            else:
                text = line
                sample_id = f"utt_{seq:05d}"
            if not text:
                continue
            seen_ids.add(sample_id)
            prompts.append(
                {
                    "id": sample_id,
                    "text": text,
                    "tts_text": text,
                    "province_name": "Central",
                }
            )
    return prompts


def load_unique_refs(
    provider_name: str,
    ref_dir: Optional[Path],
    ref_manifest_path: Optional[Path],
    voices_arg: List[str],
    voices_file: Optional[Path],
    base_dir: Path,
) -> List[Dict[str, str]]:
    """Build a strictly deduplicated pool of voice refs (each ref can only be used ONCE)."""
    pool: List[Dict[str, str]] = []
    seen_keys = set()

    def _add(voice_id: str, ref_audio: str, province: str) -> None:
        key = f"{voice_id}|{ref_audio}"
        if key in seen_keys:
            return
        seen_keys.add(key)
        pool.append({"voice_id": voice_id, "ref_audio": ref_audio, "province_name": province})

    # 1. From ref_voices_manifest.json
    if ref_manifest_path and ref_manifest_path.is_file():
        rows = json.loads(ref_manifest_path.read_text(encoding="utf-8-sig"))
        for r in rows:
            prov = str(r.get("province_name") or "Central")
            if provider_name == "vieneu_local":
                ref_p = Path(r.get("ref_audio", ""))
                if not ref_p.is_absolute():
                    ref_p = (base_dir / ref_p).resolve()
                if ref_p.is_file():
                    _add(str(r.get("voice_id") or ref_p.stem), str(ref_p), prov)
            else:
                cloud_id = str(r.get("vieneu_cloud_voice_id") or r.get("cloud_voice_id") or "").strip()
                if cloud_id:
                    _add(cloud_id, "", prov)

    # 2. From a directory of raw .wav/.flac ref files (best for vieneu_local)
    if ref_dir and ref_dir.is_dir():
        for f in sorted(ref_dir.rglob("*")):
            if f.is_file() and f.suffix.lower() in AUDIO_EXTS and "__MACOSX" not in f.parts:
                _add(f.stem, str(f.resolve()), "Central")

    # 3. From --voices_file (1 API voice_code / voice_id per line; supports `#` comments & optional `id | province`)
    if voices_file and voices_file.is_file():
        for raw_line in voices_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if "|" in line:
                v, prov = [part.strip() for part in line.split("|", 1)]
                if v:
                    _add(v, "", prov or "Central")
            else:
                _add(line, "", "Central")

    # 4. From --voices CLI args
    for v in voices_arg:
        v = v.strip()
        if v:
            _add(v, "", "Central")

    if not pool:
        raise ValueError(
            "Không tìm thấy ref voice nào! Hãy truyền:\n"
            "  - Với `vieneu_local`: `--ref_dir ref_voices` hoặc `--ref_manifest ref_voices/ref_voices_manifest.json`\n"
            "  - Với `vieneu_api` / `vbee`: `--voices_file <file_ids.txt>`, `--voices <id1 id2 ...>`, "
            "hoặc điền `vieneu_cloud_voice_id` trong `ref_voices/ref_voices_manifest.json`."
        )
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("vieneu_api", "vieneu_local", "vbee"), required=True)
    parser.add_argument("--prompts", required=True, help="File chứa các câu (.txt, .jsonl, hoặc .csv)")
    parser.add_argument("--ref_dir", default="", help="Thư mục chứa các file .wav ref (mỗi file ref dùng đúng 1 lần)")
    parser.add_argument("--ref_manifest", default="", help="Đường dẫn ref_voices/ref_voices_manifest.json")
    parser.add_argument("--voices", nargs="*", default=[], help="Danh sách voice ID / voice_code (1 ID dùng đúng 1 lần)")
    parser.add_argument("--voices_file", default="", help="File .txt chứa danh sách voice ID (mỗi dòng 1 ID)")
    parser.add_argument("--noise_dirs", nargs="*", default=["noise_bank"], help="Thư mục kho tạp âm đời thực")
    parser.add_argument("--out_dir", default="output/central_final", help="Thư mục lưu ĐÚNG 1 file wave_final / câu + manifest.jsonl")
    parser.add_argument("--dataset_name", default="Central_TTS_Final", help="Tên dataset ghi vào manifest.jsonl")
    parser.add_argument("--api_speed_min", type=float, default=0.92)
    parser.add_argument("--api_speed_max", type=float, default=1.12)
    parser.add_argument("--sleep_sec", type=float, default=0.25, help="Nghỉ giữa các lần gọi API tránh rate limit")
    parser.add_argument("--strict_unique_refs", action="store_true", help="Báo lỗi nếu số câu > số ref (mặc định sẽ xoay vòng đều danh sách ref)")
    parser.add_argument("--no_shuffle_refs", action="store_true", help="Giữ nguyên thứ tự ref thay vì xáo trộn ngẫu nhiên")
    parser.add_argument("--env_file", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent

    def _res(p_str: str) -> Optional[Path]:
        if not p_str:
            return None
        p = Path(p_str)
        return p if p.is_absolute() else (here / p).resolve()

    prompts_path = _res(args.prompts)
    assert prompts_path is not None and prompts_path.is_file(), f"Không tìm thấy file câu: {prompts_path}"

    prompts = load_prompts(prompts_path)
    refs = load_unique_refs(
        provider_name=args.provider,
        ref_dir=_res(args.ref_dir),
        ref_manifest_path=_res(args.ref_manifest),
        voices_arg=args.voices,
        voices_file=_res(args.voices_file),
        base_dir=here,
    )

    rng = np.random.default_rng(args.seed)
    if not args.no_shuffle_refs:
        order = rng.permutation(len(refs))
        refs = [refs[i] for i in order]

    if args.strict_unique_refs and len(refs) < len(prompts):
        raise ValueError(
            f"Không đủ ref! Có {len(prompts)} câu nhưng chỉ có {len(refs)} ref (đang bật --strict_unique_refs)."
        )

    out_dir = _res(args.out_dir)
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    # Resume support: preserve already-finished sentences & never reuse their refs
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    used_ref_ids = set()
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r.get("sample_id", ""))
            wav_p = out_dir / str(r.get("audio", ""))
            if sid and wav_p.is_file():
                existing_by_id[sid] = r
                used_ref_ids.add(str(r.get("speaker_id", "")))

    # Build shuffled deck of refs: uses every ref evenly (no repeat until deck finishes)
    deck = [r for r in refs if r["voice_id"] not in used_ref_ids]
    if not deck:
        deck = list(refs)
    ref_cursor = 0

    noise_dirs = [_res(d) for d in args.noise_dirs]
    ambient_bank = AmbientBank([d for d in noise_dirs if d is not None], sr=16000)
    provider = create_provider(args.provider, args.env_file or None)

    print(
        f"Bắt đầu luồng 1 câu -> 1 ref -> 1 wave_final | provider={args.provider} | "
        f"prompts={len(prompts)} | refs_available={len(refs)} | resumed={len(existing_by_id)}\n"
        f"Kho tạp âm ({len(ambient_bank.all_files)} file): "
        f"{dict((k, len(v)) for k, v in sorted(ambient_bank.groups.items()))}"
    )

    stats_speed: Counter[str] = Counter()
    stats_warp: Counter[str] = Counter()
    stats_layers: Counter[int] = Counter()
    final_rows: List[Dict[str, Any]] = []
    skipped = 0

    with manifest_path.open("a", encoding="utf-8") as mf:
        for item in tqdm(prompts, desc="1 Sentence -> 1 Ref -> 1 Final WAV"):
            sample_id = item["id"]
            if sample_id in existing_by_id:
                final_rows.append(existing_by_id[sample_id])
                continue

            if ref_cursor >= len(deck):
                if args.strict_unique_refs:
                    print(f"[WARN] Hết ref chưa dùng ở câu {sample_id}, dừng sớm.")
                    break
                # Reshuffle full ref pool for next balanced cycle
                deck = list(refs)
                if not args.no_shuffle_refs:
                    deck = [deck[i] for i in rng.permutation(len(deck))]
                ref_cursor = 0

            chosen_ref = deck[ref_cursor]
            ref_cursor += 1

            voice_id = chosen_ref["voice_id"]
            ref_audio = chosen_ref["ref_audio"] or None
            province = (
                chosen_ref["province_name"]
                if chosen_ref["province_name"] != "Central"
                else item["province_name"]
            )
            api_speed = round(float(rng.uniform(args.api_speed_min, args.api_speed_max)), 2)

            # Step A: Synthesize raw TTS strictly in memory (NO extra raw WAV saved!)
            try:
                tts_res = provider.synthesize(
                    text=item["tts_text"],
                    voice=voice_id,
                    speed=api_speed,
                    ref_audio=ref_audio,
                    target_sr=16000,
                )
                raw_audio, sr = tts_res.audio, tts_res.sample_rate
                if args.sleep_sec > 0 and args.provider != "vieneu_local":
                    time.sleep(args.sleep_sec)
            except Exception as exc:
                print(f"[WARN] Bỏ qua {sample_id} (ref={voice_id}) do lỗi TTS: {exc}")
                skipped += 1
                continue

            raw_dur = len(raw_audio) / max(1, sr)
            raw_rms = float(np.sqrt(np.mean(raw_audio * raw_audio) + 1e-12))
            if raw_dur < 0.35 or raw_dur > 28.0 or raw_rms < 1e-4 or not np.isfinite(raw_audio).all():
                print(f"[WARN] Bỏ qua {sample_id} (TTS lỗi: dur={raw_dur:.2f}s, rms={raw_rms:.5f})")
                skipped += 1
                continue

            # Step B: Process immediately into the SINGLE final WAV (random stretch + distortion + multi-noise)
            final_audio, aug_meta = augment_waveform(raw_audio, sr=sr, ambient_bank=ambient_bank, rng=rng)
            final_dur = len(final_audio) / sr
            if final_dur < 0.35 or final_dur > 29.5 or not np.isfinite(final_audio).all():
                skipped += 1
                continue

            # STRICT 1-SENTENCE -> 1 FINAL WAV ONLY
            final_wav_name = f"{sample_id}.wav"
            final_wav_path = out_dir / final_wav_name
            sf.write(str(final_wav_path), final_audio, sr, subtype="PCM_16")

            stats_speed[aug_meta["speed_mode"]] += 1
            stats_warp[aug_meta["warp_mode"]] += 1
            stats_layers[aug_meta["ambient_layers"]] += 1

            row = {
                "sample_id": sample_id,
                "dataset": args.dataset_name,
                "language": "Vietnamese",
                "region": "Central",
                "province_name": province,
                "speaker_id": voice_id,
                "group_id": f"{args.dataset_name}:{voice_id}:{sample_id}",
                "text": item["text"],
                "audio": final_wav_name,
                "duration_sec": round(final_dur, 3),
                "sample_rate": sr,
                "is_synthetic": True,
                "tts_provider": args.provider,
                "ref_used": ref_audio or voice_id,
                "api_speed": api_speed,
                "augment_params": aug_meta,
            }
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.flush()
            final_rows.append(row)

    total_hours = sum(r["duration_sec"] for r in final_rows) / 3600.0
    print(
        f"\nHOÀN TẤT! Tổng số file wave_final: {len(final_rows)} ({total_hours:.2f} giờ), bỏ qua: {skipped}.\n"
        f"  Đảm bảo 1 câu = 1 ref duy nhất = 1 file wave_final trong: {out_dir}\n"
        f"  Phân bổ tốc độ    : {dict(stats_speed)}\n"
        f"  Phân bổ méo giọng : {dict(stats_warp)}\n"
        f"  Phân bổ số tạp âm : {dict(sorted(stats_layers.items()))}\n"
        f"  Manifest chuẩn ASR: {manifest_path}"
    )


if __name__ == "__main__":
    main()
