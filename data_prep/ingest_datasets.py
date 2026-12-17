#!/usr/bin/env python3
# coding: utf-8
"""Inspect (`--survey`) and ingest heterogeneous multi-folder ASR datasets into
a single deduplicated Qwen3-ASR manifest JSONL compatible with `split_dataset.py`.

Designed specifically for messy multi-source archives where every subfolder has
a different structure:
- Subfolders with `.jsonl` or `.csv` manifests + `raw_audio/` or nested subdirs
- Pure noise/negative folders with raw `.wav`/`.flac`/`.mp3` and no manifest
- Mixed target formats (raw text or `language <Lang><asr_text>...`)
- Audio path resolution across manifest dir, `raw_audio/`, project root, and
  per-dataset recursive filename index fallback
- Automatic exclusion of known draft/unlabeled/held-out manifests
  (`don't use`, `draff`, `test_data`, `englishcorpus/meta.jsonl`, `korean_english`)
- Byte-level SHA-256 audio deduplication (prevents duplicates & conflicting labels)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


TARGET_RE = re.compile(r"^language (English|Vietnamese|None)<asr_text>(.*)$", re.DOTALL)
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
DEFAULT_EXCLUDE_MANIFEST_RE = r"(?i)(don't use|draff|test_data|(?:^|[/\\])englishcorpus[/\\]meta\.jsonl$)"
DEFAULT_NEGATIVE_HINTS = (
    "negative",
    "ambient_noise",
    "noise_free_sound",
    "noise_sound_bible",
    "silence",
)
GROUP_FIELDS = (
    "group_id", "speaker_id", "speaker", "video_id", "source_id",
    "session_id", "recording_id", "conversation_id",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fast_duration_sec(audio_path: Path) -> float:
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                rate = wf.getframerate()
                return round(wf.getnframes() / float(rate), 4) if rate > 0 else 0.0
        except Exception:
            pass
    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        return round(float(info.duration), 4)
    except Exception:
        return 0.0


def build_filename_index(folder: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS and "__MACOSX" not in p.parts:
            index.setdefault(p.name, p.resolve())
    return index


def resolve_audio_file(
    audio_raw: str,
    manifest_dir: Path,
    dataset_dir: Path,
    project_root: Path,
    name_index: Optional[Dict[str, Path]] = None,
) -> Optional[Path]:
    clean = (audio_raw or "").strip().replace("\\", "/")
    if not clean:
        return None
    base_name = Path(clean).name
    candidates = [
        Path(clean),
        manifest_dir / clean,
        manifest_dir / "raw_audio" / clean,
        manifest_dir / "raw_audio" / base_name,
        dataset_dir / clean,
        dataset_dir / "raw_audio" / base_name,
        project_root / clean,
        project_root / "data" / clean,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    if name_index and base_name in name_index:
        return name_index[base_name]
    return None


def infer_language_and_text(
    raw_text: str,
    dataset_name: str,
    row_lang: str,
    is_negative_dir: bool,
) -> Tuple[str, str, str]:
    text = " ".join((raw_text or "").strip().split())
    if is_negative_dir or row_lang == "None" or text == "language None<asr_text>":
        return "None", "negative", "language None<asr_text>"

    m = TARGET_RE.fullmatch(text)
    if m:
        lang, content = m.group(1), m.group(2).strip()
        if lang == "None":
            return "None", "negative", "language None<asr_text>"
        if not content:
            return lang, "speech", ""
        return lang, "speech", f"language {lang}<asr_text>{content}"

    if not text:
        return row_lang or "Vietnamese", "speech", ""

    ds_low = dataset_name.lower()
    if row_lang in ("English", "Vietnamese"):
        lang = row_lang
    elif any(k in ds_low for k in ("librispeech", "english_everyday", "englishcorpus", "short_en", "korean_english", "audio_mdd")):
        lang = "English"
    else:
        lang = "Vietnamese"
    return lang, "speech", f"language {lang}<asr_text>{text}"


def infer_group_id(dataset: str, item: Dict[str, Any], audio_path: Path, digest: str) -> str:
    for field in GROUP_FIELDS:
        val = item.get(field)
        if val is not None and str(val).strip():
            return f"{dataset}:{field}:{str(val).strip()}"
    if dataset == "audio_MDD":
        m = re.search(r"(?:^|_)S(\d+)(?:_|$)", audio_path.stem, re.I)
        if m:
            return f"{dataset}:speaker:S{int(m.group(1)):04d}"
    return f"{dataset}:row:{digest[:16]}"


def infer_negative_type(item: Dict[str, Any], dataset: str, audio_name: str, sample_type: str) -> str:
    if sample_type != "negative":
        return ""
    explicit = item.get("negative_type")
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    stem = f"{dataset}_{Path(audio_name).stem}".casefold()
    for neg_type, pattern in (
        ("silence", r"silence|silent|digital_zero"),
        ("crowd", r"crowd|babble"),
        ("music", r"music"),
        ("room_tone", r"room[_ -]?tone|roomtone"),
        ("noise", r"noise|ambient|sound_bible|free_sound"),
    ):
        if re.search(pattern, stem):
            return neg_type
    return dataset.lower()


def survey_root(input_root: Path) -> None:
    print(f"=== SURVEYING DATASET ROOT: {input_root} ===")
    subdirs = sorted(p for p in input_root.iterdir() if p.is_dir() and p.name != "__MACOSX")
    top_files = sorted(p for p in input_root.iterdir() if p.is_file() and not p.name.startswith("."))
    if top_files:
        print(f"Top-level files: {[p.name for p in top_files]}")

    for sub in subdirs:
        exts = Counter()
        manifests = []
        for p in sub.rglob("*"):
            if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._") or p.name == ".DS_Store":
                continue
            ext = p.suffix.lower()
            exts[ext] += 1
            if ext in {".jsonl", ".csv", ".tsv", ".parquet"}:
                manifests.append(p.relative_to(sub).as_posix())
        audio_total = sum(exts[e] for e in AUDIO_EXTS)
        print(f"\n[{sub.name}] audio_files={audio_total} | exts={dict(exts)}")
        print(f"  manifests ({len(manifests)}): {manifests[:8]}")
        for m_rel in manifests[:2]:
            mp = sub / m_rel
            if mp.suffix.lower() in {".jsonl", ".csv"}:
                try:
                    first_line = next(line.strip() for line in mp.open("r", encoding="utf-8-sig") if line.strip())
                    print(f"  sample ({m_rel}): {first_line[:200]}")
                except Exception as exc:
                    print(f"  sample ({m_rel}): <unreadable: {exc}>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", nargs="+", required=True, help="One or more root folders or manifest files to ingest")
    parser.add_argument("--output_jsonl", default="data/manifest_ingested.jsonl")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--survey", action="store_true", help="Only inspect subfolder structures and print summary")
    parser.add_argument(
        "--exclude_dirs",
        nargs="*",
        default=["korean_english"],
        help="Subfolder names to skip (e.g. held-out test sets)",
    )
    parser.add_argument("--exclude_manifest_regex", default=DEFAULT_EXCLUDE_MANIFEST_RE)
    parser.add_argument("--min_duration", type=float, default=0.25)
    parser.add_argument("--max_duration", type=float, default=30.0)
    args = parser.parse_args()

    if args.survey:
        for root_str in args.input_root:
            p = Path(root_str).resolve()
            if p.is_dir():
                survey_root(p)
        return

    project_root = Path(args.project_root).resolve()
    exclude_set = {d.lower() for d in args.exclude_dirs}
    exclude_re = re.compile(args.exclude_manifest_regex) if args.exclude_manifest_regex else None

    candidates: List[Dict[str, Any]] = []
    stats = Counter()
    per_dataset = Counter()

    def process_manifest(manifest_path: Path, dataset_name: str, dataset_dir: Path, name_index: Dict[str, Path]) -> int:
        is_neg_dir = any(h in dataset_name.lower() for h in DEFAULT_NEGATIVE_HINTS)
        count_added = 0
        if manifest_path.suffix.lower() == ".csv":
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
                raw_items = list(csv.DictReader(f))
        else:
            raw_items = []
            with manifest_path.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        raw_items.append(json.loads(line))
                    except json.JSONDecodeError:
                        stats["bad_json"] += 1

        for item in raw_items:
            audio_raw = item.get("audio") or item.get("audio_path") or item.get("file") or ""
            audio_abs = resolve_audio_file(audio_raw, manifest_path.parent, dataset_dir, project_root, name_index)
            if audio_abs is None:
                stats["missing_audio"] += 1
                continue

            raw_text = item.get("text") or item.get("transcript") or ""
            row_lang = (item.get("language") or "").strip()
            lang, sample_type, formatted_text = infer_language_and_text(raw_text, dataset_name, row_lang, is_neg_dir)
            if not formatted_text:
                stats["empty_transcript"] += 1
                continue

            dur = float(item.get("duration") or item.get("duration_sec") or 0.0)
            if dur <= 0:
                dur = fast_duration_sec(audio_abs)
            if dur <= 0 or dur < args.min_duration or dur > args.max_duration:
                stats["duration_filtered"] += 1
                continue

            digest = (item.get("audio_sha256") or "").strip() or sha256_file(audio_abs)
            try:
                rel_audio = audio_abs.relative_to(project_root).as_posix()
            except ValueError:
                rel_audio = audio_abs.as_posix()

            region = (item.get("region") or "").strip()
            if not region:
                region = "None" if lang == "None" else ("general_en" if lang == "English" else "standard")

            candidates.append(
                {
                    "audio": rel_audio,
                    "text": formatted_text,
                    "dataset": (item.get("dataset") or dataset_name).strip(),
                    "language": lang,
                    "sample_type": sample_type,
                    "group_id": infer_group_id(dataset_name, item, audio_abs, digest),
                    "negative_type": infer_negative_type(item, dataset_name, audio_abs.name, sample_type),
                    "duration": round(dur, 4),
                    "audio_sha256": digest,
                    "region": region,
                    "source_split": (item.get("source_split") or manifest_path.stem).strip(),
                }
            )
            count_added += 1
        return count_added

    for root_str in args.input_root:
        src = Path(root_str).resolve()
        if src.is_file() and src.suffix.lower() in {".jsonl", ".csv"}:
            n = process_manifest(src, src.stem, src.parent, {})
            print(f"[Manifest] {src.name} -> {n} candidate rows")
            continue

        if not src.is_dir():
            print(f"[Warn] Path not found: {src}")
            continue

        subdirs = sorted(p for p in src.iterdir() if p.is_dir() and p.name != "__MACOSX")
        if not subdirs:
            subdirs = [src]

        for sub in subdirs:
            if sub.name.lower() in exclude_set:
                print(f"[Skip excluded dir] {sub.name}")
                continue

            manifests = sorted(
                p
                for p in sub.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {".jsonl", ".csv"}
                and "__MACOSX" not in p.parts
                and not p.name.startswith("._")
                and (exclude_re is None or not exclude_re.search(str(p.relative_to(src))))
            )

            name_index = build_filename_index(sub)
            if manifests:
                sub_count = 0
                for mf in manifests:
                    sub_count += process_manifest(mf, sub.name, sub, name_index)
                print(f"[Ingested dir] {sub.name} ({len(manifests)} manifests) -> {sub_count} candidate rows")
            elif any(h in sub.name.lower() for h in DEFAULT_NEGATIVE_HINTS):
                # Pure noise folder with no manifest -> auto-label as negative non-speech
                neg_count = 0
                for audio_abs in sorted(name_index.values()):
                    dur = fast_duration_sec(audio_abs)
                    if dur < args.min_duration or dur > args.max_duration:
                        stats["duration_filtered"] += 1
                        continue
                    digest = sha256_file(audio_abs)
                    try:
                        rel_audio = audio_abs.relative_to(project_root).as_posix()
                    except ValueError:
                        rel_audio = audio_abs.as_posix()
                    candidates.append(
                        {
                            "audio": rel_audio,
                            "text": "language None<asr_text>",
                            "dataset": sub.name,
                            "language": "None",
                            "sample_type": "negative",
                            "group_id": f"{sub.name}:row:{digest[:16]}",
                            "negative_type": infer_negative_type({}, sub.name, audio_abs.name, "negative"),
                            "duration": round(dur, 4),
                            "audio_sha256": digest,
                            "region": "None",
                            "source_split": "raw_noise_dir",
                        }
                    )
                    neg_count += 1
                print(f"[Ingested noise dir] {sub.name} (no manifest) -> {neg_count} negative rows")
            else:
                print(f"[Warn] {sub.name}: no eligible .jsonl/.csv manifest found (audio files={len(name_index)}) — check with --survey!")

    # Byte-level SHA-256 deduplication & conflicting-label removal
    by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_hash[row["audio_sha256"]].append(row)

    final_rows: List[Dict[str, Any]] = []
    for dupes in by_hash.values():
        unique_texts = {r["text"] for r in dupes}
        if len(unique_texts) > 1:
            stats["conflicting_duplicate_audio"] += len(dupes)
            continue
        # Prefer row with explicit regional metadata (e.g. Central/North/South over standard)
        best = next((r for r in dupes if r["region"] in ("Central", "North", "South")), dupes[0])
        final_rows.append(best)
        per_dataset[best["dataset"]] += 1
        if len(dupes) > 1:
            stats["exact_duplicate_audio_removed"] += len(dupes) - 1

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_hours = round(sum(r["duration"] for r in final_rows) / 3600.0, 2)
    print("\n=== FINAL INGEST SUMMARY ===")
    print(f"Candidates before dedup : {len(candidates)}")
    print(f"Final deduplicated rows : {len(final_rows)} ({total_hours} hours)")
    print(f"By dataset              : {json.dumps(dict(sorted(per_dataset.items())), indent=2)}")
    print(f"By region               : {json.dumps(dict(sorted(Counter(r['region'] for r in final_rows).items())), indent=2)}")
    print(f"By language             : {json.dumps(dict(sorted(Counter(r['language'] for r in final_rows).items())), indent=2)}")
    print(f"Filtered / Deduplicated : {json.dumps(dict(stats), indent=2)}")
    print(f"Output manifest         : {out_path}")


if __name__ == "__main__":
    main()
