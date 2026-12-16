#!/usr/bin/env python3
"""Merge a Qwen3-ASR LoRA adapter and run qualitative transcriptions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument(
        "--base_revision",
        default="",
        help="Exact Hugging Face revision; defaults to the adapter experiment manifest",
    )
    parser.add_argument("--adapter", default="/workspace/lora_qwen3asr/final_adapter")
    parser.add_argument("--merged_model", default="/workspace/lora_qwen3asr/merged_model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("audio", nargs="*", help="Optional WAV files for a qualitative check")
    return parser.parse_args()


def adapter_base_revision(adapter_path: Path) -> str:
    manifest_path = adapter_path / "experiment_manifest.json"
    if not manifest_path.is_file():
        return ""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest.get("resolved_revision") or manifest.get("requested_revision") or ""


def merged_model_is_complete(merged_path: Path) -> bool:
    """Return true only for a merge that reached our final manifest write."""
    has_weights = any(merged_path.glob("*.safetensors"))
    return (
        (merged_path / "config.json").is_file()
        and (merged_path / "merge_manifest.json").is_file()
        and has_weights
    )


def make_generation_config_saveable(model: torch.nn.Module) -> None:
    """Remove a Qwen sampling option that is invalid for greedy decoding.

    The upstream checkpoint currently combines ``do_sample=False`` with
    ``temperature=1e-6``. Transformers can load that configuration but recent
    releases reject it under the strict validation used by ``save_pretrained``.
    Temperature has no effect during greedy decoding, so clearing it preserves
    the model's intended inference behavior.
    """
    generation_config = getattr(model, "generation_config", None)
    if (
        generation_config is not None
        and not generation_config.do_sample
        and generation_config.temperature is not None
    ):
        print(
            "Clearing generation_config.temperature because do_sample=False "
            "(required by Transformers strict save validation)"
        )
        generation_config.temperature = None


def merge_adapter(
    base_model: str,
    base_revision: str,
    adapter_path: Path,
    merged_path: Path,
) -> None:
    if merged_model_is_complete(merged_path):
        print(f"Using existing merged model: {merged_path}")
        return
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No PEFT adapter_config.json under {adapter_path}")
    merged_path.mkdir(parents=True, exist_ok=True)
    revision = base_revision or adapter_base_revision(adapter_path)
    print(f"Loading base model on CPU: {base_model} (revision={revision or 'default'})")
    load_kwargs = {"revision": revision} if revision else {}
    wrapper = Qwen3ASRModel.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        **load_kwargs,
    )
    processor = wrapper.processor
    peft_model = PeftModel.from_pretrained(wrapper.model, str(adapter_path), is_trainable=False)
    merged_model = peft_model.merge_and_unload(safe_merge=True)
    make_generation_config_saveable(merged_model)
    merged_model.save_pretrained(merged_path, safe_serialization=True)
    processor.save_pretrained(merged_path)

    source_manifest = adapter_path / "experiment_manifest.json"
    if source_manifest.is_file():
        (merged_path / "experiment_manifest.json").write_text(
            source_manifest.read_text(encoding="utf-8"), encoding="utf-8"
        )
    merge_manifest = {
        "base_model": base_model,
        "base_revision": revision or None,
        "adapter": str(adapter_path),
        "merge_dtype": "torch.bfloat16",
        "safe_merge": True,
    }
    (merged_path / "merge_manifest.json").write_text(
        json.dumps(merge_manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved merged model and processor: {merged_path}")


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter).resolve()
    merged = Path(args.merged_model).resolve()
    merge_adapter(args.base_model, args.base_revision, adapter, merged)
    if not args.audio:
        print("Merge complete. Pass WAV paths as positional arguments to transcribe them.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this inference check")

    asr = Qwen3ASRModel.from_pretrained(
        str(merged),
        dtype=torch.bfloat16,
        device_map=args.device,
        max_inference_batch_size=1,
        max_new_tokens=args.max_new_tokens,
    )
    for audio_path in args.audio:
        path = Path(audio_path).resolve()
        if not path.is_file():
            print(f"SKIP missing file: {path}")
            continue
        # language=None matches the intended bilingual production behavior and
        # lets silence produce an empty language/text result.
        result = asr.transcribe(audio=str(path), language=None)[0]
        print(json.dumps({
            "audio": str(path),
            "detected_language": result.language,
            "text": result.text,
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
