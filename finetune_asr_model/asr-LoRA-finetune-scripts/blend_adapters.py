#!/usr/bin/env python3
# coding: utf-8
"""Blend / Interpolate two LoRA adapters using Task Arithmetic / Linear Weight Merging.

This preserves prior benchmarks (English WER, no-speech rejection) while absorbing
improvements on new Vietnamese dialect speech.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter_base",
        required=True,
        help="Path to original/base LoRA adapter (e.g. lora_qwen3asr_v36/final_adapter)",
    )
    parser.add_argument(
        "--adapter_new",
        required=True,
        help="Path to continued LoRA adapter trained on new dataset",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="Weight for new adapter (1 - alpha for base adapter). Range: 0.0 to 1.0 (recommended: 0.5 - 0.7)",
    )
    parser.add_argument(
        "--output_dir",
        default="continued_finetune_v37/blended_adapter",
        help="Where to save the blended LoRA adapter",
    )
    return parser.parse_args()


def blend_weights(base_file: Path, new_file: Path, alpha: float) -> dict[str, torch.Tensor]:
    print(f"Loading base adapter: {base_file}")
    base_tensors = load_file(str(base_file))
    print(f"Loading new adapter:  {new_file}")
    new_tensors = load_file(str(new_file))

    blended = {}
    missing_in_new = 0
    missing_in_base = 0

    all_keys = sorted(set(base_tensors.keys()) | set(new_tensors.keys()))
    print(f"Total LoRA parameter keys to blend: {len(all_keys)}")

    for key in all_keys:
        if key in base_tensors and key in new_tensors:
            t_base = base_tensors[key].to(torch.float32)
            t_new = new_tensors[key].to(torch.float32)
            # Linear interpolation / Task Arithmetic
            t_blended = (1.0 - alpha) * t_base + alpha * t_new
            blended[key] = t_blended.to(base_tensors[key].dtype)
        elif key in base_tensors:
            blended[key] = base_tensors[key]
            missing_in_new += 1
        else:
            blended[key] = new_tensors[key]
            missing_in_base += 1

    if missing_in_new or missing_in_base:
        print(f"Note: {missing_in_new} keys only in base, {missing_in_base} keys only in new adapter.")
    return blended


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError("--alpha must be between 0.0 and 1.0")

    base_dir = Path(args.adapter_base).resolve()
    new_dir = Path(args.adapter_new).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_st = base_dir / "adapter_model.safetensors"
    new_st = new_dir / "adapter_model.safetensors"

    if not base_st.is_file():
        raise FileNotFoundError(f"Missing {base_st}")
    if not new_st.is_file():
        raise FileNotFoundError(f"Missing {new_st}")

    blended_tensors = blend_weights(base_st, new_st, args.alpha)
    out_st = out_dir / "adapter_model.safetensors"
    save_file(blended_tensors, str(out_st))
    print(f"Saved blended safetensors to {out_st}")

    # Copy config and tokenizer files from new_dir (or base_dir)
    for fname in [
        "adapter_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "special_tokens_map.json",
        "added_tokens.json",
    ]:
        src = new_dir / fname if (new_dir / fname).is_file() else base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    # Save blending metadata
    manifest = {
        "method": "linear_task_arithmetic",
        "adapter_base": str(base_dir),
        "adapter_new": str(new_dir),
        "alpha_new": args.alpha,
        "alpha_base": round(1.0 - args.alpha, 4),
        "keys_blended": len(blended_tensors),
    }
    (out_dir / "blend_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Blended adapter created successfully at: {out_dir}")
    print(f"Weights ratio: {manifest['alpha_base']*100}% Base + {manifest['alpha_new']*100}% New")


if __name__ == "__main__":
    main()

