#!/usr/bin/env python3
# coding: utf-8
"""Merge a LoRA adapter (and optional audio_tower.safetensors) into a standalone Qwen3-ASR model."""

import argparse
from pathlib import Path
import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from safetensors.torch import load_file


def merge_lora_checkpoint(
    base_model_path: str,
    adapter_dir: str,
    output_dir: str,
    revision: str = "",
    dtype: str = "bfloat16",
):
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    load_kwargs = {"dtype": torch_dtype, "device_map": "cpu"}
    if revision.strip() and not Path(base_model_path).is_dir():
        load_kwargs["revision"] = revision.strip()

    print(f"Loading base model: {base_model_path} (dtype={dtype})...")
    wrapper = Qwen3ASRModel.from_pretrained(base_model_path, **load_kwargs)
    model = wrapper.model
    processor = wrapper.processor

    adapter_path = Path(adapter_dir)
    audio_tower_file = adapter_path / "audio_tower.safetensors"
    if audio_tower_file.is_file():
        print(f"Applying Audio Tower weights from {audio_tower_file}...")
        audio_state = load_file(str(audio_tower_file))
        model_state = model.state_dict()
        applied = 0
        for k, v in audio_state.items():
            target_key = k
            if not target_key.startswith("thinker.") and f"thinker.{k}" in model_state:
                target_key = f"thinker.{k}"
            if target_key in model_state:
                model_state[target_key].copy_(v.to(torch_dtype))
                applied += 1
            else:
                print(f"Warning: key {k} ({target_key}) not found in base model")
        print(f"Applied {applied}/{len(audio_state)} Audio Tower tensors.")

    if (adapter_path / "adapter_config.json").is_file():
        print(f"Loading and merging LoRA adapter from {adapter_dir}...")
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        merged_model = peft_model.merge_and_unload()
    else:
        merged_model = model

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # Sanitize generation_config for transformers>=4.57 strict validation (do_sample=False with temperature=1e-6)
    gen_cfg = getattr(merged_model, "generation_config", None)
    if gen_cfg is not None and not getattr(gen_cfg, "do_sample", False):
        gen_cfg.temperature = None
        gen_cfg.top_p = None
        gen_cfg.top_k = None
    merged_model.save_pretrained(str(out_path), safe_serialization=True)
    processor.save_pretrained(str(out_path))
    print(f"Standalone merged model saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--revision", default="")
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    args = parser.parse_args()

    merge_lora_checkpoint(
        base_model_path=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        revision=args.revision,
        dtype=args.dtype,
    )
