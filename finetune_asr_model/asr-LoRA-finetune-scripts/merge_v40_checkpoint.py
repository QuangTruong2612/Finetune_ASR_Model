#!/usr/bin/env python3
# coding: utf-8
"""Merge Audio Tower + LoRA weights into a standalone Qwen3ASRModel directory."""

import argparse
from pathlib import Path
import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from safetensors.torch import load_file


def merge_v40(
    base_model_path: str,
    adapter_dir: str,
    output_dir: str,
    revision: str = "7278e1e70fe206f11671096ffdd38061171dd6e5",
    dtype: str = "bfloat16",
):
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    print(f"Loading base model: {base_model_path} (dtype={dtype})...")
    wrapper = Qwen3ASRModel.from_pretrained(
        base_model_path,
        revision=revision,
        dtype=torch_dtype,
        device_map="cpu",
    )
    model = wrapper.model
    processor = wrapper.processor

    adapter_path = Path(adapter_dir)
    audio_tower_file = adapter_path / "audio_tower.safetensors"
    if audio_tower_file.is_file():
        print(f"Loading unfrozen Audio Tower weights from {audio_tower_file}...")
        audio_state = load_file(str(audio_tower_file))
        # Strip thinker.audio_tower. or adjust prefix to match model state_dict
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
                print(f"Warning: Key {k} ({target_key}) not found in model state_dict")
        print(f"Applied {applied}/{len(audio_state)} Audio Tower tensors to base model.")

    if (adapter_path / "adapter_model.safetensors").is_file() or (adapter_path / "adapter_config.json").is_file():
        print(f"Loading LoRA weights from {adapter_dir}...")
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        print("Merging LoRA into LLM Decoder layers...")
        merged_model = peft_model.merge_and_unload()
    else:
        merged_model = model

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged standalone model to {output_dir}...")
    merged_model.save_pretrained(str(out_path), safe_serialization=True)
    processor.save_pretrained(str(out_path))
    print(f"Model successfully merged and saved to {output_dir}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--revision", default="7278e1e70fe206f11671096ffdd38061171dd6e5")
    parser.add_argument("--adapter_dir", default="/workspace/Finetune_ASR/final_adapter")
    parser.add_argument("--output_dir", default="/workspace/Finetune_ASR/merged_v40_model")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    merge_v40(
        base_model_path=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        revision=args.revision,
        dtype=args.dtype,
    )
