#!/usr/bin/env python3
# coding: utf-8
"""General-purpose LoRA SFT script for Qwen3-ASR models (1.7B / 0.6B).

Supports two training modes:
1. Pure LoRA (default): applies LoRA on LLM Decoder (--lora_scope decoder) or
   both Audio Tower & LLM Decoder (--lora_scope both).
2. Unfrozen Audio Tower + LoRA Decoder (--unfreeze_audio_tower --lora_scope decoder):
   full-tunes 100% of Audio Tower with a dedicated --audio_tower_lr while training
   LoRA on the LLM Decoder, saving both adapter_model.safetensors and
   audio_tower.safetensors at every checkpoint and final export.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from qwen_asr import Qwen3ASRModel
from safetensors.torch import load_file, save_file
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments, set_seed


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
DECODER_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
AUDIO_LEAVES = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}


def patch_outer_forward(model: torch.nn.Module) -> None:
    """Route Trainer's forward call to model.thinker.forward."""
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError("Incompatible qwen-asr model: missing model.thinker.forward")

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        input_features=None,
        feature_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        return self.thinker.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            labels=labels,
            **kwargs,
        )

    cls.forward = forward
    cls._forward_patched = True


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    candidates = []
    if os.path.isdir(output_dir):
        for name in os.listdir(output_dir):
            match = _CKPT_RE.match(name)
            if match and os.path.isdir(os.path.join(output_dir, name)):
                candidates.append((int(match.group(1)), os.path.join(output_dir, name)))
    return max(candidates)[1] if candidates else None


def resolve_audio_path(path: str, project_root: str = "") -> str:
    if os.path.isabs(path) and os.path.exists(path):
        return path
    if os.path.exists(path):
        return path
    if project_root:
        candidate = os.path.join(project_root, path)
        if os.path.exists(candidate):
            return candidate
    for alt in (os.path.abspath(path), os.path.abspath(os.path.join("..", path))):
        if os.path.exists(alt):
            return alt
    return path


def load_audio(path: str, sr: int = 16000, project_root: str = ""):
    resolved = resolve_audio_path(path, project_root)
    waveform, _ = librosa.load(resolved, sr=sr, mono=True)
    if waveform.size == 0:
        raise ValueError(f"Decoded empty audio: {path}")
    return waveform


def build_prefix_messages(prompt: str, audio_array):
    return [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": audio_array}]},
    ]


def make_preprocess_fn_prefix_only(processor):
    def preprocess(example: Dict[str, Any]) -> Dict[str, Any]:
        prompt = example.get("prompt", "")
        prefix_messages = build_prefix_messages(prompt, None)
        prefix_text = processor.apply_chat_template(
            [prefix_messages], add_generation_prompt=True, tokenize=False
        )[0]
        return {
            "prompt": prompt,
            "audio": example["audio"],
            "target": example["text"],
            "prefix_text": prefix_text,
            "sample_type": example.get("sample_type", "speech"),
            "negative_type": example.get("negative_type", ""),
            "duration": example.get("duration", 0.0),
        }

    return preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000
    project_root: str = ""

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio_paths = [feature["audio"] for feature in features]
        prefix_texts = [feature["prefix_text"] for feature in features]
        targets = [feature["target"] for feature in features]
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [prefix + target + eos for prefix, target in zip(prefix_texts, targets)]
        audios = [load_audio(path, self.sampling_rate, self.project_root) for path in audio_paths]

        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        prefix_lengths = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        full_attention_mask = full_inputs["attention_mask"].bool()
        for index, prefix_length in enumerate(prefix_lengths):
            token_positions = full_attention_mask[index].nonzero(as_tuple=False).flatten()
            prefix_length = int(prefix_length)
            if prefix_length > token_positions.numel():
                raise RuntimeError(
                    f"Prefix length {prefix_length} exceeds full token length "
                    f"{token_positions.numel()} for {audio_paths[index]}"
                )
            labels[index, token_positions[:prefix_length]] = -100
        labels[~full_attention_mask] = -100
        full_inputs["labels"] = labels
        return full_inputs


def extract_and_save_audio_tower(model: torch.nn.Module, destination_dir: str | Path) -> None:
    dest = Path(destination_dir)
    dest.mkdir(parents=True, exist_ok=True)
    audio_state = {}
    for k, v in model.state_dict().items():
        if "audio_tower" in k and "lora_" not in k:
            clean_k = k
            if clean_k.startswith("base_model.model."):
                clean_k = clean_k[len("base_model.model."):]
            audio_state[clean_k] = v.detach().cpu().to(torch.bfloat16)
    save_path = dest / "audio_tower.safetensors"
    save_file(audio_state, str(save_path))
    print(f"[SaveAudioTower] Saved {len(audio_state)} tensors to {save_path}")


class SaveAudioTowerCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if checkpoint_dir.is_dir() and "model" in kwargs:
            extract_and_save_audio_tower(kwargs["model"], checkpoint_dir)


class Qwen3ASRLoRATrainer(Trainer):
    def __init__(self, *args, audio_tower_lr: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.audio_tower_lr = audio_tower_lr

    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for key, value in list(inputs.items()):
                if torch.is_tensor(value) and value.is_floating_point():
                    inputs[key] = value.to(dtype=model_dtype)
        return inputs

    def create_optimizer(self):
        if self.optimizer is None:
            audio_decay, audio_no_decay = [], []
            lora_decay, lora_no_decay = [], []
            no_decay_terms = ("bias", "layernorm", "layer_norm", "rmsnorm", "norm")

            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                is_no_decay = p.ndim < 2 or any(t in name.lower() for t in no_decay_terms)
                if "audio_tower" in name and "lora_" not in name:
                    (audio_no_decay if is_no_decay else audio_decay).append(p)
                else:
                    (lora_no_decay if is_no_decay else lora_decay).append(p)

            audio_lr = self.audio_tower_lr if self.audio_tower_lr > 0 else self.args.learning_rate
            lora_lr = self.args.learning_rate

            groups = []
            if audio_decay:
                groups.append({"params": audio_decay, "lr": audio_lr, "weight_decay": self.args.weight_decay})
            if audio_no_decay:
                groups.append({"params": audio_no_decay, "lr": audio_lr, "weight_decay": 0.0})
            if lora_decay:
                groups.append({"params": lora_decay, "lr": lora_lr, "weight_decay": self.args.weight_decay})
            if lora_no_decay:
                groups.append({"params": lora_no_decay, "lr": lora_lr, "weight_decay": 0.0})

            use_fused = torch.cuda.is_available()
            self.optimizer = torch.optim.AdamW(
                groups,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                fused=use_fused,
            )
            print(
                f"[Optimizer] AdamW(fused={use_fused}): "
                f"audio_tower={len(audio_decay) + len(audio_no_decay)} tensors (lr={audio_lr}), "
                f"lora={len(lora_decay) + len(lora_no_decay)} tensors (lr={lora_lr})"
            )
        return self.optimizer


def select_lora_targets(model: torch.nn.Module, scope: str = "decoder") -> list[str]:
    selected = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_decoder = name.startswith("thinker.model.layers.") and leaf in DECODER_LEAVES
        is_audio = "audio_tower" in name and leaf in AUDIO_LEAVES
        if scope == "decoder" and is_decoder:
            selected.append(name)
        elif scope == "both" and (is_decoder or is_audio):
            selected.append(name)
    if not selected:
        raise RuntimeError(f"No LoRA target modules found for scope={scope}.")
    return selected


def trainable_summary(model: torch.nn.Module, allowed_targets: list[str]) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n)
    audio_params = sum(
        p.numel() for n, p in model.named_parameters() if p.requires_grad and "audio_tower" in n and "lora_" not in n
    )
    if trainable == 0:
        raise RuntimeError("Zero trainable parameters configured.")
    actual_targets = set(getattr(model.base_model, "targeted_module_names", []))
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "lora_parameters": lora_params,
        "audio_tower_unfrozen_parameters": audio_params,
        "trainable_percent": round(100.0 * trainable / total, 4),
        "target_module_count": len(actual_targets) if actual_targets else len(allowed_targets),
    }


def package_versions() -> dict[str, str]:
    result = {}
    for package in ("torch", "qwen-asr", "transformers", "peft", "datasets", "accelerate", "librosa"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="Qwen/Qwen3-ASR-1.7B", help="HF repo ID or local model directory")
    parser.add_argument("--model_revision", default="", help="Optional HF revision commit hash")
    parser.add_argument("--init_adapter", default="", help="Optional existing PEFT adapter for continued fine-tuning")
    parser.add_argument("--init_audio_tower", default="", help="Optional path to initial audio_tower.safetensors")
    parser.add_argument("--project_root", default=".", help="Root directory for resolving relative audio paths")
    parser.add_argument("--attn_implementation", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa")

    parser.add_argument("--train_file", required=True, help="Path to train JSONL manifest")
    parser.add_argument("--eval_file", default="", help="Optional path to validation JSONL manifest")
    parser.add_argument("--output_dir", default="./outputs/lora_checkpoints")
    parser.add_argument("--final_adapter_dir", default="./outputs/final_adapter")
    parser.add_argument("--sr", type=int, default=16000)

    # LoRA & architecture settings
    parser.add_argument("--lora_scope", choices=("decoder", "both"), default="decoder")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--unfreeze_audio_tower",
        action="store_true",
        help="Full-tune 100% of Audio Tower alongside LoRA Decoder (use with --lora_scope decoder)",
    )

    # Hyperparameters
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_acc", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for LoRA parameters")
    parser.add_argument("--audio_tower_lr", type=float, default=1.5e-5, help="Learning rate for unfrozen Audio Tower")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    # Runtime & checkpointing
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=int, choices=(0, 1), default=1)
    parser.add_argument("--persistent_workers", type=int, choices=(0, 1), default=1)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--max_eval_samples", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--resume_from", default="")
    parser.add_argument("--resume", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max_steps", type=int, default=-1, help="Positive integer for smoke tests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")
    if not Path(args.train_file).is_file():
        raise FileNotFoundError(args.train_file)
    if args.unfreeze_audio_tower and args.lora_scope == "both":
        raise ValueError("Do not combine --unfreeze_audio_tower with --lora_scope both; use --lora_scope decoder.")

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)} | dtype={dtype}")

    load_kwargs: Dict[str, Any] = {
        "dtype": dtype,
        "device_map": None,
        "attn_implementation": args.attn_implementation,
    }
    if args.model_revision.strip() and not Path(args.model_path).is_dir():
        load_kwargs["revision"] = args.model_revision.strip()

    print(f"Loading model from: {args.model_path}")
    wrapper = Qwen3ASRModel.from_pretrained(args.model_path, **load_kwargs)
    model = wrapper.model
    processor = wrapper.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "thinker") and hasattr(model.thinker.config, "use_cache"):
        model.thinker.config.use_cache = False

    if args.init_audio_tower and Path(args.init_audio_tower).is_file():
        print(f"Loading initial audio tower weights from {args.init_audio_tower}...")
        tower_weights = load_file(args.init_audio_tower)
        missing, unexpected = model.load_state_dict(tower_weights, strict=False)
        print(f"Audio tower loaded: {len(tower_weights)} tensors (missing={len(missing)}, unexpected={len(unexpected)})")

    initial_adapter = args.init_adapter.strip()
    if initial_adapter:
        print(f"Loading existing LoRA adapter from {initial_adapter}...")
        model = PeftModel.from_pretrained(model, initial_adapter, is_trainable=True)
        active_adapter = model.active_adapter if isinstance(model.active_adapter, str) else "default"
        lora_config = model.peft_config[active_adapter]
        target_modules = sorted(getattr(model.base_model, "targeted_module_names", [])) or select_lora_targets(
            model, args.lora_scope
        )
    else:
        target_modules = select_lora_targets(model, args.lora_scope)
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)

    if args.unfreeze_audio_tower:
        for name, param in model.named_parameters():
            if "audio_tower" in name and "lora_" not in name:
                param.requires_grad = True

    parameter_summary = trainable_summary(model, target_modules)
    model.print_trainable_parameters()
    print(json.dumps(parameter_summary, indent=2))

    # Load & preprocess dataset
    data_files: Dict[str, str] = {"train": args.train_file}
    if args.eval_file and Path(args.eval_file).is_file():
        data_files["validation"] = args.eval_file
    raw_dataset = load_dataset("json", data_files=data_files)
    dataset = raw_dataset.map(make_preprocess_fn_prefix_only(processor), num_proc=1)
    keep = {"prompt", "audio", "target", "prefix_text", "sample_type", "negative_type", "duration"}
    for split in dataset:
        removable = [col for col in dataset[split].column_names if col not in keep]
        if removable:
            dataset[split] = dataset[split].remove_columns(removable)

    if args.max_train_samples > 0 and len(dataset["train"]) > args.max_train_samples:
        dataset["train"] = dataset["train"].shuffle(seed=args.seed).select(range(args.max_train_samples))

    if "validation" in dataset and args.max_eval_samples > 0 and len(dataset["validation"]) > args.max_eval_samples:
        shuffled_eval = dataset["validation"].shuffle(seed=args.seed)
        negative_indices = [i for i, row in enumerate(shuffled_eval) if row.get("sample_type") == "negative"]
        speech_indices = [i for i, row in enumerate(shuffled_eval) if row.get("sample_type") != "negative"]
        neg_budget = min(len(negative_indices), max(1, round(args.max_eval_samples * 0.1))) if negative_indices else 0
        selected_eval = negative_indices[:neg_budget] + speech_indices[: args.max_eval_samples - neg_budget]
        random.Random(args.seed).shuffle(selected_eval)
        dataset["validation"] = shuffled_eval.select(selected_eval)

    collator = DataCollatorForQwen3ASRFinetuning(processor, args.sr, args.project_root)

    # Preflight verification
    preflight_rows = [dataset["train"][0]]
    for row in dataset["train"]:
        if row.get("sample_type") == "negative":
            preflight_rows.append(row)
            break
    preflight = collator(preflight_rows)
    supervised_counts = (preflight["labels"] != -100).sum(dim=1).tolist()
    if any(c <= 0 for c in supervised_counts):
        raise RuntimeError(f"Preflight found row with zero supervised labels: {supervised_counts}")
    print(f"Preflight supervised tokens per row: {supervised_counts}")
    del preflight

    has_eval = "validation" in dataset and len(dataset["validation"]) > 0
    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_acc,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.log_steps,
        logging_first_step=True,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=bool(args.pin_memory),
        dataloader_persistent_workers=bool(args.persistent_workers and args.num_workers > 0),
        dataloader_prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_safetensors=True,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=args.eval_steps,
        do_eval=has_eval,
        bf16=use_bf16,
        fp16=not use_bf16,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to="none",
        load_best_model_at_end=False,
        seed=args.seed,
        data_seed=args.seed,
    )

    n_train = len(dataset["train"])
    optimizer_steps = (
        args.max_steps if args.max_steps > 0 else math.ceil(n_train / (args.batch_size * args.grad_acc) * args.epochs)
    )
    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": "unfrozen_audio_tower_lora" if args.unfreeze_audio_tower else f"lora_{args.lora_scope}",
        "cli_args": vars(args),
        "base_model": args.model_path,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "packages": package_versions(),
        "gpu": torch.cuda.get_device_name(0),
        "dtype": str(dtype),
        "parameter_summary": parameter_summary,
        "lora_config": lora_config.to_dict(),
        "n_train": n_train,
        "n_validation": len(dataset["validation"]) if has_eval else 0,
        "effective_batch_size": args.batch_size * args.grad_acc,
        "estimated_optimizer_steps": optimizer_steps,
    }

    callbacks = [SaveAudioTowerCallback()] if args.unfreeze_audio_tower else []
    trainer = Qwen3ASRLoRATrainer(
        model=model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        data_collator=collator,
        processing_class=processor,
        callbacks=callbacks,
        audio_tower_lr=args.audio_tower_lr,
    )

    resume_from = args.resume_from.strip()
    if not resume_from and args.resume:
        resume_from = find_latest_checkpoint(args.output_dir) or ""
    train_result = trainer.train(resume_from_checkpoint=resume_from or None)
    trainer.save_state()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    final_dir = Path(args.final_adapter_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir, safe_serialization=True)
    processor.save_pretrained(final_dir)
    if args.unfreeze_audio_tower:
        extract_and_save_audio_tower(model, final_dir)
    (final_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(f"Saved final LoRA artifacts to {final_dir}")


if __name__ == "__main__":
    main()
