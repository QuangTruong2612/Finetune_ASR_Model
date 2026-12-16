#!/usr/bin/env python3
# coding: utf-8
"""General-purpose Full Fine-Tuning (Full SFT) script for Qwen3-ASR models (0.6B / 1.7B).

Trains all model parameters directly without LoRA adapters:
- Supports both HuggingFace repo IDs (e.g. Qwen/Qwen3-ASR-0.6B) and local model
  directories (e.g. ./model_qwen3_asr_0.6b).
- Supports dual learning rates (--audio_tower_lr vs --lr for LLM decoder/projector).
- Optional --freeze_embeddings flag to preserve tied input/output embeddings on
  smaller fine-tuning datasets.
- Optional --use_8bit_adam for lower VRAM GPUs (16GB-24GB).
- Exports a standalone HuggingFace Qwen3ASRModel directory ready for direct inference.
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
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import torch
from datasets import load_dataset
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainingArguments, set_seed


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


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


class FullSFTTrainer(Trainer):
    def __init__(self, *args, audio_tower_lr: float = 0.0, use_8bit_adam: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.audio_tower_lr = audio_tower_lr
        self.use_8bit_adam = use_8bit_adam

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
            dec_decay, dec_no_decay = [], []
            no_decay_terms = ("bias", "layernorm", "layer_norm", "rmsnorm", "norm")

            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                is_no_decay = p.ndim < 2 or any(t in name.lower() for t in no_decay_terms)
                if "audio_tower" in name:
                    (audio_no_decay if is_no_decay else audio_decay).append(p)
                else:
                    (dec_no_decay if is_no_decay else dec_decay).append(p)

            audio_lr = self.audio_tower_lr if self.audio_tower_lr > 0 else self.args.learning_rate
            dec_lr = self.args.learning_rate

            groups = []
            if audio_decay:
                groups.append({"params": audio_decay, "lr": audio_lr, "weight_decay": self.args.weight_decay})
            if audio_no_decay:
                groups.append({"params": audio_no_decay, "lr": audio_lr, "weight_decay": 0.0})
            if dec_decay:
                groups.append({"params": dec_decay, "lr": dec_lr, "weight_decay": self.args.weight_decay})
            if dec_no_decay:
                groups.append({"params": dec_no_decay, "lr": dec_lr, "weight_decay": 0.0})

            if self.use_8bit_adam:
                import bitsandbytes as bnb

                self.optimizer = bnb.optim.AdamW8bit(
                    groups,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
                opt_label = "AdamW8bit"
            else:
                use_fused = torch.cuda.is_available()
                self.optimizer = torch.optim.AdamW(
                    groups,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                    fused=use_fused,
                )
                opt_label = f"AdamW(fused={use_fused})"

            print(
                f"[Optimizer] {opt_label}: "
                f"audio_tower={len(audio_decay) + len(audio_no_decay)} tensors (lr={audio_lr}), "
                f"decoder={len(dec_decay) + len(dec_no_decay)} tensors (lr={dec_lr})"
            )
        return self.optimizer


def trainable_summary(model: torch.nn.Module) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    audio_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "audio_tower" in n)
    decoder_trainable = trainable - audio_trainable
    if trainable == 0:
        raise RuntimeError("Zero trainable parameters configured.")
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "audio_tower_trainable": audio_trainable,
        "decoder_trainable": decoder_trainable,
        "trainable_percent": round(100.0 * trainable / total, 4),
    }


def package_versions() -> dict[str, str]:
    result = {}
    for package in ("torch", "qwen-asr", "transformers", "datasets", "accelerate", "librosa"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="Qwen/Qwen3-ASR-0.6B", help="HF repo ID or local model directory")
    parser.add_argument("--model_revision", default="", help="Optional HF revision commit hash")
    parser.add_argument("--project_root", default=".", help="Root directory for resolving relative audio paths")
    parser.add_argument("--attn_implementation", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa")

    parser.add_argument("--train_file", required=True, help="Path to train JSONL manifest")
    parser.add_argument("--eval_file", default="", help="Optional path to validation JSONL manifest")
    parser.add_argument("--output_dir", default="./outputs/full_sft/checkpoints")
    parser.add_argument("--final_model_dir", default="./outputs/full_sft/final_model")
    parser.add_argument("--sr", type=int, default=16000)

    # Full SFT options
    parser.add_argument(
        "--freeze_embeddings",
        action="store_true",
        help="Freeze embed_tokens and lm_head (useful on small datasets when tie_word_embeddings=true)",
    )
    parser.add_argument("--use_8bit_adam", action="store_true", help="Use bitsandbytes 8-bit AdamW to save VRAM")
    parser.add_argument("--gradient_checkpointing", type=int, choices=(0, 1), default=1)

    # Hyperparameters (conservative defaults tuned for 0.6B Full SFT)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_acc", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for LLM Decoder & Projector")
    parser.add_argument("--audio_tower_lr", type=float, default=1e-5, help="Learning rate for Audio Tower")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    # Runtime & checkpointing
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=int, choices=(0, 1), default=1)
    parser.add_argument("--persistent_workers", type=int, choices=(0, 1), default=1)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=250)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--load_best_model_at_end", action="store_true")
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

    print(f"Loading model for Full SFT from: {args.model_path}")
    wrapper = Qwen3ASRModel.from_pretrained(args.model_path, **load_kwargs)
    model = wrapper.model
    processor = wrapper.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "thinker") and hasattr(model.thinker.config, "use_cache"):
        model.thinker.config.use_cache = False

    # Enable full parameter training (optionally freeze embeddings)
    for name, param in model.named_parameters():
        if args.freeze_embeddings and ("embed_tokens" in name or "lm_head" in name):
            param.requires_grad = False
        else:
            param.requires_grad = True

    parameter_summary = trainable_summary(model)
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
    load_best = bool(args.load_best_model_at_end and has_eval)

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
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        remove_unused_columns=False,
        report_to="none",
        load_best_model_at_end=load_best,
        metric_for_best_model="eval_loss" if load_best else None,
        greater_is_better=False if load_best else None,
        seed=args.seed,
        data_seed=args.seed,
    )

    n_train = len(dataset["train"])
    optimizer_steps = (
        args.max_steps if args.max_steps > 0 else math.ceil(n_train / (args.batch_size * args.grad_acc) * args.epochs)
    )
    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": "full_sft",
        "cli_args": vars(args),
        "base_model": args.model_path,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "packages": package_versions(),
        "gpu": torch.cuda.get_device_name(0),
        "dtype": str(dtype),
        "parameter_summary": parameter_summary,
        "n_train": n_train,
        "n_validation": len(dataset["validation"]) if has_eval else 0,
        "effective_batch_size": args.batch_size * args.grad_acc,
        "estimated_optimizer_steps": optimizer_steps,
    }

    trainer = FullSFTTrainer(
        model=model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        data_collator=collator,
        processing_class=processor,
        audio_tower_lr=args.audio_tower_lr,
        use_8bit_adam=args.use_8bit_adam,
    )

    resume_from = args.resume_from.strip()
    if not resume_from and args.resume:
        resume_from = find_latest_checkpoint(args.output_dir) or ""
    train_result = trainer.train(resume_from_checkpoint=resume_from or None)
    trainer.save_state()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    # Save complete standalone Qwen3ASRModel
    final_dir = Path(args.final_model_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir, safe_serialization=True)
    processor.save_pretrained(final_dir)

    # Preserve auxiliary config files when loading from a local model directory
    src_dir = Path(args.model_path)
    if src_dir.is_dir():
        for aux_file in ("chat_template.json", "preprocessor_config.json", "generation_config.json"):
            src_aux = src_dir / aux_file
            dst_aux = final_dir / aux_file
            if src_aux.is_file() and not dst_aux.is_file():
                shutil.copy2(src_aux, dst_aux)

    (final_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(f"Saved standalone Full SFT model to {final_dir}")


if __name__ == "__main__":
    main()
