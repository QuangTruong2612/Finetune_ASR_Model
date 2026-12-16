#!/usr/bin/env python3
# coding: utf-8
"""LoRA SFT for Qwen/Qwen3-ASR-1.7B on one memory-constrained GPU.

The preprocessing/collator follows Qwen's official fine-tuning implementation.
This variant adds scope-safe LoRA injection, reproducibility metadata, validation
subsampling, preflight label checks, resume support, and a portable adapter.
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
from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainingArguments, set_seed


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
DECODER_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
AUDIO_LEAVES = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}


def patch_outer_forward(model: torch.nn.Module) -> None:
    """Route Trainer's forward call to the Qwen thinker, as upstream does."""
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError("Incompatible qwen-asr model: missing model.thinker.forward")

    def forward(
        self, input_ids=None, attention_mask=None, input_features=None,
        feature_attention_mask=None, labels=None, **kwargs,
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
    for alt in [
        os.path.abspath(path),
        os.path.abspath(os.path.join("..", path)),
        os.path.abspath(os.path.join("..", "..", path)),
    ]:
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
            "sample_type": example.get("sample_type", "unknown"),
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
            text=full_texts, audio=audios, return_tensors="pt",
            padding=True, truncation=False,
        )
        prefix_inputs = self.processor(
            text=prefix_texts, audio=audios, return_tensors="pt",
            padding=True, truncation=False,
        )
        prefix_lengths = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        full_attention_mask = full_inputs["attention_mask"].bool()
        for index, prefix_length in enumerate(prefix_lengths):
            # Mask the first `prefix_length` *attended* tokens. Qwen's
            # multimodal processor can produce internal audio padding or a
            # non-contiguous attention layout, so labels[index, :prefix_length]
            # can leave part of the prompt supervised even with right padding.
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


class CastFloatInputsTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for key, value in list(inputs.items()):
                if torch.is_tensor(value) and value.is_floating_point():
                    inputs[key] = value.to(dtype=model_dtype)
        return inputs


def select_lora_targets(model: torch.nn.Module, scope: str) -> list[str]:
    """Return exact linear-module paths so suffix names cannot hit the wrong tower."""
    selected = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_decoder = name.startswith("thinker.model.layers.") and leaf in DECODER_LEAVES
        is_audio = name.startswith("thinker.audio_tower.layers.") and leaf in AUDIO_LEAVES
        if (scope in {"decoder", "both"} and is_decoder) or (scope in {"audio", "both"} and is_audio):
            selected.append(name)
    if not selected:
        raise RuntimeError(
            f"No LoRA modules found for scope={scope}. qwen-asr architecture may have changed."
        )
    return selected


def trainable_summary(model: torch.nn.Module, allowed_targets: list[str]) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    unexpected = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and "lora_" not in name:
            unexpected.append(name)
    if unexpected:
        raise RuntimeError(f"Unexpected non-LoRA trainable parameters: {unexpected[:10]}")
    if trainable == 0:
        raise RuntimeError("LoRA injection produced zero trainable parameters")
    actual_targets = set(getattr(model.base_model, "targeted_module_names", []))
    expected_targets = set(allowed_targets)
    if actual_targets and actual_targets != expected_targets:
        diff_missing = sorted(expected_targets - actual_targets)
        diff_unexpected = sorted(actual_targets - expected_targets)
        if diff_missing or diff_unexpected:
            print(f"Notice: PEFT target module differences. Missing: {len(diff_missing)}, unexpected: {len(diff_unexpected)}")
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent": 100 * trainable / total,
        "target_module_count": len(actual_targets) if actual_targets else len(allowed_targets),
        "target_module_examples": allowed_targets[:12],
    }


def package_versions() -> dict[str, str]:
    result = {}
    for package in ("torch", "qwen-asr", "transformers", "peft", "datasets", "accelerate", "librosa"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


def read_dataset_fingerprint(train_file: str) -> str | None:
    audit = Path(train_file).parent / "data_audit.json"
    if not audit.is_file():
        return None
    return json.loads(audit.read_text(encoding="utf-8")).get("dataset_fingerprint_sha256")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--model_revision", default="main")
    parser.add_argument(
        "--init_adapter",
        default="",
        help=(
            "Optional completed PEFT adapter to continue training on a new dataset. "
            "This starts a new optimizer schedule; use --resume/--resume_from only for "
            "Trainer checkpoint-* directories created by the current run."
        ),
    )
    parser.add_argument(
        "--project_root",
        default=".",
        help="Root directory to resolve relative audio paths.",
    )
    parser.add_argument(
        "--attn_implementation", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa"
    )
    parser.add_argument("--train_file", default="/workspace/lora_qwen3asr/data/train.jsonl")
    parser.add_argument("--eval_file", default="/workspace/lora_qwen3asr/data/validation.jsonl")
    parser.add_argument("--output_dir", default="/workspace/lora_qwen3asr/checkpoints")
    parser.add_argument("--final_adapter_dir", default="/workspace/lora_qwen3asr/final_adapter")
    parser.add_argument("--config_dir", default="/workspace/lora_qwen3asr/configs")
    parser.add_argument("--sr", type=int, default=16000)

    parser.add_argument("--lora_scope", choices=("decoder", "audio", "both"), default="both")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_acc", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr_scheduler_type", default="linear")
    parser.add_argument("--warmup_ratio", type=float, default=0.02)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=int, choices=(0, 1), default=1)
    parser.add_argument("--persistent_workers", type=int, choices=(0, 1), default=1)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--max_eval_samples", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--resume_from", default="")
    parser.add_argument("--resume", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max_steps", type=int, default=-1, help="Use a small value for smoke tests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this training configuration")
    if args.lora_r <= 0 or args.lora_alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    if args.batch_size <= 0 or args.grad_acc <= 0:
        raise ValueError("Batch size and gradient accumulation must be positive")
    if args.lr <= 0 or args.epochs <= 0:
        raise ValueError("Learning rate and epochs must be positive")
    for required in (args.train_file,):
        if not Path(required).is_file():
            raise FileNotFoundError(required)
    if args.init_adapter and not Path(args.init_adapter).is_dir():
        raise FileNotFoundError(args.init_adapter)
    if args.init_adapter and (Path(args.model_path) / "merge_manifest.json").is_file():
        raise ValueError(
            "Do not combine --init_adapter with a model that already contains the merged "
            "adapter weights. Load the original base model/revision instead."
        )

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}; dtype={dtype}")

    wrapper = Qwen3ASRModel.from_pretrained(
        args.model_path,
        revision=args.model_revision,
        dtype=dtype,
        device_map=None,
        attn_implementation=args.attn_implementation,
    )
    model = wrapper.model
    processor = wrapper.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "thinker") and hasattr(model.thinker.config, "use_cache"):
        model.thinker.config.use_cache = False

    initial_adapter = args.init_adapter.strip()
    if initial_adapter:
        adapter_config = PeftConfig.from_pretrained(initial_adapter)
        adapter_base = adapter_config.base_model_name_or_path
        if adapter_base and args.model_path == "Qwen/Qwen3-ASR-1.7B" and adapter_base != args.model_path:
            raise ValueError(
                f"Adapter expects base model {adapter_base!r}, got {args.model_path!r}"
            )
        model = PeftModel.from_pretrained(model, initial_adapter, is_trainable=True)
        active_adapter = model.active_adapter
        if not isinstance(active_adapter, str):
            active_adapter = "default"
        lora_config = model.peft_config[active_adapter]
        target_modules = sorted(getattr(model.base_model, "targeted_module_names", []))
        if not target_modules:
            target_modules = sorted({
                name.rsplit(".", 1)[0]
                for name, module in model.named_modules()
                if "lora_" in name or hasattr(module, "lora_A")
            })
        if not target_modules:
            target_modules = select_lora_targets(model, args.lora_scope)
        if not target_modules:
            raise RuntimeError("Loaded adapter has no targeted modules")
        print(f"Continuing trainable adapter from {initial_adapter} ({len(target_modules)} target modules)")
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
    # Do not call enable_input_require_grads() on this composite ASR wrapper:
    # Qwen3ASRForConditionalGeneration intentionally does not expose outer
    # input embeddings. The hook is only needed by reentrant checkpointing;
    # TrainingArguments below explicitly uses the non-reentrant implementation.
    parameter_summary = trainable_summary(model, target_modules)
    model.print_trainable_parameters()
    print(json.dumps(parameter_summary, indent=2))

    data_files: Dict[str, str] = {"train": args.train_file}
    if args.eval_file and Path(args.eval_file).is_file():
        data_files["validation"] = args.eval_file
    raw_dataset = load_dataset("json", data_files=data_files)
    dataset = raw_dataset.map(make_preprocess_fn_prefix_only(processor), num_proc=1)
    keep = {
        "prompt", "audio", "target", "prefix_text", "sample_type",
        "negative_type", "duration",
    }
    for split in dataset:
        removable = [column for column in dataset[split].column_names if column not in keep]
        if removable:
            dataset[split] = dataset[split].remove_columns(removable)
    if args.max_train_samples > 0 and len(dataset["train"]) > args.max_train_samples:
        shuffled_train = dataset["train"].shuffle(seed=args.seed)
        chosen = list(range(args.max_train_samples))
        chosen_set = set(chosen)
        required_negative_indices = {}
        for index, row in enumerate(shuffled_train):
            if row.get("sample_type") != "negative":
                continue
            negative_type = row.get("negative_type") or "other"
            required_negative_indices.setdefault(negative_type, index)
        present_types = {
            shuffled_train[index].get("negative_type") or "other"
            for index in chosen
            if shuffled_train[index].get("sample_type") == "negative"
        }
        replace_at = len(chosen) - 1
        for negative_type, index in sorted(required_negative_indices.items()):
            if negative_type in present_types or index in chosen_set:
                continue
            while replace_at >= 0 and shuffled_train[chosen[replace_at]].get("sample_type") == "negative":
                replace_at -= 1
            if replace_at < 0:
                break
            chosen_set.discard(chosen[replace_at])
            chosen[replace_at] = index
            chosen_set.add(index)
            present_types.add(negative_type)
            replace_at -= 1
        dataset["train"] = shuffled_train.select(chosen)
    if "validation" in dataset and args.max_eval_samples > 0 and len(dataset["validation"]) > args.max_eval_samples:
        shuffled_eval = dataset["validation"].shuffle(seed=args.seed)
        negative_by_type = {}
        for index, row in enumerate(shuffled_eval):
            if row.get("sample_type") == "negative":
                negative_by_type.setdefault(row.get("negative_type") or "other", []).append(index)
        negative_budget = min(
            sum(len(indices) for indices in negative_by_type.values()),
            args.max_eval_samples,
            max(len(negative_by_type), round(args.max_eval_samples * 0.1)),
        )
        kept_negative = [
            indices[0] for _, indices in sorted(negative_by_type.items())
        ][:negative_budget]
        remaining_negative = [
            index
            for _, indices in sorted(negative_by_type.items())
            for index in indices[1:]
        ]
        kept_negative.extend(remaining_negative[:max(0, negative_budget - len(kept_negative))])
        all_negative = {index for indices in negative_by_type.values() for index in indices}
        speech_slots = args.max_eval_samples - len(kept_negative)
        speech_indices = [
            index for index in range(len(shuffled_eval))
            if index not in all_negative
        ][:speech_slots]
        selected_eval = kept_negative + speech_indices
        random.Random(args.seed).shuffle(selected_eval)
        dataset["validation"] = shuffled_eval.select(selected_eval)

    collator = DataCollatorForQwen3ASRFinetuning(processor, args.sr, args.project_root)
    # The cheapest decisive pipeline test: verify both speech and non-speech
    # examples produce supervised target tokens (not an all--100 label tensor).
    preflight_indices = {0}
    preflight_negative_types = set()
    longest_target = (0, -1)
    longest_audio = (0, -1.0)
    for index, row in enumerate(dataset["train"]):
        if row.get("sample_type") == "negative":
            negative_type = row.get("negative_type") or "other"
            if negative_type not in preflight_negative_types:
                preflight_indices.add(index)
                preflight_negative_types.add(negative_type)
        if len(row["target"]) > longest_target[1]:
            longest_target = (index, len(row["target"]))
        if float(row.get("duration", 0.0)) > longest_audio[1]:
            longest_audio = (index, float(row.get("duration", 0.0)))
    preflight_indices.update((longest_target[0], longest_audio[0]))
    ordered_preflight = sorted(preflight_indices)
    preflight = collator([dataset["train"][index] for index in ordered_preflight])
    supervised_per_row = (preflight["labels"] != -100).sum(dim=1).tolist()
    if any(count <= 0 for count in supervised_per_row):
        raise RuntimeError(f"Preflight found a row with no supervised labels: {supervised_per_row}")
    print(f"Preflight supervised tokens per row: {supervised_per_row}")
    print(f"Tokenizer padding side: {processor.tokenizer.padding_side}")
    for row_index, labels in zip(ordered_preflight, preflight["labels"]):
        rendered = processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=False)
        row = dataset["train"][row_index]
        if not rendered.startswith(row["target"]):
            raise RuntimeError(
                f"Preflight label-mask mismatch for row {row_index}: expected supervised "
                f"text to start with {row['target'][:120]!r}, got {rendered[:120]!r}"
            )
        print(
            f"Preflight row {row_index} type={row.get('sample_type')} "
            f"negative_type={row.get('negative_type')!r} supervised target: {rendered[:300]!r}"
        )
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
        optim="adamw_torch_fused",
    )

    config_dir = Path(args.config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    n_train = len(dataset["train"])
    optimizer_steps = args.max_steps if args.max_steps > 0 else math.ceil(n_train / (args.batch_size * args.grad_acc) * args.epochs)
    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cli_args": vars(args),
        "base_model": args.model_path,
        "initial_adapter": initial_adapter or None,
        "requested_revision": args.model_revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "dataset_fingerprint_sha256": read_dataset_fingerprint(args.train_file),
        "packages": package_versions(),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "dtype": str(dtype),
        "parameter_summary": parameter_summary,
        "lora_config": lora_config.to_dict(),
        "n_train": n_train,
        "n_validation_used_for_loss": len(dataset["validation"]) if has_eval else 0,
        "effective_batch_size": args.batch_size * args.grad_acc,
        "estimated_optimizer_steps": optimizer_steps,
    }
    (config_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )

    trainer = CastFloatInputsTrainer(
        model=model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        data_collator=collator,
        processing_class=processor,
    )
    resume_from = args.resume_from.strip()
    if not resume_from and args.resume:
        resume_from = find_latest_checkpoint(args.output_dir) or ""
    print(
        f"Starting: {n_train} rows, effective batch={args.batch_size * args.grad_acc}, "
        f"estimated optimizer steps={optimizer_steps}, LoRA scope={args.lora_scope}"
    )
    train_result = trainer.train(resume_from_checkpoint=resume_from or None)
    trainer.save_state()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    final_dir = Path(args.final_adapter_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir, safe_serialization=True)
    processor.save_pretrained(final_dir)
    (final_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(f"Saved final adapter and processor to {final_dir}")


if __name__ == "__main__":
    main()
