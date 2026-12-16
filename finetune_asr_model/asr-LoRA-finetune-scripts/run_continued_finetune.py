#!/usr/bin/env python3
# coding: utf-8
"""Orchestrator for continued fine-tuning of Qwen3-ASR with existing LoRA checkpoint."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("prepare", "smoke", "train", "merge", "evaluate", "all"),
        default="all",
        help="Pipeline phase to run.",
    )
    parser.add_argument("--project_root", default=".", help="Project workspace root.")
    parser.add_argument("--train_csv", default="data/train_only.csv")
    parser.add_argument("--eval_csv", default="data/eval_only.csv")
    parser.add_argument(
        "--output_dir",
        default="continued_finetune_v37",
        help="Directory to save prepared data, checkpoints, and final model.",
    )

    # Base model and checkpoint reuse
    parser.add_argument(
        "--base_model",
        default="Qwen/Qwen3-ASR-1.7B",
        help="Base model HF repo or local directory (e.g. 'lora_qwen3asr_v36/merged_model').",
    )
    parser.add_argument(
        "--base_revision",
        default="7278e1e70fe206f11671096ffdd38061171dd6e5",
        help="Pinned base model revision for reproducibility.",
    )
    parser.add_argument(
        "--init_adapter",
        default="lora_qwen3asr_v36/final_adapter",
        help="Path to previous LoRA adapter to warm-start/continue from (leave empty if training fresh or using merged_model).",
    )

    # Replay and regularization parameters
    parser.add_argument(
        "--v31_dir",
        default="data-for-Qwen3-ASR-v3.1",
        help="Path to v3.1 dataset directory for automatic replay curation.",
    )
    parser.add_argument(
        "--auto_curate_replay",
        type=int,
        choices=(0, 1),
        default=1,
        help="Automatically curate v3.1 replay if v31_dir exists.",
    )
    parser.add_argument(
        "--replay_jsonl",
        default="",
        help="Optional previous training JSONL for experience replay.",
    )
    parser.add_argument("--replay_ratio", type=float, default=0.0)
    parser.add_argument(
        "--extra_train_jsonl",
        action="append",
        default=[],
        help="Extra JSONL files (e.g. data/synthetic_negatives.jsonl) to include in train.jsonl.",
    )
    parser.add_argument(
        "--extra_val_jsonl",
        action="append",
        default=[],
        help="Extra JSONL files (e.g. data/replay_v31_val.jsonl) to include in validation.jsonl.",
    )

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_acc", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-5, help="Learning rate for continued SFT.")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--save_steps", type=int, default=400)
    parser.add_argument("--eval_steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0 if os.name == "nt" else 4,
        help="DataLoader worker count (0 recommended on Windows).",
    )

    # Inference / evaluation
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    parser.add_argument("--skip_smoke", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n[RUNNING] {' '.join(cmd)}\n")
    proc = subprocess.run(cmd, cwd=str(cwd))
    if proc.returncode != 0:
        print(f"[ERROR] Command failed with exit code {proc.returncode}: {' '.join(cmd)}")
        sys.exit(proc.returncode)


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    scripts_dir = root / "finetune_asr_model" / "asr-LoRA-finetune-scripts"
    output_dir = root / args.output_dir

    data_dir = output_dir / "data"
    checkpoints_dir = output_dir / "checkpoints"
    final_adapter_dir = output_dir / "final_adapter"
    configs_dir = output_dir / "configs"
    merged_model_dir = output_dir / "merged_model"
    eval_results_dir = output_dir / "eval_results"
    logs_dir = output_dir / "logs"

    for d in (data_dir, checkpoints_dir, final_adapter_dir, configs_dir, merged_model_dir, eval_results_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    python_exe = sys.executable

    # Phase 1: Prepare data
    if args.phase in ("prepare", "all"):
        print("\n=======================================================")
        print("  PHASE 1: Prepare continued fine-tuning data JSONL")
        print("=======================================================")

        # If v3.1 directory exists, use the dedicated split_and_prepare_dataset.py
        v31_path = root / args.v31_dir
        syn_neg_file = root / "data" / "synthetic_negatives.jsonl"
        if not syn_neg_file.is_file():
            print("--- Auto-generating synthetic negative samples for anti-hallucination guard ---")
            syn_cmd = [
                python_exe,
                str(scripts_dir / "generate_synthetic_negatives.py"),
                "--output_audio_dir", str(root / "data" / "audio" / "synthetic_negatives"),
                "--output_jsonl", str(syn_neg_file),
                "--count", "100",
            ]
            run_cmd(syn_cmd, cwd=root)

        if v31_path.is_dir():
            print("--- Running custom split_and_prepare_dataset (VietMed 8/1/1, NewsASR 50/50, v3.1 10% 8/1/1) ---")
            prep_cmd = [
                python_exe,
                str(scripts_dir / "split_and_prepare_dataset.py"),
                "--project_root", str(root),
                "--train_csv", args.train_csv,
                "--eval_csv", args.eval_csv,
                "--v31_dir", str(v31_path),
                "--syn_neg_file", str(syn_neg_file),
                "--output_dir", str(data_dir),
                "--seed", str(args.seed),
            ]
            run_cmd(prep_cmd, cwd=root)
        else:
            prep_cmd = [
                python_exe,
                str(scripts_dir / "prepare_continued_finetune_data.py"),
                "--project_root", str(root),
                "--train_csv", args.train_csv,
                "--eval_csv", args.eval_csv,
                "--output_dir", str(data_dir),
                "--seed", str(args.seed),
            ]
            run_cmd(prep_cmd, cwd=root)

    train_file = data_dir / "train.jsonl"
    eval_file = data_dir / "validation.jsonl"
    test_file = data_dir / "test.jsonl"

    # Resolve init_adapter path
    init_adapter_arg = ""
    if args.init_adapter:
        adapter_path = Path(args.init_adapter)
        if not adapter_path.is_absolute():
            adapter_path = root / adapter_path
        if adapter_path.is_dir() and (adapter_path / "adapter_config.json").is_file():
            init_adapter_arg = str(adapter_path)
            print(f"Verified LoRA checkpoint to reuse: {init_adapter_arg}")
        else:
            print(f"Warning: Adapter path '{args.init_adapter}' not found. Training from scratch on base.")

    # Phase 2: Smoke test
    if args.phase in ("smoke", "all") and not args.skip_smoke:
        print("\n=======================================================")
        print("  PHASE 2: Run 5-step smoke test with adapter init")
        print("=======================================================")
        smoke_ckpt = output_dir / "checkpoints-smoke"
        smoke_adapter = output_dir / "adapter-smoke"
        smoke_configs = output_dir / "configs-smoke"
        smoke_cmd = [
            python_exe,
            str(scripts_dir / "qwen3_asr_lora_sft.py"),
            "--project_root", str(root),
            "--model_path", args.base_model,
            "--model_revision", args.base_revision,
            "--train_file", str(train_file),
            "--eval_file", str(eval_file),
            "--output_dir", str(smoke_ckpt),
            "--final_adapter_dir", str(smoke_adapter),
            "--config_dir", str(smoke_configs),
            "--max_train_samples", "64",
            "--max_eval_samples", "32",
            "--max_steps", "5",
            "--save_steps", "5",
            "--eval_steps", "5",
            "--batch_size", str(args.batch_size),
            "--grad_acc", "2",
            "--num_workers", str(args.num_workers),
            "--seed", str(args.seed),
        ]
        if init_adapter_arg:
            smoke_cmd.extend(["--init_adapter", init_adapter_arg])
        run_cmd(smoke_cmd, cwd=root)

    # Phase 3: Training
    if args.phase in ("train", "all"):
        print("\n=======================================================")
        print("  PHASE 3: Full continued LoRA SFT training")
        print("=======================================================")
        train_cmd = [
            python_exe,
            str(scripts_dir / "qwen3_asr_lora_sft.py"),
            "--project_root", str(root),
            "--model_path", args.base_model,
            "--model_revision", args.base_revision,
            "--train_file", str(train_file),
            "--eval_file", str(eval_file),
            "--output_dir", str(checkpoints_dir),
            "--final_adapter_dir", str(final_adapter_dir),
            "--config_dir", str(configs_dir),
            "--batch_size", str(args.batch_size),
            "--grad_acc", str(args.grad_acc),
            "--lr", str(args.lr),
            "--epochs", str(args.epochs),
            "--save_steps", str(args.save_steps),
            "--eval_steps", str(args.eval_steps),
            "--num_workers", str(args.num_workers),
            "--seed", str(args.seed),
        ]
        if init_adapter_arg:
            train_cmd.extend(["--init_adapter", init_adapter_arg])
        if args.max_steps > 0:
            train_cmd.extend(["--max_steps", str(args.max_steps)])
        run_cmd(train_cmd, cwd=root)

    # Phase 4: Merge adapter
    if args.phase in ("merge", "all"):
        print("\n=======================================================")
        print("  PHASE 4: Merge trained LoRA adapter into base model")
        print("=======================================================")
        merge_cmd = [
            python_exe,
            str(scripts_dir / "4_inference.py"),
            "--base_model", args.base_model,
            "--base_revision", args.base_revision,
            "--adapter", str(final_adapter_dir),
            "--merged_model", str(merged_model_dir),
        ]
        run_cmd(merge_cmd, cwd=root)

    # Phase 5: Evaluation
    if args.phase in ("evaluate", "all"):
        print("\n=======================================================")
        print("  PHASE 5: Evaluate base vs tuned model on test set")
        print("=======================================================")
        eval_output = eval_results_dir / "offline_comparison.json"
        eval_cmd = [
            python_exe,
            str(scripts_dir / "5_evaluate.py"),
            "--project_root", str(root),
            "--test_file", str(test_file),
            "--base_model", args.base_model,
            "--base_revision", args.base_revision,
            "--tuned_model", str(merged_model_dir),
            "--output", str(eval_output),
            "--batch_size", str(args.eval_batch_size),
            "--seed", str(args.seed),
            "--device", args.device,
        ]
        if args.max_eval_samples > 0:
            eval_cmd.extend(["--max_samples", str(args.max_eval_samples)])
        run_cmd(eval_cmd, cwd=root)

    print("\n=======================================================")
    print("  CONTINUED FINE-TUNING PIPELINE FINISHED SUCCESSFULLY")
    print(f"  Artifacts saved to: {output_dir}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()

