# Qwen3-ASR Continued LoRA Fine-Tuning Pipeline (PowerShell)
param(
    [string]$Phase = "all",
    [string]$ProjectRoot = ".",
    [string]$BaseModel = "Qwen/Qwen3-ASR-1.7B",
    [string]$BaseRevision = "7278e1e70fe206f11671096ffdd38061171dd6e5",
    [string]$InitAdapter = "lora_qwen3asr_v36/final_adapter",
    [string]$OutputDir = "continued_finetune_v37",
    [int]$BatchSize = 1,
    [int]$GradAcc = 16,
    [double]$LR = 1.5e-5,
    [double]$Epochs = 1.0,
    [int]$MaxSteps = -1
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$runner = Join-Path $scriptDir "run_continued_finetune.py"

python $runner `
    --phase $Phase `
    --project_root $ProjectRoot `
    --base_model $BaseModel `
    --base_revision $BaseRevision `
    --init_adapter $InitAdapter `
    --output_dir $OutputDir `
    --batch_size $BatchSize `
    --grad_acc $GradAcc `
    --lr $LR `
    --epochs $Epochs `
    --max_steps $MaxSteps

