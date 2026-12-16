# Qwen3-ASR English/Vietnamese LoRA pipeline

This pipeline adapts `Qwen/Qwen3-ASR-1.7B` for bilingual microphone audio and
evaluates speech accuracy plus non-speech hallucinations. It follows Qwen's
required target format and official training collator.

For the complete local archive, Vast.ai upload, smoke/pilot/full-run, backup,
and billing-safe teardown sequence, see [`../finetune_guide.md`](../finetune_guide.md).

## Go/no-go status

The files are technically usable after validation, but the current data is not
yet a production-ready experiment:

- The data owner has confirmed that `ambient_crowd` is valid non-speech noise.
- The added `Negative_Samples` raises the raw negative set to 1,288 clips and
  about 1.96 hours. Its 500 silence clips are digital zero, so real microphone
  room tone and device artifacts are still required for production testing.
- The prepared test set now has 64 negatives. This supports regression checks,
  but it is too small for a credible 1% hallucination-rate claim.
- Most sources are TTS, read speech, or clean media. Add held-out, consented
  recordings from the real microphones, rooms, accents, ages, SNRs, and chunking
  conditions used in production.
- Most JSONL rows have no `speaker_id`, `session_id`, or source-video ID. The
  preparer isolates groups when these fields exist and infers `audio_MDD`
  speakers, but other sources fall back to utterance-level splits.
- `vietnamese-english-voice` states that commercial use requires written
  permission. Confirm every dataset's provenance, license, consent, privacy,
  and deletion policy before renting a GPU or publishing an adapter.

See [`DATASET_AUDIT.md`](DATASET_AUDIT.md) for measured findings.

## Recommended data contract

Each JSONL row should include source identity so it can be isolated across
splits:

```json
{"audio":"raw_audio/u001.wav","text":"language English<asr_text>Hello there.","speaker_id":"spk-001","session_id":"session-2026-08-01"}
{"audio":"raw_audio/n001.wav","text":"language None<asr_text>","recording_id":"roomtone-office-01"}
```

For the non-speech set, collect real silence/room tone, fan/HVAC, typing,
handling noise, traffic, music without vocals, packet gaps, and microphone
start/stop artifacts. Keep intelligible human speech out of the negative class.
Also add difficult positive speech mixed with those noises at several SNRs;
otherwise the model can learn to suppress quiet speech.

Maintain a manually labeled, source/speaker-disjoint production test set. The
unlabeled `audio_MDD/test_data.jsonl` cannot provide WER/CER until transcribed.

## 1. Vast.ai environment

Choose a PyTorch image whose CUDA build supports the RTX 5090 (Blackwell), with
at least 32 GB system RAM and enough disk for the 33 GB dataset, model cache,
checkpoints, and merged model. Python 3.12 is recommended.

```bash
bash 0_survey.sh /workspace/datasets/train_extracted
bash 1_setup_env.sh
```

The setup pins `qwen-asr==0.0.6`; that package pins
`transformers==4.57.6` and `accelerate==1.12.0`. It writes `pip-freeze.txt`
and GPU metadata for reproduction. PyTorch SDPA is the default. Optionally try
FlashAttention only after the SDPA smoke test succeeds:

```bash
INSTALL_FLASH_ATTN=1 MAX_JOBS=4 bash 1_setup_env.sh
```

## 2. Audit and prepare immutable splits

The reviewed `ambient_crowd` data can now be included:

```bash
python3 prepare_data.py \
  --train_dir /workspace/datasets/train_extracted \
  --output_dir /workspace/lora_qwen3asr/data \
  --val_ratio 0.05 \
  --test_ratio 0.05
```

Inspect `data_audit.json`. Do not proceed if targets are invalid, audio is
missing, hashes cross splits, or the negative validation/test slices are too
small. Preserve `test.jsonl`; never use it for hyperparameter selection.

## 3. Prove the loop before a paid run

Run a five-step smoke test. It loads speech and non-speech examples, verifies
label masking, checks scoped trainable parameters, saves PEFT state via Trainer,
and exercises evaluation:

```bash
python3 qwen3_asr_lora_sft.py \
  --train_file /workspace/lora_qwen3asr/data/train.jsonl \
  --eval_file /workspace/lora_qwen3asr/data/validation.jsonl \
  --output_dir /workspace/lora_qwen3asr/checkpoints-smoke \
  --final_adapter_dir /workspace/lora_qwen3asr/adapter-smoke \
  --config_dir /workspace/lora_qwen3asr/configs-smoke \
  --max_train_samples 64 \
  --max_eval_samples 32 \
  --max_steps 5 \
  --save_steps 5 \
  --eval_steps 5
```

Required smoke-test evidence:

- finite, decreasing loss;
- nonzero LoRA gradients and no non-LoRA trainable parameters;
- no CUDA OOM, NaN, or all-`-100` labels;
- checkpoint and final adapter files exist;
- adapter merges and transcribes at least one English, Vietnamese, and reviewed
  non-speech clip.

Then overfit a tiny clean subset (for example 64 rows for 100-300 steps). If it
cannot nearly memorize that subset, debug the loop instead of scaling.

## 4. Bounded pilot, then full run

The default is conservative for one RTX 5090: BF16, batch 1, gradient
accumulation 16, rank 16, audio+decoder LoRA, learning rate `2e-5`, one epoch,
linear schedule, and SDPA. Audio+decoder scope is intentional for acoustic
adaptation; compare it with `--lora_scope decoder` in a bounded pilot because
the current clean/TTS-heavy data can overfit the audio encoder.

```bash
python3 qwen3_asr_lora_sft.py \
  --train_file /workspace/lora_qwen3asr/data/train.jsonl \
  --eval_file /workspace/lora_qwen3asr/data/validation.jsonl \
  --output_dir /workspace/lora_qwen3asr/checkpoints \
  --final_adapter_dir /workspace/lora_qwen3asr/final_adapter \
  --config_dir /workspace/lora_qwen3asr/configs \
  --lora_scope both \
  --lora_r 16 \
  --lora_alpha 32 \
  --batch_size 1 \
  --grad_acc 16 \
  --lr 2e-5 \
  --epochs 1 \
  --save_steps 500 \
  --eval_steps 500
```

First run this command with `--max_steps 500` in a separate output directory.
Compare its validation slices and qualitative outputs with the unchanged base.
Only then authorize the full paid run. Resume after interruption with
`--resume 1`. Do not raise the learning rate to `1e-4` or train three epochs
without evidence; those settings are aggressive for this data volume and base
model.

## 5. Merge and evaluate

```bash
python3 4_inference.py \
  --adapter /workspace/lora_qwen3asr/final_adapter \
  --merged_model /workspace/lora_qwen3asr/merged_model \
  /path/english.wav /path/vietnamese.wav /path/reviewed_noise.wav

python3 5_evaluate.py \
  --test_file /workspace/lora_qwen3asr/data/test.jsonl \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --tuned_model /workspace/lora_qwen3asr/merged_model
```

`5_evaluate.py` uses the same automatic-language, greedy decoding path for both
models and reports English WER, Vietnamese CER, language accuracy, negative
hallucination rate, dataset slices, and bootstrap intervals.

Streaming is a separate acceptance gate because Qwen's streaming API is vLLM
only and partial hypotheses can behave differently:

```bash
python3 -m pip install --requirement requirements-streaming.txt

python3 6_streaming_evaluate.py \
  --test_file /workspace/lora_qwen3asr/data/test.jsonl \
  --model Qwen/Qwen3-ASR-1.7B \
  --model /workspace/lora_qwen3asr/merged_model \
  --max_samples 300
```

## Acceptance gates

Set final thresholds from a baseline on the production-recorded test set. A
reasonable initial gate is:

- at least 5% relative improvement in both English WER and Vietnamese CER;
- no important microphone/accent/age/noise slice degrades by more than 2
  absolute percentage points;
- final non-speech hallucination rate at or below 1%, with transient streaming
  hallucinations at or below 2%;
- no increase in missed quiet speech, code-switch failures, or wrong-language
  output;
- acceptable streaming real-time factor and partial-result latency on the
  deployment GPU.

Training loss alone is not an acceptance signal.

## Production silence/noise handling

Do not rely on model fine-tuning as the only anti-hallucination control. Use a
streaming VAD/endpointing layer before ASR, require a minimum voiced duration,
discard output for sessions with no confirmed speech, and monitor false accepts
and false rejects. Keep the VAD thresholds and chunk configuration identical in
evaluation and serving. Qwen3-ASR streaming requires the vLLM backend and does
not support batch streaming or timestamps.
