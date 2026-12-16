# Fine-tune guide Qwen3-ASR v3.6 (English + Vietnamese + no-speech)

Ngày cập nhật: 2026-08-25
Model: `Qwen/Qwen3-ASR-1.7B`
Phương pháp hiện tại: LoRA SFT trên một RTX 5090
Mục tiêu: cải thiện English/Vietnamese và giảm text hallucination khi audio chỉ
có silence/noise, không làm mất quiet/noisy speech thật.

## Quyết định kỹ thuật

V3.6 nên được coi là một thí nghiệm multi-objective, không phải chỉ là “thêm
data rồi train thêm một epoch”. Ba output phải đồng thời tốt hơn:

1. English speech accuracy;
2. Vietnamese speech accuracy;
3. speech-presence behavior: negative trả text rỗng nhưng speech thật không bị
   từ chối.

Khuyến nghị candidate chính là **LoRA mới từ đúng base revision**, train trên
toàn bộ replay v3.5 + data v3.6 đã curate. Không tiếp tục mù từ final v3.5:
continued adapter làm old data bị nhìn thấy thêm một lần và khó tách ảnh hưởng
data mới khỏi history cũ. Nếu có budget, chạy thêm một continual candidate từ
v3.5 như ablation, rồi chọn bằng immutable test.

Official public Qwen recipe là full SFT, không cung cấp LoRA defaults. Repo này
dùng custom LoRA vì giới hạn GPU; mọi rank/target/LR dưới đây là starting point
đã tương thích pipeline v3.5, không phải hyperparameter được Qwen bảo đảm.
Xem [official fine-tuning README](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md)
và [official SFT source](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/qwen3_asr_sft.py).

## Release contract phải khóa trước training

### Baseline v3.5 hiện có

| Mode      | English WER | Vietnamese CER |     Negative hallucination |
| --------- | ----------: | -------------: | -------------------------: |
| Offline   |     5,8918% |        4,3301% |                       0/64 |
| Streaming |     8,6591% |        6,4516% | 0/64 final, 0/64 transient |

Các số này lấy từ `eval_results_v3.5/`. Chúng không chứng minh production
hallucination đã bằng 0; 64 negative quá ít và không cùng distribution với lỗi
thực tế.

### Gate đề xuất cho v3.6

Chỉ áp dụng numeric gate trên **cùng một frozen, hash-verified test suite** và
cùng decoder/backend/normalizer/chunking:

- English offline WER ≤ 5,597% (ít nhất 5% relative tốt hơn v3.5);
- Vietnamese offline CER ≤ 4,114%; báo thêm Vietnamese WER;
- English streaming WER ≤ 8,226%; Vietnamese streaming CER ≤ 6,129%;
- overall production-like negative hallucination ≤ 1%, kèm 95% binomial CI;
- từng critical slice (`room_tone`, `fan/HVAC`, `wind`, `traffic`, `music`,
  `handling/keyboard`, `codec/glitch`) không tệ hơn v3.5;
- transient streaming hallucination phải được đo riêng, không chỉ final output;
- clean speech false-reject không tăng quá 0,5 percentage point; low-SNR/quiet
  speech false-reject không tăng quá 1 point;
- không source/accent/device slice đủ lớn nào regress >10% relative mà chưa được
  giải thích và chấp nhận.

Nếu frozen production test chưa có baseline v3.5, chạy v3.5 trên nó trước và
khóa gate theo baseline đó. Không dùng test để chọn negative ratio/VAD threshold.

## 0. Điều kiện bắt buộc về data

Đọc [`Dataset_audit_v3.6.md`](Dataset_audit_v3.6.md) trước. Không chạy full job
cho đến khi hoàn tất các mục sau:

- giữ nguyên fixed split/checksums đã hoàn tất cho `korean_english`; không dùng
  speaker `G00059` để chọn checkpoint hoặc hyperparameter;
- gắn group ID cho speaker/session/clean parent/noise parent của các source còn
  dùng `row_fallback`;
- review noise mới để không label distant speech/TV/radio/vocal music là `None`;
- segment 188 long noise files nếu muốn dùng, giữ mọi segment cùng parent/split;
- xác nhận provenance/license/consent của từng source;
- giữ v3.5 test ngoài v3.6 train bằng audio SHA-256, không chỉ filename.

Negative contract phải chính xác:

```text
language None<asr_text>
```

Qwen technical report dùng output này cho no-speech. Official parser trả
`("", "")` khi output đúng contract. Nếu caller force English/Vietnamese,
wrapper prefill language prefix và native `language None` không còn khả dụng;
mode forced-language bắt buộc có external VAD/gate. Xem
[technical report](https://arxiv.org/html/2601.21337#S2.SS2),
[parser](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/utils.py),
và [inference wrapper](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py).

### Chuẩn hóa manifest mới

`prepare_data.py` nhận các group fields như `speaker_id` và `source_id`, đồng
thời tôn trọng optional `split: train|validation|test`. Dùng `source_id` cho
clean/noise parent để mọi derivative ở cùng split.

Ví dụ logic cần áp dụng khi tạo curated manifests (không overwrite raw manifest):

```text
korean_english (đã hoàn tất):
  korean_english.jsonl -> 1,966 rows, split=train, 5 speakers
  test_data.jsonl      -> 450 rows, split=test, speaker G00059
  raw_audio/train/ and raw_audio/test/ physically isolated

3k_vietnamese_voice_augmented:
  source_id = filename without augmentation suffix -1, -2, ...

segmented noise/noisy speech:
  source_id = original noise recording or clean speech parent
  retain noise_parent_id, SNR, transform seed as metadata
```

Với `englishcorpus`, `meta.jsonl` đã cung cấp authoritative `speaker_id`. Manifest
operational đã tích hợp metadata này và chỉ bảo tồn split gốc trong
`source_split`, vì split gốc overlap speaker. Preparer chia lại theo
`speaker_id`: 18 speakers train, `A.4920` validation và `A.4596` internal test.
Không thêm `split` operational từ source metadata.

Verify `korean_english` trước khi archive/upload:

```bash
cd Datasets/korean_english
shasum -a 256 -c SHA256SUMS
wc -l korean_english.jsonl test_data.jsonl
find raw_audio/train -type f -name '*.wav' | wc -l
find raw_audio/test -type f -name '*.wav' | wc -l
```

Expected: checksum pass, 1.966 train rows/WAV và 450 immutable test rows/WAV.
`raw_audio/*.ndjson` chỉ giữ source/canonical metadata và không bị training
scanner đọc. Xem `Datasets/korean_english/README.md`.

### Production holdout tối thiểu

Tạo ngoài training root:

- 500–1.000 negative recordings độc lập từ đúng microphone/room/codec;
- quiet/normal speech English và Vietnamese;
- speech+noise ở SNR bins, ví dụ `20`, `10`, `5`, `0`, `-5 dB`;
- onset/endpoint, short utterance, pause dài, packet gap và streaming chunks;
- metadata `device`, `room`, `speaker`, `noise_type`, `snr_db`, `session_id`.

Khoảng 300 negatives không lỗi chỉ mới cho upper 95% bound xấp xỉ 1% overall.
Muốn claim theo từng noise type cần hàng trăm mẫu độc lập cho từng critical slice.

## 1. Chuẩn bị project và instance

Local project:

```text
/Users/quoctruong/Documents/My_projects/Windify_projects/finetune_asr_model
```

Remote layout:

```text
/workspace/finetune_asr_model/
/workspace/lora_qwen3asr_v36/
```

Khuyến nghị một RTX 5090, CUDA ≥12.8, PyTorch tương thích Blackwell, container
disk ít nhất 150 GB, RAM 64 GB (32 GB là minimum thực dụng), 8 CPU cores. Dùng
on-demand/reliable host cho full run và `tmux` để tránh SSH disconnect.

Tạo archive sau khi data remediation hoàn tất:

```bash
PROJECT_DIR="/Users/quoctruong/Documents/My_projects/Windify_projects/finetune_asr_model"
ARCHIVE_DIR="/Volumes/Windify/asr_qwen3_17_finetuned"
ARCHIVE_PATH="$ARCHIVE_DIR/finetune_asr_v36_upload.tar.gz"
ARCHIVE_SHA256_PATH="$ARCHIVE_PATH.sha256"

# Bảo đảm ổ cứng ngoài đã được mount trước khi tiếp tục.
mkdir -p "$ARCHIVE_DIR"
cd "$PROJECT_DIR"

du -sh Datasets asr-LoRA-finetune-scripts
find Datasets -type f -name '*.wav' | wc -l

COPYFILE_DISABLE=1 tar \
  --no-xattrs \
  --exclude='.DS_Store' \
  --exclude='__pycache__' \
  -czf "$ARCHIVE_PATH" \
  Datasets \
  asr-LoRA-finetune-scripts \
  Dataset_audit_v3.6.md \
  finetune_guide_v3.6.md \
  research_notes

tar -tzf "$ARCHIVE_PATH" >/dev/null
shasum -a 256 "$ARCHIVE_PATH" > "$ARCHIVE_SHA256_PATH"
```

Archive và checksum sau khi tạo sẽ nằm tại
`/Volumes/Windify/asr_qwen3_17_finetuned`. Upload trực tiếp từ ổ ngoài (thay
`<USER>@<HOST>` bằng SSH endpoint của instance):

```bash
rsync -avP --partial \
  "/Volumes/Windify/asr_qwen3_17_finetuned/finetune_asr_v36_upload.tar.gz" \
  "/Volumes/Windify/asr_qwen3_17_finetuned/finetune_asr_v36_upload.tar.gz.sha256" \
  <USER>@<HOST>:/workspace/
```

Trên instance, verify SHA-256 rồi extract dưới
`/workspace/finetune_asr_model`:

```bash
cd /workspace
sha256sum -c finetune_asr_v36_upload.tar.gz.sha256
mkdir -p finetune_asr_model
tar -xzf finetune_asr_v36_upload.tar.gz -C finetune_asr_model
```

Không xóa instance trước khi tải về adapter, merged model, manifests, logs và
eval results.

## 2. Cài environment và pin base revision

Trên instance:

```bash
cd /workspace/finetune_asr_model/asr-LoRA-finetune-scripts
bash 0_survey.sh /workspace/finetune_asr_model/Datasets
bash 1_setup_env.sh

python3 -m pip check
nvidia-smi
cat /workspace/lora_qwen3asr/configs/base_model.json
```

V3.5 evaluation đã dùng resolved revision:

```text
7278e1e70fe206f11671096ffdd38061171dd6e5
```

Để so sánh sạch, v3.6 phải dùng cùng revision hoặc ghi rõ lý do đổi base. Không
dùng floating `main` mà không lưu resolved commit.

```bash
QWEN_BASE_REVISION="$(python3 -c 'import json; print(json.load(open("/workspace/lora_qwen3asr/configs/base_model.json"))["resolved_revision"] or "main")')"
echo "$QWEN_BASE_REVISION"
```

Record thêm code commit, package versions, GPU, precision và dataset checksums.

## 3. Prepare splits đã curate

`korean_english/test_data.jsonl` và `englishcorpus/meta.jsonl` khớp default
exclude regex; scanner chỉ đọc operational manifests:

```bash
mkdir -p /workspace/lora_qwen3asr_v36/data

python3 prepare_data.py \
  --train_dir /workspace/finetune_asr_model/Datasets \
  --output_dir /workspace/lora_qwen3asr_v36/data \
  --val_ratio 0.05 \
  --test_ratio 0.05 \
  --seed 42
```

Expected fingerprint cho preparation pool hiện tại:

```text
57ed7ba8efae4dcbd076ee95646f032460231d551edbeb245d574c9c6e7d7366
```

Assert fingerprint này nếu chưa sửa thêm data. Nếu segment/curate noise hoặc
sửa manifest khác, audit và khóa fingerprint mới:

```bash
jq '{dataset_fingerprint_sha256,accepted_after_dedup,issues,group_method_counts,fixed_split_counts,splits}' \
  /workspace/lora_qwen3asr_v36/data/data_audit.json

wc -l /workspace/lora_qwen3asr_v36/data/*.jsonl
```

Go gate cho prepared data:

- `malformed_json`, `missing_audio_file`, `invalid_wav`, `invalid_target` = 0;
- duration rejects đều đã được review/giải thích;
- exact duplicate không cross split; conflicting labels được quarantine;
- `row_fallback` không còn ở multi-utterance speaker/session/parent sources;
- `fixed_split_counts.train` có 1.966 Korean rows;
- `G00059` không xuất hiện trong prepared train/validation/internal-test và
  production holdout hash overlap với train = 0;
- train/validation/test distributions và final fingerprint được commit/lưu.

Test set là immutable. Validation dùng chọn ratio/checkpoint; test chỉ chạy sau
khi chốt candidate.

## 4. Tạo hai training mixtures cho ablation

Natural mixture hiện có 1.686 negative / 49.445 train rows = 3,41%.
Không có tỷ lệ negative chính thức từ Qwen. Chạy ít nhất hai pilot:

- `NATURAL`: giữ distribution 3–4%;
- `NEG_X3`: lặp có chủ đích mỗi negative ba lần tổng cộng, khoảng 9,5% với
  inventory hiện tại.

Tạo balanced manifest sau split để không làm negative duplicate cross split:

```bash
cd /workspace/lora_qwen3asr_v36/data
cp train.jsonl train_natural.jsonl

{
  cat train_natural.jsonl
  jq -c 'select(.sample_type == "negative")' train_natural.jsonl
  jq -c 'select(.sample_type == "negative")' train_natural.jsonl
} > train_neg_x3.jsonl

for FILE in train_natural.jsonl train_neg_x3.jsonl; do
  echo "$FILE"
  jq -r '.sample_type' "$FILE" | sort | uniq -c
  sha256sum "$FILE"
done
```

Đây là deliberate sampling, không phải data dedup failure. Với inventory hiện
tại, `NEG_X3` có 52.817 rows, 5.058 negative, 9,58%, tương đương khoảng 3.302
optimizer steps ở effective batch 16.

Không tăng negative ratio thêm nếu chưa đo speech false-reject. Candidate tốt
nhất thường cần thêm **speech+noise positives**, không chỉ noise-only.

## 5. Record baselines trên validation và production dev

Chạy base Qwen và v3.5 với cùng greedy decoding/auto-language:

```bash
mkdir -p /workspace/lora_qwen3asr_v36/eval_results

python3 5_evaluate.py \
  --test_file /workspace/lora_qwen3asr_v36/data/validation.jsonl \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --base_revision "$QWEN_BASE_REVISION" \
  --base_only \
  --output /workspace/lora_qwen3asr_v36/eval_results/validation_base.json
```

Chạy riêng v3.5 merged model trên cùng file và lưu output. Baseline report phải
có English WER, Vietnamese CER/WER, LID accuracy, negative hallucination theo
type, mean/p95 hallucinated characters và speech empty-output rate. Nếu evaluator
chưa báo Vietnamese WER hoặc speech false-reject, bổ sung metric trước khi chọn
v3.6.

Auto-language là evaluation chính cho native no-speech. Nếu production force
language, chạy thêm forced EN/VI suite sau VAD và không dùng auto-language result
để suy ra behavior forced mode.

## 6. Smoke test bắt buộc

Smoke dùng 64 train / 32 validation / 5 optimizer steps. Chạy lần lượt cho
natural và balanced manifest nếu data loader/mixing khác nhau.

```bash
mkdir -p /workspace/lora_qwen3asr_v36/{logs,checkpoints-smoke,adapter-smoke,configs-smoke}
set -o pipefail

python3 qwen3_asr_lora_sft.py \
  --model_revision "$QWEN_BASE_REVISION" \
  --train_file /workspace/lora_qwen3asr_v36/data/train_neg_x3.jsonl \
  --eval_file /workspace/lora_qwen3asr_v36/data/validation.jsonl \
  --output_dir /workspace/lora_qwen3asr_v36/checkpoints-smoke \
  --final_adapter_dir /workspace/lora_qwen3asr_v36/adapter-smoke \
  --config_dir /workspace/lora_qwen3asr_v36/configs-smoke \
  --max_train_samples 64 \
  --max_eval_samples 32 \
  --max_steps 5 \
  --save_steps 5 \
  --eval_steps 5 \
  2>&1 | tee /workspace/lora_qwen3asr_v36/logs/smoke.log
```

Smoke pass khi:

- finite loss, nonzero trainable gradients/expected trainable parameter count;
- preflight decode có English, Vietnamese và từng negative type;
- supervised labels không all `-100`, negative target render đúng;
- checkpoint save/reload/merge được;
- qualitative inference trả plausible speech và empty text cho negatives;
- GPU không OOM và còn memory headroom.

## 7. Pilot matrix

Giữ mọi major factor giống nhau, chỉ đổi mixture/init:

| Candidate   | Init            | Train manifest                      | Mục đích               |
| ----------- | --------------- | ----------------------------------- | ---------------------- |
| P0          | exact base      | `train_natural.jsonl`               | Baseline natural mix   |
| P1          | exact base      | `train_neg_x3.jsonl`                | Test 9–10% negative    |
| P2          | exact base      | P1 + grouped noisy-speech positives | Candidate robust chính |
| P3 optional | v3.5 checkpoint | mixture thắng                       | Test continual init    |

Script hiện tại tạo LoRA mới trên base và không load một final adapter tùy ý làm
init. P3 chỉ được chạy bằng exact resumable v3.5 trainer checkpoint tương thích,
hoặc sau khi implement/test adapter-init support; không giả vờ resume bằng cách
đổi `--model_path` sang merged v3.5.

Chạy 500-step pilot cho P0/P1 trước. Ví dụ P1:

```bash
python3 qwen3_asr_lora_sft.py \
  --model_revision "$QWEN_BASE_REVISION" \
  --train_file /workspace/lora_qwen3asr_v36/data/train_neg_x3.jsonl \
  --eval_file /workspace/lora_qwen3asr_v36/data/validation.jsonl \
  --output_dir /workspace/lora_qwen3asr_v36/checkpoints-p1 \
  --final_adapter_dir /workspace/lora_qwen3asr_v36/adapter-p1 \
  --config_dir /workspace/lora_qwen3asr_v36/configs-p1 \
  --lora_scope both \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --batch_size 1 \
  --grad_acc 16 \
  --lr 2e-5 \
  --epochs 1 \
  --max_steps 500 \
  --save_steps 250 \
  --eval_steps 250 \
  2>&1 | tee /workspace/lora_qwen3asr_v36/logs/p1.log
```

Merge từng pilot bằng `4_inference.py`, rồi evaluate cùng validation + production
dev bằng `5_evaluate.py`. P1 chỉ thắng nếu hallucination giảm mà English/VI và
quiet/noisy speech false-reject không regress. Nếu P0 và P1 cùng kém trên noisy
speech, ưu tiên P2 augmentation thay vì tiếp tục tăng negative ratio.

### Noisy-speech positives cho P2

Tạo variants từ subset speech sạch tại nhiều SNR, ví dụ 20/10/5/0/-5 dB. Giữ:

- transcript không đổi;
- `source_id=clean_parent_id`;
- `noise_parent_id`, `snr_db`, transform seed/version;
- clean parent và mọi child cùng split;
- noise recording không cross train/test qua crop/gain khác nhau.

Spot-check SNR thấp để chắc speech vẫn recognizable. Official torchaudio có
`add_noise()` để scale theo SNR: [audio augmentation tutorial](https://docs.pytorch.org/audio/stable/tutorials/audio_data_augmentation_tutorial.html#adding-background-noise).

## 8. Full LoRA run

Chỉ chạy full sau khi một pilot pass multi-objective gate. Với P1 hiện tại,
một epoch khoảng 3.302 optimizer steps. Không hard-code `max_steps`; để
`epochs=1` chạy hết curated manifest.

```bash
python3 qwen3_asr_lora_sft.py \
  --model_revision "$QWEN_BASE_REVISION" \
  --train_file /workspace/lora_qwen3asr_v36/data/train_neg_x3.jsonl \
  --eval_file /workspace/lora_qwen3asr_v36/data/validation.jsonl \
  --output_dir /workspace/lora_qwen3asr_v36/checkpoints \
  --final_adapter_dir /workspace/lora_qwen3asr_v36/final_adapter \
  --config_dir /workspace/lora_qwen3asr_v36/configs \
  --lora_scope both \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --batch_size 1 \
  --grad_acc 16 \
  --lr 2e-5 \
  --epochs 1 \
  --warmup_ratio 0.02 \
  --save_steps 400 \
  --eval_steps 400 \
  --save_total_limit 3 \
  2>&1 | tee /workspace/lora_qwen3asr_v36/logs/full.log
```

Theo dõi `train_loss`, `eval_loss`, GPU memory và qualitative samples; loss chỉ
là diagnostic. Dừng và điều tra nếu loss NaN/Inf, validation tăng liên tục,
negative prediction mode-collapses thành một câu lặp, hoặc speech false-reject
tăng rõ rệt. Resume chỉ từ checkpoint cùng code/data/config fingerprint.

## 9. Merge và offline final test

```bash
python3 4_inference.py \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --base_revision "$QWEN_BASE_REVISION" \
  --adapter /workspace/lora_qwen3asr_v36/final_adapter \
  --merged_model /workspace/lora_qwen3asr_v36/merged_model

python3 5_evaluate.py \
  --test_file /workspace/lora_qwen3asr_v36/data/test.jsonl \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --base_revision "$QWEN_BASE_REVISION" \
  --tuned_model /workspace/lora_qwen3asr_v36/merged_model \
  --output /workspace/lora_qwen3asr_v36/eval_results/offline_comparison.json
```

Ngoài base-v3.6 comparison, chạy v3.5 và v3.6 trên cùng immutable production
test. Báo paired bootstrap CI cho WER/CER deltas và binomial CI cho hallucination
/ false-reject. Với reference rỗng, không dùng WER; dùng:

- `final_hallucination_rate = nonempty normalized prediction / N_negative`;
- native `language None<asr_text>` contract rate trước parser;
- by-type hallucination;
- mean/p95 hallucinated chars/tokens và top repeated strings;
- speech false-reject/empty-output rate.

Không chọn lại checkpoint sau khi xem final test. Nếu fail, quay lại dev với một
experiment version mới và giữ test audit trail.

### Korean-accented English immutable test (`G00059`)

Chỉ chạy sau khi đã chốt candidate. Manifest dùng audio paths relative với
dataset directory, vì vậy chạy từ đúng CWD:

```bash
cd /workspace/finetune_asr_model/Datasets/korean_english

python3 ../../asr-LoRA-finetune-scripts/5_evaluate.py \
  --test_file test_data.jsonl \
  --base_model Qwen/Qwen3-ASR-1.7B \
  --base_revision "$QWEN_BASE_REVISION" \
  --tuned_model /workspace/lora_qwen3asr_v36/merged_model \
  --output /workspace/lora_qwen3asr_v36/eval_results/korean_english_G00059_v36.json
```

Chạy thêm v3.5 merged model trên đúng manifest và lưu file khác. Báo WER,
utterance bootstrap CI, LID accuracy và delta v3.6-v3.5. Không dùng `G00059`
để thay đổi negative ratio, LoRA config, checkpoint hoặc VAD threshold.

## 10. Streaming và production-path evaluation

Official Qwen streaming hiện dùng vLLM backend. Giữ đúng production config:

```bash
python3 -m pip install --requirement requirements-streaming.txt
python3 -m pip check

python3 6_streaming_evaluate.py \
  --test_file /workspace/lora_qwen3asr_v36/data/test.jsonl \
  --model Qwen/Qwen3-ASR-1.7B \
  --model /workspace/lora_qwen3asr_v36/merged_model \
  --max_samples 0 \
  --input_step_ms 500 \
  --chunk_size_sec 2.0 \
  --unfixed_chunk_num 2 \
  --unfixed_token_num 5 \
  --output /workspace/lora_qwen3asr_v36/eval_results/streaming_comparison.json
```

Đo cả final và transient hallucination. UI có thể đã hiển thị text sai dù final
được clear; nên bổ sung time-to-first-false-text và time-to-clear nếu partial
hypotheses được đưa ra client. Xem [official streaming inference](https://github.com/QwenLM/Qwen3-ASR#streaming-inference).

Chạy thêm đúng hai file thực tế `107_user.wav`, `110_user.wav` và các recording
đã tái hiện bug, nhưng chỉ dùng chúng như regression examples nếu không có
ground-truth/coverage đủ lớn.

## 11. VAD/no-speech gate trong production

Fine-tuning không nên là hàng rào duy nhất. Pipeline khuyến nghị:

```text
audio chunks -> VAD/endpointing -> đủ voiced duration? -> Qwen3-ASR
                                       no  -> empty result
                                       yes -> ASR result + output gate
```

Tune trên development set rồi khóa:

- VAD threshold;
- minimum accumulated voiced duration;
- `min_speech_duration_ms`, `min_silence_duration_ms`, speech padding;
- endpoint timeout và chunk buffering;
- rule bỏ ASR text khi VAD không xác nhận speech.

Đo VAD false accept, false reject, endpoint latency và end-to-end ASR
hallucination. Silero VAD hỗ trợ 8/16 kHz và các knobs trên, nhưng threshold phải
tune cho device/domain này: [official Silero VAD API](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py).

Không copy Whisper `no_speech_prob`/`no_speech_threshold` sang Qwen. Đó là logic
model-specific; Qwen wrapper không expose cùng score và dùng output contract
khác. Xem [official Whisper transcribe logic](https://github.com/openai/whisper/blob/main/whisper/transcribe.py).

## 12. Artifact và rollback

Trước khi hủy instance, giữ tối thiểu:

```text
final_adapter/
merged_model/
configs/base_model.json
configs/experiment_manifest.json
configs/gpu.txt
logs/
eval_results/
data/data_audit.json
data/{train_natural,train_neg_x3,validation,test}.jsonl
production_test_manifest + labels + hashes
korean_english/test_data.jsonl + SHA256SUMS
normalizer/evaluator versions
VAD/streaming configuration
```

```bash
cd /workspace
tar -czf qwen3asr_v36_results.tar.gz \
  lora_qwen3asr_v36/final_adapter \
  lora_qwen3asr_v36/merged_model \
  lora_qwen3asr_v36/configs \
  lora_qwen3asr_v36/logs \
  lora_qwen3asr_v36/eval_results \
  lora_qwen3asr_v36/data/data_audit.json \
  lora_qwen3asr_v36/data/validation.jsonl \
  lora_qwen3asr_v36/data/test.jsonl \
  finetune_asr_model/Datasets/korean_english/test_data.jsonl \
  finetune_asr_model/Datasets/korean_english/SHA256SUMS

sha256sum qwen3asr_v36_results.tar.gz \
  > qwen3asr_v36_results.tar.gz.sha256
```

Retain v3.5 artifact/config làm rollback. Deploy v3.6 theo staged rollout và log
empty/non-empty decisions, VAD decisions, language, latency và opt-in failure
audio theo privacy policy.

## Ưu tiên bổ sung tiếp theo

Không cần tải thêm dataset để bắt đầu pilot hiện tại. Khi bổ sung, làm theo thứ
tự này và khóa HF revision/hash:

1. `google/fleurs` configs `en_us`/`vi_vn`: immutable external evaluation only;
   không đưa train/dev/test FLEURS vào v3.6 train.
2. `openslr/librispeech_asr` `clean/train.100`: optional English clean expansion,
   giữ `speaker_id`; local v3.5 đã có 5.000 LibriSpeech rows nên deduplicate chéo
   trước khi ingest.
3. `corypaik/musan`: ưu tiên noise và instrumental/non-vocal music đã review để
   tạo negative/noisy-speech; tuyệt đối không gán empty target cho speech slice.
4. `EaseZh/rirs_noises`: optional simulated RIR để tạo reverberant hard positives;
   clean parent và mọi derivative luôn cùng split.
5. EdAcc là optional accented/conversational English hard eval. DNS5, FSD50K,
   Speech Commands `_silence_` và VocalSound chỉ ingest sau các license,
   provenance, contamination và grouping checks ghi trong research note.
6. Bỏ qua Common Voice 17 trên Hugging Face cho run này vì official repository
   đã chuyển distribution sang Mozilla Data Collective. Chưa dùng Viet-Bud500
   do dataset card mâu thuẫn license và thiếu grouping đáng tin cậy.
7. Production microphone negatives và low-SNR positives vẫn quan trọng hơn
   generic public noise; không Hugging Face dataset nào thay được immutable
   500–1.000 production room/microphone/codec clips.
8. Implement data-builder có parent grouping, near-duplicate detection,
   speech+noise augmentation manifest và automated split-leakage assertions.

Nguồn, license caveat và field mapping chi tiết:
[`research_notes/huggingface_datasets_v3.6.md`](research_notes/huggingface_datasets_v3.6.md).

## Checklist cuối

- [x] `vietnamese-english-voice` permission được người dùng xác nhận đã nhận từ
      tác giả; giữ grant scope/evidence trong private experiment records.
- [ ] License/provenance/consent của các source khác và mọi source mới đã duyệt.
- [ ] 100% negative mới đã review không có recognizable speech.
- [x] Korean official train/test speaker-disjoint, hash-verified và fixed split.
- [ ] Production holdout không overlap train.
- [x] `englishcorpus` và `korean_english` đã speaker-disjoint/group-split.
- [ ] Vietnamese augmented/noise còn lại đã clean/noise parent group-split.
- [ ] Final data fingerprint, code revision, base revision, seed đã khóa.
- [ ] Smoke save/reload/merge pass.
- [ ] P0/P1/P2 so sánh trên cùng dev suite.
- [ ] English WER, Vietnamese CER+WER, LID và per-slice metrics pass.
- [ ] Negative final/transient hallucination và speech false-reject pass với CI.
- [ ] Auto-language và production forced-language/VAD modes đều được test.
- [ ] Offline + vLLM streaming production path pass.
- [ ] Artifacts/checksums đã tải về; v3.5 rollback còn nguyên.

Nguồn nghiên cứu và source boundaries chi tiết ở
[`research_notes/qwen3_asr_v3.6_research.md`](research_notes/qwen3_asr_v3.6_research.md).
