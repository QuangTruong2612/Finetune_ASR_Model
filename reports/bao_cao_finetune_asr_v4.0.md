# BÁO CÁO KỸ THUẬT: HUẤN LUYỆN VÀ ĐÁNH GIÁ ĐỐI ĐẦU MÔ HÌNH QWEN3-ASR v4.0

## Phương Án 1A: 100% Unfrozen Audio Tower (Full-tune) + LoRA LLM Decoder

* **Mô hình gốc (Base):** `Qwen/Qwen3-ASR-1.7B` (revision `7278e1e70fe206f11671096ffdd38061171dd6e5`)
* **Phần cứng huấn luyện & đánh giá:** NVIDIA GeForce RTX 5090 (32GB VRAM, Compute Capability 12.0, `bfloat16`)
* **Bộ công cụ đo lường:** `jiwer 4.0.0`, chuẩn hóa chuỗi (`NFC`, xóa dấu câu, `casefold`)
* **Dữ liệu nguồn đối chiếu:** `head_to_head_benchmark_results.json`, `eval_results_v40.json`, `quang_tri_eval_v40.json`, `data_audit_v40.json`, `experiment_manifest.json`

---

## 1. TỔNG QUAN KIẾN TRÚC & DỮ LIỆU HUẤN LUYỆN

### 1.1. Khác biệt kiến trúc cốt lõi của v4.0 so với v3.6

| Thành phần | Qwen3-ASR Base (Gốc) | Model v3.6 (`--lora_scope both`) | Model v4.0 (Phương án 1A) |
| :--- | :--- | :--- | :--- |
| **Audio Tower (317.48M params)** | Đóng băng (Pre-trained) | Gắn LoRA (r=16) trên `fc1`, `fc2`, `out_proj`; phần lớn trọng số gốc đóng băng | **Mở khóa Full-tune 100%** (397 tensors / 317,477,504 params, `lr = 1.5e-5`) |
| **LLM Decoder** | Đóng băng (Pre-trained) | LoRA (r=16, alpha=32) trên Attention & MLP | LoRA (`--lora_scope decoder`, r=16, alpha=32, 17,432,576 params, `lr = 2e-5`) |
| **Tổng tham số huấn luyện** | 0 (Zero-shot) | Chỉ LoRA adapters | **334,910,080 / 2,055,485,056 (16.29%)** |
| **Artifact đóng gói** | Base model gốc | `adapter_model.safetensors` (~98 MB) | `audio_tower.safetensors` (605.59 MiB) + `adapter_model.safetensors` (66.55 MiB) |

### 1.2. Cấu trúc Super Dataset v4.0 (`data_audit_v40.json`, `seed=42`)

Tổng quy mô dữ liệu đạt **25,621 mẫu (68.04 giờ)**, phân tách chặt chẽ theo nhóm người nói (`group_id`) nhằm loại bỏ rò rỉ dữ liệu giữa các tập:

| Phân vùng (Split) | Số mẫu | Thời lượng | Tiếng Việt | Tiếng Anh | Negative (`None`) | Phân bổ vùng miền TV (Trung / Bắc / Nam / Phổ thông) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** (`train_v40.jsonl`) | **20,230** | 53.33 giờ | 11,064 | 9,086 | 80 | 5,399 / 901 / 868 / 3,896 |
| **Validation** (`validation_v40.jsonl`) | **2,679** | 7.16 giờ | 1,533 | 1,136 | 10 | 808 / 123 / 116 / 486 |
| **Test** (`test_v40.jsonl`) | **2,712** | 7.55 giờ | 1,566 | 1,136 | 10 | **830 / 126 / 124 / 486** |
| **Tổng cộng** | **25,621** | **68.04 giờ** | **14,163** | **11,358** | **100** | **7,037 / 1,150 / 1,108 / 4,868** |

*Thành phần tập Test (2,712 mẫu):* `English_Everyday_Conversation` (1,073), `ViMD` (763), `vlsp2020_vinai` (367), `VietMed` (164), `NewsASR` (153), `Short_En_Elevenlabs` (63), `Short_Vi_Elevenlabs` (63), `Short_Mix_Elevenlabs` (56), `synthetic_negatives` (10). Trong đó nhóm phương ngữ **Miền Trung (830 mẫu)** gồm các mẫu Central của `ViMD` và `VietMed`; 486 mẫu tiếng Việt còn lại thuộc nhóm `standard` (`vlsp2020_vinai`, `NewsASR`, `ElevenLabs`).

---

## 2. KẾT QUẢ ĐÁNH GIÁ ĐỐI ĐẦU KHÁCH QUAN (HEAD-TO-HEAD BENCHMARK)

Toàn bộ 3 mô hình (`Base Model`, `Model v3.6`, `Model v4.0`) được đánh giá đồng thời trên **cùng GPU RTX 5090**, **cùng môi trường runtime**, **cùng tập dữ liệu** (`10 file thực địa Quảng Trị` và `2,712 mẫu test_v40.jsonl`), sử dụng cùng kịch bản `run_head_to_head_benchmark.py` (batch inference, `merge_and_unload()`, `bfloat16`):

| Chỉ số đánh giá | Base Model (Qwen3-ASR) | Model v3.6 (LoRA `both`) | Model v4.0 (100% Audio Tower + LoRA) | Chênh lệch v4.0 vs v3.6 | Chênh lệch v4.0 vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Quảng Trị WER (10 file IoT, 84 từ)** | 64.29% | 38.10% | **32.14%** | **-5.96 điểm %** | **-32.15 điểm %** |
| **Quảng Trị CER (10 file IoT)** | 36.39% | 23.50% | **19.48%** | **-4.02 điểm %** | **-16.91 điểm %** |
| **Số file Quảng Trị đạt 0.0% WER** | 0 / 10 | **3 / 10** | 2 / 10 | -1 file | +2 file |
| **Số file Quảng Trị lỗi cao (>50% WER)** | 6 / 10 | 2 / 10 | **2 / 10** | 0 | -4 file |
| **Tổng thể Speech WER (2,702 mẫu)** | 15.08% | 13.84% | **12.37%** | **-1.47 điểm %** | **-2.71 điểm %** |
| **Tổng thể Speech CER (2,702 mẫu)** | 10.23% | 9.56% | **8.83%** | **-0.73 điểm %** | **-1.40 điểm %** |
| **Tiếng Việt tổng thể WER (1,566 mẫu)** | 14.99% | 14.17% | **12.30%** | **-1.87 điểm %** | **-2.69 điểm %** |
| **Tiếng Việt tổng thể CER (1,566 mẫu)** | 10.07% | 9.80% | **8.87%** | **-0.93 điểm %** | **-1.20 điểm %** |
| — *Phương ngữ Miền Trung WER (830 mẫu)* | 16.92% | 15.77% | **13.54%** | **-2.23 điểm %** | **-3.38 điểm %** |
| — *Phương ngữ Miền Trung CER (830 mẫu)* | 11.19% | 10.91% | **9.77%** | **-1.14 điểm %** | **-1.42 điểm %** |
| — *Giọng Miền Bắc WER (126 mẫu)* | 10.71% | 10.60% | **9.13%** | **-1.47 điểm %** | **-1.58 điểm %** |
| — *Giọng Miền Bắc CER (126 mẫu)* | 8.22% | 8.10% | **7.01%** | **-1.09 điểm %** | **-1.21 điểm %** |
| — *Giọng Miền Nam WER (124 mẫu)* | 9.40% | 10.68% | **8.93%** | **-1.75 điểm %** | **-0.47 điểm %** |
| — *Giọng Miền Nam CER (124 mẫu)* | 6.89% | 7.75% | **6.73%** | **-1.02 điểm %** | **-0.16 điểm %** |
| **Tiếng Anh WER (1,136 mẫu)** | 15.44% | **12.54%** | 12.61% | +0.07 điểm % | **-2.83 điểm %** |
| **Tiếng Anh CER (1,136 mẫu)** | 10.84% | **8.71%** | 8.72% | +0.01 điểm % | **-2.12 điểm %** |
| **Tỷ lệ ảo giác âm tĩnh (Negative 10 mẫu)** | 0.00% | 0.00% | **0.00%** | 0.00% | 0.00% |

> **Ghi chú minh bạch về sai số chế độ suy luận (`batch_size=1` vs `batch_size=16`):**
> * Trong lần chạy đánh giá đơn lẻ (`eval_quang_tri_v40.py` & `eval_test_v40.py`, `batch_size=1`, chưa gọi `merge_and_unload()`), Model v4.0 đạt **30.95% WER / 19.20% CER** (3/10 file đạt 0.0% WER) trên tập Quảng Trị và **12.41% Overall WER** (VN 12.35%, Trung 13.62%, Bắc 9.11%, Nam 9.00%, EN 12.61%) trên tập `test_v40.jsonl`.
> * Sự chênh lệch nhỏ giữa 2 chế độ (`30.95%` vs `32.14%` trên 10 file Quảng Trị, tương đương thay đổi 1 từ trên tổng 84 từ chuẩn) bắt nguồn từ sai số dấu phẩy động `bfloat16` khi batch padding và merge trọng số LoRA. Toàn bộ bảng so sánh trong báo cáo này dùng **cùng một cấu hình Head-to-Head** để bảo đảm tính công bằng tuyệt đối giữa Base, v3.6 và v4.0.

---

## 3. ĐỐI SOÁT CHI TIẾT 10 TỆP ÂM THANH THỰC ĐỊA QUẢNG TRỊ (IOT)

Trích xuất nguyên bản từ `head_to_head_benchmark_results.json` (tổng 84 từ chuẩn):

| File | Ground Truth (Chuẩn) | Base Model (WER) | Model v3.6 (WER) | Model v4.0 (WER) | Nhận xét |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `007_user.wav` | quả táo tiếng anh là gì (lặp 3 lần) | quà tảo tiệm An La Di (x3) **(100.0%)** | Quà tảo điểm anh là gì? (x3) **(50.0%)** | Quà tảo điểm anh là gì? (x3) **(50.0%)** | Giọng khàn, âm rung lặp nhanh; v3.6 và v4.0 ngang nhau |
| `010_user.wav` | quả táo trong tiếng anh là gì | quả đảo không được ăn ra đi. **(85.71%)** | Quạt, tao không biết anh đang đi. Anh đang đi. **(128.57%)** | Quạt, tao không biết anh đang đi. **(85.71%)** | **v4.0 tốt hơn:** tránh được lỗi ảo giác lặp cụm của v3.6 |
| `016_user.wav` | quả táo trong tiếng anh là gì | กว่า tạoความติดอัลลิเจีย **(100.0%)** | quả táo trong tiếng anh là gì **(0.0%)** | Quà tặng trong tiếng Anh là gì? **(28.57%)** | Base ảo giác tiếng Thái; v3.6 đạt 0% (v4.0 đạt 0% ở batch=1) |
| `025_user.wav` | quả táo trong tiếng anh là gì | quả tạo năng lượng là gì? **(57.14%)** | quả táo trong tiếng anh là gì **(0.0%)** | **Quả táo trong tiếng Anh là gì? (0.0%)** | Cả v3.6 và v4.0 chuẩn xác 100% |
| `028_user.wav` | cái bàn trong tiếng anh là gì | ban đóng tiếng Anh là gì? **(42.86%)** | bạn đang tiếng anh là gì **(42.86%)** | **Ban trong tiếng Anh là gì? (28.57%)** | **v4.0 tốt hơn:** bắt đúng cụm "trong tiếng Anh là gì" |
| `029_user.wav` | cây xanh giúp ích gì cho môi trường | cây sen giúp ít nhi có môi trường về **(62.5%)** | cây sen giúp ích gì cho môi trường vậy **(25.0%)** | **Cây xanh giúp ích gì cho môi trường vậy? (12.5%)** | **v4.0 vượt trội:** sửa đúng biến âm nặng "cây sen" → "Cây xanh" |
| `031_user.wav` | cái bàn trong tiếng anh là gì | Cải ban trong tiếng Anh là gì? **(28.57%)** | cái ban trong tiếng anh là gì **(14.29%)** | **Cái ban trong tiếng Anh là gì? (14.29%)** | Sửa đúng "Cải" → "Cái", chỉ thiếu dấu huyền (CER 3.45%) |
| `034_user.wav` | cái bàn trong tiếng anh là gì | ban công chợ An La Di. **(100.0%)** | bạn có thể ăn la di **(100.0%)** | **Ban công việc là gì? (71.43%)** | **v4.0 tốt hơn:** v3.6 lạc đề 100%, v4.0 giữ được đuôi "là gì" |
| `035_user.wav` | hôm nay tôi muốn học về môi trường | Hôm nay tôi học về môi trường. **(12.5%)** | hôm nay tôi học về môi trường **(12.5%)** | Hôm nay tôi học về môi trường. **(12.5%)** | Người nói nuốt âm "muốn", cả 3 bản cùng nhận diện chuẩn phần còn lại |
| `069_user.wav` | cây xanh giúp ích gì cho môi trường | cây xanh giúp ít gì cho môi trường **(12.5%)** | cây xanh giúp ích gì cho môi trường **(0.0%)** | **Cây xanh giúp ích gì cho môi trường? (0.0%)** | Cả v3.6 và v4.0 chuẩn xác 100%, sửa đúng "ít" → "ích" |
| **TỔNG HỢP** | **84 từ chuẩn** | **WER 64.29% / CER 36.39%** | **WER 38.10% / CER 23.50%** | **WER 32.14% / CER 19.48%** | **v4.0 giảm 5.96 điểm % WER so với v3.6 và 32.15 điểm % so với Base** |

---

## 4. THÔNG SỐ & DIỄN BIẾN HUẤN LUYỆN (TRAINING DYNAMICS)

Trích xuất từ `experiment_manifest.json` và `start_v40_training.sh`:

* **Cấu hình tối ưu hóa:** `epochs = 2.0`, `batch_size = 1`, `grad_acc = 16` (effective batch size = 16), `estimated_optimizer_steps = 2,529`, `lr = 2e-5` (LoRA Decoder), `audio_tower_lr = 1.5e-5` (Unfrozen Audio Tower), `cosine` scheduler, `warmup_ratio = 0.03`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, `sdpa`, `bfloat16`, `seed = 42`.
* **Diễn biến Validation Loss (trên `max_eval_samples = 512`):**
  * Step 1 (Train loss khởi điểm): `11.1793`
  * Step 500: `eval_loss = 0.4189`
  * Step 1,000: `eval_loss = 0.4031`
  * Step 1,500: `eval_loss = 0.3967`
  * Step 2,000: `eval_loss = 0.3929`
  * **Step 2,500 (Cuối):** `eval_loss = 0.3921`
* **Trọng số đầu ra (`final_adapter/`):**
  * `audio_tower.safetensors`: **605.59 MiB** (635,003,480 bytes — 397 tensors)
  * `adapter_model.safetensors`: **66.55 MiB** (69,785,520 bytes — LoRA r=16 trên 196 modules LLM Decoder)
  * Toàn vẹn kiểm định qua `ARTIFACT_SHA256SUMS`.

---

## 5. KẾT LUẬN XẾP HẠNG & KHUYẾN NGHỊ RELEASE

1. **Xếp hạng đối đầu trực tiếp (Head-to-Head):** **#1 Model v4.0** > **#2 Model v3.6** > **#3 Base Model**.
   * Model v4.0 thắng toàn diện trên mọi lát cắt tiếng Việt (Quảng Trị **32.14%** vs 38.10%, Tổng tiếng Việt **12.30%** vs 14.17%, Phương ngữ Trung **13.54%** vs 15.77%, Giọng Bắc **9.13%** vs 10.60%, Giọng Nam **8.93%** vs 10.68% — khắc phục luôn điểm thụt lùi giọng Nam của v3.6 so với Base).
   * **Không suy giảm tiếng Anh (Zero-forgetting):** Trên cùng 1,136 mẫu tiếng Anh, v4.0 đạt **12.61% WER** so với **12.54%** của v3.6 (chênh lệch +0.07 điểm % không đáng kể).
   * **An toàn chống ảo giác:** Duy trì **0.00%** ảo giác trên 10 mẫu âm thanh tĩnh/nhiễu nền, đồng thời loại bỏ lỗi lặp cụm từ ở audio nhiễu nặng (file `010_user.wav`).
2. **Khuyến nghị triển khai Production:**
   * Đề xuất triển khai **Model v4.0** theo lộ trình Canary **10% → 50% → 100%**, giữ v3.6 làm rollback dự phòng.
   * Khi đóng gói suy luận (vLLM / TensorRT-LLM), bắt buộc nạp và merge **cả** `audio_tower.safetensors` và `adapter_model.safetensors` vào đúng base revision `7278e1e70fe206f11671096ffdd38061171dd6e5`; tổng số tham số suy luận không đổi (1.7B), đảm bảo độ trễ và VRAM tương đương v3.6.
   * Hướng cải tiến v4.1: Bổ sung 200–300 mẫu giọng địa phương thu trực tiếp từ thiết bị IoT thực tế kết hợp SpecAugment miền tần số để kéo giảm WER trên các ca tạp âm/nuốt âm nặng (`007`, `010`, `034`).
