# `create_data`: Pipeline 1 Câu → 1 Ref → 1 File `wave_final` (ASR Miền Trung)

Luồng chuẩn hóa dữ liệu ASR tiếng Việt **Miền Trung**:

1. Đọc danh sách câu đầu vào (`.txt`, `.jsonl`, hoặc `.csv`).
2. Duyệt từng câu → lấy **đúng 1 ref voice duy nhất** (**1 ref chỉ dùng để tạo tối đa 1 file wave**).
3. Gọi TTS API / SDK (`vieneu_api`, `vieneu_local`, hoặc `vbee`) tạo audio thô trong RAM (**không** lưu file thô thứ 2).
4. Xử lý ngẫu nhiên theo tần suất qua `augment_audio.py`: kéo ngắn–dài Praat TD-PSOLA + méo giọng đủ kiểu + trộn đa lớp tạp âm đời thực với **tỷ lệ giọng/tạp âm chuẩn kiểu ghi âm** (giọng không to đè noise quá nhiều).
5. Xuất **đúng 1 file `wave_final` duy nhất** cho mỗi câu (`<out_dir>/<sample_id>.wav`) + `manifest.jsonl` chuẩn `Qwen3-ASR`.

---

## 1. Cấu trúc thư mục

| File / Thư mục                | Chức năng                                                                                                                                                                                                                     |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tts_providers.py`            | Client gọi **VieNeu Cloud API** (`vieneu_api`), **VieNeu Local Clone SDK** (`vieneu_local`), và **Vbee API** (`vbee`)                                                                                                         |
| `extract_reference_voices.py` | Trích lọc giọng Miền Trung nặng thật (chỉ từ tập `train` của `ViMD`) vào `ref_voices/`                                                                                                                                        |
| `augment_audio.py`            | Bộ augment theo tần suất: kéo ngắn–dài Praat + 6 kiểu méo giọng + 0–4 lớp tạp âm cân bằng kiểu ghi âm                                                                                                                         |
| `generate_dataset.py`         | Script chính chạy chuẩn **1 câu → 1 ref (dùng 1 lần) → 1 file `wave_final` duy nhất**                                                                                                                                         |
| `noise_bank/`                 | Kho tạp âm đời thực đa dạng 6 nhóm: quán cà phê (`demand_cafe`), đám đông (`ambient_noise_audio`), giao thông (`esc50_traffic`), thiên nhiên (`esc50_nature`), sinh hoạt trong nhà (`esc50_home`), động vật (`esc50_animals`) |
| `ref_voices/`                 | Các giọng mẫu Miền Trung thật đã trích từ `ViMD/train`                                                                                                                                                                        |

---

## 2. Quy tắc Random & Tỷ lệ giọng/noise chuẩn ghi âm (`augment_audio.py`)

- **Kéo ngắn / kéo dài (Praat TD-PSOLA):** `15%` nói gấp (`0.74–0.84×`) · `20%` hơi nhanh (`0.85–0.94×`) · `20%` bình thường (`0.95–1.05×`) · `25%` kéo dài (`1.08–1.22×`) · `20%` kéo dài sâu (`1.23–1.40×`) + `65%` co giãn không đều từng vế câu.
- **Méo giọng đủ kiểu:** `20%` giữ gốc · `20%` trầm nặng & nén F0 Bắc Trung Bộ · `15%` trầm ồm/đục · `15%` cao mỏng trẻ em · `15%` khàn + nghẹt mũi · `15%` mic/loa IoT (`bandpass + Opus + overdrive mềm`). Không thêm hiss/ù điện giả.
- **Giảm chất studio & cân bằng giọng/noise kiểu ghi âm thật:**
  - Làm dịu giọng kiểu ghi âm ở khoảng cách thực tế + `70%` phản xạ phòng tự nhiên (`wet 12–26%`).
  - `5%` phòng yên tĩnh (`0` lớp) · `30%` `1` lớp (`SNR 5.5–11.5 dB`) · `35%` `2` lớp (`4.5–10.0 dB`) · `20%` `3` lớp (`3.5–9.0 dB`) · `10%` `4` lớp (`3.0–8.0 dB`).

---

## 3. Lệnh chạy chuẩn

```powershell
cd E:\Finetune_ASR\create_data

# 1. Xem danh sách mã giọng Miền Trung trên API (nếu cần tra mã để điền vào voices_ref.txt):
C:\Python312\python.exe tts_providers.py --provider vbee --list_voices --only_central
C:\Python312\python.exe tts_providers.py --provider vieneu_api --list_voices

# 2. Điền danh sách mã giọng vào `voices_ref.txt` (mỗi dòng 1 mã giọng), rồi chạy:
#    (1 câu trong prompts.txt -> bốc 1 giọng trong voices_ref.txt -> gọi API -> xử lý -> ĐÚNG 1 file wave_final)
C:\Python312\python.exe generate_dataset.py `
  --provider vbee `
  --prompts <file_cau.txt> `
  --voices_file voices_ref.txt `
  --out_dir output\central_final

# Hoặc dùng VieNeu Cloud API (đổi --provider thành vieneu_api):
C:\Python312\python.exe generate_dataset.py `
  --provider vieneu_api `
  --prompts <file_cau.txt> `
  --voices_file voices_ref.txt `
  --out_dir output\central_final
```
