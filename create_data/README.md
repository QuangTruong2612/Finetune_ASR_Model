# `create_data`: Pipeline 1 Câu → 1 Giọng Ref → 1 File `wave_final` (ASR Miền Trung)

Luồng chuẩn hóa dữ liệu ASR tiếng Việt **Miền Trung**:

1. Đọc file danh sách câu đầu vào `prompts.txt` (hỗ trợ dạng `1. nội dung câu`, `.txt` thuần, `.jsonl`, hoặc `.csv`).
2. Duyệt từng câu → bốc **1 giọng ref** từ `voices_ref.txt` (xoay vòng ngẫu nhiên đều danh sách giọng).
3. Gọi TTS API (`vieneu_api` hoặc `vbee`) tạo audio thô trong RAM (**không** lưu file thô thứ 2).
4. Xử lý ngẫu nhiên theo tần suất qua `augment_audio.py`: kéo ngắn–dài Praat TD-PSOLA + méo giọng đủ kiểu + trộn đa lớp tạp âm đời thực với **tỷ lệ giọng/tạp âm chuẩn kiểu ghi âm** (giọng không to đè noise quá nhiều).
5. Xuất **đúng 1 file `wave_final` duy nhất** cho mỗi câu (`<out_dir>/utt_00001.wav`, ...) + `manifest.jsonl` chuẩn `Qwen3-ASR`.

---

## 1. Cấu trúc thư mục

| File / Thư mục | Chức năng |
|---|---|
| `.env.example` | File mẫu biến môi trường **không chứa key** (đẩy lên Git). Khi chạy trên máy mới, copy thành `.env` rồi điền API key |
| `.env` | File chứa API key thật trên máy local (đã chặn trong `.gitignore`, **không** đẩy lên Git) |
| `prompts.txt` | File danh sách câu đầu vào (hỗ trợ đánh số `1. nội dung câu`, tự tách số trước khi đọc TTS) |
| `voices_ref.txt` | Danh sách mã giọng Miền Trung trên API (đã điền sẵn 19 giọng Miền Trung của VieNeu; mỗi dòng 1 mã giọng) |
| `tts_providers.py` | Client gọi **VieNeu Cloud API** (`vieneu_api`), **VieNeu Local Clone SDK** (`vieneu_local`), và **Vbee API** (`vbee`) |
| `augment_audio.py` | Bộ augment theo tần suất: kéo ngắn–dài Praat + 6 kiểu méo giọng + 0–4 lớp tạp âm cân bằng kiểu ghi âm |
| `generate_dataset.py` | Script chính chạy chuẩn **1 câu → 1 giọng ref → 1 file `wave_final` duy nhất** |
| `extract_reference_voices.py` | (Tùy chọn) Trích giọng mẫu Miền Trung thật từ `ViMD/train` để phục vụ Voice Cloning |
| `noise_bank/` | Kho tạp âm đời thực 238 file chia 6 nhóm (`demand_cafe`, `ambient_noise_audio`, `esc50_traffic`, `esc50_nature`, `esc50_home`, `esc50_animals`) |

---

## 2. Quy tắc Random & Tỷ lệ giọng/noise chuẩn ghi âm (`augment_audio.py`)

- **Kéo ngắn / kéo dài (Praat TD-PSOLA):** `15%` nói gấp (`0.74–0.84×`) · `20%` hơi nhanh (`0.85–0.94×`) · `20%` bình thường (`0.95–1.05×`) · `25%` kéo dài (`1.08–1.22×`) · `20%` kéo dài sâu (`1.23–1.40×`) + `65%` co giãn không đều từng vế câu.
- **Méo giọng đủ kiểu:** `20%` giữ gốc · `20%` trầm nặng & nén F0 Bắc Trung Bộ · `15%` trầm ồm/đục · `15%` cao mỏng trẻ em · `15%` khàn + nghẹt mũi · `15%` mic/loa IoT (`bandpass + Opus + overdrive mềm`). Không thêm hiss/ù điện giả.
- **Giảm chất studio & cân bằng giọng/noise kiểu ghi âm thật:**
  - Làm dịu giọng kiểu ghi âm ở khoảng cách thực tế + `70%` phản xạ phòng tự nhiên (`wet 12–26%`).
  - `5%` phòng yên tĩnh (`0` lớp) · `30%` `1` lớp (`SNR 5.5–11.5 dB`) · `35%` `2` lớp (`4.5–10.0 dB`) · `20%` `3` lớp (`3.5–9.0 dB`) · `10%` `4` lớp (`3.0–8.0 dB`).

---

## 3. Hướng dẫn cài đặt & chạy chuẩn

### Bước 1: Cài thư viện và tạo file `.env` từ `.env.example`

```powershell
cd E:\Finetune_ASR\create_data
pip install -r requirements.txt

# Copy file mẫu .env.example thành .env (chỉ làm 1 lần trên máy mới):
Copy-Item .env.example .env      # PowerShell (Windows)
# hoặc: cp .env.example .env     # Git Bash / Linux / macOS
```
Sau đó mở file `.env` vừa tạo và điền `VIENEU_API_KEY` (hoặc `VBEE_ACCESS_TOKEN` + `VBEE_APP_ID`).

### Bước 2: Chuẩn bị câu (`prompts.txt`) và giọng (`voices_ref.txt`)

- Viết các câu vào `prompts.txt` theo dạng đánh số `1. nội dung câu` (code tự bỏ số trước khi đọc TTS và dùng số đó đặt tên file `utt_00001.wav`).
- Chỉnh danh sách mã giọng Miền Trung trong `voices_ref.txt` (có thể tra mã trực tiếp từ API):

```powershell
# Tra danh sách giọng Miền Trung trên VieNeu hoặc Vbee:
C:\Python312\python.exe tts_providers.py --provider vieneu_api --list_voices --only_central
C:\Python312\python.exe tts_providers.py --provider vbee --list_voices --only_central
```

### Bước 3: Chạy tạo dữ liệu (`N` câu → đúng `N` file `wave_final`)

```powershell
# Dùng VieNeu Cloud API:
C:\Python312\python.exe generate_dataset.py `
  --provider vieneu_api `
  --prompts prompts.txt `
  --voices_file voices_ref.txt `
  --out_dir output\central_final

# Hoặc dùng Vbee API (đổi --provider thành vbee):
C:\Python312\python.exe generate_dataset.py `
  --provider vbee `
  --prompts prompts.txt `
  --voices_file voices_ref.txt `
  --out_dir output\central_final
```

*(Script có sẵn cơ chế resume: nếu dừng giữa chừng và chạy lại lệnh trên, các câu đã có file `.wav` trong `output\central_final` sẽ được bỏ qua tự động, không gọi lại API.)*
