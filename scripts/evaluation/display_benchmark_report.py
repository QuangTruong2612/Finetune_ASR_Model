import json
from pathlib import Path

def main():
    json_path = Path("reports/head_to_head_benchmark_results.json")
    if not json_path.is_file():
        print("File not found!")
        return

    data = json.loads(json_path.read_text(encoding="utf-8"))
    base = data["base_model"]
    v36 = data["v36_model"]
    v40 = data["v40_model"]

    print("=" * 105)
    print("BẢNG ĐỐI ĐẦU KHÁCH QUAN THỰC TẾ (BASE MODEL vs MODEL V3.6 vs MODEL V4.0)")
    print("=" * 105)

    headers = f"{'Chỉ số đánh giá':<42} | {'Base Model':<16} | {'Model v3.6':<16} | {'Model v4.0':<16} | {'v4.0 vs v3.6':<12}"
    print(headers)
    print("-" * 105)

    def diff(val4, val3, suffix="%"):
        d = round(val4 - val3, 2)
        sign = "+" if d > 0 else ""
        return f"{sign}{d}{suffix}"

    rows = [
        # Quang Tri
        ("Quang Trị WER (10 file IoT)", f"{base['quang_tri']['wer']}%", f"{v36['quang_tri']['wer']}%", f"{v40['quang_tri']['wer']}%", diff(v40['quang_tri']['wer'], v36['quang_tri']['wer'])),
        ("Quang Trị CER (10 file IoT)", f"{base['quang_tri']['cer']}%", f"{v36['quang_tri']['cer']}%", f"{v40['quang_tri']['cer']}%", diff(v40['quang_tri']['cer'], v36['quang_tri']['cer'])),
        ("Số file đạt 0% WER tuyệt đối", f"{base['quang_tri']['zero_wer_count']}/10", f"{v36['quang_tri']['zero_wer_count']}/10", f"{v40['quang_tri']['zero_wer_count']}/10", f"{v40['quang_tri']['zero_wer_count'] - v36['quang_tri']['zero_wer_count']}"),
        ("Số file lỗi cao (>50% WER)", f"{base['quang_tri']['high_error_count']}/10", f"{v36['quang_tri']['high_error_count']}/10", f"{v40['quang_tri']['high_error_count']}/10", f"{v40['quang_tri']['high_error_count'] - v36['quang_tri']['high_error_count']}"),
        ("-" * 42, "-" * 16, "-" * 16, "-" * 16, "-" * 12),
        # Overall
        ("Tổng thể Speech WER (2.702 mẫu)", f"{base['test_dataset']['overall_wer']}%", f"{v36['test_dataset']['overall_wer']}%", f"{v40['test_dataset']['overall_wer']}%", diff(v40['test_dataset']['overall_wer'], v36['test_dataset']['overall_wer'])),
        ("Tổng thể Speech CER (2.702 mẫu)", f"{base['test_dataset']['overall_cer']}%", f"{v36['test_dataset']['overall_cer']}%", f"{v40['test_dataset']['overall_cer']}%", diff(v40['test_dataset']['overall_cer'], v36['test_dataset']['overall_cer'])),
        ("-" * 42, "-" * 16, "-" * 16, "-" * 16, "-" * 12),
        # Vietnamese
        ("Tiếng Việt WER (1.566 mẫu)", f"{base['test_dataset']['vietnamese']['wer']}%", f"{v36['test_dataset']['vietnamese']['wer']}%", f"{v40['test_dataset']['vietnamese']['wer']}%", diff(v40['test_dataset']['vietnamese']['wer'], v36['test_dataset']['vietnamese']['wer'])),
        ("Tiếng Việt CER (1.566 mẫu)", f"{base['test_dataset']['vietnamese']['cer']}%", f"{v36['test_dataset']['vietnamese']['cer']}%", f"{v40['test_dataset']['vietnamese']['cer']}%", diff(v40['test_dataset']['vietnamese']['cer'], v36['test_dataset']['vietnamese']['cer'])),
        ("  * Phương ngữ Trung (Central 830 mẫu) WER", f"{base['test_dataset']['dialect_breakdown']['central']['wer']}%", f"{v36['test_dataset']['dialect_breakdown']['central']['wer']}%", f"{v40['test_dataset']['dialect_breakdown']['central']['wer']}%", diff(v40['test_dataset']['dialect_breakdown']['central']['wer'], v36['test_dataset']['dialect_breakdown']['central']['wer'])),
        ("  * Phương ngữ Trung (Central 830 mẫu) CER", f"{base['test_dataset']['dialect_breakdown']['central']['cer']}%", f"{v36['test_dataset']['dialect_breakdown']['central']['cer']}%", f"{v40['test_dataset']['dialect_breakdown']['central']['cer']}%", diff(v40['test_dataset']['dialect_breakdown']['central']['cer'], v36['test_dataset']['dialect_breakdown']['central']['cer'])),
        ("  * Giọng Bắc (North 126 mẫu) WER", f"{base['test_dataset']['dialect_breakdown']['north']['wer']}%", f"{v36['test_dataset']['dialect_breakdown']['north']['wer']}%", f"{v40['test_dataset']['dialect_breakdown']['north']['wer']}%", diff(v40['test_dataset']['dialect_breakdown']['north']['wer'], v36['test_dataset']['dialect_breakdown']['north']['wer'])),
        ("  * Giọng Bắc (North 126 mẫu) CER", f"{base['test_dataset']['dialect_breakdown']['north']['cer']}%", f"{v36['test_dataset']['dialect_breakdown']['north']['cer']}%", f"{v40['test_dataset']['dialect_breakdown']['north']['cer']}%", diff(v40['test_dataset']['dialect_breakdown']['north']['cer'], v36['test_dataset']['dialect_breakdown']['north']['cer'])),
        ("  * Giọng Nam (South 124 mẫu) WER", f"{base['test_dataset']['dialect_breakdown']['south']['wer']}%", f"{v36['test_dataset']['dialect_breakdown']['south']['wer']}%", f"{v40['test_dataset']['dialect_breakdown']['south']['wer']}%", diff(v40['test_dataset']['dialect_breakdown']['south']['wer'], v36['test_dataset']['dialect_breakdown']['south']['wer'])),
        ("  * Giọng Nam (South 124 mẫu) CER", f"{base['test_dataset']['dialect_breakdown']['south']['cer']}%", f"{v36['test_dataset']['dialect_breakdown']['south']['cer']}%", f"{v40['test_dataset']['dialect_breakdown']['south']['cer']}%", diff(v40['test_dataset']['dialect_breakdown']['south']['cer'], v36['test_dataset']['dialect_breakdown']['south']['cer'])),
        ("-" * 42, "-" * 16, "-" * 16, "-" * 16, "-" * 12),
        # English
        ("Tiếng Anh WER (1.136 mẫu)", f"{base['test_dataset']['english']['wer']}%", f"{v36['test_dataset']['english']['wer']}%", f"{v40['test_dataset']['english']['wer']}%", diff(v40['test_dataset']['english']['wer'], v36['test_dataset']['english']['wer'])),
        ("Tiếng Anh CER (1.136 mẫu)", f"{base['test_dataset']['english']['cer']}%", f"{v36['test_dataset']['english']['cer']}%", f"{v40['test_dataset']['english']['cer']}%", diff(v40['test_dataset']['english']['cer'], v36['test_dataset']['english']['cer'])),
        ("-" * 42, "-" * 16, "-" * 16, "-" * 16, "-" * 12),
        # Negative
        ("Tỷ lệ ảo giác âm tĩnh (Negative 10 mẫu)", f"{base['test_dataset']['hallucination_rate']}%", f"{v36['test_dataset']['hallucination_rate']}%", f"{v40['test_dataset']['hallucination_rate']}%", "0.0%"),
    ]

    for m, b, v3, v4, d in rows:
        print(f"{m:<42} | {b:<16} | {v3:<16} | {v4:<16} | {d:<12}")
    print("=" * 105)

    print("\n" + "=" * 105)
    print("CHI TIẾT 10 TỆP ÂM THANH THỰC ĐỊA QUẢNG TRỊ (IOT)")
    print("=" * 105)
    base_det = {d['file']: d for d in base['quang_tri']['details']}
    v36_det = {d['file']: d for d in v36['quang_tri']['details']}
    v40_det = {d['file']: d for d in v40['quang_tri']['details']}

    print(f"{'File':<14} | {'Base WER':<10} | {'v3.6 WER':<10} | {'v4.0 WER':<10} | Ground Truth")
    print("-" * 105)
    for fn in sorted(base_det.keys()):
        gt = base_det[fn]['reference']
        bw = f"{base_det[fn]['wer']}%"
        v3w = f"{v36_det[fn]['wer']}%"
        v4w = f"{v40_det[fn]['wer']}%"
        print(f"{fn:<14} | {bw:<10} | {v3w:<10} | {v4w:<10} | {gt}")
        print(f"  [Base]: {base_det[fn]['prediction']}")
        print(f"  [v3.6]: {v36_det[fn]['prediction']}")
        print(f"  [v4.0]: {v40_det[fn]['prediction']}")
        print()

if __name__ == "__main__":
    main()
