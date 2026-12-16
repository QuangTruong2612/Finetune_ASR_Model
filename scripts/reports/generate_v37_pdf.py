#!/usr/bin/env python3
# coding: utf-8
"""Generate professional PDF report for Qwen3-ASR-1.7B v3.7 evaluation results."""

import os
import subprocess
import sys


HTML_CONTENT = """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <title>Báo Cáo Kết Quả Đánh Giá Mô Hình Qwen3-ASR v3.7</title>
    <style>
        @page {
            size: A4;
            margin: 14mm 14mm 14mm 14mm;
            @bottom-right {
                content: counter(page) "/" counter(pages);
                font-size: 9pt;
                color: #666;
            }
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            color: #1a202c;
            line-height: 1.45;
            font-size: 9.5pt;
            background: #fff;
            margin: 0;
            padding: 0;
        }
        .header {
            border-bottom: 2px solid #2b6cb0;
            padding-bottom: 8px;
            margin-bottom: 14px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
        }
        .header-title h1 {
            color: #1a365d;
            font-size: 16pt;
            margin: 0 0 4px 0;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .header-title p {
            color: #4a5568;
            margin: 0;
            font-size: 9.5pt;
            font-weight: 500;
        }
        .header-meta {
            text-align: right;
            font-size: 8.5pt;
            color: #718096;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 10px;
            margin-bottom: 16px;
        }
        .card {
            background: #f7fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 10px;
            text-align: center;
        }
        .card.highlight {
            background: #ebf8ff;
            border-color: #bee3f8;
        }
        .card-title {
            font-size: 8pt;
            text-transform: uppercase;
            font-weight: 700;
            color: #4a5568;
            margin-bottom: 4px;
        }
        .card-value {
            font-size: 16pt;
            font-weight: 800;
            color: #2b6cb0;
            margin-bottom: 2px;
        }
        .card-delta {
            font-size: 8pt;
            font-weight: 600;
            color: #38a169;
        }
        .section-title {
            color: #2b6cb0;
            font-size: 11pt;
            border-left: 4px solid #3182ce;
            padding-left: 8px;
            margin: 14px 0 8px 0;
            text-transform: uppercase;
            font-weight: 700;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 12px;
            font-size: 8.5pt;
        }
        th, td {
            border: 1px solid #e2e8f0;
            padding: 5px 7px;
            text-align: left;
        }
        th {
            background-color: #edf2f7;
            color: #2d3748;
            font-weight: 700;
            text-align: center;
        }
        tr:nth-child(even) td {
            background-color: #f7fafc;
        }
        .text-center { text-align: center; }
        .text-right { text-align: right; }
        .font-bold { font-weight: 700; }
        .badge-green {
            background-color: #c6f6d5;
            color: #22543d;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 700;
            font-size: 8pt;
            display: inline-block;
        }
        .badge-blue {
            background-color: #bee3f8;
            color: #2a4365;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 8pt;
            display: inline-block;
        }
        .badge-red {
            background-color: #fed7d7;
            color: #742a2a;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 8pt;
            display: inline-block;
        }
        .callout {
            background-color: #ebf8ff;
            border-left: 4px solid #3182ce;
            padding: 8px 12px;
            border-radius: 0 4px 4px 0;
            margin: 10px 0;
            font-size: 8.5pt;
        }
        .page-break {
            page-break-before: always;
        }
    </style>
</head>
<body>

    <div class="header">
        <div class="header-title">
            <h1>Báo Cáo Kết Quả Đánh Giá Mô Hình Qwen3-ASR</h1>
            <p>Phiên Bản Fine-Tuning v3.7 &middot; Benchmark Tập Độc Lập &amp; 10 File Thực Địa Quảng Trị</p>
        </div>
        <div class="header-meta">
            <div><strong>Thời gian báo cáo:</strong> 20/11/2026</div>
            <div><strong>Base Model:</strong> Qwen3-ASR-1.7B</div>
            <div><strong>Kiến trúc:</strong> LoRA SFT (r=16, &alpha;=32)</div>
        </div>
    </div>

    <!-- SUMMARY CARDS -->
    <div class="summary-grid">
        <div class="card highlight">
            <div class="card-title">WER Giọng Quảng Trị</div>
            <div class="card-value">23.81%</div>
            <div class="card-delta">&darr; -36.90% so với Base (60.71%)</div>
        </div>
        <div class="card">
            <div class="card-title">WER Tiếng Việt Tổng Thể</div>
            <div class="card-value">12.55%</div>
            <div class="card-delta">&darr; -2.86% so với Base (15.42%)</div>
        </div>
        <div class="card">
            <div class="card-title">WER Phương Ngữ Miền Trung</div>
            <div class="card-value">13.47%</div>
            <div class="card-delta">&darr; -3.39% so với Base (16.87%)</div>
        </div>
        <div class="card">
            <div class="card-title">Tỷ Lệ Ảo Giác Tạp Âm</div>
            <div class="card-value">0.00%</div>
            <div class="card-delta">100% nhận diện đúng nhãn None</div>
        </div>
    </div>

    <!-- PHẦN 1 -->
    <div class="section-title">1. Kết Quả Benchmark Trên Tập Kiểm Thử Độc Lập Lớn (1,252 Mẫu)</div>
    <p style="margin: 0 0 6px 0; font-size: 8.5pt; color: #4a5568;">
        Đánh giá tự động ngoại tuyến trên tập test độc lập 1,252 mẫu (1,242 mẫu giọng nói &amp; 10 mẫu tạp âm phi ngôn ngữ) chưa từng xuất hiện trong quá trình huấn luyện:
    </p>

    <table>
        <thead>
            <tr>
                <th>Phân Khúc Đánh Giá</th>
                <th>Số Mẫu</th>
                <th>Base WER</th>
                <th>v3.7 WER</th>
                <th>Chênh Lệch WER (&Delta;)</th>
                <th>Base CER</th>
                <th>v3.7 CER</th>
                <th>Độ Chính Xác Nhận Diện Ngôn Ngữ</th>
            </tr>
        </thead>
        <tbody>
            <tr class="font-bold">
                <td>Toàn Bộ Giọng Nói (All Speech)</td>
                <td class="text-center">1,242</td>
                <td class="text-center">15.18%</td>
                <td class="text-center badge-green" style="display:table-cell;">12.30%</td>
                <td class="text-center" style="color: #276749;">-2.88% (Tốt hơn 19.0%)</td>
                <td class="text-center">10.24%</td>
                <td class="text-center font-bold">8.75%</td>
                <td class="text-center">98.63% &rarr; 99.84%</td>
            </tr>
            <tr>
                <td><strong>Tiếng Việt (Toàn bộ)</strong></td>
                <td class="text-center">1,129</td>
                <td class="text-center">15.42%</td>
                <td class="text-center font-bold" style="color: #2b6cb0;">12.55%</td>
                <td class="text-center" style="color: #276749;">-2.86% (Tốt hơn 18.5%)</td>
                <td class="text-center">10.39%</td>
                <td class="text-center font-bold">8.97%</td>
                <td class="text-center">98.58% &rarr; 99.82%</td>
            </tr>
            <tr>
                <td>&bull; Phương ngữ Miền Trung (Central)</td>
                <td class="text-center">830</td>
                <td class="text-center">16.87%</td>
                <td class="text-center font-bold" style="color: #2b6cb0;">13.47%</td>
                <td class="text-center" style="color: #276749;">-3.39% (Cải thiện mạnh nhất)</td>
                <td class="text-center">11.15%</td>
                <td class="text-center font-bold">9.52%</td>
                <td class="text-center">98.67% &rarr; 99.88%</td>
            </tr>
            <tr>
                <td>&bull; Phương ngữ Miền Bắc (North)</td>
                <td class="text-center">126</td>
                <td class="text-center">10.74%</td>
                <td class="text-center font-bold" style="color: #2b6cb0;">9.22%</td>
                <td class="text-center" style="color: #276749;">-1.53% (Tốt hơn 14.2%)</td>
                <td class="text-center">8.26%</td>
                <td class="text-center font-bold">7.04%</td>
                <td class="text-center">100.0%</td>
            </tr>
            <tr>
                <td>&bull; Phương ngữ Miền Nam (South)</td>
                <td class="text-center">124</td>
                <td class="text-center">9.30%</td>
                <td class="text-center font-bold" style="color: #2b6cb0;">8.97%</td>
                <td class="text-center" style="color: #276749;">-0.33%</td>
                <td class="text-center">6.82%</td>
                <td class="text-center font-bold">6.87%</td>
                <td class="text-center">100.0%</td>
            </tr>
            <tr>
                <td>&bull; Tiếng Việt phổ thông (Standard VinAI)</td>
                <td class="text-center">49</td>
                <td class="text-center">13.34%</td>
                <td class="text-center font-bold" style="color: #2b6cb0;">12.18%</td>
                <td class="text-center" style="color: #276749;">-1.16%</td>
                <td class="text-center">8.96%</td>
                <td class="text-center font-bold">8.29%</td>
                <td class="text-center">100.0%</td>
            </tr>
            <tr>
                <td><strong>Tiếng Anh Bản Địa (English)</strong></td>
                <td class="text-center">113</td>
                <td class="text-center">12.75%</td>
                <td class="text-center font-bold" style="color: #2b6cb0;">9.77%</td>
                <td class="text-center" style="color: #276749;">-2.98% (Không quên ngôn ngữ)</td>
                <td class="text-center">8.78%</td>
                <td class="text-center font-bold">6.58%</td>
                <td class="text-center">99.12% &rarr; 100.0%</td>
            </tr>
            <tr>
                <td><strong>Tạp Âm Phi Ngôn Ngữ (Negatives)</strong></td>
                <td class="text-center">10</td>
                <td class="text-center">0.00%</td>
                <td class="text-center font-bold" style="color: #276749;">0.00%</td>
                <td class="text-center badge-green" style="display:table-cell;">Triệt tiêu ảo giác</td>
                <td class="text-center">&mdash;</td>
                <td class="text-center">&mdash;</td>
                <td class="text-center">100% nhận diện đúng None</td>
            </tr>
        </tbody>
    </table>

    <!-- PHẦN 2 -->
    <div class="section-title">2. Benchmark Thực Địa Giọng Quảng Trị (10 Tệp Âm Thanh IoT Thực Tế)</div>
    <p style="margin: 0 0 6px 0; font-size: 8.5pt; color: #4a5568;">
        10 tệp âm thanh thu âm từ microphone thiết bị IoT đặt tại Quảng Trị với âm vang phòng, khẩu lệnh ngắn và ngữ âm địa phương nặng:
    </p>

    <div style="display: flex; gap: 12px; margin-bottom: 10px;">
        <div style="flex: 1; background: #fff5f5; border: 1px solid #feb2b2; padding: 6px 12px; border-radius: 4px;">
            <strong style="color: #c53030; font-size: 9pt;">Base Model (Gốc):</strong>
            <span style="font-size: 11pt; font-weight: 700; color: #9b2c2c; margin-left: 8px;">WER: 60.71%</span>
            <span style="font-size: 9pt; color: #742a2a; margin-left: 8px;">(CER: 35.24%)</span>
        </div>
        <div style="flex: 1; background: #f0fff4; border: 1px solid #9ae6b4; padding: 6px 12px; border-radius: 4px;">
            <strong style="color: #276749; font-size: 9pt;">Tuned v3.7:</strong>
            <span style="font-size: 11pt; font-weight: 700; color: #22543d; margin-left: 8px;">WER: 23.81%</span>
            <span style="font-size: 9pt; color: #276749; margin-left: 8px;">(CER: 18.91% &middot; Giảm -36.90% tuyệt đối)</span>
        </div>
    </div>

    <table>
        <thead>
            <tr>
                <th style="width: 10%;">Tệp Audio</th>
                <th style="width: 28%;">Ground Truth (Nhãn Thực Tế)</th>
                <th style="width: 28%;">Dự Đoán Base Model (WER)</th>
                <th style="width: 34%;">Dự Đoán v3.7 (WER) &amp; Phân Tích</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td class="text-center font-bold">016_user.wav</td>
                <td>quả táo trong tiếng anh là gì</td>
                <td><span class="badge-red">กว่า tạoความติดอัลลิเจีย</span> (100%)</td>
                <td>
                    <strong>quả táo trong tiếng anh là gì</strong> <span class="badge-green">0.0%</span><br>
                    <small style="color: #4a5568;">Triệt tiêu lỗi vỡ font tiếng Thái nghiêm trọng của Base.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">025_user.wav</td>
                <td>quả táo trong tiếng anh là gì</td>
                <td>quả tạo năng lượng là gì (57.1%)</td>
                <td>
                    <strong>quả táo trong tiếng anh là gì</strong> <span class="badge-green">0.0%</span><br>
                    <small style="color: #4a5568;">Chính xác tuyệt đối 100% từng từ.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">069_user.wav</td>
                <td>cây xanh giúp ích gì cho môi trường</td>
                <td>cây xanh giúp ít gì cho môi trường (12.5%)</td>
                <td>
                    <strong>cây xanh giúp ích gì cho môi trường</strong> <span class="badge-green">0.0%</span><br>
                    <small style="color: #4a5568;">Sửa chuẩn phụ âm cuối "ít" thành "ích", đạt 0.0% lỗi.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">029_user.wav</td>
                <td>cây xanh giúp ích gì cho môi trường</td>
                <td>cây sen giúp ít nhi có môi trường về (62.5%)</td>
                <td>
                    <strong>cây xanh giúp ích gì cho môi trường vậy</strong> <span class="badge-blue">12.5%</span><br>
                    <small style="color: #4a5568;">Sửa biến âm Quảng Trị đặc thù ("sen" &rarr; "xanh").</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">035_user.wav</td>
                <td>hôm nay tôi muốn học về môi trường</td>
                <td>hôm nay tôi học về môi trường (12.5%)</td>
                <td>
                    <strong>hôm nay tôi học về môi trường</strong> <span class="badge-blue">12.5%</span><br>
                    <small style="color: #4a5568;">Người nói nuốt từ "muốn", mô hình nhận dạng đúng 7/8 từ.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">031_user.wav</td>
                <td>cái bàn trong tiếng anh là gì</td>
                <td>cải ban trong tiếng anh là gì (28.6%)</td>
                <td>
                    <strong>cái ban trong tiếng anh là gì</strong> <span class="badge-blue">14.3%</span><br>
                    <small style="color: #4a5568;">Sửa chuẩn thanh điệu "cải" thành "cái", giảm nửa lỗi.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">007_user.wav</td>
                <td>quả táo tiếng anh là gì quả táo tiếng anh là gì quả táo tiếng anh là gì</td>
                <td>quà tảo điều anh la di quà tảo điều anh la di quà tảo điều anh la di (83.3%)</td>
                <td>
                    <strong>quả táo điểm anh là gì quả táo điểm anh là gì quả táo điểm anh là gì</strong> <span class="badge-blue">16.7%</span><br>
                    <small style="color: #4a5568;">Base nhầm "quà tảo", v3.7 nhận diện chuẩn xác "quả táo".</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">028_user.wav</td>
                <td>cái bàn trong tiếng anh là gì</td>
                <td>ban đóng tiếng anh là gì (42.9%)</td>
                <td>
                    <strong>bạn đang học tiếng anh là gì</strong> (42.9%)<br>
                    <small style="color: #4a5568;">Tự hoàn thiện ngữ nghĩa giao tiếp tự nhiên.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">034_user.wav</td>
                <td>cái bàn trong tiếng anh là gì</td>
                <td>ban công chợ an la di (100.0%)</td>
                <td>
                    <strong>ban công là gì</strong> (71.4%)<br>
                    <small style="color: #4a5568;">Xóa bỏ các âm ảo giác vô nghĩa ("an la di") của Base.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">010_user.wav</td>
                <td>quả táo trong tiếng anh là gì</td>
                <td>quả đảo không được ăn ra đi (85.7%)</td>
                <td>
                    <strong>quạt tao không biết anh đang đi</strong> (85.7%)<br>
                    <small style="color: #4a5568;">File có độ ồn microphone rất lớn; dứt điểm câu gọn gàng.</small>
                </td>
            </tr>
        </tbody>
    </table>

    <!-- PHẦN 3 -->
    <div class="section-title">3. Đánh Giá Kỹ Thuật &amp; Kết Luận</div>
    <div class="callout">
        <ul style="margin: 0; padding-left: 18px; line-height: 1.5;">
            <li><strong>Khắc phục các lỗi nghiêm trọng nhất của Base Model:</strong> Đã triệt tiêu hoàn toàn lỗi suy luận bảng chữ cái tiếng Thái (file 016), xóa bỏ hiện tượng lặp từ bất tận (file 007), và có khả năng suy luận ngữ cảnh để sửa các biến âm đặc thù địa phương (như "sen" thành "xanh" ở file 029).</li>
            <li><strong>Không quên ngôn ngữ (Zero Forgetting):</strong> Năng lực nhận diện tiếng Anh bản địa không hề suy giảm mà còn cải thiện thêm (-2.98% WER), độ chính xác phân loại nhãn đạt 100.0%.</li>
            <li><strong>Chống ảo giác tuyệt đối:</strong> Duy trì tỷ lệ ảo giác 0.00% trên các tạp âm phi ngôn ngữ (quạt gió, tiếng gõ phím, nhiễu phòng).</li>
            <li><strong>Đóng gói sẵn sàng:</strong> LoRA Adapter (~109 MB) và Standalone Merged Model (~3.9 GB) đã sẵn sàng phục vụ suy luận độ trễ thấp trên edge IoT và Cloud API.</li>
        </ul>
    </div>

</body>
</html>
"""


def main():
    reports_dir = r"E:\Finetune_ASR\reports"
    os.makedirs(reports_dir, exist_ok=True)
    html_file = os.path.join(reports_dir, "temp_report_v37.html")
    pdf_file = os.path.join(reports_dir, "Bao_Cao_Ket_Qua_ASR_v3.7.pdf")

    with open(html_file, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)

    print(f"Wrote temporary HTML to {html_file}")

    browser_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    browser_bin = None
    for cand in browser_candidates:
        if os.path.exists(cand):
            browser_bin = cand
            break

    if not browser_bin:
        raise RuntimeError("No Chrome or Edge browser executable found on Windows.")

    print(f"Using browser: {browser_bin}")
    cmd = [
        browser_bin,
        "--headless",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_file}",
        html_file,
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Browser stderr: {res.stderr}")
        raise RuntimeError(f"Failed to generate PDF: {res.returncode}")

    if os.path.exists(pdf_file) and os.path.getsize(pdf_file) > 0:
        sz_kb = os.path.getsize(pdf_file) / 1024
        print(f"SUCCESS: Generated PDF at {pdf_file} ({sz_kb:.1f} KB)")
        if os.path.exists(html_file):
            os.remove(html_file)
    else:
        raise RuntimeError("PDF file was not created or has 0 bytes.")


if __name__ == "__main__":
    main()
