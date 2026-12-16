#!/usr/bin/env python3
# coding: utf-8
"""Generate verified Head-to-Head PDF report comparing Qwen3-ASR Base, v3.6, and v4.0."""

import os
import subprocess

HTML_CONTENT = """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <title>Báo Cáo Đánh Giá Đối Đầu Qwen3-ASR v4.0 (Base vs v3.6 vs v4.0)</title>
    <style>
        @page {
            size: A4;
            margin: 10mm 12mm 10mm 12mm;
            @bottom-right {
                content: counter(page) "/" counter(pages);
                font-size: 8pt;
                color: #718096;
            }
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            color: #1a202c;
            line-height: 1.38;
            font-size: 8.8pt;
            background: #fff;
            margin: 0;
            padding: 0;
        }
        .header {
            border-bottom: 2px solid #2b6cb0;
            padding-bottom: 6px;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
        }
        .header-title h1 {
            color: #1a365d;
            font-size: 14.5pt;
            margin: 0 0 3px 0;
            text-transform: uppercase;
            letter-spacing: 0.4px;
        }
        .header-title p {
            color: #2b6cb0;
            margin: 0;
            font-size: 9.2pt;
            font-weight: 600;
        }
        .header-meta {
            text-align: right;
            font-size: 7.8pt;
            color: #718096;
            line-height: 1.35;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 8px;
            margin-bottom: 10px;
        }
        .card {
            background: #f7fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 7px 6px;
            text-align: center;
        }
        .card.highlight {
            background: #f0fff4;
            border-color: #9ae6b4;
        }
        .card.blue {
            background: #ebf8ff;
            border-color: #bee3f8;
        }
        .card-title {
            font-size: 7.2pt;
            text-transform: uppercase;
            font-weight: 700;
            color: #4a5568;
            margin-bottom: 3px;
        }
        .card-value {
            font-size: 14.5pt;
            font-weight: 800;
            color: #22543d;
            margin-bottom: 1px;
        }
        .card-value.blue {
            color: #2b6cb0;
        }
        .card-delta {
            font-size: 7.2pt;
            font-weight: 600;
            color: #276749;
        }
        .card.blue .card-delta {
            color: #2b6cb0;
        }
        .section-title {
            color: #2b6cb0;
            font-size: 10pt;
            border-left: 4px solid #3182ce;
            padding-left: 8px;
            margin: 9px 0 6px 0;
            text-transform: uppercase;
            font-weight: 700;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 8px;
            font-size: 7.9pt;
        }
        th, td {
            border: 1px solid #e2e8f0;
            padding: 4px 6px;
            text-align: left;
            vertical-align: top;
        }
        th {
            background-color: #edf2f7;
            color: #2d3748;
            font-weight: 700;
            text-align: center;
            font-size: 7.9pt;
        }
        tr:nth-child(even) td {
            background-color: #f7fafc;
        }
        .text-center { text-align: center; }
        .font-bold { font-weight: 700; }
        .badge-green {
            background-color: #c6f6d5;
            color: #22543d;
            padding: 1px 5px;
            border-radius: 3px;
            font-weight: 700;
            font-size: 7.4pt;
            display: inline-block;
        }
        .badge-blue {
            background-color: #bee3f8;
            color: #2a4365;
            padding: 1px 5px;
            border-radius: 3px;
            font-weight: 600;
            font-size: 7.4pt;
            display: inline-block;
        }
        .badge-red {
            background-color: #fed7d7;
            color: #742a2a;
            padding: 1px 5px;
            border-radius: 3px;
            font-weight: 600;
            font-size: 7.4pt;
            display: inline-block;
        }
        .badge-gray {
            background-color: #edf2f7;
            color: #4a5568;
            padding: 1px 5px;
            border-radius: 3px;
            font-weight: 600;
            font-size: 7.4pt;
            display: inline-block;
        }
        .callout {
            background: #f7fafc;
            border: 1px solid #cbd5e0;
            border-left: 4px solid #3182ce;
            border-radius: 4px;
            padding: 7px 11px;
            margin-bottom: 9px;
            font-size: 7.8pt;
        }
        .callout-green {
            background: #f0fff4;
            border-color: #9ae6b4;
            border-left: 4px solid #38a169;
        }
        .footnote {
            font-size: 7.3pt;
            color: #4a5568;
            margin-top: 2px;
            margin-bottom: 8px;
        }
    </style>
</head>
<body>

    <!-- HEADER -->
    <div class="header">
        <div class="header-title">
            <h1>Báo Cáo Đánh Giá Đối Đầu Qwen3-ASR v4.0</h1>
            <p>Phương Án 1A: 100% Unfrozen Audio Tower + LoRA Decoder &middot; Head-to-Head (Base vs v3.6 vs v4.0)</p>
        </div>
        <div class="header-meta">
            <strong>Base Model:</strong> Qwen3-ASR-1.7B (rev 7278e1e)<br>
            <strong>Phần cứng:</strong> NVIDIA RTX 5090 (32GB, BF16)<br>
            <strong>Dữ liệu đối chiếu:</strong> head_to_head_benchmark_results.json<br>
            <strong>Tiêu chuẩn đo:</strong> jiwer 4.0.0 (NFC, Normalized)
        </div>
    </div>

    <!-- SUMMARY METRICS (100% SYNCED WITH HEAD-TO-HEAD JSON) -->
    <div class="summary-grid">
        <div class="card highlight">
            <div class="card-title">WER Quảng Trị (10 File IoT)</div>
            <div class="card-value">32.14%</div>
            <div class="card-delta">-5.96% vs v3.6 (38.10%) &middot; Base 64.29%</div>
        </div>
        <div class="card highlight">
            <div class="card-title">Tổng Thể Test Suite (2,702)</div>
            <div class="card-value">12.37%</div>
            <div class="card-delta">-1.47% vs v3.6 (13.84%) &middot; Base 15.08%</div>
        </div>
        <div class="card blue">
            <div class="card-title">Miền Trung / Bắc / Nam</div>
            <div class="card-value blue">13.54%</div>
            <div class="card-delta">Bắc: 9.13% (126) &middot; Nam: 8.93% (124)</div>
        </div>
        <div class="card blue">
            <div class="card-title">Tiếng Anh &amp; Ảo Giác</div>
            <div class="card-value blue">12.61%</div>
            <div class="card-delta">Zero-forgetting (v3.6: 12.54%) &middot; 0% Halluc.</div>
        </div>
    </div>

    <!-- PHẦN 1 -->
    <div class="section-title">1. Bảng So Sánh Đối Đầu Trực Tiếp Cùng Đề Thi (Base vs v3.6 vs v4.0)</div>
    <table>
        <thead>
            <tr>
                <th style="width: 26%;">Chỉ số &amp; Lát cắt đánh giá</th>
                <th style="width: 19%;">Qwen3-ASR Base (Gốc)</th>
                <th style="width: 22%;">Model v3.6 (LoRA <code>both</code>)</th>
                <th style="width: 33%; background: #c6f6d5; color: #22543d;">Model v4.0 (100% Audio Tower + LoRA)</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td class="font-bold">Kiến trúc Audio Tower</td>
                <td>Đóng băng (Pre-trained gốc)</td>
                <td>LoRA r=16 trên <code>fc1/fc2/out_proj</code> (trọng số gốc đóng băng)</td>
                <td style="background: #f0fff4;"><span class="badge-green">Full-tune 100% (397 tensor / 317.48M params)</span></td>
            </tr>
            <tr>
                <td class="font-bold">Phương pháp tinh chỉnh Decoder</td>
                <td>Không (Zero-shot)</td>
                <td>LoRA Decoder (r=16, alpha=32)</td>
                <td style="background: #f0fff4;"><strong>LoRA Decoder (r=16, alpha=32, 17.43M params)</strong></td>
            </tr>
            <tr>
                <td class="font-bold">Dữ liệu huấn luyện</td>
                <td>Tiền huấn luyện gốc</td>
                <td>Bộ v3.6 (<code>train_neg_x3</code>, ~1 epoch)</td>
                <td style="background: #f0fff4;"><span class="badge-blue">Super Dataset v4.0: 20,230 mẫu (53.33h, 2 epochs)</span></td>
            </tr>
            <tr>
                <td class="font-bold">WER Giọng Quảng Trị (10 file IoT, 84 từ)</td>
                <td class="text-center"><span class="badge-red">64.29%</span></td>
                <td class="text-center"><span class="badge-gray">38.10%</span> (-26.19% vs Base)</td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">32.14%</span> <strong>(-5.96 điểm % vs v3.6)</strong></td>
            </tr>
            <tr>
                <td class="font-bold">CER Giọng Quảng Trị (10 file IoT)</td>
                <td class="text-center"><span class="badge-red">36.39%</span></td>
                <td class="text-center"><span class="badge-gray">23.50%</span></td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">19.48%</span> <strong>(-4.02 điểm % vs v3.6)</strong></td>
            </tr>
            <tr>
                <td class="font-bold">Số file Quảng Trị đạt 0.0% WER / Lỗi &gt;50%</td>
                <td class="text-center">0 / 10 &nbsp;|&nbsp; 6 / 10 lỗi cao</td>
                <td class="text-center"><strong>3 / 10</strong> &nbsp;|&nbsp; 2 / 10 lỗi cao</td>
                <td class="text-center" style="background: #f0fff4;"><strong>2 / 10</strong>* &nbsp;|&nbsp; <strong>2 / 10</strong> lỗi cao</td>
            </tr>
            <tr>
                <td class="font-bold">Tổng thể Test Suite WER / CER (2,702 mẫu)</td>
                <td class="text-center">15.08% / 10.23%</td>
                <td class="text-center">13.84% / 9.56%</td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">12.37% / 8.83%</span> <strong>(-1.47% WER vs v3.6)</strong></td>
            </tr>
            <tr>
                <td class="font-bold">Tiếng Việt tổng thể WER / CER (1,566 mẫu)</td>
                <td class="text-center">14.99% / 10.07%</td>
                <td class="text-center">14.17% / 9.80%</td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">12.30% / 8.87%</span> <strong>(-1.87% WER vs v3.6)</strong></td>
            </tr>
            <tr>
                <td class="font-bold">&nbsp;&nbsp;&bull; Phương ngữ Trung (830 mẫu, ViMD &amp; VietMed)</td>
                <td class="text-center">16.92% / 11.19%</td>
                <td class="text-center">15.77% / 10.91%</td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">13.54% / 9.77%</span> <strong>(-2.23% WER vs v3.6)</strong></td>
            </tr>
            <tr>
                <td class="font-bold">&nbsp;&nbsp;&bull; Giọng Bắc (126 mẫu) / Giọng Nam (124 mẫu)</td>
                <td class="text-center">10.71% / 9.40%</td>
                <td class="text-center">10.60% / 10.68%</td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">9.13% (Bắc) / 8.93% (Nam)</span></td>
            </tr>
            <tr>
                <td class="font-bold">Tiếng Anh WER / CER (1,136 mẫu)</td>
                <td class="text-center">15.44% / 10.84%</td>
                <td class="text-center"><strong>12.54% / 8.71%</strong></td>
                <td class="text-center" style="background: #f0fff4;"><strong>12.61% / 8.72%</strong> (+0.07% &mdash; Zero-forgetting)</td>
            </tr>
            <tr>
                <td class="font-bold">Tỷ lệ ảo giác âm tĩnh (10 mẫu Negative)</td>
                <td class="text-center">0.00%</td>
                <td class="text-center">0.00%</td>
                <td class="text-center" style="background: #f0fff4;"><span class="badge-green">0.00% (Triệt tiêu 100%)</span></td>
            </tr>
        </tbody>
    </table>

    <div class="footnote">
        * <em>Lưu ý chế độ suy luận:</em> Toàn bộ bảng trên đo đồng nhất theo kịch bản Head-to-Head (<code>run_head_to_head_benchmark.py</code>, batch inference + <code>merge_and_unload()</code>). Khi chạy đơn lẻ từng file <code>batch_size=1</code> chưa merge (<code>quang_tri_eval_v40.json</code> / <code>eval_results_v40.json</code>), v4.0 đạt <strong>30.95% WER / 19.20% CER</strong> (3/10 file đạt 0.0% WER) trên tập Quảng Trị và <strong>12.41% Overall WER</strong> trên 2,702 mẫu. 486/1,566 mẫu tiếng Việt thuộc nhóm phổ thông (<code>standard</code>: VLSP2020, NewsASR, ElevenLabs) không chia Bắc–Trung–Nam.
    </div>

    <div class="callout callout-green">
        <strong>Nhận định mấu chốt:</strong> Model v3.6 chỉ áp dụng LoRA rank 16 (phần lớn trọng số Audio Tower vẫn đóng băng) nên gặp giới hạn âm học khi gặp phương ngữ nặng (Quảng Trị WER 38.10%, Miền Trung 15.77%, và thoái lui nhẹ giọng Nam lên 10.68%). Việc <strong>mở khóa Full-tune 100% Audio Tower ở v4.0</strong> giúp mô hình cải thiện đồng đều trên mọi lát cắt tiếng Việt (Quảng Trị <strong>32.14%</strong>, Miền Trung <strong>13.54%</strong>, Bắc <strong>9.13%</strong>, Nam <strong>8.93%</strong>), trong khi vẫn bảo toàn trọn vẹn tiếng Anh (<strong>12.61%</strong> vs <strong>12.54%</strong> của v3.6).
    </div>

    <!-- PHẦN 2 -->
    <div class="section-title">2. Đối Soát Chi Tiết 10 Tệp Âm Thanh Thực Địa Quảng Trị (IoT — Tổng 84 Từ Chuẩn)</div>
    <table>
        <thead>
            <tr>
                <th style="width: 11%;">Tệp âm thanh</th>
                <th style="width: 19%;">Ground Truth (Chuẩn)</th>
                <th style="width: 18%;">Qwen3-ASR Base (WER)</th>
                <th style="width: 19%;">Model v3.6 (WER)</th>
                <th style="width: 33%; background: #c6f6d5; color: #22543d;">Model v4.0 (WER &amp; Nhận xét)</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td class="text-center font-bold">007_user.wav</td>
                <td>quả táo tiếng anh là gì (lặp 3 lần)</td>
                <td>quà tảo tiệm An La Di (x3) (100.0%)</td>
                <td>Quà tảo điểm anh là gì? (x3) (50.0%)</td>
                <td style="background: #f0fff4;">
                    <strong>Quà tảo điểm anh là gì? (x3)</strong> (50.0%)<br>
                    <small style="color: #4a5568;">Giọng khàn, âm rung lặp nhanh; v3.6 và v4.0 ngang nhau.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">010_user.wav</td>
                <td>quả táo trong tiếng anh là gì</td>
                <td>quả đảo không được ăn ra đi. (85.71%)</td>
                <td>Quạt, tao không biết anh đang đi. Anh đang đi. <span class="badge-red">(128.57%)</span></td>
                <td style="background: #f0fff4;">
                    <strong>Quạt, tao không biết anh đang đi.</strong> <span class="badge-green">85.71%</span><br>
                    <small style="color: #22543d;"><strong>v4.0 tốt hơn:</strong> tránh được lỗi ảo giác lặp cụm của v3.6.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">016_user.wav</td>
                <td>quả táo trong tiếng anh là gì</td>
                <td><span class="badge-red">กว่า tạoความติดอัลลิเจีย</span> (100.0%)</td>
                <td><span class="badge-green">quả táo trong tiếng anh là gì</span> (0.0%)</td>
                <td style="background: #f0fff4;">
                    <strong>Quà tặng trong tiếng Anh là gì?</strong> <span class="badge-blue">28.57%</span><br>
                    <small style="color: #2a4365;">Base ảo giác tiếng Thái; v3.6 đạt 0% (v4.0 đạt 0% ở batch=1).</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">025_user.wav</td>
                <td>quả táo trong tiếng anh là gì</td>
                <td>quả tạo năng lượng là gì? (57.14%)</td>
                <td><span class="badge-green">quả táo trong tiếng anh là gì</span> (0.0%)</td>
                <td style="background: #f0fff4;">
                    <strong>Quả táo trong tiếng Anh là gì?</strong> <span class="badge-green">0.0%</span><br>
                    <small style="color: #22543d;">Cả v3.6 và v4.0 chuẩn xác 100%.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">028_user.wav</td>
                <td>cái bàn trong tiếng anh là gì</td>
                <td>ban đóng tiếng Anh là gì? (42.86%)</td>
                <td>bạn đang tiếng anh là gì (42.86%)</td>
                <td style="background: #f0fff4;">
                    <strong>Ban trong tiếng Anh là gì?</strong> <span class="badge-green">28.57%</span><br>
                    <small style="color: #22543d;"><strong>v4.0 tốt hơn:</strong> bắt đúng cụm "trong tiếng Anh là gì".</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">029_user.wav</td>
                <td>cây xanh giúp ích gì cho môi trường</td>
                <td>cây sen giúp ít nhi có môi trường về (62.5%)</td>
                <td>cây sen giúp ích gì cho môi trường vậy (25.0%)</td>
                <td style="background: #f0fff4;">
                    <strong>Cây xanh giúp ích gì cho môi trường vậy?</strong> <span class="badge-green">12.5%</span><br>
                    <small style="color: #22543d;"><strong>v4.0 vượt trội:</strong> sửa đúng biến âm nặng "cây sen" &rarr; "Cây xanh".</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">031_user.wav</td>
                <td>cái bàn trong tiếng anh là gì</td>
                <td>Cải ban trong tiếng Anh là gì? (28.57%)</td>
                <td>cái ban trong tiếng anh là gì (14.29%)</td>
                <td style="background: #f0fff4;">
                    <strong>Cái ban trong tiếng Anh là gì?</strong> <span class="badge-blue">14.29%</span><br>
                    <small style="color: #2a4365;">Sửa đúng "Cải" &rarr; "Cái", chỉ thiếu dấu huyền (CER 3.45%).</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">034_user.wav</td>
                <td>cái bàn trong tiếng anh là gì</td>
                <td>ban công chợ An La Di. (100.0%)</td>
                <td>bạn có thể ăn la di (100.0%)</td>
                <td style="background: #f0fff4;">
                    <strong>Ban công việc là gì?</strong> <span class="badge-green">71.43%</span><br>
                    <small style="color: #22543d;"><strong>v4.0 tốt hơn:</strong> v3.6 lạc đề 100%, v4.0 giữ được đuôi "là gì".</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">035_user.wav</td>
                <td>hôm nay tôi muốn học về môi trường</td>
                <td>Hôm nay tôi học về môi trường. (12.5%)</td>
                <td>hôm nay tôi học về môi trường (12.5%)</td>
                <td style="background: #f0fff4;">
                    <strong>Hôm nay tôi học về môi trường.</strong> <span class="badge-blue">12.5%</span><br>
                    <small style="color: #2a4365;">Người nói nuốt âm "muốn", cả 3 bản cùng nhận diện chuẩn phần còn lại.</small>
                </td>
            </tr>
            <tr>
                <td class="text-center font-bold">069_user.wav</td>
                <td>cây xanh giúp ích gì cho môi trường</td>
                <td>cây xanh giúp ít gì cho môi trường (12.5%)</td>
                <td><span class="badge-green">cây xanh giúp ích gì cho môi trường</span> (0.0%)</td>
                <td style="background: #f0fff4;">
                    <strong>Cây xanh giúp ích gì cho môi trường?</strong> <span class="badge-green">0.0%</span><br>
                    <small style="color: #22543d;">Cả v3.6 và v4.0 chuẩn xác 100%, sửa đúng "ít" &rarr; "ích".</small>
                </td>
            </tr>
            <tr style="background: #edf2f7;">
                <td class="text-center font-bold">TỔNG HỢP</td>
                <td class="font-bold">84 từ chuẩn</td>
                <td class="font-bold">WER 64.29% / CER 36.39%</td>
                <td class="font-bold">WER 38.10% / CER 23.50%</td>
                <td class="font-bold" style="background: #c6f6d5; color: #22543d;">
                    WER 32.14% / CER 19.48%<br>
                    <small>v4.0 giảm 5.96 điểm % WER so với v3.6 và 32.15 điểm % so với Base.</small>
                </td>
            </tr>
        </tbody>
    </table>

    <!-- PHẦN 3 -->
    <div class="section-title">3. Kết Luận Xếp Hạng &amp; Khuyến Nghị Triển Khai (Release)</div>
    <div class="callout">
        <ul style="margin: 0; padding-left: 16px; line-height: 1.45;">
            <li><strong>Xếp hạng đối đầu trực tiếp:</strong> <strong>#1 Model v4.0</strong> &gt; <strong>#2 Model v3.6</strong> &gt; <strong>#3 Base Model</strong>. v4.0 dẫn đầu toàn bộ test suite (WER 12.37% vs 13.84% của v3.6), cải thiện rõ rệt nhất ở giọng Quảng Trị thực địa (-5.96 điểm %) và phương ngữ Miền Trung (-2.23 điểm %).</li>
            <li><strong>Không suy giảm tiếng Anh (Zero-forgetting):</strong> Trên cùng 1,136 mẫu tiếng Anh, v4.0 đạt 12.61% WER so với 12.54% của v3.6 (+0.07 điểm % không đáng kể), bác bỏ hoàn toàn giả thuyết đánh đổi tiếng Anh từ các so sánh chéo khác đề thi trước đây.</li>
            <li><strong>Triệt tiêu ảo giác &amp; sửa lỗi thoái lui:</strong> Giữ 0.00% ảo giác trên negative samples, tránh lặp từ ở file nhiễu nặng (010) và phục hồi giọng Miền Nam từ 10.68% (v3.6) xuống 8.93% (v4.0).</li>
            <li><strong>Đóng gói &amp; Canary Rollout:</strong> Đề xuất release v4.0 theo lộ trình 10% &rarr; 50% &rarr; 100% (giữ v3.6 làm rollback). Khi triển khai, cần merge đồng thời <code>audio_tower.safetensors</code> (605.59 MiB) và <code>adapter_model.safetensors</code> (66.55 MiB) vào base revision <code>7278e1e</code>; độ trễ suy luận và VRAM tương đương v3.6.</li>
        </ul>
    </div>

</body>
</html>
"""


def main():
    project_root = r"E:\Finetune_ASR"
    report_targets = [
        os.path.join(project_root, "reports", "Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf"),
        os.path.join(project_root, "qwen3asr_v40_results", "reports", "Bao_Cao_Ket_Qua_ASR_v4.0_So_Sanh.pdf"),
    ]
    html_file = os.path.join(project_root, "reports", "temp_report_v40.html")
    os.makedirs(os.path.dirname(html_file), exist_ok=True)

    with open(html_file, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)

    browser_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    browser_bin = next((c for c in browser_candidates if os.path.exists(c)), None)
    if not browser_bin:
        raise RuntimeError("No Chrome or Edge browser executable found on Windows.")

    for pdf_file in report_targets:
        os.makedirs(os.path.dirname(pdf_file), exist_ok=True)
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
        if res.returncode != 0 or not os.path.exists(pdf_file) or os.path.getsize(pdf_file) == 0:
            raise RuntimeError(f"Failed to generate PDF {pdf_file}: {res.stderr}")
        print(f"SUCCESS: Generated PDF at {pdf_file} ({os.path.getsize(pdf_file) / 1024:.1f} KB)")

    if os.path.exists(html_file):
        os.remove(html_file)


if __name__ == "__main__":
    main()
