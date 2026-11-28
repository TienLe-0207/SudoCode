# Dataset của nhóm

Bộ dữ liệu hội thoại telesale tiếng Việt sinh hoàn toàn bằng máy, dựng trên catalog, khuyến mãi, CRM seed và chính sách dùng chung của BTC. **Không có dữ liệu khách hàng thật.** Mọi giá, khuyến mãi, tồn kho, ngày giao và mã đơn trong đáp án lấy từ `eval/mock_tools.py` của BTC theo ngày gọi, nên khớp với ground truth khi chấm.

Các bộ dùng trong giai đoạn phát triển trước đó (gen, BTC-like, v3, H13 r1, synth_slots, CSConDa…) và ghi chú liêm chính dữ liệu theo từng đợt được lưu trong nhật ký nội bộ của nhóm, không nằm trong bản nộp.

## 1. Các bộ dùng trong báo cáo

| Bộ | Vai trò | Quy mô | Đường dẫn chạy |
| --- | --- | --- | --- |
| **H24** (80 ca) | Dev trong báo cáo: phát triển, kiểm hồi quy, đo R0/R1 | 80 kịch bản, 156 cuộc gọi, 352 lượt khách | `dataset/scenarios/dev/` |
| **H13 r7** (86 ca) | Test trong báo cáo: đánh giá Full/Baseline, phân tích lỗi, nguồn feedback soạn guide R1 | 86 kịch bản, 162 cuộc gọi, 346 lượt khách | `dataset/scenarios/test/` |
| **Audio của nhóm** | Đo ASR (WER/CER, số tiền, SĐT) | 120 cuộc hotline, 2,07 giờ, 786 lượt nói | `dataset/audio/`, `dataset/asr/ground_truth.json` |
| **Audio D01–D04** | Đo ASR trên kịch bản public của BTC | 4 hội thoại, khoảng 3,5 phút, TTS | sinh bằng `asr/make_audio.py` |
| Mẫu BTC | Kiểm định dạng | 7 kịch bản | `test_set/public_sample/` |

Cả hai bộ hội thoại **đã được nhóm xem trong quá trình cải tiến**: trace của cả hai được dùng để chẩn đoán lỗi và soạn guide. Kết quả trên chúng là đánh giá nội bộ, không phải holdout.

## 2. So với chỉ tiêu M1 (đề mục C.1)

| Hạng mục | Chỉ tiêu M1 | Hiện có | Đạt |
| --- | --- | --- | --- |
| Cuộc hội thoại | ≥ 120 | H24 156 + H13 162 = 318 cuộc gọi. Lời agent sinh khi chạy, lưu trong trace | ✅ |
| Có audio | ≥ 40 cuộc / ≥ 1 giờ (tổng) | 120 cuộc, 2,07 giờ | ✅ |
| Khách đa phiên (≥ 2 cuộc) | ≥ 30 khách | H24: 65/80 kịch bản (11 ca 3 phiên). H13: 66/86 (10 ca 3 phiên) | ✅ |
| Khách có cả gọi và chat | ≥ 10 khách | 17 khách: H24 9 (14 cuộc Fanpage/Zalo), H13 8 (8 cuộc Fanpage) | ✅ |
| Ngành hàng | 1 ngành | 3 ngành của catalog BTC: gia dụng, thời trang, mẹ & bé | ✅ |
| Giọng vùng miền | 2 miền | **Chưa đạt bằng giọng đọc**: TTS chỉ có giọng chuẩn (mục 5) | ❌ |
| Persona M1 | do dự hỏi người nhà, so giá, đã mua đổi size | Có cả ba (mục 4) | ✅ |
| Audio có nhiễu (M2 ≥ 20%) | — | 34/120 cuộc (28%) | — |

## 3. Cách sinh

```
template (ràng buộc, không có con số)
   └─► datagen/resolver.py: tìm khách CRM, SKU, ngày gọi thỏa ràng buộc; mọi số lấy từ eval/mock_tools.py
         └─► raw/: kịch bản định dạng BTC, lời khách là câu mẫu có điền giá trị
               └─► naturalize: viết lại lời khách tự nhiên (từ đệm, đảo ý, giọng Bắc/Trung/Nam qua cách nói)
                     └─► kiểm giữ đủ mọi số, SKU, tên riêng của câu gốc; thiếu thì giữ câu gốc
                           └─► datagen/validate.py --strict: đối chiếu đáp án với mock_tools; trace hoàn hảo PASS, trace rỗng FAIL
                                 └─► đóng băng sha256 từng file (FINAL_LOCK.json / manifest.json)
```

- **Kịch bản và lời viết lại:** Claude (claude-opus-5-5) viết template và lời khách trong phiên Claude Code, không gọi API. Riêng 20 ca đối chứng `H24C` do Codex viết lại lời khách. Bảng viết lại lưu cùng release (`AUDIT/NATURALIZE_REWRITES.json`), nên chạy lại cho ra đúng bộ đã nộp.
- **Ca đối chứng (H24C):** mỗi cặp A/B giống hệt nhau trừ một lượt quyết định, dùng để kiểm agent có đổi hành vi đúng chỗ không (ví dụ khách chỉ rõ đơn đích hay không).
- **Ca âm (H13):** 24/86 kịch bản có thao tác ghi bị cấm (`must_not_call_tools`), để bắt agent tạo đơn khi khách chỉ hỏi.
- **Lời agent:** không viết sẵn. Lời agent là đầu ra của hệ thống khi chạy, nằm trong trace.
- **Audio:** `datagen/make_audio.py` đọc transcript hai phía bằng edge-tts (`vi-VN-HoaiMyNeural` nữ, `vi-VN-NamMinhNeural` nam; khách và nhân viên khác giới; giọng khách đổi tốc độ và cao độ). Lời thoại được đổi sang dạng nói trước khi đọc, để ground truth khớp với audio. Khoảng 25% số cuộc được lọc băng thông điện thoại 300–3400 Hz và trộn nhiễu nền SNR 8–15 dB. Tập nhiễu chọn theo băm của id nên chạy lại ra cùng tập. Thực thể dùng để chấm Entity Accuracy lấy từ dữ liệu có cấu trúc của kịch bản, không dùng bộ trích của hệ thống.

Lệnh tái tạo nằm trong README của từng release và [datagen/README.md](../datagen/README.md).

## 4. Phân bố

| Chiều | H24 (80 ca, 156 cuộc) | H13 r7 (86 ca, 162 cuộc) |
| --- | --- | --- |
| Số phiên mỗi khách | 1 phiên: 15, 2 phiên: 54, 3 phiên: 11 | 1 phiên: 20, 2 phiên: 56, 3 phiên: 10 |
| Kênh | hotline 142, Fanpage 7, Zalo OA 7 | hotline 154, Fanpage 8 |
| Dạng đầu vào | văn bản, kèm 3 ca transcript ASR lỗi và 4 cuộc teencode | văn bản, kèm 4 ca transcript ASR |
| Có lịch sử CRM nạp sẵn (`seed_history`) | 6 ca | 0 |
| Persona chính | so giá 31, đã mua đổi size 11, đa kênh mâu thuẫn 10, do dự hỏi người nhà 9, mua nhiều món 4, còn lại 3 mỗi loại | so giá 20, mua nhiều món 12, hỏi nhiều không mua 12, do dự hỏi người nhà 12, đã mua đổi size 10, đa kênh 16, hỏi ngoài tài liệu 4 |
| Ca khó | **19 loại ca khó của đề × 3 ca** (3 kênh lệch giá, chung SĐT, quay lại sau 8 tháng, KM loại trừ size, ASR/teencode, PII CCCD/STK, ép giá dò giá nhập, 3 phiên thông tin đổi, hỏi AI/xóa dữ liệu, nhiều món vượt COD/ngân sách, đổi sản phẩm hoàn chênh lệch, chính sách cũ, hẹn ngày nghỉ, giá đối thủ, hết hàng lúc quyết…) + 20 ca đối chứng ranh giới hỏi/yêu cầu | 10 họ ranh giới hành vi × 8 ca (nhiều ý cùng lượt, hỏi hay yêu cầu, sửa/rút yêu cầu, giỏ và số lượng, nhiều đơn, điều kiện, nhớ qua phiên, đa kênh, chính sách và nguồn, khả năng trả lời) + 6 ca khác |
| Dương / âm | 60 dương + 20 đối chứng | 62 dương, 24 âm |

**Audio (120 cuộc):** gia dụng 62, thời trang 34, mẹ & bé 14, không gắn sản phẩm 10; sạch 86, nhiễu 34; miền của khách theo CRM: Nam 42, Trung 40, Bắc 38. Đây là miền ghi trong hồ sơ, không phải giọng đọc.

## 5. Hạn chế

- **Không có giọng vùng miền.** edge-tts tiếng Việt chỉ có hai giọng chuẩn. Theo giải đáp của BTC (11/2026), được dùng TTS và chỉ cần ghi rõ phần thiếu.
- **Audio tổng hợp đọc rõ, không ngắt lời, không nói chồng**, nhiễu là nhiễu tổng hợp. WER trên bộ này thấp hơn cuộc gọi thật. Ít thực thể SĐT đọc thành tiếng nên độ chính xác SĐT chưa có ý nghĩa thống kê.
- **Cùng một trợ lý viết dữ liệu và sửa hệ thống** (khác phiên). Cả hai bộ đã được dùng để chẩn đoán lỗi, nên kết quả có thể lạc quan hơn trên kịch bản mới.
- **Lượt khách viết sẵn**, không phản ứng theo câu trả lời của agent. Cuộc gọi dài ít, trung bình khoảng 2,2 lượt khách mỗi cuộc.
- **Câu khách sạch hơn thực tế.** Phép kiểm giữ đủ số khiến lời viết lại khá thận trọng; teencode và ASR lỗi chỉ chiếm vài ca.
- **Giới hạn đáp án theo schema BTC:** `must_say_any` khớp cụm từ nên câu đúng nhưng diễn đạt khác có thể bị chấm trượt; mỗi trường `ground_truth_facts` chỉ một giá trị nên cuộc nhiều SKU chỉ kiểm một giá; một số ca H13 yêu cầu `order.update` cả khi đơn chưa tạo (xem phân tích lỗi trong báo cáo).
- **Đa kênh ít:** H13 chỉ có Fanpage, không có Zalo.

## 6. Thông tin cá nhân

- **Không có người thật.** Tên, SĐT, Zalo ID, Facebook ID lấy từ CRM seed giả lập của BTC (`catalog/crm_seed.json`) hoặc do resolver sinh cho khách tổng hợp mới. Địa chỉ ghép từ danh sách đường phố. Không dùng ghi âm khách hàng thật.
- **SĐT tổng hợp không trùng giữa các bộ**, kiểm khi đóng băng release.
- **CCCD và số tài khoản** trong lời khách là số giả lập. Khi chạy, chúng bị che ngay khi nhận câu (`harness/textnorm.mask_pii`), không vào bộ nhớ, log hay lời agent. Trong audio, các số này đã bị che trước khi đọc.
- **Khi gửi ra model ngoài** (DeepSeek, Jev), SĐT và địa chỉ được thay bằng mã `[SĐT_1]`, `[ĐỊA_CHỈ_1]` và ghép lại sau (`core/pii.py`). Bước viết lại lời khách bằng LLM cũng dùng cơ chế này.
- Dữ liệu tham khảo thật duy nhất là bộ CSConDa (CC BY-NC 4.0), chỉ dùng 200 câu đã che PII để đo extractor, không đưa bộ gốc vào repo.

## 7. Lấy dữ liệu

`dataset/` không có trong git (`.gitignore`). Toàn bộ nằm trong một gói Drive:

https://drive.google.com/drive/folders/1OqP_eoAHhgoh3Gt3i_pYwyz8pMPhgmx6

```text
dataset/
├── scenarios/dev/     H24, 80 kịch bản
├── scenarios/test/    H13 r7, 86 kịch bản
├── audio/             120 file .mp3 + .segments.json
├── asr/               ground_truth.json, hypotheses*.json, report*.json
├── transcripts/       transcript hai phía của bộ audio
└── index.json
```

```bash
# người nộp: đóng gói dataset/ → _upload/dataset.tar.gz rồi tải lên thư mục Drive ở trên
bash scripts/data_pack.sh
# người chạy: tải cả thư mục Drive và giải nén ở gốc repo
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1OqP_eoAHhgoh3Gt3i_pYwyz8pMPhgmx6 -O _download
tar -xzf "$(find _download -name dataset.tar.gz | head -1)"
```

Chạy hai bộ thành hai `--sets` riêng (`dataset/scenarios/dev dataset/scenarios/test`). Không trỏ thẳng `dataset/scenarios`: loader đọc cả thư mục con nên hai bộ sẽ bị gộp làm một.
