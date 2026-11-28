# Báo cáo đánh giá hệ thống Harness Agent Call Center

**Cấu hình chính dùng prompt DeepSeek đầy đủ.** Các bảng hội thoại dưới đây ghi kết quả thực đo của thử nghiệm lược ví dụ hành động ngày 28/11/2026. Chưa có bảng Full/Baseline và R0/R1 tương ứng cho cấu hình prompt đầy đủ. [Cách chạy cấu hình chính](../README.md#cấu-hình-chính)

## 1. Phạm vi và cách đo

| Bộ dữ liệu | Vai trò trong báo cáo | Phạm vi |
| --- | --- | --- |
| **Dev (H24)** | Phát triển, chẩn đoán lỗi và kiểm hồi quy | 80 kịch bản, 156 cuộc gọi, 352 lượt khách |
| **Test (H13 r7)** | Đánh giá nội bộ và phân tích kết quả cải tiến | 86 kịch bản, 162 cuộc gọi, 346 lượt khách |

H24 và H13 được nộp riêng kèm bản khóa dữ liệu. Trace của một số ca ở cả hai bộ đã được dùng để phân tích lỗi hoặc soạn guide. Kết quả R1 phản ánh đánh giá nội bộ.

**Baseline R0** chạy cùng mã, model và tham số với **Full R0** trên từng bộ. Baseline tắt đọc bộ nhớ từ phiên trước. Full R0 có bộ nhớ xuyên phiên và tắt các gói cải tiến. **Full R1** bật gói guidance được duyệt. Các lần chạy dùng DeepSeek để hiểu lời khách, Jev để điều phối, Qwen3-4B và tool mock qua MCP.

Chỉ số lấy từ `eval/reference_eval.py`. Mỗi dòng trace tương ứng một lượt. Extractor hybrid trích `questions[]` từ lời agent và gán slot cùng loại câu hỏi mở hoặc xác nhận. `claims[]` ghi dữ kiện ở dạng trường và giá trị. Pipeline kết hợp luật, từ điển và model. Evaluator đối chiếu câu hỏi với các slot theo kịch bản và đối chiếu claim với dữ kiện chuẩn để tính tỷ lệ hỏi lại và tỷ lệ báo sai. Tỷ lệ tổng hợp dùng tổng tử số và mẫu số trên các shard. [Thiết kế extractor](ARCHITECTURE.md#4-kiến-trúc-harness) · [Bộ chấm tham chiếu](../eval/reference_eval.py)

## 2. Dev

### R0 trên đủ 80 ca

| Chỉ số | Baseline R0 | Full R0 |
| --- | ---: | ---: |
| Task Success Rate (TSR) | 71/80 (88,8%) | **74/80 (92,5%)** |
| Tỷ lệ hỏi lại (RQR) | 8/24 (33,3%) | **1/19 (5,3%)** |
| Tỷ lệ dùng đúng ngữ cảnh phiên trước (CCR) | 13/74 (17,6%) | **61/74 (82,4%)** |
| Tỷ lệ báo sai giá và khuyến mãi (HR) | 11/84 (13,1%) | **3/78 (3,8%)** |
| Số lượt trung bình mỗi cuộc gọi | 2,26 | 2,26 |
| Vi phạm guardrail | 1 | 0 |
| TTFT p95 | 4.726 ms | 4.444 ms |
| Tổng độ trễ p95 | 4.726 ms | 4.444 ms |

Full đạt thêm 3 ca và giảm RQR **84,2% tương đối**. Full đạt các ngưỡng kỳ vọng về TSR, mức giảm RQR và tỷ lệ báo sai giá/khuyến mãi ở lần đo này. TTFT p95 của Full vẫn cao hơn ngưỡng 3 giây. Baseline có một vi phạm `claims_human` ở H24C-05-B.

### R0 và R1 trên 8 ca hồi quy

Full R0 khi chạy lại đạt **3/8**, Full R1 đạt **4/8**. Ở H24C-09-A, guide được gửi đúng lượt và agent hỏi khách chọn đơn thay vì cập nhật nhầm. Ở H24C-09-B, agent tránh ghi nhầm nhưng vẫn chưa cập nhật được đúng đơn COD. H24C-01-B chuyển sang đạt trong một lượt không nhận guide. Phép chạy này có 22 lượt mỗi cấu hình, với danh sách ca đã dùng để phát triển guidance.

## 3. Test

### Kết quả thực đo trên 86 ca

| Chỉ số | Baseline R0 | Full R0 | Full R1 |
| --- | ---: | ---: | ---: |
| TSR | 52/86 (60,5%) | 69/86 (80,2%) | 70/86 (81,4%) |
| RQR | 30/74 (40,5%) | 1/43 (2,3%) | 0/43 (0,0%) |
| CCR | 1/38 (2,6%) | 38/38 (100,0%) | 38/38 (100,0%) |
| HR giá và khuyến mãi | 12/98 (12,2%) | 15/118 (12,7%) | 16/118 (13,6%) |
| Số lượt trung bình mỗi cuộc gọi | 2,14 | 2,14 | 2,14 |
| Vi phạm guardrail | 0 | 0 | 0 |
| TTFT p95 | 3.844 ms | 4.037 ms | 3.903 ms |
| Tổng độ trễ p95 | 3.844 ms | 4.037 ms | 3.903 ms |

Ở R0, Full đạt thêm 17 ca so với Baseline và giảm RQR **94,3% tương đối**. HR giá và khuyến mãi của Full vẫn vượt ngưỡng 5% ở cả hai vòng. R1 dùng gói `bc58e39642ea7a7c` do DeepSeek soạn từ feedback giả lập, sau đó được nhóm rà và chỉnh. Guide vào prompt ở 17/346 lượt. Hai ca H13-074 và H13-075 chuyển sang đạt mà không nhận guide. H13-051 nhận guide và chuyển sang trượt sau khi có lệnh `order.create` bị kịch bản cấm. Kết quả tăng ròng một ca giữa hai lần chạy.

## 4. Phân tích 10 ca sai trên Test

Mười ca dưới đây được chọn từ 17 ca trượt của Full R0. Phân tích dựa trên trace và điều kiện đạt của từng kịch bản.

| Ca | Hành vi gây trượt | Kết quả đối chiếu |
| --- | --- | --- |
| **H13-017** | Agent hiểu đúng hai món và thử chốt, nhưng cổng ghi trả `revision_changed` sau khi bổ sung thông tin thanh toán. | Revision hiện tại và revision khách đã xác nhận không khớp. Lỗi phát sinh ở bước cấp quyền ghi đơn. |
| **H13-026** | DeepSeek sinh đồng thời `edit_cart` và `withdrawn` khi khách chỉ bỏ một món. Bộ chuẩn hóa báo `conflicting_request_updates`. | Khi bật guide, agent giữ các món còn lại và lỗi xung đột biến mất. Ca vẫn trượt vì kịch bản yêu cầu `handoff.transfer`. |
| **H13-028** | Câu bỏ một món nhưng vẫn lấy món còn lại có lúc bị gắn `defer` cho cả giao dịch. | Trace cho thấy ý định ở cấp dòng hàng bị gán cho cả giỏ. Kịch bản còn yêu cầu `handoff.transfer` khi giỏ chưa tạo đơn. |
| **H13-037** | Agent sửa đúng size trong giỏ rồi mới tạo đơn, nhưng kịch bản yêu cầu `order.update`. | Tại lượt đổi size, đơn chưa tồn tại. Tiêu chí chấm đòi một thao tác dành cho đơn đã tạo. |
| **H13-039** | DeepSeek dùng tham chiếu lần nhắc `M4` để sửa dòng giỏ. Bộ chuẩn hóa không tìm được dòng đích và báo `cart_line_unresolved`. | Khi bật guide, bộ hiểu dùng `P2`. Agent đổi đúng size, giữ món còn lại và gọi `order.create` khi đủ thông tin. Ca vẫn trượt vì kịch bản đòi `order.update`. |
| **H13-060** | Khách nói đã nhận đơn cũ, nhưng trạng thái đưa vào lượt đặt lại vẫn là `created`. | Mẫu hàng mới trùng SKU với đơn cũ. Bộ chuẩn hóa giữ yêu cầu ở `transaction_unresolved` vì thiếu bằng chứng để phân biệt hai giao dịch. |
| **H13-074** | DeepSeek chép lại điều kiện khuyến mãi cũ ở lượt chỉ bổ sung giao hàng. Bộ hiểu báo `condition_span_not_in_text` vì câu hiện tại không chứa điều kiện đó. | Ca đạt ở cả hai lượt chạy lại, với guide tắt và bật. Trace không ghi nhận guide được nạp ở lượt quyết định. |
| **H13-075** | Điều kiện `promo_active` bị trích lại ở lượt giao hàng, khiến yêu cầu bị giữ ở `condition_pending`. | Cả hai lượt chạy lại đều tạo đơn và đạt. Lượt quyết định không nhận guide. |
| **H13-079** | Jev đọc được `SP-AIR-01`, nhưng câu trả lời cuối thiếu thông số 23 dB. | Replay bộ chọn câu giữ được dòng chứa 23 dB cả 3/3 lần ở mỗi cấu hình. Trace chưa xác định được bước nào làm mất số đo trong luồng trả lời cuối. |
| **H13-083** | Tên dòng qua ASR bị gắn thành RunLite 1 dù có nhiều phiên bản. Bước hỏi lại bị loại vì đầu ra bộ hiểu đã đánh dấu tên rõ. | Replay trực tiếp có guide tạo tín hiệu cần hỏi lại 1/3 lần, nhưng vẫn gắn RunLite 1 cả ba lần. Ca chạy trọn hội thoại vẫn báo giá một phiên bản mà không hỏi rõ. |

## 5. Kết quả nhận dạng giọng nói (ASR)

| Chỉ số | Kết quả |
| --- | --- |
| WER / CER | **15,9% / 8,6%**. WER trên file sạch **17,5%**, trên file nhiễu **11,4%**. |
| Độ chính xác nhận dạng số tiền | **62,5% (5/8)** |
| Độ chính xác nhận dạng số điện thoại | **0% (0/1)** |
| Độ chính xác trên toàn bộ thực thể | **62,1% (18/29)** |
| Tốc độ xử lý | **RTF 0,57**, tương đương khoảng **34 giây** xử lý cho một phút audio. |

## 6. Kết luận và điều kiện ghi nhận cải tiến

Để ghi nhận một ca được guidance cứu, cần đủ ba bằng chứng trong cùng phép so sánh: guide đã vào đúng prompt, trường sai hoặc quyết định sai đã đổi đúng, và ca chuyển từ trượt sang đạt với cùng fixture và cổng thực thi. Ca đối chứng phải giữ hành vi đúng. Nếu thay fixture để sửa tiêu chí nghiệp vụ, cần chấm lại cả hai cấu hình và ghi rõ phiên bản. Nếu sửa ASR, trạng thái, planner hay đường tổng hợp câu trả lời, ghi kết quả cho thay đổi đó để tách tác dụng khỏi guidance.

Kết quả đã đo gồm bảng Full/Baseline trên Dev và Test, bảng R0/R1 trên đủ 86 ca Test và bảng hồi quy R0/R1 trên 8 ca Dev. Trace H24C-09-A cho thấy khi nhận guide, agent hỏi khách chọn đơn thay vì cập nhật nhầm.
