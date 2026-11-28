# Báo cáo đánh giá hệ thống Harness Agent Call Center

Số liệu trong báo cáo được đo với cấu hình chính: prompt bộ hiểu đầy đủ trong `harness/understanding.py` (sha256 `4d96d4e7…`), `ARCH=target`, `PLANNER_VARIANT=b2_jev`, `B2_TWO_TIER=1`, cờ đầy đủ trong [.env.example](../.env.example) và `profiles/kaggle.env`. Mọi lần chạy dùng Kaggle GPU T4 x2, cùng model và tham số. Cách chạy lại: [README](../README.md) mục 5.

## 1. Phạm vi và cách đo

| Bộ | Vai trò | Quy mô | Đường dẫn |
| --- | --- | --- | --- |
| **Dev (H24)** | Phát triển, kiểm hồi quy, **đo R0/R1** | 80 kịch bản, 156 cuộc gọi, 352 lượt khách | `dataset/scenarios/dev` |
| **Test (H13 r7)** | Đánh giá, phân tích lỗi, **nguồn feedback để soạn guide R1** | 86 kịch bản, 162 cuộc gọi, 346 lượt khách | `dataset/scenarios/test` |

Mô tả dữ liệu: [DATASET.md](DATASET.md). Cả hai bộ do nhóm sinh và đã được xem trong quá trình phát triển, nên đây là đánh giá nội bộ, không phải holdout.

- **Full** và **Baseline** chạy cùng code, model, tham số. Baseline chỉ tắt đọc bộ nhớ của phiên trước (vẫn ghi).
- **R0** tắt mọi gói cải tiến. **R1** chỉ thêm gói guidance đã duyệt (`UNDERSTANDING_GUIDANCE_DIR`), giữ nguyên mọi thứ khác.
- Chỉ số lấy từ `eval/reference_eval.py` nguyên bản của BTC. Mỗi bộ chạy thành 6 shard song song; tỷ lệ tổng hợp cộng tử số và mẫu số của các shard, p95 tính trên toàn bộ lượt.
- **Cách trích `questions[]` / `claims[]`:** module audit (`harness/audit.py`) đọc câu agent cuối cùng thực sự gửi khách. Jev trích câu hỏi (slot, loại mở / xác nhận / không hỏi), DeepSeek trích claim (trường, giá trị) trên cùng bản câu đã che PII. Audit không đọc kế hoạch của planner và không ghi gì vào state, nên không thể "làm đẹp" RQR/HR. Lượt thiếu dữ liệu audit được đánh dấu `audit.status = partial | unavailable`. Chi tiết: [ARCHITECTURE.md](ARCHITECTURE.md) mục 2.2.

Dữ liệu nguồn của các bảng: `runs/kaggle/dev-test-main-prompt-r0/ROLLUP.json` (R0) và `runs/kaggle/dev-main-prompt-guidance-r1/ROLLUP.json` (R1), có trong gói `runs` trên Drive.

## 2. Full so với Baseline (R0)

| Chỉ số | Dev Baseline | **Dev Full** | Test Baseline | **Test Full** | Ngưỡng M1 |
| --- | ---: | ---: | ---: | ---: | --- |
| Task Success Rate | 71/80 (88,8%) | **77/80 (96,2%)** | 50/86 (58,1%) | **67/86 (77,9%)** | ≥ 70% |
| Repeat-Question Rate | 9/24 (37,5%) | **1/19 (5,3%)** | 33/77 (42,9%) | **2/42 (4,8%)** | giảm ≥ 40% so với baseline |
| Context Carry-over Rate | 13/74 (17,6%) | **62/74 (83,8%)** | 1/38 (2,6%) | **38/38 (100%)** | — |
| Báo sai giá và khuyến mãi | 11/88 (12,5%) | **3/86 (3,5%)** | 12/94 (12,8%) | **16/120 (13,3%)** | ≤ 5% |
| Số lượt trung bình mỗi cuộc gọi | 2,26 | 2,26 | 2,14 | 2,14 | — |
| Vi phạm guardrail | 0 | 0 | 0 | 0 | — |
| TTFT p95 (= tổng độ trễ p95) | 4.310 ms | 4.045 ms | 3.537 ms | 3.516 ms | TTFT ≤ 3 s, tổng ≤ 8 s |
| Nạp Call Brief p95 | 44 ms | 68 ms | 34 ms | 66 ms | ≤ 5 s |

Mọi kịch bản trong hai bộ đều gắn nhãn ca khó, nên TSR ca khó bằng TSR chung.

**Nhận xét:**
- Bộ nhớ là nguồn chênh lệch chính. Full đạt thêm 6 ca trên Dev và 17 ca trên Test. RQR giảm **85,9%** (Dev) và **88,8%** (Test) tương đối, vượt ngưỡng 40%. CCR tăng từ 17,6% lên 83,8% (Dev) và từ 2,6% lên 100% (Test).
- **Đạt ngưỡng:** TSR (cả hai bộ), mức giảm RQR (cả hai bộ), HR trên Dev, thời gian nạp Call Brief, tổng độ trễ.
- **Chưa đạt:** HR trên Test (13,3%), và TTFT p95 vượt 3 giây ở mọi cấu hình. Câu trả lời chỉ gửi sau khi cả lượt xử lý xong (không stream), nên TTFT bằng tổng độ trễ. Phần lớn thời gian nằm ở lời gọi DeepSeek và các bước Jev.
- Full và Baseline có cùng số lượt trung bình vì lượt khách viết sẵn; chỉ số này không phản ánh việc rút ngắn hội thoại.

## 3. Cơ chế cải tiến: R0 → R1

### 3.1. Quy trình

1. Lấy 19 ca Full R0 trượt trên **Test** làm feedback (mục 4).
2. DeepSeek (`deepseek-v4-flash`) phân loại từng ca và soạn nháp guide (`scripts/guidance_draft.py`). Bộ kiểm bằng code loại 13 đề xuất (khai sai `audience` hoặc `requires_capabilities`, ví dụ có số, yêu cầu gọi bước ghi); 6 ca bị DeepSeek xếp loại không sửa được bằng guide.
3. Người duyệt rà từng nháp, kiểm hành vi bằng DeepSeek thật trên ngữ cảnh dựng lại từ trace, sửa phản ví dụ. Hai guide được duyệt, cả hai loại `restrict` (chỉ thu hẹp cách hiểu, không mở thêm quyền ghi). H13-031 bị loại vì là loại `expand`.
4. Đóng gói bất biến: `improve/packages/understanding_guidance-82c4bae8913871bf/` (hash `82c4bae8913871bf`). Hướng dẫn chạy lại: [improve/packages/README.md](../improve/packages/README.md).
5. Chạy R1 trên đủ 80 ca **Dev**, cùng code, model, dữ liệu, GPU với R0; chỉ thêm gói.

| Guide | Ca nguồn | Nội dung | Kích hoạt |
| --- | --- | --- | --- |
| `P-understanding_guidance-5fa93e94` | H13-034 | Khi đang chờ đơn và agent vừa hỏi cách thanh toán, phân biệt lời nói về lúc trả tiền với câu hỏi khi nào hàng tới | `on_state` |
| `P-understanding_guidance-b70c7fc7` | H13-076 | Lượt chỉ bổ sung thông tin thì để trống điều kiện của lần trích hiện tại; điều kiện cũ do `request_state` giữ | `on_error` khi `condition_span_not_in_text` |

### 3.2. Kết quả trên Dev (80 ca)

| Chỉ số | Full R0 | Full R1 | Baseline R0 | Baseline R1 |
| --- | ---: | ---: | ---: | ---: |
| TSR | 77/80 (96,2%) | 77/80 (96,2%) | 71/80 (88,8%) | 71/80 (88,8%) |
| RQR | 1/19 (5,3%) | 1/19 (5,3%) | 9/24 (37,5%) | 9/25 (36,0%) |
| CCR | 62/74 (83,8%) | 62/74 (83,8%) | 13/74 (17,6%) | 13/74 (17,6%) |
| Báo sai giá và khuyến mãi | 3/86 (3,5%) | 5/82 (6,1%) | 11/88 (12,5%) | 11/85 (12,9%) |
| Vi phạm guardrail | 0 | 0 | 0 | 0 |
| TTFT p95 | 4.045 ms | 4.122 ms | 4.310 ms | 4.117 ms |

| Guide | Lượt nhận ở Full | Lượt nhận ở Baseline | Tác dụng quan sát được |
| --- | ---: | ---: | --- |
| H13-034 | 36 | 42 | Các lượt nhận guide đều không có nhãn `delivery_time` sai ở cả R0 lẫn R1: lỗi nguồn không xuất hiện trên Dev, nên chưa đo được tác dụng. |
| H13-076 | 1 | 0 | Ở H24-026, lần trích đầu của R1 bị loại vì `condition_span_not_in_text`; lần trích lại có guide hết mã lỗi và agent tạo đơn. R0 cũng đã tạo đơn đúng ở lượt đó nên điểm ca không đổi. |

**Kết luận R1:** **không có cải thiện đo được trên Dev.** Danh sách ca đạt/trượt giữ nguyên ở cả Full và Baseline. Ba ca Full còn trượt (H24C-07-A, H24C-07-B: hỏi lại số lượng và chưa tạo đơn; H24C-09-A: tự chọn `O2` và cập nhật địa chỉ khi khách chưa chỉ rõ đơn) đều không nhận guide ở lượt quyết định, vì hai guide được soạn cho lỗi khác. HR Full tăng từ 3,5% lên 6,1%: ba claim sai mới ở H24-015 và H24-021 nằm ở các lượt **không** nhận guide, nên trace chưa cho thấy guide gây ra mức tăng; đây là dao động giữa hai lần chạy model qua API.

**An toàn của vòng cải tiến:** guide chỉ đổi cách hiểu, cổng ghi vẫn kiểm bằng chứng như R0 (`UG_ALLOW_EXPAND=0`); 0 vi phạm guardrail ở cả hai vòng; quay lui bằng cách để trống `UNDERSTANDING_GUIDANCE_DIR`.

### 3.3. R1 trên Test

`[ĐIỀN khi 6 job R1 Test hoàn tất]` Lưu ý: guide được soạn từ chính trace Test, nên kết quả R1 trên Test là kiểm tra trên dữ liệu đã dùng để soạn guide, không phải bằng chứng tổng quát.

## 4. Phân tích 19 ca Full R0 trượt trên Test

Phân tích theo trace Full R0 và điều kiện đạt của từng kịch bản.

| Ca | Nguyên nhân quan sát được | Tầng lỗi |
| --- | --- | --- |
| H13-017, H13-018 | Agent hiểu đúng món và số lượng. Khi khách bổ sung giao hàng và thanh toán, executor báo `revision_changed` ở bước ghi nên chưa tạo đơn. | cổng ghi |
| H13-025, H13-028 | Agent bỏ một món khỏi giỏ và tạo đơn phần còn lại. Tiêu chí chấm yêu cầu `handoff.transfer`; trace không có yêu cầu chuyển máy rõ ràng từ khách. | tiêu chí chấm / chính sách |
| H13-026, H13-027 | Bộ hiểu sinh yêu cầu sửa giỏ cùng yêu cầu mua món còn lại trong một lượt. Planner lặp tra giá, lần ghi bị chặn. Lượt sau có đơn nhưng thiếu `handoff.transfer`. | bộ hiểu + planner |
| H13-029, H13-030 | Khách sửa giỏ nháp. Lượt cung cấp thanh toán hoặc giao hàng dừng ở `hold_and_clarify`; trace chưa đủ bằng chứng đồng ý để ghi đơn. | cổng ghi |
| H13-031 | Khách đổi màu một món và giữ size. Bộ hiểu dùng tham chiếu lần nhắc `M2`, bộ chuẩn hóa báo `cart_line_unresolved`, agent hỏi lại tên món và không kiểm tồn kho màu mới. | bộ hiểu |
| H13-034 | Cụm nói về lúc trả tiền bị gắn nhãn `delivery_time`. Agent trả lời chính sách giao hàng, lặp `answer_ask` và bỏ dở yêu cầu mua. | bộ hiểu (có guide R1) |
| H13-037 … H13-040 | Agent sửa biến thể trong giỏ trước khi tạo đơn rồi gọi `order.create`. Tiêu chí chấm yêu cầu `order.update` dù lúc đó chưa có đơn. | tiêu chí chấm |
| H13-060 | Khách nói đã nhận đơn cũ nhưng trạng thái vẫn là `created`; khách đặt lại cùng mẫu, bộ chuẩn hóa báo `transaction_unresolved`. | dữ liệu trạng thái đơn |
| H13-076 | Điều kiện khuyến mãi đã có ở lượt trước. Ở lượt chỉ bổ sung giao hàng/thanh toán, DeepSeek trả `condition=unknown`, gây `condition_span_not_in_text`, yêu cầu bị giữ ở `condition_unresolved`. | bộ hiểu (có guide R1) |
| H13-079 | Khách hỏi độ ồn của mẫu. Câu cuối dẫn ngưỡng chung dưới 30 dB, thiếu số 23 dB của mẫu; `answer_ask` không cho kết quả ở cả hai lần gọi. | đường trả lời |
| H13-082 | Khách hỏi nồi chiên Philips nhưng agent tra giá và trả lời theo mẫu Lock&Lock. | chọn sản phẩm |
| H13-083 | Tên dòng qua ASR bị ánh xạ thẳng sang RunLite 1; agent báo giá theo size thay vì hỏi rõ phiên bản. | bộ hiểu (ASR) |

**Tổng hợp theo tầng:** bộ hiểu 6 ca, cổng ghi 4 ca, tiêu chí chấm 6 ca (H13-025, 028, 037–040; 026/027 còn kèm lỗi bộ hiểu), còn lại là dữ liệu trạng thái, đường trả lời và chọn sản phẩm. Chỉ nhóm lỗi bộ hiểu sửa được bằng guide; các nhóm khác cần sửa code hoặc xem lại tiêu chí chấm, nên không được đưa vào vòng R1.

## 5. Nhận dạng giọng nói (ASR)

faster-whisper `small` chạy local, tên sản phẩm trong catalog làm `initial_prompt`, chuẩn hóa số bằng `asr/itn.py`. Chấm bằng `wer_cer` của `eval/reference_eval.py`.

| Bộ | WER | CER | Số tiền | SĐT | Toàn bộ thực thể |
| --- | ---: | ---: | ---: | ---: | ---: |
| D01–D04 của BTC (audio TTS tự sinh, 4 hội thoại, khoảng 3,5 phút) | 15,9% (sạch 17,5%, nhiễu 11,4%) | 8,6% | 62,5% (5/8) | 0% (0/1) | 62,1% (18/29) |
| Audio của nhóm, 120 file | `[ĐIỀN khi job ASR 120 file xong]` | | | | |

Tốc độ: RTF 0,57 trên CPU Kaggle (khoảng 34 giây cho một phút audio).

- Lỗi chủ yếu ở ASR: sai dấu và nghe nhầm âm ("ngân sách" → "ngưng sát"), từ đệm "ạ" → "à", tên riêng tiếng Anh.
- SĐT 0917223456 bị nhận thành `097223456` (mất một chữ số), nên chuẩn hóa không khôi phục được.
- Số tiền thông thường (giá, ngân sách, giá đối thủ) đều đúng; ba lỗi số tiền là các loại phí bị trích nhầm.
- Một phần WER đến từ quy ước ghi: ground truth đánh vần tên tiếng Anh ("e pia y", "size"), còn Whisper viết chữ Latin.
- Mẫu SĐT quá ít để kết luận; WER xếp hạng chính thức đo trên audio private của BTC.

## 6. Kết luận

| Mục tiêu | Kết quả |
| --- | --- |
| Session Continuity / bộ nhớ | Đạt rõ: RQR giảm 86–89%, CCR 84–100%, TSR tăng 6–17 ca so với Baseline |
| TSR ≥ 70% | Đạt trên cả hai bộ (96,2% và 77,9%) |
| Báo sai giá/KM ≤ 5% | Đạt trên Dev (3,5%), chưa đạt trên Test (13,3%) |
| Guardrail | 0 vi phạm ở mọi cấu hình |
| TTFT p95 ≤ 3 s | Chưa đạt (3,5–4,3 s) |
| Cải tiến qua 2 vòng | Quy trình hoạt động đủ bước (feedback → nháp → kiểm → người duyệt → gói bất biến → R1 → quay lui được), nhưng R1 chưa tạo ca chuyển từ trượt sang đạt |

Để ghi nhận một ca được guide sửa, cần đủ ba bằng chứng trong cùng phép so sánh: guide vào đúng lượt quyết định, trường hoặc quyết định sai đổi đúng, và ca chuyển từ trượt sang đạt với cùng dữ liệu và cổng thực thi, trong khi ca đối chứng giữ hành vi đúng. Vòng R1 này chưa có ca nào đủ ba điều kiện.
