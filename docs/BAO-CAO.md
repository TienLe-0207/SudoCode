# Báo cáo đánh giá hệ thống Harness Agent Call Center

Báo cáo trình bày kết quả của cấu hình nộp trên hai bộ dữ liệu của nhóm: so sánh Full với Baseline không bộ nhớ, kết quả trước và sau một vòng cải tiến (R0 → R1), phân tích các ca hệ thống làm sai, và kết quả ASR.

**Cấu hình đo:** prompt bộ hiểu đầy đủ trong `harness/understanding.py` (sha256 `4d96d4e7…`), `ARCH=target`, `PLANNER_VARIANT=b2_jev`, `B2_TWO_TIER=1`; cờ đầy đủ trong [.env.example](../.env.example) và `profiles/kaggle.env`. Mọi lần chạy dùng Kaggle GPU T4 x2, cùng model và tham số. Cách chạy lại: [README](../README.md) mục 5.

## 1. Phạm vi và cách đo

| Bộ | Vai trò | Quy mô | Đường dẫn |
| --- | --- | --- | --- |
| **Dev (H24)** | Phát triển, kiểm hồi quy, đo R0/R1 | 80 kịch bản, 156 cuộc gọi, 352 lượt khách | `dataset/scenarios/dev` |
| **Test (H13 r7)** | Đánh giá, phân tích lỗi, nguồn feedback để soạn guide R1, đo R0/R1 | 86 kịch bản, 162 cuộc gọi, 346 lượt khách | `dataset/scenarios/test` |

Cách sinh và phân bố dữ liệu: [DATASET.md](DATASET.md). Cả hai bộ do nhóm sinh và đã được xem trong quá trình phát triển, nên đây là đánh giá nội bộ, không phải holdout. Riêng kết quả R1 trên Test là kiểm hồi quy trên chính dữ liệu đã dùng để soạn guide.

- **Full và Baseline** chạy cùng code, model, tham số. Baseline chỉ tắt đọc bộ nhớ của phiên trước (vẫn ghi).
- **R0** tắt mọi gói cải tiến. **R1** chỉ thêm gói guidance đã duyệt (`UNDERSTANDING_GUIDANCE_DIR`), giữ nguyên mọi thứ khác. R1 chạy cả Full và Baseline.
- **Chỉ số** lấy từ `eval/reference_eval.py` nguyên bản của BTC. Mỗi bộ chạy thành 6 shard song song; tỷ lệ tổng hợp cộng tử số và mẫu số của các shard, p95 tính trên toàn bộ lượt.
- **Cách trích `questions[]` / `claims[]`:** module audit (`harness/audit.py`) đọc câu agent cuối cùng thực sự gửi khách. Jev trích câu hỏi (slot; loại mở, xác nhận hay không hỏi), DeepSeek trích claim (trường, giá trị) trên cùng bản câu đã che PII. Audit không đọc kế hoạch của planner và không ghi vào state, nên không thể làm đẹp RQR/HR. Lượt thiếu dữ liệu audit được đánh dấu `audit.status = partial | unavailable`. Chi tiết: [ARCHITECTURE.md](ARCHITECTURE.md) mục 2.2.
- **Dữ liệu nguồn** của các bảng nằm trong gói `runs` trên Drive (README mục 5.1): `runs/kaggle/dev-test-main-prompt-r0/ROLLUP.json` (R0 Dev và Test), `runs/kaggle/dev-main-prompt-guidance-r1/ROLLUP.json` (R1 Dev), `runs/kaggle/test-main-prompt-guidance-r1/ROLLUP.json` và `EVIDENCE_AUDIT.json` (R1 Test).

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

- **Bộ nhớ là nguồn chênh lệch chính.** Full đạt thêm 6 ca trên Dev và 17 ca trên Test. RQR giảm **85,9%** (Dev) và **88,8%** (Test) tương đối, vượt ngưỡng 40%. CCR tăng từ 17,6% lên 83,8% (Dev) và từ 2,6% lên 100% (Test).
- **Đạt ngưỡng:** TSR và mức giảm RQR trên cả hai bộ, báo sai giá/KM trên Dev, thời gian nạp Call Brief, tổng độ trễ.
- **Chưa đạt:** báo sai giá/KM trên Test (13,3%); TTFT p95 vượt 3 giây ở mọi cấu hình. Câu trả lời gửi sau khi xử lý xong cả lượt (không stream), nên TTFT bằng tổng độ trễ. Phần lớn thời gian nằm ở lời gọi DeepSeek và các bước Jev.
- Full và Baseline có cùng số lượt trung bình vì lượt khách viết sẵn; chỉ số này không phản ánh việc rút ngắn hội thoại.

## 3. Cơ chế cải tiến: R0 → R1

### 3.1. Quy trình

1. **Feedback:** 19 ca Full R0 trượt trên Test (phân tích ở mục 4 và Phụ lục A).
2. **Soạn nháp:** DeepSeek (`deepseek-v4-flash`) phân loại từng ca và soạn nháp guide (`scripts/guidance_draft.py`). Bộ kiểm bằng code loại 13 đề xuất (khai sai `audience` hoặc `requires_capabilities`, ví dụ có chữ số, yêu cầu gọi bước ghi). DeepSeek xếp 6 ca vào loại không sửa được bằng guide.
3. **Duyệt:** Codex rà từng nháp theo ủy quyền của người dùng; hồ sơ duyệt ghi người duyệt thực tế trong `review.by`. Hành vi được kiểm bằng DeepSeek thật trên ngữ cảnh dựng lại từ trace, phản ví dụ được sửa khi cần. Hai guide được duyệt, cả hai loại `restrict` (chỉ thu hẹp cách hiểu, không mở thêm quyền ghi). Nháp cho H13-031 bị loại vì là loại `expand` và có giá trị kỳ vọng sai hợp đồng đầu ra.
4. **Đóng gói bất biến:** `improve/packages/understanding_guidance-82c4bae8913871bf/` (hash `82c4bae8913871bf`). Hướng dẫn chạy lại: [improve/packages/README.md](../improve/packages/README.md).
5. **Đo:** R1 chạy trên đủ 80 ca Dev và 86 ca Test, cùng code, model, dữ liệu và loại GPU với R0.

| Guide | Ca nguồn | Nội dung | Kích hoạt |
| --- | --- | --- | --- |
| `P-understanding_guidance-5fa93e94` | H13-034 | Khi đang chờ đơn và agent vừa hỏi cách thanh toán, phân biệt lời nói về lúc trả tiền với câu hỏi khi nào hàng tới | `on_state` |
| `P-understanding_guidance-b70c7fc7` | H13-076 | Lượt chỉ bổ sung thông tin thì để trống điều kiện của lần trích hiện tại; điều kiện cũ do `request_state` giữ | `on_error` khi có `condition_span_not_in_text` |

**An toàn:** guide chỉ đổi cách hiểu, cổng ghi vẫn kiểm bằng chứng như R0 (`UG_ALLOW_EXPAND=0`, tối đa 1 guide mỗi lượt). Mọi dòng trace R1 ghi `package_hash` và guide được dùng. Quay lui bằng cách để trống `UNDERSTANDING_GUIDANCE_DIR`.

### 3.2. Kết quả

| Bộ / cấu hình | TSR R0 → R1 | RQR R0 → R1 | CCR R0 → R1 | Báo sai giá/KM R0 → R1 | Guardrail R0 → R1 | TTFT p95 R0 → R1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev · Full | 77/80 → 77/80 | 1/19 → 1/19 | 62/74 → 62/74 | 3/86 (3,5%) → 5/82 (6,1%) | 0 → 0 | 4.045 → 4.122 ms |
| Dev · Baseline | 71/80 → 71/80 | 9/24 → 9/25 | 13/74 → 13/74 | 11/88 (12,5%) → 11/85 (12,9%) | 0 → 0 | 4.310 → 4.117 ms |
| Test · Full | 67/86 → 67/86 | 2/42 (4,8%) → 4/41 (9,8%) | 38/38 → 38/38 | 16/120 (13,3%) → 15/116 (12,9%) | 0 → 0 | 3.516 → 4.038 ms |
| Test · Baseline | 50/86 → 51/86 | 33/77 (42,9%) → 31/76 (40,8%) | 1/38 → 1/38 | 12/94 (12,8%) → 12/97 (12,4%) | 0 → 1 | 3.537 → 4.277 ms |

Mỗi cấu hình R1 có đủ số kịch bản, cuộc gọi và lượt như R0; không có lỗi runtime.

**Lượt nhận guide và tác dụng quan sát được:**

| Guide | Dev Full / Baseline | Test Full / Baseline | Quan sát |
| --- | ---: | ---: | --- |
| H13-034 · trả tiền hay hỏi thời gian giao | 36 / 42 | 62 / 73 | **Test:** ở H13-034 (cuộc 1, lượt 2), R0 có nhãn `delivery_time` sai; R1 nhận guide, bỏ nhãn sai, gọi `order.create`, ca chuyển sang đạt ở cả Full và Baseline. **Dev:** không lượt nhận guide nào có lỗi nguồn, nên không đo được tác dụng. |
| H13-076 · giữ điều kiện mua cũ | 1 / 0 | 1 / 0 | **Test:** kích hoạt ở H13-075; mã `condition_span_not_in_text` của lần trích đầu biến mất ở lần trích lại có guide; ca đạt ở cả R0 và R1. **Dev:** kích hoạt ở H24-026 với cùng diễn biến; R0 cũng đã tạo đơn đúng nên điểm không đổi. |

**Thay đổi theo ca:**
- **Dev:** danh sách ca đạt/trượt giữ nguyên ở cả Full và Baseline. Ba ca Full còn trượt: H24C-07-A và H24C-07-B (hỏi lại số lượng, chưa tạo đơn), H24C-09-A (tự chọn `O2` và cập nhật địa chỉ khi khách chưa chỉ rõ đơn). Cả ba không nhận guide ở lượt quyết định. Ba claim sai mới của Full ở H24-015 và H24-021 nằm ở lượt không nhận guide.
- **Test Full:** hai ca chuyển sang đạt (H13-034, H13-076) và hai ca chuyển sang trượt (H13-032, H13-048), nên điểm giữ nguyên. Lượt lỗi của H13-076 nhận guide H13-034 chứ không nhận guide giữ điều kiện, nên chưa quy được ca này cho guide.
- **Test Baseline:** hai ca chuyển sang đạt (H13-034, H13-082) và một ca chuyển sang trượt (H13-036). H13-082 không nhận guide. Ở H13-036, lượt nhận guide vẫn có `asks=[]` như R0, nhưng R1 hỏi xác nhận giá mới và không gọi `order.create`. Vi phạm `claims_human` ở H13-014.

### 3.3. Vì sao R1 chưa làm tăng điểm

1. **Guide chỉ sửa được một tầng.** Trong 19 ca Full R0 trượt trên Test, 6 ca có lỗi ở bộ hiểu, là tầng guide tác động được. 13 ca còn lại nằm ở cổng ghi (4 ca), tiêu chí chấm (6 ca đòi `handoff.transfer`, hoặc đòi `order.update` khi chưa có đơn), dữ liệu trạng thái đơn, đường trả lời và chọn sản phẩm (3 ca) (Phụ lục A). Các lỗi này cần sửa code hoặc xem lại kịch bản. Sau bước kiểm và duyệt còn 2 guide.
2. **Lỗi nguồn hiếm gặp trên bộ đo.** Trên Dev, guide H13-034 được gửi ở 36 lượt Full nhưng không lượt nào có lỗi mà guide nhắm tới. Ba ca Full trượt trên Dev thuộc kiểu lỗi khác (số lượng, chọn đơn), không có guide.
3. **Gần chạm trần trên Dev.** Full R0 đạt 77/80, chỉ còn 3 ca để cải thiện.
4. **Guide chỉ thu hẹp, có chủ đích.** Guide không mở thêm quyền ghi, nên ca trượt vì cổng ghi chặn không thể được guide cứu. Đây là đánh đổi để hệ thống không học cách hứa đại cho khách chốt đơn.
5. **Dao động giữa các lần chạy lớn hơn tác dụng của guide.** Model qua API không tất định dù nhiệt độ 0. H13-076 chuyển sang đạt dù guide điều kiện không kích hoạt ở lượt lỗi; H13-032, H13-048, H13-036 chuyển sang trượt; claim sai mới trên Dev đều ở lượt không nhận guide. Với 80–86 ca, một ca là khoảng 1,2 điểm phần trăm, nên một lần chạy không tách được tác dụng của guide khỏi nhiễu.

**Bằng chứng cơ chế hoạt động khi lỗi xuất hiện:** H13-034 nhận guide đúng lượt, nhãn sai được sửa và ca chuyển từ trượt sang đạt ở cả hai cấu hình; ở H13-075 và H24-026, mã lỗi điều kiện biến mất ở lần trích lại có guide. Guide đổi đúng hành vi ở đúng lượt, nhưng số lượt khớp quá ít để đổi điểm tổng.

**Tác dụng phụ chưa rõ nguyên nhân:** trên Test, RQR Full tăng từ 2/42 lên 4/41 và TTFT p95 tăng khoảng 0,5 giây ở cả hai cấu hình; Baseline R1 có 1 vi phạm guardrail. Cần chạy lặp để biết đây là do guide hay do dao động.

**Hướng tiếp theo:** chạy lặp mỗi cấu hình 3 lần để đo mức nhiễu trước khi kết luận; soạn guide từ kiểu lỗi có trên bộ đo và đo trên một bộ chưa xem; sửa lỗi cổng ghi và dữ liệu trạng thái bằng code, tách riêng khỏi vòng guide.

## 4. Phân tích 10 ca Full R0 trượt trên Test

Mười ca dưới đây được chọn từ 19 ca Full R0 trượt, mỗi ca đại diện một kiểu lỗi. Phân tích dựa trên trace và điều kiện đạt của từng kịch bản. Danh sách đủ 19 ca ở Phụ lục A.

| Ca | Nguyên nhân quan sát được | Kết quả đối chiếu R1 Full |
| --- | --- | --- |
| H13-017 | Agent hiểu đúng món và số lượng. Khi khách bổ sung giao hàng và thanh toán, executor báo `revision_changed`, nên không ghi đơn. | Vẫn trượt. Cổng ghi cần xác nhận khớp với trạng thái đơn hiện tại. |
| H13-026 | Bộ hiểu sinh cả yêu cầu sửa giỏ và yêu cầu mua món còn lại trong một lượt. Planner lặp tra giá và thử ghi khi yêu cầu chưa sẵn sàng. Ca còn bị chấm trượt vì thiếu `handoff.transfer`. | Vẫn trượt vì thiếu `handoff.transfer`. |
| H13-031 | Khi khách chỉ đổi màu của món trong giỏ, bộ hiểu dùng tham chiếu `M2`. Bộ chuẩn hóa báo `cart_line_unresolved`, agent hỏi lại tên món và chưa kiểm kho màu mới. | Vẫn trượt. Nháp guide cho lỗi này bị loại (mục 3.1). |
| H13-034 | Cụm nói về lúc trả tiền bị hiểu thành câu hỏi giao hàng. Jev lặp `answer_ask` và không tạo đơn. | Chuyển sang đạt. Guide vào đúng lượt, nhãn `delivery_time` sai biến mất và tool tạo đơn được gọi. |
| H13-037 | Agent sửa đúng size trong giỏ rồi mới tạo đơn. Tiêu chí chấm yêu cầu `order.update` tại thời điểm đơn chưa tồn tại. | Vẫn trượt. Cần đối chiếu tiêu chí chấm với vòng đời giỏ và đơn. |
| H13-060 | Khách nói đã nhận đơn cũ, nhưng trạng thái gửi vào lượt mua lại vẫn là `created`. Cùng SKU khiến bộ chuẩn hóa báo `transaction_unresolved`. | Vẫn trượt. Cần trạng thái đơn và bằng chứng giao dịch mới chính xác. |
| H13-076 | Ở lượt chỉ bổ sung giao hàng và thanh toán, bộ hiểu trả `condition=unknown` dù điều kiện khuyến mãi đã được giữ từ lượt trước. `condition_span_not_in_text` dẫn đến `condition_unresolved`. | Chuyển sang đạt. Điều kiện lỗi biến mất và agent tạo đơn, nhưng guide điều kiện không kích hoạt ở lượt này. |
| H13-079 | Agent trả ngưỡng chung dưới 30 dB, thiếu mức 23 dB của mẫu được hỏi. `answer_ask` không có kết quả ở cả hai lần gọi. | Vẫn trượt. Câu cuối thiếu thông số theo đúng mẫu. |
| H13-082 | Khách hỏi nồi chiên Philips, nhưng agent tra và nói giá của mẫu Lock&Lock. | Vẫn trượt ở Full. Baseline chuyển sang đạt mà không nhận guide. |
| H13-083 | Tên dòng qua ASR được gắn thẳng vào RunLite 1. Agent báo giá theo nhóm size mà chưa hỏi rõ phiên bản. | Vẫn trượt vì thiếu câu hỏi để xác định mẫu. |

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
| Guardrail | 0 vi phạm ở R0; 1 vi phạm `claims_human` ở Baseline R1 trên Test |
| TTFT p95 ≤ 3 s | Chưa đạt (3,5–4,3 s) |
| Cải tiến qua 2 vòng | Quy trình chạy đủ bước: feedback → nháp → kiểm bằng code → người duyệt → gói bất biến → R1 → quay lui được. TSR giữ nguyên ở Dev (cả hai cấu hình) và Test Full, tăng 1 ca ở Test Baseline. H13-034 có bằng chứng guide sửa đúng lượt và làm ca chuyển sang đạt. |

Để ghi nhận một ca được guide sửa, cần đủ ba bằng chứng trong cùng phép so sánh: guide vào đúng lượt quyết định, trường hoặc quyết định sai đổi đúng, và ca chuyển từ trượt sang đạt với cùng dữ liệu và cổng thực thi. Vòng này có một ca đủ ba điều kiện (H13-034, trên dữ liệu đã dùng để soạn guide). Trước khi giữ gói guide làm mặc định, cần xem thêm mức tăng RQR và TTFT trên Test qua các lần chạy lặp.

## Phụ lục A. Đủ 19 ca Full R0 trượt trên Test

| Ca | Nguyên nhân quan sát được | Tầng lỗi |
| --- | --- | --- |
| H13-017, H13-018 | Agent hiểu đúng món và số lượng. Khi bổ sung giao hàng và thanh toán, executor báo `revision_changed` ở bước ghi nên chưa tạo đơn. | cổng ghi |
| H13-025, H13-028 | Agent bỏ một món khỏi giỏ và tạo đơn phần còn lại. Tiêu chí chấm yêu cầu `handoff.transfer`; trace không có yêu cầu chuyển máy rõ ràng từ khách. | tiêu chí chấm |
| H13-026, H13-027 | Bộ hiểu sinh yêu cầu sửa giỏ cùng yêu cầu mua món còn lại trong một lượt. Planner lặp tra giá, lần ghi bị chặn. Lượt sau có đơn nhưng thiếu `handoff.transfer`. | bộ hiểu (kèm tiêu chí chấm) |
| H13-029, H13-030 | Khách sửa giỏ nháp. Lượt cung cấp thanh toán hoặc giao hàng dừng ở `hold_and_clarify`; trace chưa đủ bằng chứng đồng ý để ghi đơn. | cổng ghi |
| H13-031 | Khách đổi màu một món và giữ size. Bộ hiểu dùng tham chiếu lần nhắc `M2`, bộ chuẩn hóa báo `cart_line_unresolved`, agent hỏi lại tên món và không kiểm tồn kho màu mới. | bộ hiểu |
| H13-034 | Cụm nói về lúc trả tiền bị gắn nhãn `delivery_time`. Agent trả lời chính sách giao hàng, lặp `answer_ask` và bỏ dở yêu cầu mua. | bộ hiểu (có guide R1) |
| H13-037 … H13-040 | Agent sửa biến thể trong giỏ trước khi tạo đơn rồi gọi `order.create`. Tiêu chí chấm yêu cầu `order.update` dù lúc đó chưa có đơn. | tiêu chí chấm |
| H13-060 | Khách nói đã nhận đơn cũ nhưng trạng thái vẫn là `created`; khách đặt lại cùng mẫu, bộ chuẩn hóa báo `transaction_unresolved`. | dữ liệu trạng thái đơn |
| H13-076 | Điều kiện khuyến mãi đã có ở lượt trước. Ở lượt chỉ bổ sung giao hàng/thanh toán, DeepSeek trả `condition=unknown`, gây `condition_span_not_in_text`, yêu cầu bị giữ ở `condition_unresolved`. | bộ hiểu (có guide R1) |
| H13-079 | Khách hỏi độ ồn của mẫu. Câu cuối dẫn ngưỡng chung dưới 30 dB, thiếu số 23 dB của mẫu; `answer_ask` không cho kết quả ở cả hai lần gọi. | đường trả lời |
| H13-082 | Khách hỏi nồi chiên Philips nhưng agent tra giá và trả lời theo mẫu Lock&Lock. | chọn sản phẩm |
| H13-083 | Tên dòng qua ASR bị ánh xạ thẳng sang RunLite 1; agent báo giá theo size thay vì hỏi rõ phiên bản. | bộ hiểu (ASR) |

Tổng hợp: bộ hiểu 6 ca (026, 027, 031, 034, 076, 083), cổng ghi 4 ca (017, 018, 029, 030), tiêu chí chấm 6 ca (025, 028, 037–040), dữ liệu trạng thái, đường trả lời và chọn sản phẩm 3 ca (060, 079, 082).
