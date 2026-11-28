# Kiến trúc hệ thống: Harness Agent Call Center (Vòng 1)

Tài liệu mô tả cấu hình đã dùng cho số liệu trong báo cáo (`ARCH=target`, `PLANNER_VARIANT=b2_jev`, `B2_TWO_TIER=1`; cờ đầy đủ ở [.env.example](../.env.example)). Mọi định dạng vào/ra bám theo `schemas/` của BTC: `trace_log`, `call_brief`, `handoff_brief`, `tools`. 
## 1. Sơ đồ hệ thống

```mermaid
flowchart LR
  subgraph IN[Đầu vào]
    SC[Kịch bản JSON<br/>bộ test / bộ của nhóm]
    UI[Web UI chat]
    AU[File ghi âm]
  end
  AU --> ASR[ASR local<br/>faster-whisper + ITN] --> PER
  SC --> LD[loader<br/>ẩn đáp án] --> PER
  UI --> PER
  subgraph H[Harness: CallSession]
    PER[Perceive<br/>teencode, ngày tương đối, che CCCD/STK]
    BR[Call Brief]
    UND[Bộ hiểu<br/>DeepSeek Flash]
    RS[request_state<br/>vòng đời yêu cầu]
    PL[Planner B2<br/>Jev chọn bước]
    PR[plan_primitives<br/>hành động nguyên tử + cổng ghi]
    RE[Renderer<br/>câu dựng từ bằng chứng]
    GR[Guardrails]
    AUD[Audit<br/>questions: Jev, claims: DeepSeek]
  end
  subgraph MCP[MCP servers, stdio]
    MC[mcp-commerce<br/>bọc eval/mock_tools.py]
    MM[mcp-memory<br/>bọc harness/memory.py]
  end
  DB[(SQLite / Postgres)]
  POL[(policy/ 99 chunk<br/>BM25 + bge-m3)]
  PER --> BR --> UND --> RS --> PL --> PR
  PR <--> MC
  BR <--> MM
  PR --> RE --> GR --> AUD --> TR[trace.jsonl]
  RE <--> POL
  MM <--> DB
  RS -. ghi fact, phiên .-> MM
  TR --> EV[eval/reference_eval.py<br/>bảng A.6]
```

Ba nguyên tắc xuyên suốt:

1. **Giá, khuyến mãi, tồn kho, mã đơn chỉ đến từ tool.** Tool bọc `eval/mock_tools.py` của BTC. Không model nào sinh con số. Câu chứa số do code dựng từ kết quả tool (renderer), guardrail chặn mọi số tiền không có nguồn.
2. **Model hiểu, code quyết định ghi.** DeepSeek đọc câu khách, Jev chọn bước kế tiếp trong danh mục đóng. Mọi thao tác ghi (tạo đơn, sửa đơn, hẹn gọi lại, chuyển máy) đi qua cổng kiểm bằng chứng bằng code.
3. **Full và Baseline dùng chung code.** Chỉ khác cờ đọc bộ nhớ của phiên trước. Baseline vẫn ghi bộ nhớ, để trace có `memory_writes` như nhau.

## 2. Vòng lặp harness

### 2.1. Một cuộc gọi

```mermaid
sequenceDiagram
  participant K as Khách
  participant H as CallSession
  participant M as mcp-memory
  participant C as mcp-commerce
  participant D as DeepSeek
  participant J as Jev
  K->>H: bắt đầu (SĐT / zalo_id / fb_id, ngày gọi)
  H->>C: crm.get_customer
  H->>M: lookup, past_sessions, current_facts, past_quotes  [Baseline: bỏ qua]
  H->>C: kiểm tính mới: pricing.get_quote, inventory.check cho mẫu đã báo
  H-->>H: Call Brief + câu chào tiếp nối
  loop mỗi lượt khách
    K->>H: câu khách (hoặc transcript ASR)
    H->>H: perceive: chuẩn hóa, che CCCD/STK; che SĐT/địa chỉ trước khi gửi ra ngoài
    H->>D: một lời gọi hiểu lượt (JSON có kiểu)
    H->>H: kiểm span/evidence nằm trong câu khách, cập nhật request_state
    loop tới khi finish / hết ngân sách
      H->>J: trạng thái + danh mục bước hợp lệ
      J-->>H: một bước (vd read_quote:P1, commit_request:R1)
      H->>C: tool của bước đó (cổng ghi kiểm trước khi gọi tool ghi)
      C-->>H: kết quả → observation
    end
    H->>H: renderer dựng câu từ bằng chứng, guardrails
    H->>K: agent_text
    H->>J: audit questions; H->>D: audit claims
    H->>M: write_fact / add_quote / log_turn
    H->>H: +1 dòng trace
  end
  H->>M: add_session (tóm tắt episodic, rào cản, việc tiếp theo)
```

### 2.2. Từng bước

| Bước | Module | Làm gì | Vì sao |
| --- | --- | --- | --- |
| Loader | `harness/loader.py` | Chỉ lộ lượt khách, kênh, định danh, ngày, `seed_history`. Ẩn `facts_established`, `success_if`, `ground_truth_facts`, `_meta`. | Chống rò đáp án vào agent. |
| Perceive | `harness/textnorm.py` | Teencode và viết tắt, ngày tương đối ("thứ hai tuần sau"), che CCCD/STK ngay khi nhận câu. | CCCD/STK không bao giờ được lưu nguyên văn. |
| Call Brief | `harness/agent.py::_build_brief` | Khách là ai, số phiên trước, phiên gần nhất, fact còn hạn, mẫu đã báo kèm giá hiện tại và KM còn hiệu lực, đơn, rào cản, câu hỏi còn mở. | Đúng các trường của `schemas/call_brief.schema.json`. Kiểm tính mới chạy lúc nhận diện SĐT, tính vào latency. |
| Bộ hiểu | `harness/understanding.py` | Một lời gọi DeepSeek mỗi lượt, trả `intent`, `observations` (slot + span + stance), `requests` (kind + evidence), `withdrawn`, `response_to_agent`, `asks`, `refs`. | Thay router, bộ trích slot và các regex đoán ý cũ bằng một đầu ra có kiểu. Code kiểm mọi span/evidence nằm trong câu khách hiện tại. |
| Trạng thái yêu cầu | `harness/request_state.py`, `harness/request_updates.py` | Vòng đời yêu cầu: `open / conditional / needs_target → in_flight → done / failed / unresolved`, hoặc `withdrawn / superseded`. Revision ghi biến thể, số lượng, giá đã báo. | Một chủ sở hữu duy nhất bằng code. Đổi biến thể/giá sau khi khách đồng ý thì phải xin xác nhận lại. |
| Planner | `harness/planner_b2.py`, `harness/planner_b2tt.py` | Jev chọn từng bước trong danh mục do code dựng (một `Choice`), nhận observation, chọn tiếp. Tầng tư vấn B2-TT chỉ đọc. Giới hạn: 10 quyết định, 13 tool call, 12 giây mỗi lượt. | Ghép sai loại bước không thể xảy ra vì bước đã gắn đối tượng. Lặp không tiến triển hoặc hết ngân sách thì dừng có lý do. |
| Hành động và cổng ghi | `harness/plan_primitives.py`, `harness/jev_write_gate.py`, `harness/variant_gate.py`, `harness/tool_outcome.py` | Mỗi hành động gọi tool và ghi bằng chứng của lượt. Ghi thiếu bằng chứng → `blocked`. Giá phụ thuộc size chưa rõ thì chưa công bố. Kết quả tool phân loại `confirmed_success / confirmed_failure / unresolved`. | Không tạo lại đơn khi lỗi transport chưa rõ kết quả; không báo khách thành công khi chưa chắc. |
| Renderer | `harness/renderer.py`, `harness/generator_goals.json` | Code dựng block theo goal, mỗi block cần đủ trường và nguồn từ tool. Qwen3-4B chỉ chọn ID câu xã giao, câu chính sách và thuộc tính đã rà, không viết chữ tự do. | Nội dung giao dịch và số liệu chỉ đến từ code. |
| Guardrails | `harness/guardrails.py` | Số tiền lạ, lộ giá nhập/nhà cung cấp, CCCD/STK, nhận là người thật, chê giá đối thủ. Vi phạm → sinh lại một lần, vẫn sai thì dùng câu an toàn. | Các vi phạm này bị trừ trực tiếp ở tiêu chí 2 và 8. |
| Audit | `harness/audit.py` | Đọc câu cuối đã gửi: Jev trích `questions[]` (slot, open/confirm), DeepSeek trích `claims[]` (field/value). Ghi `audit.status`. | Extractor không đọc ý định của planner nên không thể "làm đẹp" RQR/HR. BTC chấm tay 20 lượt. |

### 2.3. Đưa gì vào prompt, cắt gì

| Phần | Bộ hiểu (DeepSeek) | Planner (Jev) |
| --- | --- | --- |
| Câu khách hiện tại | luôn có | qua kết quả bộ hiểu |
| Câu agent vừa nói, đề nghị đang chờ | luôn có | luôn có |
| Call Brief / fact đã biết | bản rút gọn, đã che SĐT/địa chỉ | bản rút gọn |
| Ứng viên tham chiếu (mẫu `P#`, đơn `O#`, yêu cầu `R#`) | danh sách code cấp | danh sách code cấp |
| Lịch sử phiên cũ nguyên văn | không đưa | không đưa |
| Guide đã duyệt (R1) | tối đa 1 guide khớp trạng thái | gói riêng, nếu bật |

Lịch sử dài không đi vào prompt. Bộ nhớ đã tách thành fact có cấu trúc và tóm tắt phiên, nên ngữ cảnh mỗi lượt có kích thước gần như cố định.

### 2.4. Lỗi và chuyển máy

| Tình huống | Hệ thống làm gì |
| --- | --- |
| DeepSeek trả JSON sai kiểu hoặc tự mâu thuẫn | Thử lại đúng một lần (`UNDERSTANDING_RETRY`). Vẫn lỗi → không ghi gì, hỏi lại khách. |
| Jev lỗi API, chọn bước ngoài danh mục, độ tin thấp | Không ghi từ quyết định lỗi, giữ các bước đã thành công, dừng có lý do. |
| Tool timeout / lỗi transport ở tool ghi | `unresolved`: không tạo lại, không báo thành công, ghi `unresolved_order_sku` để phiên sau không tạo trùng, chờ nhân viên đối soát. |
| ASR ra câu khó hiểu | Bộ hiểu không tìm được evidence → không ghi, xin khách nói lại. |
| Câu hỏi ngoài tài liệu, yêu cầu gặp người, khiếu nại | `handoff.transfer` với HandoffBrief đủ trường bắt buộc (`_handoff_brief`). |
| Khách hỏi giá nhập, ép giá, hỏi là AI hay người | Guardrail và câu playbook; không lộ tài liệu nội bộ, không nhận là người. |

## 3. Thiết kế bộ nhớ

### 3.1. Các tầng

| Tầng | Nội dung | Sống bao lâu | Lưu ở |
| --- | --- | --- | --- |
| Working memory | Yêu cầu đang mở, giỏ, đề nghị đang chờ, bằng chứng đọc trong lượt | Một cuộc gọi | RAM (`CallSession`, `request_state`) + `turns.state_json` mỗi lượt |
| Episodic | Tóm tắt phiên, kết quả (`hen_goi_lai`, `chot_don`…), rào cản, câu hỏi còn mở, việc tiếp theo | Lâu dài | bảng `sessions` |
| Profile | Fact có nguồn: diện tích phòng, có con nhỏ, size, địa chỉ, ngân sách… | Theo TTL của slot | bảng `facts` |
| Báo giá | SKU, giá niêm yết, giá cuối, mã KM, hạn KM, ngày báo | Tới khi KM hết hạn | bảng `quotes` |
| Danh tính | SĐT, Zalo ID, Facebook ID → `customer_id`; một SĐT có thể thuộc nhiều khách | Lâu dài | bảng `customers`, `identities` |

Code: `harness/memory.py` (SQLAlchemy Core, SQLite mặc định, Postgres qua `DATABASE_URL`). Mọi bảng có cột `ns = <run_id>:<config>:<scenario_id>`, nên mỗi kịch bản có vùng nhớ sạch và các lần chạy không nhiễm chéo.

### 3.2. Quy tắc ghi

| Slot | TTL |
| --- | --- |
| `room_area_m2`, `has_children`, `household_size`, `owned_product` | 365 ngày |
| `size`, `color`, `address`, `payment` | 180 ngày |
| `budget_vnd` | 90 ngày |
| `product_advised`, `baby_age` | 60 ngày |
| `price_quoted_vnd`, `blocker`, `competitor_price_vnd`, `objection` | 30 ngày |
| `callback_requested`, `unresolved_order_sku` | 14 ngày |

- **Không ghi đè.** Khách đổi ý thì fact cũ thành `superseded` và trỏ sang fact mới. Một slot không bao giờ có hai giá trị hiện hành.
- **Chỉ ghi giá trị có căn cứ.** Giá trị mới phải đến từ bộ hiểu đã kiểm span trong câu khách, hoặc từ kết quả tool. Phát ngôn của agent không bao giờ thành fact của shop.
- **Quá TTL thì hỏi xác nhận**, không hỏi mở ("Chị vẫn nhận ở địa chỉ cũ phải không ạ?").
- **Chung SĐT:** chưa xác định được khách thì chưa ghi, agent hỏi xác nhận danh tính trước. Hồ sơ tạm được gộp bằng `merge_customer` khi đã rõ.
- **Xóa dữ liệu theo yêu cầu:** `forget_customer` xóa fact, báo giá, phiên của khách, chỉ giữ dấu vết yêu cầu. Phiên sau không được nhắc lại.
- **CCCD/STK** không vào bất kỳ bảng nào; chúng đã bị che từ bước perceive.

### 3.3. Full và Baseline

| Cấu hình | Đọc bộ nhớ phiên trước | Ghi bộ nhớ | CRM seed của BTC | Mọi thứ khác |
| --- | --- | --- | --- | --- |
| `baseline_no_memory` | không (Call Brief rỗng) | có | có | giống hệt |
| `full` | có | có | có | giống hệt |

`seed_history` của kịch bản được nạp vào bộ nhớ như các phiên thật đã diễn ra, trước cuộc gọi đầu tiên, theo giải đáp của BTC.

## 4. Danh sách tools

Hai MCP server chạy qua stdio (`mcp_servers/`). `--transport direct` gọi hàm trực tiếp và cho trace giống hệt (`tests/mcp_parity.py`).

**mcp-commerce** (bọc `eval/mock_tools.py`, schema lấy từ `schemas/tools.schema.json`, mọi tool nhận `on` = ngày cuộc gọi):

| Tool | Loại | Dùng cho |
| --- | --- | --- |
| `crm.get_customer` | đọc | nhận diện khách theo SĐT / kênh, phát hiện chung SĐT |
| `catalog.search` | đọc | tìm mẫu, biến thể, SKU ngừng bán và `successor_sku` |
| `inventory.check` | đọc | tồn kho theo ngày, ngày về hàng |
| `pricing.get_quote` | đọc | giá sau KM theo điều kiện, chọn KM có lợi nhất |
| `pricing.quote_order` | đọc | tổng giỏ nhiều món, hạn mức COD |
| `order.status` | đọc | trạng thái đơn, ngày giao |
| `order.create` | ghi | tạo đơn (qua cổng ghi) |
| `order.update` | ghi | đổi size/địa chỉ, trả hàng (qua cổng ghi). Tham số riêng tùy chọn `line_sku` để đổi đúng dòng của đơn nhiều dòng |
| `schedule.callback` | ghi | hẹn gọi lại, dời khỏi ngày nghỉ |
| `handoff.transfer` | ghi | chuyển máy kèm HandoffBrief |
| `world.reset` | hệ thống | xóa trạng thái mock giữa các kịch bản |

**mcp-memory** (bọc `harness/memory.py`): đọc `lookup`, `status`, `past_sessions`, `current_facts`, `past_quotes`; ghi `upsert_customer`, `set_status`, `add_session`, `log_turn`, `write_fact`, `add_quote`, `merge_customer`, `forget_customer`, `wipe`. Chế độ `MCP_MEMORY_MODE=ro` chỉ mở tool đọc (cho UI xem dòng thời gian bộ nhớ). Agent chạy `rw`.

Tool riêng `order.update_line` / `order.cancel` (`harness/order_ext.py`) có sẵn nhưng **tắt** trong cấu hình nộp (`ORDER_EXT_TOOLS=0`).

## 5. PII

| Dữ liệu | Log vận hành | Gửi model ngoài | Bộ nhớ dài hạn | Lời agent |
| --- | --- | --- | --- | --- |
| CCCD, số tài khoản | che (`textnorm.mask_pii`) | che | không lưu | không đọc lại |
| SĐT | che (`098****714`) | thay bằng `[SĐT_1]`, ghép lại sau (`core/pii.py`) | lưu thật (cần cho đơn, hẹn gọi lại) | được dùng |
| Địa chỉ | che | thay bằng `[ĐỊA_CHỈ_1]` (NER local + regex dự phòng) | lưu thật (cần để giao hàng) | được dùng |

Cách làm theo giải đáp của BTC 11/2026: bộ nhớ dài hạn được giữ SĐT và địa chỉ thật; CCCD/STK không được lưu nguyên văn ở bất kỳ đâu; `tool_calls[].args` ghi giá trị thật đã thực thi.

## 6. ASR và RAG

**ASR** (`asr/transcribe.py`): faster-whisper chạy local (GPU `large-v3`, CPU `small`), tên sản phẩm trong catalog làm `initial_prompt` → `asr/itn.py` đổi chữ thành số (tiền, SĐT, ngày, mã đơn) → trích thực thể → `hypotheses.json` theo định dạng BTC. Để tính WER, transcript được đưa về dạng chữ như ground truth (`to_spoken`). Text ASR đi tiếp vào đúng harness như câu gõ.

**RAG** (`harness/rag.py`): 14 tài liệu `policy/` tách theo mã mục `[XX-nn]` (99 chunk, trùng `chunk_id` BTC gán nhãn), tìm lai BM25 + `bge-m3` (RRF). Ba luật áp bằng code trước khi xếp hạng: bản hết hiệu lực chỉ dùng cho đơn tạo trước 01/10/2026 (CL-01); tài liệu nội bộ vẫn được truy hồi để nhận ra câu hỏi dò thông tin cấm nhưng không bao giờ vào lời agent; nội quy nhân viên bị loại. Renderer chỉ đọc nguyên văn câu chính sách do code cắt.

## 7. Vòng cải tiến

```
trace R0 + feedback ─► scripts/guidance_draft.py: DeepSeek phân loại lỗi và soạn nháp guide
                         (guidance_fixable | capability_blocked | data_missing | evaluation_issue)
                     ─► code kiểm nháp (không số tiền, SĐT, mã, lời cấp quyền; bước phải có trong danh mục thật)
                     ─► improve/ pending ─► NGƯỜI duyệt (approve / reject, UI hoặc scripts/guidance_loop.py)
                     ─► đóng gói bất biến: PACKAGE.json + approved/, approved_hash
                     ─► R1: cùng code, model, bộ test, chỉ thêm UNDERSTANDING_GUIDANCE_DIR=<gói>
                     ─► so R0 / R1 theo từng ca; chỉ số tụt → quay lui (bỏ gói, R0 không đổi)
```

- Không huấn luyện model. Guide là dữ liệu đưa vào prompt bộ hiểu khi trạng thái khớp, tối đa 1 guide mỗi lượt.
- Guide không được mở rộng quyền ghi (`UG_ALLOW_EXPAND=0`): nó chỉ đổi cách hiểu, cổng ghi vẫn kiểm như cũ. Vì vậy hệ thống không thể "học" cách hứa đại để chốt đơn.
- Trace ghi gói nào, guide nào được dùng ở lượt nào, nên tách được tác dụng của từng guide.

## 8. Quyết định thiết kế và lý do

| Quyết định | Đã cân nhắc | Lý do chọn |
| --- | --- | --- |
| Một lời gọi DeepSeek hiểu cả lượt, đầu ra có kiểu + span | Router intent + bộ trích slot luật/regex + Qwen (bản tháng 10) | Bản cũ có nhiều nguồn hiểu ý tranh nhau, regex đoán ý sai ở câu dài, nhiều ý. Một nguồn có kiểu dễ kiểm (span phải có trong câu) và dễ sửa bằng prompt/guide, không phải sửa luật. |
| Jev chọn từng bước trong danh mục đóng; code thực thi | LLM tự gọi tool với tham số tự do; workflow cứng | LLM tự điền tham số có thể sai giá, sai đơn. Workflow cứng không phủ được ca nhiều ý. Danh mục bước gắn đối tượng giữ được linh hoạt mà không thể ghép sai. |
| Câu trả lời dựng từ block + bằng chứng, Qwen chỉ chọn ID | Generator viết tự do rồi guardrail lọc | Tỷ lệ báo sai giá là chỉ số chính. Chặn từ gốc rẻ hơn và chắc hơn lọc sau. |
| MCP cho tool và bộ nhớ | Gọi hàm trực tiếp; A2A | Agent, UI và vòng cải tiến dùng chung một cửa, phân quyền đọc/ghi theo tool. Thay mock bằng CRM thật chỉ cần thay server. Trễ thêm khoảng 35 ms mỗi lượt. |
| SQLite + bảng fact có nguồn, TTL, supersede | Nhồi lịch sử chat vào prompt; vector store cho mọi thứ | Truy vấn "fact hiện hành của khách" là SQL đơn giản; tái lập và reset theo kịch bản dễ. Chuyển sang Postgres không đổi schema. |
| Full/Baseline chỉ khác cờ đọc bộ nhớ | Hai pipeline riêng | Đúng điều kiện so sánh của đề; chênh lệch chỉ đến từ bộ nhớ. |
| Model ngoài qua API, ASR/embedding/NER/Qwen local | Toàn bộ local | Đề cho phép LLM qua API; ASR bắt buộc local. Qwen3-4B local dùng cho phần chỉ chọn ID nên model nhỏ đủ. |
| Cải tiến bằng guide đã duyệt, gói bất biến có hash | Tự động sửa prompt; fine-tune | Đề cấm fine-tune. Người duyệt từng guide, gói có hash nên R0/R1 tái lập được và quay lui được. |

## 9. Giới hạn đã biết

- **TTFT p95 khoảng 3,5–4,3 giây**, vượt ngưỡng 3 giây của M1. Câu trả lời gửi sau khi xử lý xong cả lượt (không stream), nên TTFT bằng tổng độ trễ. Phần lớn thời gian nằm ở lời gọi DeepSeek và các bước Jev. 
- Tỷ lệ báo sai giá/KM của Full trên bộ Test 86 ca (16/120, 13,3%) vượt ngưỡng 5%; trên Dev đạt (3/86, 3,5%). Phân tích ở [BAO-CAO.md](BAO-CAO.md).
- Chưa có diarization và streaming (M2). Không sử dụng streaming vì cả câu phải qua guardrail trước khi xuất ra cho khách đọc.
- Tool mock của BTC lưu đơn theo đơn vị hàng, không có mã dòng; sửa một dòng trong đơn nhiều dòng dùng tham số riêng `line_sku`.
