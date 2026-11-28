# Harness Agent Call Center | SUDO CODE 2026

Agent telesale tiếng Việt có bộ nhớ xuyên phiên và đa kênh. Khi khách quay lại, agent nhận diện khách, nạp Call Brief và tiếp tục hội thoại. Hai MCP server cung cấp công cụ thương mại giả lập và bộ nhớ SQLite. Hệ thống có web demo, nhận dạng file ghi âm bằng ASR local và bộ đánh giá so sánh với baseline không đọc bộ nhớ phiên trước.

## Cấu hình chính

Bản nộp dùng prompt DeepSeek đầy đủ trong [harness/understanding.py](harness/understanding.py), với `ARCH=target`, `PLANNER_VARIANT=b2_jev` và `B2_TWO_TIER=1` khi đánh giá. Dùng mã nguồn tại commit được gửi trong hồ sơ nộp.

| Thành phần | Model và cách chạy |
| --- | --- |
| Hiểu lời khách | DeepSeek API, `deepseek-v4-flash`, tắt suy luận |
| Điều phối | TypeSafe API, `jev-latest` |
| Soạn trả lời và trích xuất bổ trợ | `Qwen/Qwen3-4B` qua vLLM, extractor `hybrid` |
| Truy hồi chính sách | BM25 cho cấu hình máy cá nhân. Profile Kaggle mặc định thử embedding `BAAI/bge-m3` trên GPU và dùng BM25 khi không nạp được model. |
| Che địa chỉ | `Keithsel/Aster-Vietnamese-NER-MiniLM` chạy trên CPU, có cơ chế che dự phòng nếu model không nạp được |
| ASR | faster-whisper chạy local. CPU dùng `small` với INT8, GPU dùng `large-v3` với FP16 khi chọn model tự động. |
| TTS cho dữ liệu | edge-tts với giọng `vi-VN-HoaiMyNeural` và `vi-VN-NamMinhNeural`. Agent demo trả lời bằng văn bản. |

## Cài đặt và chạy trên máy cá nhân

Cần Python 3, kết nối Internet, khóa DeepSeek và TypeSafe do BTC cấp, cùng endpoint vLLM phục vụ Qwen. Máy chạy harness có thể dùng CPU nếu Qwen chạy trên máy khác. Chạy từ thư mục gốc repo.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt torch transformers
Copy-Item .env.example .env
$env:PYTHONIOENCODING = 'utf-8'
$env:RUN_PROFILE = 'local'
$env:QWEN_MODEL = 'Qwen/Qwen3-4B'
```

Điền `DEEPSEEK_API_KEY` và `TYPESAFE_API_KEY` vào `.env` hoặc môi trường. Endpoint vLLM mặc định là `http://127.0.0.1:8000/v1`. Nếu dùng endpoint khác, đặt `QWEN_BASE_URL` trong môi trường trước khi chạy để ghi đè profile. Đặt `QWEN_API_KEY` nếu endpoint yêu cầu khóa. Xem [.env.example](.env.example) để cấu hình model, endpoint và cơ sở dữ liệu.

### Xuất trace và chấm

Lệnh thứ nhất chạy hệ thống Full. Baseline dùng cùng model, tham số và bộ ca, với quyền đọc bộ nhớ phiên trước được tắt. Để đo R0, để trống `IMPROVE_DIR`, `PLANNER_GUIDANCE_DIR` và `UNDERSTANDING_GUIDANCE_DIR`.

```bash
python run_eval.py --scenarios test_set/public_sample --config full --router jev --generator qwen --extractor hybrid --transport mcp --out runs/submission/full.jsonl
python run_eval.py --scenarios test_set/public_sample --config baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp --out runs/submission/baseline.jsonl
python eval/reference_eval.py --scenarios test_set/public_sample --trace runs/submission/full.jsonl --baseline runs/submission/baseline.jsonl --out runs/submission/report.json
```

Thay `test_set/public_sample` trong cả ba lệnh bằng thư mục kịch bản cần chấm. Hai trace và báo cáo nằm trong `runs/submission/`. Bộ chấm đọc `questions[]` và `claims[]` trong trace để tính chỉ số. Để chạy R1, dùng cùng mã, model và dữ liệu của R0, nạp gói cải tiến đã duyệt qua biến môi trường tương ứng và ghi kết quả vào thư mục khác.

### Chạy web demo

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run ui/dashboard.py
```

Dashboard dùng profile UI `b2_v52n` mặc định. Mở **Demo C.6**. Cuộc đầu tư vấn, báo giá và khuyến mãi rồi ghi nhận việc khách muốn hỏi người nhà. Cuộc sau hiển thị Call Brief và dòng thời gian bộ nhớ để tiếp tục tư vấn và chốt đơn.

## Chạy trên Kaggle

Dùng notebook có Internet và GPU **T4 x2** theo profile [kaggle.env](profiles/kaggle.env). Profile dùng GPU 0 cho Qwen qua vLLM và GPU 1 cho embedding. Gắn `DEEPSEEK_API_KEY` và `TYPESAFE_API_KEY` trong Kaggle Secrets. Trong cell Python đầu tiên, nạp khóa vào môi trường.

```python
import os
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for key in ("DEEPSEEK_API_KEY", "TYPESAFE_API_KEY"):
    os.environ[key] = secrets.get_secret(key)
```

Chạy các lệnh sau từ thư mục gốc của repo trong notebook.

```bash
export RUN_PROFILE=kaggle
SETUP_LAYA=0 bash scripts/setup_env.sh
python scripts/run_suite.py --sets test_set/public_sample --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp --tag btc --out /kaggle/working/out/btc
```

Suite khởi động vLLM, xuất hai trace và chạy bộ chấm BTC. Với bộ mẫu, lấy `full.jsonl`, `baseline_no_memory.jsonl` và `report.json` trong `/kaggle/working/out/btc/public_sample/`. Để mở web demo từ Kaggle, gắn thêm Secret `UI_PASSWORD` rồi chạy `python -u kaggle/ui_dashboard.py`.

## Dữ liệu nộp riêng

Repo chứa mã và template sinh dữ liệu, catalog, chính sách, schema, tool mock và bộ mẫu public của BTC. **H24 Dev (80 kịch bản), H13 Test (86 kịch bản), transcript, audio, nhãn và kết quả ASR được nộp riêng qua link Drive gửi cùng hồ sơ.** Sau khi giải nén, dùng thư mục chứa JSON của từng bộ làm `--scenarios`. Hai bộ đã được dùng để phân tích lỗi hoặc phát triển guidance. Kết quả trên chúng là đánh giá nội bộ.

Dữ liệu thoại được sinh từ template trên catalog và chính sách BTC, sau đó được viết lại theo lời nói tiếng Việt. Audio của nhóm dùng TTS từ transcript giả lập. Xem [mô tả dữ liệu](docs/DATASET.md) để biết cách sinh, phân bố, cách xử lý thông tin cá nhân và các hạn chế về giọng và nhiễu. Có thể khởi tạo bộ kịch bản mới bằng mã trong [datagen](datagen/README.md).

```bash
python datagen/resolver.py --out datagen/out
python datagen/validate.py datagen/out/dev datagen/out/test
```

Để nhận dạng audio trên CPU, đặt audio và ground truth của gói nộp ở các đường dẫn tương ứng rồi chạy:

```bash
python -m pip install faster-whisper
python asr/transcribe.py --audio-dir dataset/audio --ground-truth dataset/asr/ground_truth.json --device cpu --model small --out dataset/asr/hypotheses.json --report dataset/asr/report.json
```

Kết quả gồm WER, CER và độ chính xác thực thể. Khi đã có `ground_truth.json` và `hypotheses.json` cùng thư mục, có thể thêm `--asr dataset/asr` vào lệnh bộ chấm.

## Hồ sơ nộp

| Hạng mục | Tài liệu |
| --- | --- |
| Kiến trúc, Call Brief, bộ nhớ và công cụ | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Mô tả dữ liệu và cách khởi tạo | [docs/DATASET.md](docs/DATASET.md) · [datagen/README.md](datagen/README.md) |
| Đánh giá Full/Baseline, R0/R1 và phân tích lỗi | [Báo cáo đánh giá Dev và Test](docs/BAO-CAO-NHAP-DEV-TEST.md) |
| Website, video demo 5–8 phút và slide tối đa 15 trang | Link gửi cùng hồ sơ nộp. Video minh họa hai cuộc gọi ở mục C.6. |
