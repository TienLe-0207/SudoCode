# Harness Agent Call Center | SUDO CODE 2026

Agent telesale tiếng Việt có bộ nhớ xuyên phiên và đa kênh. Khi khách gọi lại, agent nhận diện khách qua SĐT hoặc định danh kênh, nạp Call Brief rồi tiếp tục hội thoại mà không hỏi lại thông tin đã có. Công cụ nghiệp vụ và bộ nhớ chạy qua hai MCP server. Repo có bộ đánh giá Full so với Baseline không đọc bộ nhớ, ASR local cho file ghi âm và web demo.

## 1. Bản nộp

| Hạng mục | Giá trị |
| --- | --- |
| Profile đánh giá | `RUN_PROFILE=kaggle` (GPU) hoặc `RUN_PROFILE=server` |
| Cờ hành vi | Đã đặt sẵn trong `.env.example` (`ARCH=target`, `PLANNER_VARIANT=b2_jev`, `B2_TWO_TIER=1`…). Không cần sửa. |

## 2. Model và phần cứng

Mọi khóa và endpoint đọc từ biến môi trường. Repo không chứa khóa nào. Danh sách biến đầy đủ ở [.env.example](.env.example).

| Thành phần | Provider / model | Biến môi trường | Chạy ở đâu |
| --- | --- | --- | --- |
| Hiểu lời khách | DeepSeek, `deepseek-v4-flash` (tắt suy luận) | `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL` | API |
| Điều phối | TypeSafe, `jev-latest` | `TYPESAFE_API_KEY`, `JEV_MODEL` | API |
| Soạn trả lời, trích xuất | `Qwen/Qwen3-4B` qua vLLM (API kiểu OpenAI) | `QWEN_BASE_URL`, `QWEN_MODEL` | Tự host |
| Embedding RAG | `BAAI/bge-m3`; không nạp được thì dùng BM25 | `EMBED_MODEL`, `RAG_MODE` | Tự host |
| Che địa chỉ (NER) | `Keithsel/Aster-Vietnamese-NER-MiniLM` | `PII_NER` | Tự host, CPU |
| ASR | faster-whisper: GPU `large-v3` FP16, CPU `small` INT8 | `ASR_MODEL` | Tự host |
| TTS | Agent không dùng TTS. edge-tts chỉ dùng để sinh audio cho dataset | — | — |

**Phần cứng tối thiểu cho model tự host**

| Cấu hình | Yêu cầu |
| --- | --- |
| Khuyến nghị (đã dùng để đo) | Kaggle GPU T4 x2: GPU 0 chạy Qwen3-4B (vLLM, `VLLM_MAX_MODEL_LEN=8192`), GPU 1 chạy embedding. RAM ≥ 16 GB. |
| ASR | GPU khoảng 5 GB VRAM cho `large-v3`, hoặc CPU 4 nhân cho `small` (RTF khoảng 1,0) |
| Máy không GPU | Chạy được nếu Qwen ở máy khác (đặt `QWEN_BASE_URL`). Dùng `RAG_MODE=bm25`. |

**Tải trọng số** (cần Internet, nguồn Hugging Face):

| Model | Tải lúc nào |
| --- | --- |
| `BAAI/bge-m3` | `scripts/setup_env.sh` tải trước (`run_rag_eval.py --download`). Bắt buộc tải trước: RAG chỉ nạp model đã có trên máy, thiếu thì lặng lẽ dùng BM25. |
| `Qwen/Qwen3-4B` | vLLM tự tải khi `run_suite.py` bật server lần đầu |
| `Keithsel/Aster-Vietnamese-NER-MiniLM` | `scripts/setup_env.sh` tải trước và in `NER {... 'loaded': True ...}`. Nếu `loaded` là `False`, hệ thống vẫn chạy nhưng che địa chỉ chỉ bằng regex, khác cấu hình đã đo. |
| faster-whisper `small` / `large-v3` | tự tải ở lần chạy `asr/transcribe.py` đầu tiên |

## 3. Cài đặt

Qwen3-4B chạy qua vLLM, mà vLLM chỉ chạy trên Linux. Chọn đường cài theo máy:

| Máy | Cách chạy |
| --- | --- |
| **Kaggle** (khuyến nghị, mọi hệ điều hành qua trình duyệt) | [Hướng dẫn từng cell cho BTC](docs/HUONG-DAN-KAGGLE-BTC.md) |
| Server Linux có GPU, hoặc Windows 11 + WSL2 + GPU NVIDIA | mục 3a (trong WSL là Linux) |
| Windows / macOS không GPU | mục 3b, Qwen chạy ở máy khác |

### 3a. Kaggle hoặc server Linux có GPU (cấu hình đã dùng để đo, khuyến nghị cho BTC)

Kaggle: notebook bật Internet, GPU **T4 x2** (bắt buộc hai GPU: GPU 0 cho Qwen, GPU 1 cho embedding; một GPU thì RAG tự chuyển sang BM25). Không chọn P100 vì vLLM không chạy được. Chép hoặc clone repo vào `/kaggle/working`, vì `/kaggle/input` chỉ đọc. Chạy Full + Baseline mất khoảng 1 phút mỗi kịch bản; cài đặt 10–15 phút. Gắn `DEEPSEEK_API_KEY` và `TYPESAFE_API_KEY` trong Kaggle Secrets rồi nạp vào môi trường ở cell đầu:

```python
import os
from kaggle_secrets import UserSecretsClient
for key in ("DEEPSEEK_API_KEY", "TYPESAFE_API_KEY"):
    os.environ[key] = UserSecretsClient().get_secret(key)
```

Từ thư mục gốc repo:

```bash
cp .env.example .env                     # server: điền khóa vào .env; Kaggle: khóa đã nạp từ Secrets
export RUN_PROFILE=kaggle                # server thuê: RUN_PROFILE=server
SETUP_LAYA=0 bash scripts/setup_env.sh   # cài requirements, venv vLLM, tải bge-m3 và NER (Laya không dùng trong cấu hình nộp)
```

`run_suite.py` ở mục 4 tự bật vLLM phục vụ Qwen3-4B trên GPU 0 và tắt khi xong.

### 3b. Máy cá nhân (chỉ để thử, không dùng cho số báo cáo)

Máy không GPU vẫn chạy được harness, nhưng Qwen3-4B phải chạy ở máy khác có GPU (ví dụ notebook Kaggle ở 3a giữ vLLM bằng `--keep-server`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
Copy-Item .env.example .env              # điền DEEPSEEK_API_KEY, TYPESAFE_API_KEY
$env:PYTHONIOENCODING = 'utf-8'
$env:RUN_PROFILE = 'local'
$env:QWEN_BASE_URL = 'http://<máy-có-vLLM>:8000/v1'   # hoặc giữ 127.0.0.1 và mở SSH tunnel: ssh -L 8000:127.0.0.1:8000 <server>
$env:PII_NER = '1'; python -c "from core.pii import ner_preload, ner_status; ner_preload(); print(ner_status())"
```

`profiles/local.env` được nạp trước `.env` và không bị ghi đè, nên `QWEN_BASE_URL` phải đặt bằng biến môi trường như trên. Profile này cũng đặt `RAG_MODE=bm25` (không cần model embedding); muốn giống cấu hình đo thì cài `sentence-transformers`, chạy `python run_rag_eval.py --download` và đặt `$env:RAG_MODE = 'auto'`. Khi chạy mục 4 trên máy này, thêm `--serve never` vào lệnh `run_suite.py` để suite không tự bật vLLM.

**Nạp catalog và khởi tạo dữ liệu nền:** không có bước riêng. Catalog, tồn kho, khuyến mãi, CRM seed (`catalog/`) và chính sách (`policy/`) của BTC được đọc trực tiếp khi chạy. Database bộ nhớ (SQLite `data/memory.db`, hoặc Postgres qua `DATABASE_URL`) tự tạo bảng ở lần chạy đầu. Chỉ mục RAG dựng trong bộ nhớ lúc khởi động.

## 4. Chạy trên bộ test của BTC

### 4.1. Đặt dữ liệu

BTC đặt bộ test ẩn và audio private vào một thư mục theo cấu trúc sau. Tên thư mục tùy ý; ví dụ dưới dùng `btc_input/`.

```text
btc_input/
├── scenarios/                 # bộ kịch bản ẩn: mỗi kịch bản một file .json, cùng định dạng test_set/public_sample/
└── asr/                       # không bắt buộc, chỉ khi chấm ASR
    ├── ground_truth.json      # cùng định dạng asr/ground_truth.json
    └── audio/<id>.wav         # tên file = id hội thoại trong ground_truth.json (.wav/.mp3/.m4a/.flac)
```

### 4.2. Lệnh chạy

Hệ thống Full, Baseline và chấm điểm chạy bằng một lệnh. Suite tự bật vLLM, chạy hai cấu hình, gọi `eval/reference_eval.py` của BTC rồi tắt vLLM.

```bash
python scripts/run_suite.py --sets btc_input/scenarios --configs full baseline_no_memory \
       --router jev --generator qwen --extractor hybrid --transport mcp --tag btc --out runs/btc
```

Hai cấu hình dùng chung code, model và tham số. Baseline chỉ tắt quyền đọc bộ nhớ của phiên trước.

Nếu muốn chạy từng bước, dùng đúng dạng lệnh BTC yêu cầu:

```bash
python run_eval.py --scenarios btc_input/scenarios --config full               --out runs/btc/full.jsonl
python run_eval.py --scenarios btc_input/scenarios --config baseline_no_memory --out runs/btc/baseline_no_memory.jsonl
python eval/reference_eval.py --scenarios btc_input/scenarios \
       --trace runs/btc/full.jsonl --baseline runs/btc/baseline_no_memory.jsonl --out runs/btc/report.json
```

### 4.3. ASR trên audio

```bash
python asr/transcribe.py --model small --audio-dir btc_input/asr/audio --ground-truth btc_input/asr/ground_truth.json \
       --out runs/btc/asr/hypotheses.json --report runs/btc/asr/asr_report.json
cp btc_input/asr/ground_truth.json runs/btc/asr/
python eval/reference_eval.py --scenarios btc_input/scenarios --trace runs/btc/full.jsonl \
       --baseline runs/btc/baseline_no_memory.jsonl --asr runs/btc/asr --out runs/btc/report.json
```

`--model small` là model đã dùng cho số ASR trong báo cáo (`--model auto` trên GPU sẽ chọn `large-v3`). `hypotheses.json` theo định dạng BTC. Pipeline: faster-whisper (tên sản phẩm trong catalog làm `initial_prompt`), rồi chuẩn hóa số tiền, SĐT, ngày (`asr/itn.py`), rồi trích thực thể. `asr_report.json` có thêm độ chính xác riêng cho số tiền và SĐT.

### 4.4. RAG (Recall@k)

```bash
python run_rag_eval.py --out runs/btc/rag_results.json
python eval/reference_eval.py --scenarios btc_input/scenarios --trace runs/btc/full.jsonl \
       --baseline runs/btc/baseline_no_memory.jsonl --rag runs/btc/rag_results.json --out runs/btc/report.json
```

### 4.5. Kết quả

```text
runs/btc/<tên-bộ>/full.jsonl                  # trace theo schemas/trace_log.schema.json
runs/btc/<tên-bộ>/baseline_no_memory.jsonl
runs/btc/<tên-bộ>/report.json                 # bảng A.6 của reference_eval
runs/btc/summary.md, summary.json             # bảng A.6 rút gọn của mọi bộ, do run_suite.py tự ghi
runs/btc/suite.json                           # lệnh, cấu hình, thời gian chạy
runs/btc/asr/hypotheses.json                  # nếu chạy 4.3
```

`questions[]` và `claims[]` trong trace do bộ trích của hệ thống sinh, cách trích mô tả ở [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) mục 2.2 và [docs/BAO-CAO.md](docs/BAO-CAO.md) mục 1.

Thử nhanh không cần khóa API, chỉ để kiểm luồng chứ không dùng làm số báo cáo: thêm `--router rules --generator offline --extractor rules` vào lệnh ở 4.2.

## 5. Tái lập số trong báo cáo

### 5.1. Dataset của nhóm

Kịch bản, transcript, audio và nhãn ASR không nằm trong git. Có hai cách lấy:

1. **Tải gói đã sinh** (khuyến nghị, ra đúng bộ đã dùng trong báo cáo) từ thư mục Drive <https://drive.google.com/drive/folders/1OqP_eoAHhgoh3Gt3i_pYwyz8pMPhgmx6>, rồi giải nén ở thư mục gốc repo:
   ```bash
   pip install gdown
   gdown --folder https://drive.google.com/drive/folders/1OqP_eoAHhgoh3Gt3i_pYwyz8pMPhgmx6 -O _download
   tar -xzf "$(find _download -name dataset.tar.gz | head -1)"     # → dataset/
   tar -xzf "$(find _download -name runs.tar.gz | head -1)"        # tùy chọn: trace và ROLLUP của báo cáo → runs/
   ```
   Hoặc mở link bằng trình duyệt, tải `dataset.tar.gz` về gốc repo rồi `tar -xzf dataset.tar.gz`. Gói giải nén ra `dataset/scenarios/dev`, `dataset/scenarios/test`, `dataset/audio`, `dataset/asr`.
2. **Sinh lại từ đầu:** chạy `datagen/resolver.py`, `datagen/naturalize.py`, `datagen/validate.py`, `datagen/export_transcripts.py`, `datagen/make_audio.py`. Lời viết lại của LLM đã lưu sẵn, nên kịch bản sinh lại khớp bản đã nộp. Chi tiết ở [datagen/README.md](datagen/README.md).

Cách sinh, phân bố, hạn chế và cách xử lý thông tin cá nhân: [docs/DATASET.md](docs/DATASET.md), gồm cả phần audio.

### 5.2. Bảng Full / Baseline (A.6)

Chạy lệnh ở mục 4.2, thay `btc_input/scenarios` bằng thư mục bộ của nhóm:

| Bộ trong báo cáo | `--sets` |
| --- | --- |
| Dev (H24, 80 ca) | `dataset/scenarios/dev` |
| Test (H13 r7, 86 ca) | `dataset/scenarios/test` |

```bash
python scripts/run_suite.py --sets dataset/scenarios/dev dataset/scenarios/test \
       --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp --tag r0 --out runs/r0
# → runs/r0/dev/…, runs/r0/test/… (trace + report.json mỗi bộ), runs/r0/summary.md (hai bộ cạnh nhau)
```

Trỏ hai bộ thành hai `--sets` riêng. Không trỏ `dataset/scenarios`, vì loader đọc cả thư mục con và sẽ gộp hai bộ làm một.

Số trong báo cáo được đo với prompt bộ hiểu trong `harness/understanding.py` của commit nộp (sha256 bắt đầu bằng `4d96d4e7`), không cần áp overlay.

### 5.3. Vòng cải tiến (vòng 0 → vòng 1)

Vòng 0 và vòng 1 dùng cùng code, model và bộ test. Chỉ khác ở gói cải tiến đã được người duyệt.

**Gói đã duyệt nằm sẵn trong repo**, không cần tải: [`improve/packages/understanding_guidance-82c4bae8913871bf/`](improve/packages/README.md) (hai guide soạn từ lỗi Full R0 trên Test, người duyệt rà trước khi đóng gói). Gói là bất biến; harness kiểm `PACKAGE.json` và hash khi nạp, sai thì từ chối mở phiên. Mọi dòng trace R1 ghi `"package_hash": "82c4bae8913871bf"`.

```bash
# R0: không nạp gói (mặc định của .env.example), chạy ở mục 5.2

# R1: cùng code, model, bộ test; chỉ thêm gói đã duyệt. Đo trên Dev và Test, cả Full và Baseline
UNDERSTANDING_GUIDANCE_DIR="$PWD/improve/packages/understanding_guidance-82c4bae8913871bf" \
python scripts/run_suite.py --sets dataset/scenarios/dev dataset/scenarios/test \
       --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp --tag r1 --out runs/r1
```

So hai vòng: so `runs/r0/<bộ>/report.json` với `runs/r1/<bộ>/report.json` (`<bộ>` là `dev` hoặc `test`) theo từng `scenario_id`, hoặc đặt hai file `summary.md` cạnh nhau. Kết quả và phân tích: [docs/BAO-CAO.md](docs/BAO-CAO.md) mục 3. Quay lui: để trống `UNDERSTANDING_GUIDANCE_DIR`.

Soạn gói mới (feedback → nháp → người duyệt → đóng gói):

```bash
python scripts/guidance_draft.py --root runs/c5/store --trace runs/r0/test/full.jsonl --report runs/r0/test/report.json
python scripts/guidance_loop.py approve --root runs/c5/store --id P-... --by "<người duyệt>"
python scripts/guidance_loop.py package --kind understanding_guidance --root runs/c5/store --name <tên> --by "<người duyệt>" \
       --out improve/packages/<tên>
```

## 6. Web demo

Web demo có kịch bản hai cuộc gọi C.6, Call Brief và dòng thời gian bộ nhớ. Cách mở trên laptop hoặc Kaggle: [mục 9](#9-mở-giao-diện-ui-trên-laptop-hoặc-kaggle).

## 7. Cấu trúc repo

```text
run_eval.py     chạy kịch bản, xuất trace
harness/        vòng lặp agent, Call Brief, bộ nhớ, guardrail
core/           cấu hình, client LLM, che PII
mcp_servers/    MCP công cụ thương mại + MCP bộ nhớ
asr/            ASR local + chuẩn hóa số
improve/        thu feedback, duyệt, đóng gói cải tiến
scripts/        run_suite, cài đặt, tải dữ liệu
datagen/        sinh dataset của nhóm
ui/             web demo
eval/ catalog/ policy/ schemas/ rag/ simulator/ test_set/   file gốc của BTC, không sửa
docs/           kiến trúc, dataset, báo cáo
```

## 8. Hồ sơ nộp

| Hạng mục | Tài liệu |
| --- | --- |
| Kiến trúc: sơ đồ, vòng lặp harness, bộ nhớ, danh sách tool, quyết định thiết kế | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Dataset | [docs/DATASET.md](docs/DATASET.md) · [gói dữ liệu trên Drive](https://drive.google.com/drive/folders/1OqP_eoAHhgoh3Gt3i_pYwyz8pMPhgmx6) |
| Báo cáo đánh giá: bảng chỉ số, so baseline, R0/R1 và lý do R1 chưa tăng điểm, phân tích 10 ca sai, ASR | [docs/BAO-CAO.md](docs/BAO-CAO.md) |
| Chạy trên Kaggle từng bước | [docs/HUONG-DAN-KAGGLE-BTC.md](docs/HUONG-DAN-KAGGLE-BTC.md) |
| Gói cải tiến đã duyệt | [improve/packages/README.md](improve/packages/README.md) |

## 9. Mở giao diện (UI) trên laptop hoặc Kaggle

| Cách | Cần có | Qwen3-4B |
| --- | --- | --- |
| **9.1. Kaggle** (không cài gì trên máy) | GPU T4, 3 Secrets | chạy ngay trên Kaggle |
| **9.2. Laptop + Qwen trên Kaggle** | khóa DeepSeek, TypeSafe; một notebook Kaggle GPU T4 | gọi qua tunnel có khóa |
| **9.3. Laptop, không có Qwen** | khóa DeepSeek, TypeSafe | tắt, chỉ để xem; UI ghi rõ "khác cấu hình đo" |

Dùng bản clone sạch của repo và **không giải nén `runs.tar.gz`** (mục 5.1) vào bản này. UI đối chiếu code với bản freeze cũ trong `runs/freeze/` nếu có; code lệch thì nút **Bắt đầu cuộc gọi mới** bị khóa.

### 9.1. Kaggle

1. Tạo notebook, chọn **Accelerator: GPU T4 x2** và **Internet: On**.
2. **Add-ons → Secrets**: thêm và gắn vào notebook `DEEPSEEK_API_KEY`, `TYPESAFE_API_KEY`, `UI_PASSWORD` (mật khẩu tự đặt, ít nhất 8 ký tự). Thiếu một trong ba thì script dừng.
3. Chạy cell sau ở chế độ tương tác, không dùng **Save & Run All**:

   ```python
   !git clone https://github.com/buidong941-ship-it/SudoCode.git /kaggle/working/repo
   !cd /kaggle/working/repo && cp .env.example .env && python -u kaggle/ui_dashboard.py
   ```

   Script tự cài Streamlit và vLLM, bật Qwen3-4B rồi mở UI qua Cloudflare Tunnel. Lần đầu cần chờ cài vLLM và tải model.
4. Khi cell in `Link: https://….trycloudflare.com`, mở link và nhập `UI_PASSWORD`. Giữ cell chạy trong lúc dùng; dừng cell để tắt UI. Mỗi lần chạy lại có link mới.
5. Dữ liệu UI mất khi phiên Kaggle tắt. Muốn giữ thì bấm **Chuẩn bị dữ liệu UI để tải về** ở thanh bên, rồi **Tải ui_data.zip**.

### 9.2. Laptop, Qwen chạy trên Kaggle

**Bước 1. Bật Qwen trên Kaggle.** Tạo notebook GPU T4 x2, bật Internet, để **Private** và không chia sẻ output vì output có khóa truy cập. Không cần Secrets. Chạy:

```python
!git clone https://github.com/buidong941-ship-it/SudoCode.git /kaggle/working/repo
!cd /kaggle/working/repo && python -u kaggle/qwen_tunnel.py
```

Chờ cell in `QWEN_BASE_URL` và `QWEN_API_KEY`. Giữ cell chạy.

**Bước 2. Cài trên laptop** (chỉ làm lần đầu). Windows PowerShell:

```powershell
git clone https://github.com/buidong941-ship-it/SudoCode.git
cd SudoCode
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ui.txt
Copy-Item .env.example .env
```

Mở `.env`, điền `DEEPSEEK_API_KEY` và `TYPESAFE_API_KEY`. Trên macOS/Linux, dùng `python3 -m venv .venv`, `source .venv/bin/activate` và `cp .env.example .env` cho các lệnh tương ứng.

**Bước 3. Mở UI** trong cùng cửa sổ terminal. Thay hai giá trị bằng kết quả ở bước 1:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:RUN_PROFILE = 'local'
$env:QWEN_BASE_URL = 'https://….trycloudflare.com/v1'
$env:QWEN_API_KEY = '<khóa in trên Kaggle>'
Remove-Item Env:UI_QWEN -ErrorAction SilentlyContinue
python -m streamlit run ui/dashboard.py --server.address 127.0.0.1
```

macOS/Linux:

```bash
export RUN_PROFILE=local QWEN_BASE_URL='https://….trycloudflare.com/v1' QWEN_API_KEY='<khóa in trên Kaggle>'
unset UI_QWEN
python -m streamlit run ui/dashboard.py --server.address 127.0.0.1
```

Mở <http://127.0.0.1:8501>. Đặt `QWEN_BASE_URL` bằng biến môi trường như trên, vì giá trị trong `.env` bị `profiles/local.env` ghi đè. Nhấn `Ctrl+C` để tắt UI. Độ trễ qua tunnel không so được với số trong báo cáo.

### 9.3. Laptop, không có Qwen

Cài như bước 2 của mục 9.2, rồi chạy:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:RUN_PROFILE = 'local'
$env:UI_QWEN = 'off'
python -m streamlit run ui/dashboard.py --server.address 127.0.0.1
```

macOS/Linux: `RUN_PROFILE=local UI_QWEN=off python -m streamlit run ui/dashboard.py --server.address 127.0.0.1`

### 9.4. Dùng UI

1. Kiểm thanh bên có dòng **Sẵn sàng tiếp nhận cuộc gọi** và không báo thiếu khóa API.
2. **Demo C.6:** chọn chạy tới cuộc 2 rồi bấm **Chạy demo từ đầu**. Cuộc 1 tư vấn, báo giá và khuyến mãi, khách hẹn hỏi người nhà. Cuộc 2 (3 ngày sau) hiện Call Brief, không hỏi lại thông tin cũ và chốt đơn. Nút này xóa bộ nhớ của **Khách demo** đang chọn trước khi chạy.
3. **Cuộc gọi:** bấm **Bắt đầu cuộc gọi mới**, nhập lời khách, rồi bấm **Kết thúc cuộc gọi** để lưu phiên. Gọi lại cùng SĐT để xem Call Brief.
   Lời khách cũng nhận được từ audio: ở khung **Lời khách từ audio** dưới ô chat, tải file (`.wav/.mp3/.m4a/.flac/.ogg/.webm`) hoặc ghi âm trực tiếp, bấm **Nhận dạng giọng nói** (faster-whisper `small` trên CPU, đổi bằng `UI_ASR_MODEL`), sửa lời nếu cần rồi bấm **Gửi thành 1 lượt** hoặc **Gửi mỗi dòng 1 lượt**. Lần đầu cần Internet để tải model.
4. **Bộ nhớ:** xem dòng thời gian của khách. Đổi **Chế độ** ở thanh bên để so có bộ nhớ với baseline.

| Hiện tượng | Cách xử lý |
| --- | --- |
| Thanh bên báo `code lệch freeze`, nút gọi bị khóa | Chạy từ một bản clone sạch khác, không có `runs/` |
| Thiếu khóa API | Laptop: điền `.env` rồi khởi động lại UI. Kaggle: kiểm Secrets đã gắn vào notebook |
| Lỗi kết nối Qwen | Kiểm cell Kaggle còn chạy; link đổi thì đặt lại `QWEN_BASE_URL`, `QWEN_API_KEY` và khởi động lại UI. Hoặc dùng mục 9.3 |
| Kaggle không in link | Kiểm Internet và GPU T4; xem `/kaggle/working/streamlit.log`, `vllm_tunnel.log` và `cloudflared_ui.log` (cùng thư mục) |
| Cổng 8501 đang được dùng trên laptop | Thêm `--server.port 8502` và mở <http://127.0.0.1:8502> |
