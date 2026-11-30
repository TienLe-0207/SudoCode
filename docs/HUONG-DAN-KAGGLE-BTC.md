# Chạy hệ thống trên Kaggle (dành cho BTC)

Hướng dẫn chạy tay trên một notebook Kaggle, từ lúc tạo notebook tới lúc tải trace và `report.json`. Kết quả dùng đúng cấu hình đã đo trong báo cáo (`RUN_PROFILE=kaggle`). Không cần máy cá nhân có GPU, chạy được từ mọi hệ điều hành qua trình duyệt.

## 0. Cần chuẩn bị

| Thứ | Ghi chú |
| --- | --- |
| Tài khoản Kaggle đã xác minh số điện thoại | để bật GPU và Internet |
| `DEEPSEEK_API_KEY`, `TYPESAFE_API_KEY` | khóa của BTC |
| Repo | `https://github.com/buidong941-ship-it/SudoCode.git` |
| Bộ test ẩn (và audio private nếu chấm ASR) | tải lên Kaggle dưới dạng **Dataset riêng tư** (bước 1.3) |

Thời gian ước lượng: cài đặt 10–15 phút; chạy Full + Baseline khoảng **1 phút mỗi kịch bản** (41 kịch bản ≈ 45–60 phút; 166 kịch bản của nhóm ≈ 3–4 giờ). Kaggle giới hạn 12 giờ mỗi phiên.

## 1. Tạo notebook

1. **Create → New Notebook.**
2. Bảng bên phải, mục **Session options**:
   - **Accelerator: GPU T4 x2.** Bắt buộc hai GPU: GPU 0 chạy Qwen3-4B qua vLLM, GPU 1 chạy embedding `bge-m3`. Chỉ một GPU thì RAG tự chuyển sang BM25, khác cấu hình đã đo. **Không chọn P100**: vLLM không chạy trên P100.
   - **Internet: On** (gọi API, tải thư viện và trọng số).
3. **Add Input → Datasets → Your Datasets**: gắn dataset chứa bộ test ẩn. Dataset được mount chỉ đọc ở `/kaggle/input/<tên-dataset>/`. Cấu trúc gợi ý:
   ```text
   /kaggle/input/<tên-dataset>/
   ├── scenarios/*.json         # bộ kịch bản, định dạng test_set/public_sample/
   └── asr/                     # không bắt buộc
       ├── ground_truth.json
       └── audio/<id>.wav
   ```
4. **Add-ons → Secrets**: thêm `DEEPSEEK_API_KEY` và `TYPESAFE_API_KEY`, rồi tick gắn cả hai vào notebook này.

## 2. Các cell

Chạy lần lượt từng cell.

**Cell 1. Nạp khóa** (không in giá trị):

```python
import os
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
for k in ("DEEPSEEK_API_KEY", "TYPESAFE_API_KEY"):
    os.environ[k] = s.get_secret(k)
os.environ["RUN_PROFILE"] = "kaggle"
os.environ["PYTHONIOENCODING"] = "utf-8"
print("đã nạp khóa:", [k for k in ("DEEPSEEK_API_KEY", "TYPESAFE_API_KEY") if os.environ.get(k)])
```

**Cell 2. Lấy repo** vào `/kaggle/working`. Không chạy trong `/kaggle/input` vì thư mục đó chỉ đọc.

```python
!git clone https://github.com/buidong941-ship-it/SudoCode.git /kaggle/working/repo
%cd /kaggle/working/repo
!cp .env.example .env
```

**Cell 3. Cài đặt** (10–15 phút): cài thư viện, tạo venv vLLM (Python 3.12), tải `bge-m3` và model NER che địa chỉ.

```python
!SETUP_LAYA=0 bash scripts/setup_env.sh
```

Kiểm cuối log:
- `[setup] GPU 0, Tesla T4` và `[setup] GPU 1, Tesla T4`;
- `[setup] NER {... 'loaded': True ...}`. Nếu là `False`, hệ thống vẫn chạy nhưng che địa chỉ chỉ bằng regex;
- `[setup] vLLM 0.9.2 ...`.

**Cell 4. Chạy Full + Baseline và chấm** (đổi `<tên-dataset>`):

```python
!python scripts/run_suite.py --sets /kaggle/input/<tên-dataset>/scenarios \
    --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp \
    --tag btc --out /kaggle/working/out/btc
```

Suite tự bật vLLM, chạy hai cấu hình, gọi `eval/reference_eval.py` gốc của BTC, in bảng tóm tắt rồi tắt vLLM.

**Cell 5. ASR** (chỉ khi có audio):

```python
!python asr/transcribe.py --model small --audio-dir /kaggle/input/<tên-dataset>/asr/audio \
    --ground-truth /kaggle/input/<tên-dataset>/asr/ground_truth.json \
    --out /kaggle/working/out/btc/asr/hypotheses.json --report /kaggle/working/out/btc/asr/asr_report.json
!cp /kaggle/input/<tên-dataset>/asr/ground_truth.json /kaggle/working/out/btc/asr/
!python eval/reference_eval.py --scenarios /kaggle/input/<tên-dataset>/scenarios \
    --trace /kaggle/working/out/btc/scenarios/full.jsonl --baseline /kaggle/working/out/btc/scenarios/baseline_no_memory.jsonl \
    --asr /kaggle/working/out/btc/asr --out /kaggle/working/out/btc/report_asr.json
```

`--model small` là model đã dùng cho số ASR trong báo cáo.

## 3. Kết quả

```text
/kaggle/working/out/btc/
├── scenarios/full.jsonl                 # trace theo schemas/trace_log.schema.json
├── scenarios/baseline_no_memory.jsonl
├── scenarios/report.json                # bảng A.6 từ reference_eval.py
├── summary.md, summary.json, suite.json # bảng tóm tắt, lệnh và cấu hình đã chạy
└── asr/hypotheses.json, asr_report.json # nếu chạy cell 5
```

Thư mục con `scenarios/` lấy theo tên thư mục cuối của `--sets`. Tải về ở tab **Output** sau khi lưu phiên bản, hoặc nén lại: `!cd /kaggle/working && zip -r out.zip out`.

## 4. Chạy nền (khuyến nghị cho bộ lớn)

Phiên tương tác có thể dừng khi đóng trình duyệt. Với lần chạy dài, bấm **Save Version → Save & Run All (Commit)**: notebook chạy lại toàn bộ cell ở chế độ nền tới 12 giờ. Secrets đã gắn vẫn dùng được. Kết quả nằm ở tab Output của phiên bản đó.

## 5. Tái lập số của nhóm (không bắt buộc)

Tải gói dữ liệu của nhóm rồi chạy hai bộ dev/test:

```python
!gdown --folder https://drive.google.com/drive/folders/1OqP_eoAHhgoh3Gt3i_pYwyz8pMPhgmx6 -O _download
!tar -xzf "$(find _download -name dataset.tar.gz | head -1)"
!ls dataset/scenarios/dev | wc -l; ls dataset/scenarios/test | wc -l     # 81 và 87 (kể cả file khóa hash)
!python scripts/run_suite.py --sets dataset/scenarios/dev dataset/scenarios/test \
    --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp \
    --tag r0 --out /kaggle/working/out/r0
```

Vòng R1 (đo trên Dev và Test, cả Full và Baseline, gói đã duyệt nằm sẵn trong repo):

```python
os.environ["UNDERSTANDING_GUIDANCE_DIR"] = "/kaggle/working/repo/improve/packages/understanding_guidance-82c4bae8913871bf"
!python scripts/run_suite.py --sets dataset/scenarios/dev dataset/scenarios/test \
    --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp \
    --tag r1 --out /kaggle/working/out/r1
!for s in dev test; do f=/kaggle/working/out/r1/$s/full.jsonl; echo "$s: $(grep -c '"package_hash": "82c4bae8913871bf"' $f) / $(wc -l < $f)"; done   # hai số phải bằng nhau
```

Chi tiết gói và cách kiểm: [improve/packages/README.md](../improve/packages/README.md).

## 6. Lỗi thường gặp

| Hiện tượng | Nguyên nhân | Cách xử lý |
| --- | --- | --- |
| `vLLM` không khởi động, lỗi compute capability | chọn P100 | đổi sang GPU T4 x2 |
| `[setup] NER ... 'loaded': False` | không tải được model từ Hugging Face | kiểm Internet: On; chạy lại cell 3 |
| Log RAG báo dùng BM25 | chỉ có 1 GPU hoặc chưa tải `bge-m3` | chọn T4 x2; chạy lại cell 3 |
| `Read-only file system` | chạy trong `/kaggle/input` | dùng repo ở `/kaggle/working/repo` (cell 2) |
| `TIMEOUT: bước trên chạy quá ...` | bộ quá lớn cho `STEP_TIMEOUT` | đặt `os.environ["STEP_TIMEOUT"]="36000"` ở cell 1 |
| Lượt có `fallback` / lỗi API trong trace | API chậm hoặc hết hạn mức | kiểm khóa và hạn mức; cấu hình không tự chạy lại để lỗi API hiện trong số đo |
