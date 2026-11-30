# Gói cải tiến đã duyệt: chạy lại R0 / R1

Thư mục này chứa các gói guidance **đã được người duyệt và đóng băng**, dùng cho vòng cải tiến R1 trong báo cáo. Gói nằm sẵn trong repo, không cần tải thêm.

## Gói hiện có

| Thư mục | Loại | Hash | Dùng cho |
| --- | --- | --- | --- |
| `understanding_guidance-82c4bae8913871bf/` | guide cho bộ hiểu DeepSeek | `82c4bae8913871bf` | R1 trên Dev (H24, 80 ca) và Test (H13 r7, 86 ca). Guide soạn từ lỗi Full R0 trên Test (H13-034, H13-076) |

```text
understanding_guidance-82c4bae8913871bf/
├── PACKAGE.json                                   # kind, schema, approved_hash, người duyệt, danh sách id
└── approved/
    ├── P-understanding_guidance-5fa93e94.json     # H13-034: phân biệt lúc trả tiền với câu hỏi thời gian giao (restrict, on_state)
    └── P-understanding_guidance-b70c7fc7.json     # H13-076: lượt chỉ bổ sung thông tin không chép lại điều kiện cũ (restrict, on_error)
```

Đây là bản sao nguyên byte của gói đã chạy trên Kaggle (`runs/kaggle/test-main-prompt-guidance-r1/packages/understanding_guidance/`). sha256:

```text
0aa490fdf4aaf4c5f8ec455942e1ee49d96592ebcd0c34b8353bdd2e8f1d135b  PACKAGE.json
eff3703de3b4ffd8791f7a90e43940c4b7a131a6112f3d5cd94cf9063cfd7845  approved/P-understanding_guidance-5fa93e94.json
af727f46678d0a317d496f2b31ef8221dd0a0354762961ebf6063c90c6583b0c  approved/P-understanding_guidance-b70c7fc7.json
```

## Chạy lại

Cài đặt như README mục 3 (Kaggle: [docs/HUONG-DAN-KAGGLE-BTC.md](../../docs/HUONG-DAN-KAGGLE-BTC.md)), tải dữ liệu của nhóm theo README mục 5.1 (thư mục Drive, giải nén ra `dataset/`) rồi chạy từ thư mục gốc repo. Hai vòng dùng cùng code, model, tham số và bộ test. Chỉ khác biến `UNDERSTANDING_GUIDANCE_DIR`.

```bash
# R0: không nạp gói (mặc định của .env.example)
python scripts/run_suite.py --sets dataset/scenarios/dev dataset/scenarios/test \
       --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp \
       --tag r0 --out runs/r0

# R1: nạp gói đã duyệt, chạy lại đúng hai bộ đó
UNDERSTANDING_GUIDANCE_DIR="$PWD/improve/packages/understanding_guidance-82c4bae8913871bf" \
python scripts/run_suite.py --sets dataset/scenarios/dev dataset/scenarios/test \
       --configs full baseline_no_memory --router jev --generator qwen --extractor hybrid --transport mcp \
       --tag r1 --out runs/r1
```

Trên Kaggle, đặt biến trong cell Python trước khi chạy:

```python
os.environ["UNDERSTANDING_GUIDANCE_DIR"] = "/kaggle/working/repo/improve/packages/understanding_guidance-82c4bae8913871bf"
```

Giữ mặc định `UG_MAX=1` (tối đa một guide mỗi lượt) và `UG_ALLOW_EXPAND=0` (guide không được mở rộng quyền ghi), như lần đo.

## Kiểm tra gói đã được dùng

- **Lúc nạp:** harness tự kiểm `PACKAGE.json` và hash của `approved/`. Thiếu file, sai loại hoặc hash lệch thì từ chối mở phiên và báo lỗi, không chạy tiếp với gói sai.
- **Trong trace:** mọi dòng của R1 có `"guidance": {"package_hash": "82c4bae8913871bf", "used": [...]}`. `used` liệt kê guide được gửi ở lượt đó.

```bash
for s in dev test; do f=runs/r1/$s/full.jsonl; echo "$s: $(grep -c '"package_hash": "82c4bae8913871bf"' $f) / $(wc -l < $f)"; done   # hai số phải bằng nhau
```

## So R0 và R1

So `runs/r0/<bộ>/report.json` với `runs/r1/<bộ>/report.json`, hoặc đặt hai file `summary.md` cạnh nhau. Kết quả trong báo cáo ([docs/BAO-CAO.md](../../docs/BAO-CAO.md) mục 3):

| Bộ / cấu hình | TSR R0 → R1 | Hỏi lại R0 → R1 | Dùng đúng ngữ cảnh R0 → R1 | Báo sai giá/KM R0 → R1 |
| --- | ---: | ---: | ---: | ---: |
| Dev · Full | 77/80 → 77/80 | 1/19 → 1/19 | 62/74 → 62/74 | 3/86 → 5/82 |
| Dev · Baseline | 71/80 → 71/80 | 9/24 → 9/25 | 13/74 → 13/74 | 11/88 → 11/85 |
| Test · Full | 67/86 → 67/86 | 2/42 → 4/41 | 38/38 → 38/38 | 16/120 → 15/116 |
| Test · Baseline | 50/86 → 51/86 | 33/77 → 31/76 | 1/38 → 1/38 | 12/94 → 12/97 |

Guide soạn từ lỗi của Test, nên R1 trên Test là kiểm hồi quy trên dữ liệu đã dùng để soạn guide. Ca có bằng chứng guide sửa đúng lượt: H13-034 (chuyển sang đạt ở cả Full và Baseline).

Số chạy lại có thể lệch nhẹ ở vài lượt vì model qua API không tất định hoàn toàn dù đặt nhiệt độ 0.

## Quay lui

Để trống `UNDERSTANDING_GUIDANCE_DIR`; hệ thống trở về đúng R0. Gói là bất biến: muốn sửa guide thì đóng gói mới (hash mới) bằng `scripts/guidance_loop.py package --kind understanding_guidance`, không sửa file trong thư mục này.
