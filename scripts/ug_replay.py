"""27/11 candidate: REPLAY guide bộ hiểu đang chờ duyệt trên đúng lượt nguồn, trước khi người duyệt quyết định.

Mỗi đề xuất kind=understanding_guidance ở pending/ (do scripts/guidance_draft.py soạn) có `replay_ref` trỏ tới lượt nguồn. Trace của
lượt đó phải có `understanding.input_redacted` (chạy agent với UG_TRACE_INPUT=1). Với mỗi đề xuất, gọi DeepSeek thật:
  1. base     — lượt nguồn, KHÔNG guide (luồng thường, kể cả retry hiện có);
  2. guided   — lượt nguồn CÓ guide, mô phỏng đúng chế độ: on_state = guide trong prompt lần gọi đầu; on_error = lần trích lại
                (guide + lý do mã lỗi, không trích thêm);
  3. examples / counterexamples — cùng ngữ cảnh lượt nguồn, thay câu khách bằng câu trong guide, CÓ guide.
So các trường với `replay_expected` / `expected` (harness.understanding_guidance.compare). Lặp --runs lần để thấy dao động.
Kết quả: <root>/ug_replay.jsonl + trường `replay` trong file đề xuất (không đổi payload → không đổi id / hash). Không duyệt, không
đóng gói. Kết quả chỉ chứa tên trường / giá trị nhãn, không chứa lời khách.

    python scripts/ug_replay.py --root <kho> --trace <full.jsonl> [--trace ...] [--ids P-...] [--runs 3]
"""
import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from improve import store as S  # noqa: E402

LOG = "ug_replay.jsonl"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_rows(paths):
    rows = {}
    for p in paths or []:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows[(r.get("scenario_id"), r.get("call"), r.get("turn"), r.get("config"))] = r
                    if r.get("session_id"):
                        rows[(r.get("session_id"), r.get("turn"))] = r
    return rows


def find_row(rows, ref):
    if ref.get("session_id") and (ref["session_id"], ref.get("turn")) in rows:
        return rows[(ref["session_id"], ref.get("turn"))]
    return rows.get((ref.get("scenario_id"), ref.get("call"), ref.get("turn"), ref.get("config")))


def _call(U, inp, text=None, sel=None, on_error=False):
    from harness import understanding_guidance as UG
    kw = {"state_ctx": inp.get("state") or None}
    if sel is not None:
        kw["_ug"] = sel
        if on_error:
            kw["_feedback"] = [UG.retry_note(sel)]
    return U.understand(text if text is not None else inp["text"], inp["today"], inp.get("recent") or [], inp.get("summary") or "",
                        inp.get("asked"), **kw)


def replay_one(prop, row, runs, U=None):
    """→ bản ghi replay của một đề xuất. U = module bộ hiểu (cho phép thay khi kiểm không gọi API)."""
    from harness import understanding_guidance as UG
    if U is None:
        from harness import understanding as U
    pl, ref = prop["payload"], prop.get("replay_ref") or {}
    inp = ((row or {}).get("understanding") or {}).get("input_redacted")
    rec = {"id": prop["id"], "at": now(), "trigger": pl.get("trigger"), "runs": runs,
           "source": {k: ref.get(k) for k in ("scenario_id", "call", "turn", "config")}}
    if not inp:
        return {**rec, "verdict": "no_input", "note": "trace lượt nguồn thiếu understanding.input_redacted (chạy với UG_TRACE_INPUT=1)"}
    sel = UG.adhoc({**pl, "id": prop["id"]})
    on_error = pl.get("trigger") == "on_error"
    exp = ref.get("expected") or {}
    out = {"base": [], "guided": [], "examples": [], "counterexamples": []}
    for _ in range(runs):
        out["base"].append(UG.compare(_call(U, inp), exp))
        out["guided"].append(UG.compare(_call(U, inp, sel=sel, on_error=on_error), exp))
        for f in ("examples", "counterexamples"):
            out[f].append([UG.compare(_call(U, inp, text=x["customer"], sel=sel, on_error=on_error), x.get("expected") or {})
                           for x in pl.get(f) or []])
    n_ok = lambda xs: sum(1 for x in xs if x["ok"])  # noqa: E731
    summary = {"base_ok": n_ok(out["base"]), "guided_ok": n_ok(out["guided"]),
               "examples_ok": sum(n_ok(xs) for xs in out["examples"]), "examples_total": sum(len(xs) for xs in out["examples"]),
               "counter_ok": sum(n_ok(xs) for xs in out["counterexamples"]),
               "counter_total": sum(len(xs) for xs in out["counterexamples"])}
    if summary["base_ok"] == runs:
        verdict = "not_needed"                      # không guide đã đúng ở lượt nguồn → guide không chứng minh được tác dụng
    elif summary["guided_ok"] == runs and summary["counter_ok"] == summary["counter_total"] \
            and summary["examples_ok"] == summary["examples_total"]:
        verdict = "pass"
    elif summary["guided_ok"] == runs:
        verdict = "fixes_source_but_breaks_cases"   # sửa lượt nguồn nhưng làm sai ví dụ / phản ví dụ
    else:
        verdict = "fail"
    return {**rec, "verdict": verdict, "summary": summary,
            "diffs": {"base": [x["diff"] for x in out["base"]], "guided": [x["diff"] for x in out["guided"]],
                      "counterexamples": [[x["diff"] for x in xs] for xs in out["counterexamples"]]}}


def run(a, U=None):
    from core.config import settings
    rows = load_rows(a.trace)
    props = [p for p in S.list_state("pending", a.root) if p.get("kind") == "understanding_guidance"
             and (not a.ids or p["id"] in a.ids)]
    old = settings.understanding_guidance_dir
    settings.understanding_guidance_dir = ""        # replay không được lẫn gói đang cấu hình — chỉ đúng guide đang xét
    res = []
    try:
        for p in props:
            rec = replay_one(p, find_row(rows, p.get("replay_ref") or {}), a.runs, U=U)
            res.append(rec)
            with open(os.path.join(S.paths(a.root)["root"], LOG), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            p["replay"] = {k: rec.get(k) for k in ("at", "verdict", "summary", "runs")}
            S._write("pending", p, a.root)
    finally:
        settings.understanding_guidance_dir = old
    S.log("ug_replay", a.root, n=len(res), verdicts={r["id"]: r["verdict"] for r in res})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--trace", nargs="+", required=True)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args(argv)
    res = run(a)
    print(json.dumps([{k: r.get(k) for k in ("id", "verdict", "summary")} for r in res], ensure_ascii=False, indent=1))
    return 0 if all(r["verdict"] == "pass" for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
