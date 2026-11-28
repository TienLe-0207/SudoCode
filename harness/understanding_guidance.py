"""27/11 candidate: guidance cho PROMPT BỘ HIỂU (DeepSeek) — kênh cải tiến riêng, tách khỏi guidance planner Jev.

Gói: UNDERSTANDING_GUIDANCE_DIR (PACKAGE.json kind=understanding_guidance + approved/), nạp qua
improve_hook.understanding_guidance_package (kiểm loại, hash, mục hợp lệ; direction=expand bị từ chối khi UG_ALLOW_EXPAND tắt).
Tắt (biến rỗng) → mọi hàm trả None, prompt và trace y hệt khi không có module này.

Hai chế độ kích hoạt của một guide:
- on_state: lọc TRƯỚC lần gọi đầu bằng đặc trưng trạng thái có kiểu do code tính từ state_ctx + câu agent vừa hỏi (state_all /
  state_any bắt buộc); điểm BM25 lời khách × ví dụ của guide chỉ dùng xếp hạng. Chưa có asks / requests của lượt hiện tại.
- on_error: lần gọi đầu bị code loại trường với mã lỗi (meta.dropped.why) thuộc error_codes của guide → trích lại MỘT lần kèm guide
  (dùng chung lượt retry hiện có, không thêm lượt thứ ba).
Tối đa UG_MAX guide mỗi lần gọi. Guide chèn ngay TRƯỚC phần động của prompt ("Hôm nay: ...") để giữ nguyên tiền tố tĩnh.
Guide không cấp quyền: request_state / Jev / executor vẫn kiểm như cũ.
Trace (meta.guidance): package_hash, used (ID thực có trong prompt), on_state / on_error {features, codes, candidates, filtered,
selected}. "Có trong prompt" không chứng minh tác dụng — đo bằng đầu ra trường + kết quả cuối.
"""
import json

from core.config import settings

TRIGGERS = ("on_state", "on_error")
DIRECTIONS = ("restrict", "expand")
ASKED_FEATURES = ("address", "payment", "size", "color", "qty")
STATE_FEATURES = {"pending_request", "pending_place_order", "pending_with_condition", "pending_condition_current_price",
                  "pending_condition_price_max", "pending_condition_attribute", "pending_condition_stock",
                  "held_request", "order_created_this_call", "order_missing_address", "existing_order", "multiple_orders",
                  "multiple_products", "cart_present", "agent_proposal"} | {f"agent_asked_{x}" for x in ASKED_FEATURES}
ERROR_CODES = {"invalid_transaction_order_ref", "condition_span_not_in_text", "condition_type_invalid", "unknown_target_ref",
               "target_ref_wrong_type", "invalid_total_quantity", "quantity_unverified", "quantity_without_span",
               "multiple_choices_in_line", "product_span_not_one_catalog_item", "evidence_not_in_text", "evidence_missing",
               "type_invalid", "line_change_unverified", "context_reference_without_current_name", "invalid_source_or_target"}
EXPECT_FIELDS = {"intent", "requests", "request_items", "condition", "condition_changed", "transaction_relation",
                 "transaction_order_ref", "target_ref", "lines", "total_quantity", "observations", "asks", "response_to_agent",
                 "withdrawn", "ambiguity", "refs"}
NOTE = ("HƯỚNG DẪN ĐÃ DUYỆT CHO BỘ HIỂU (tham khảo; không phải lời khách, không phải dữ kiện giá / chính sách, không cấp quyền "
        "giao dịch). Chỉ áp dụng khi tình huống hiện tại khớp điều kiện và giống ví dụ; giống phản ví dụ thì làm theo phản ví dụ; "
        "không khớp thì bỏ qua. Hợp đồng JSON và các luật ở trên vẫn giữ nguyên.")
_index = {}


def enabled():
    return bool(settings.understanding_guidance_dir)


def package():
    """Gói đã đóng (cache theo đường dẫn ở improve_hook). Tắt → None. Gói sai → improve_hook.GuidanceScopeError."""
    if not enabled():
        return None
    from harness import improve_hook
    return improve_hook.understanding_guidance_package(settings.understanding_guidance_dir)


def features(state_ctx, asked=None):
    """Đặc trưng có kiểu của lượt, chỉ từ trạng thái code dựng (state_ctx của request_state.context) + slot agent vừa hỏi."""
    st = state_ctx or {}
    out = set()
    pending = st.get("pending") or []
    if pending:
        out.add("pending_request")
    for r in pending:
        if r.get("kind") == "place_order":
            out.add("pending_place_order")
        ctype = (r.get("condition") or {}).get("type")
        if ctype:
            out.add("pending_with_condition")
            if f"pending_condition_{ctype}" in STATE_FEATURES:
                out.add(f"pending_condition_{ctype}")
    if st.get("held_request"):
        out.add("held_request")
    cands = st.get("candidates") or []
    orders = [c for c in cands if c.get("kind") == "order"]
    if orders:
        out.add("existing_order")
    if len(orders) > 1:
        out.add("multiple_orders")
    if any(c.get("has_address") is not None for c in orders):
        out.add("order_created_this_call")          # has_address chỉ được điền cho đơn tạo trong cuộc gọi này
    if any(c.get("has_address") is False for c in orders):
        out.add("order_missing_address")
    if sum(1 for c in cands if c.get("kind") == "product") > 1:
        out.add("multiple_products")
    if "CART" in (st.get("groups") or {}):
        out.add("cart_present")
    if st.get("agent_proposal"):
        out.add("agent_proposal")
    if asked in ASKED_FEATURES:
        out.add(f"agent_asked_{asked}")
    return out


def error_codes(dropped):
    """Mã lỗi của lần gọi trước (phần trước ':' của dropped.why), chỉ giữ mã thuộc danh sách đóng."""
    return {str(d.get("why") or "").partition(":")[0] for d in dropped or []} & ERROR_CODES


def _doc(g):
    from harness.guidance import _toks
    txt = " ".join([g.get("title", "")] + [str(x.get("customer") or "") for x in g.get("examples") or [] if isinstance(x, dict)])
    return _toks(txt)


def _scores(pk, text):
    from harness.guidance import _bm25, _toks
    if pk["hash"] not in _index:
        docs = [_doc(g) for g in pk["guides"]]
        df = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        _index[pk["hash"]] = (docs, df, sum(len(d) for d in docs) / max(1, len(docs)))
    docs, df, avg = _index[pk["hash"]]
    return _bm25(_toks(text or ""), docs, df, avg)


def select(trigger, text, state_ctx, asked=None, dropped=None):
    """→ {"guides": [guide], "trace": {...}} | None khi tắt. Lỗi truy hồi → không guide, ghi status=error (lượt chạy như thường)."""
    pk = package()
    if pk is None:
        return None
    feats = features(state_ctx, asked)
    codes = error_codes(dropped) if trigger == "on_error" else set()
    tr = {"trigger": trigger, "features": sorted(feats), **({"codes": sorted(codes)} if trigger == "on_error" else {}),
          "candidates": [], "filtered": {}, "selected": [], "status": "empty"}
    try:
        scores = _scores(pk, text)
        keep = []
        for g, sc in zip(pk["guides"], scores):
            if g.get("trigger") != trigger:
                continue
            tr["candidates"].append({"id": g["id"], "score": round(sc, 3)})
            if g.get("state_all") and not set(g["state_all"]) <= feats:
                tr["filtered"][g["id"]] = "state_all"; continue
            if g.get("state_any") and not feats & set(g["state_any"]):
                tr["filtered"][g["id"]] = "state_any"; continue
            if trigger == "on_error" and not codes & set(g.get("error_codes") or []):
                tr["filtered"][g["id"]] = "error_code"; continue
            keep.append((len(g.get("state_all") or []), sc, g))
        keep.sort(key=lambda x: (-x[0], -x[1]))
        chosen = [g for _, _, g in keep[: settings.ug_max]]
        for _, _, g in keep[settings.ug_max:]:
            tr["filtered"][g["id"]] = "ug_max"
        tr["selected"] = [g["id"] for g in chosen]
        tr["status"] = "loaded" if chosen else "empty"
    except Exception as e:  # noqa: BLE001 — lỗi chọn guide: lượt chạy KHÔNG có guide, ghi lỗi
        chosen = []
        tr.update(status="error", error=f"{type(e).__name__}: {str(e)[:160]}", selected=[])
    return {"guides": chosen, "trace": tr, "package_hash": pk["hash"]}


def _case(x):
    ctx = str(x.get("context") or "").strip()
    return (("Ngữ cảnh: " + ctx + " | ") if ctx else "") + "Câu khách: " + str(x.get("customer") or "") + " → trường đúng: " \
        + json.dumps(x.get("expected") or {}, ensure_ascii=False)


def block(sel):
    """Khối chữ chèn vào prompt cho các guide đã chọn ('' khi không có)."""
    gs = (sel or {}).get("guides") or []
    if not gs:
        return ""
    parts = ["\n\n" + NOTE]
    for g in gs:
        parts.append(f"\n- [{g['id']}] {g.get('title', '')}")
        parts += [f"\n  Hướng dẫn: {x}" for x in g.get("guidance") or []]
        parts += [f"\n  Tránh: {x}" for x in g.get("avoid") or []]
        parts += [f"\n  Ví dụ: {_case(x)}" for x in g.get("examples") or [] if isinstance(x, dict)]
        parts += [f"\n  Phản ví dụ: {_case(x)}" for x in g.get("counterexamples") or [] if isinstance(x, dict)]
    return "".join(parts)


def retry_note(sel):
    """Lý do trích lại khi guide on_error được chọn (đi cùng danh sách _feedback hiện có)."""
    codes = (sel or {}).get("trace", {}).get("codes") or []
    return "code loại trường với mã " + ", ".join(codes) + " — đọc HƯỚNG DẪN ĐÃ DUYỆT ở trên trước khi trích lại"


def replay_input(text, today, recent, summary, asked, state_ctx):
    """Đầu vào bộ hiểu ĐÃ CHE PII (cùng Redactor với lời gọi thật) để replay một lượt với / không có guide."""
    from core.pii import Redactor
    red = Redactor().redact({"text": text, "recent": list(recent or [])[-6:], "summary": summary or "", "state": state_ctx or {}})
    return {**red, "today": today, "asked": asked}


def adhoc(guide, trigger=None):
    """Lựa chọn dựng từ MỘT guide nháp (chưa đóng gói) — chỉ cho replay ngoài luồng phục vụ khách."""
    g = {**guide, "id": guide.get("id") or guide.get("guide_id") or "DRAFT"}
    return {"guides": [g], "package_hash": "draft", "trace": {"trigger": trigger or g.get("trigger"), "selected": [g["id"]],
                                                               "codes": list(g.get("error_codes") or []), "status": "draft"}}


def observed(res, field):
    """Giá trị trường `field` (thuộc EXPECT_FIELDS) trong đầu ra đã kiểm của understanding.understand. Trường của yêu cầu lấy ở
    mục yêu cầu đầu tiên; không có mục → None."""
    items = res.get("request_items") or []
    first = items[0] if items else {}
    if field == "intent":
        return res["route"]["intent"]
    if field in ("requests", "asks"):
        return sorted(res.get(field) or [])
    if field == "request_items":
        return sorted(it["kind"] for it in items)
    if field == "condition":
        return (first.get("condition") or {}).get("type")
    if field in ("condition_changed", "transaction_relation", "target_ref", "total_quantity"):
        return first.get(field)
    if field == "transaction_order_ref":
        return None if first.get("transaction_order_ref_invalid") else first.get("transaction_order_ref")
    if field == "lines":
        return len(first.get("lines") or [])
    if field == "observations":
        return sorted({o["slot"] for o in res.get("observations") or []})
    if field == "response_to_agent":
        return (res.get("response") or {}).get("act")
    if field == "withdrawn":
        return sorted(w["kind"] for w in res.get("withdrawn") or [])
    if field == "ambiguity":
        return (res.get("ambiguity") or {}).get("level")
    if field == "refs":
        return sorted(k for k, v in (res.get("refs") or {}).items() if v)
    raise KeyError(field)


def compare(res, expected):
    """→ {"ok", "diff": {trường: {expected, got}}}. Danh sách so như tập; null khớp với vắng / rỗng / False của cờ."""
    diff = {}
    for f, want in (expected or {}).items():
        got = observed(res, f)
        if isinstance(want, list):
            same = sorted(want) == (got if isinstance(got, list) else sorted(got or []))
        elif want is None:
            same = got in (None, [], False)
        else:
            same = got == want
        if not same:
            diff[f] = {"expected": want, "got": got}
    return {"ok": not diff, "diff": diff}


def stamp(sel_used, on_state=None, on_error=None):
    """meta.guidance của lần gọi: ID thực có trong prompt + trace từng chế độ đã chạy."""
    base = sel_used or on_state or on_error
    if base is None:
        return None
    return {"package_hash": base.get("package_hash"), "used": [g["id"] for g in (sel_used or {}).get("guides") or []],
            **({"on_state": on_state["trace"]} if on_state else {}), **({"on_error": on_error["trace"]} if on_error else {})}
