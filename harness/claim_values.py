"""Chuẩn hóa định dạng claim. Chỉ đọc ký tự; vai trò và đối tượng do extractor xác định."""
from datetime import date
from decimal import Decimal, localcontext

_DIGITS = "0123456789"
_CURRENCY = {"đồng": 1, "vnd": 1, "vnđ": 1, "đ": 1, "₫": 1,
             "triệu": 1_000_000, "nghìn": 1_000, "ngàn": 1_000, "k": 1_000, "tỷ": 1_000_000_000}
_RANGE = ("–", "—", "-", "đến", "tới")


def _number(raw, scale=1):
    raw = raw.strip().replace("\u00a0", " ").replace("\u202f", " ")
    sign = -1 if raw.startswith(("−", "-")) else 1
    if raw.startswith(("−", "-", "+")):
        raw = raw[1:]
    if not 1 <= len(raw) <= 32:
        raise ValueError("invalid_number")
    groups = raw.replace(",", ".").replace(" ", ".").split(".")
    if not all(g and all(c in _DIGITS for c in g) for g in groups):
        raise ValueError("invalid_number")
    seps = {c for c in raw if c not in _DIGITS}
    if len(groups) == 1:
        value = Decimal(groups[0])
    elif len(seps) == 1 and 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:]):
        value = Decimal("".join(groups))
    elif scale != 1 and len(groups) == 2 and seps <= {".", ","} and len(groups[1]) <= 2:
        value = Decimal(".".join(groups))
    else:
        raise ValueError("unsupported_number_format")
    with localcontext() as ctx:
        ctx.prec = 42
        value *= scale * sign
    if value != int(value):
        raise ValueError("fractional_amount")
    return int(value)


def _unit(text, start):
    j = start
    while j < len(text) and text[j].isspace():
        j += 1
    for suffix, scale in _CURRENCY.items():
        end = j + len(suffix)
        if text[j:end].casefold() == suffix and (end == len(text) or not text[end].isalnum()):
            if scale != 1:
                tail = text[end:].lstrip()
                if tail[:4].casefold() == "đồng" and (len(tail) == 4 or not tail[4].isalnum()):
                    end += len(text[end:]) - len(tail) + 4
            return scale, end
    return None, start


def amount_occurrences(text):
    """Phát hiện token có đơn vị VND. Số trần vẫn có thể được model trích theo ngữ cảnh."""
    out, i = [], 0
    while i < len(text):
        if text[i] not in _DIGITS:
            i += 1
            continue
        start = i
        while i < len(text) and (text[i] in _DIGITS or
                                 (text[i] in "., \u00a0\u202f" and i + 1 < len(text) and text[i + 1] in _DIGITS)):
            i += 1
        scale, end = _unit(text, i)
        if scale is None:
            continue
        if start and (text[start - 1].isalnum() or text[start - 1] in "/_"):
            i = end
            continue
        if start and text[start - 1] in "−-+" and (start == 1 or
                (not text[start - 2].isalnum() and text[start - 2] not in "%₫")):
            prefix = text[:start - 1].rstrip()
            if not prefix or not prefix[-1].isdigit():
                start -= 1
        # Dạng rút gọn như "1 triệu 200 nghìn" giữ một occurrence; số ghép do normalizer kiểm.
        first_end = end
        while end < len(text) and text[end].isspace():
            tail = text[end:].lstrip()
            first_digits = len(tail) - len(tail.lstrip(_DIGITS))
            if not first_digits:
                break
            part_end = len(text) - len(tail) + first_digits
            inner_scale, inner_end = _unit(text, part_end)
            if inner_scale is None or inner_scale >= scale or inner_scale == 1:
                break
            end = inner_end
            break
        out.append({"id": f"M{len(out) + 1}", "start": start, "end": end, "span": text[start:end],
                    "number": text[start:i], "scale": scale, "remainder": text[first_end:end].strip()})
        i = end
    merged = []
    for a in out:
        if merged and text[merged[-1]["end"]:a["start"]].strip().casefold() in _RANGE:
            first = merged.pop()
            a = {**a, "start": first["start"], "span": text[first["start"]:a["end"]], "lower": first}
        elif not a["number"].startswith(("−", "-", "+")):
            prefix = text[:a["start"]].rstrip()
            delim = next((d for d in _RANGE if prefix.endswith(d)), None)
            if delim:
                before = prefix[:-len(delim)].rstrip()
                j = len(before)
                while j > 0 and before[j - 1] in _DIGITS + ".,":
                    j -= 1
                if j < len(before) and (j == 0 or not before[j - 1].isalnum() and before[j - 1] != "/"):
                    a = {**a, "start": j, "span": text[j:a["end"]],
                         "lower": {"number": before[j:], "scale": a["scale"], "remainder": ""}}
        merged.append(a)
    return [{**a, "id": f"M{i}"} for i, a in enumerate(merged, 1)]


def money(span, occurrence):
    if span.casefold() in {"miễn phí", "miễn cước"}:
        return 0
    if occurrence:
        value = _number(occurrence["number"], occurrence["scale"])
        tail = occurrence["remainder"]
        if tail:
            sub = amount_occurrences(tail)
            if len(sub) != 1 or sub[0]["span"] != tail:
                raise ValueError("unsupported_compound_amount")
            value += (-1 if occurrence["number"].startswith(("-", "−")) else 1) * money(tail, sub[0])
        if occurrence.get("lower"):
            lower = money("", occurrence["lower"])
            if type(lower) is not int or lower >= value:
                raise ValueError("invalid_money_range")
            return {"min": lower, "max": value}
        return value
    return _number(span)


def percent(raw):
    raw = raw.strip().replace(",", ".")
    parts = raw.split(".")
    if not 1 <= len(parts) <= 2 or any(not 1 <= len(p) <= 4 or any(c not in _DIGITS for c in p) for p in parts):
        raise ValueError("invalid_percent")
    return format(Decimal(raw).normalize(), "f")


def duration(span, *, warranty=False):
    raw, sep, unit = span.casefold().strip().rpartition(" ")
    scale = ({"tháng": 1, "năm": 12} if warranty else {"ngày": 1}).get(unit)
    if not sep or scale is None:
        raise ValueError("unsupported_duration_unit")
    raw = raw.strip()
    for delim in ("–", "-", " đến ", " tới "):
        if delim in raw:
            lo, hi = raw.split(delim, 1)
            a, b = _count(lo) * scale, _count(hi) * scale
            if a >= b:
                raise ValueError("invalid_duration_range")
            return {"min": a, "max": b}
    return _count(raw) * scale


def _count(raw):
    raw = raw.strip()
    if not 1 <= len(raw) <= 4 or any(c not in _DIGITS for c in raw):
        raise ValueError("expected_digit_count")
    return int(raw)


def calendar_value(span):
    raw = span.strip()
    if "/" in raw:
        parts = raw.split("/")
        vals = [_count(p) for p in parts]
        if len(vals) == 2:
            day, month = vals
            date(2000, month, day)  # kiểm ngày/tháng, giữ năm chưa biết
            return {"day": day, "month": month}
        if len(vals) == 3 and len(parts[2]) == 4:
            day, month, year = vals
            return date(year, month, day).isoformat()
        raise ValueError("invalid_date")
    if len(raw) == 10:
        return date.fromisoformat(raw).isoformat()
    raise ValueError("unresolved_delivery_date")
