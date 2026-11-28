"""Ước tính chi phí các lượt thoại và audit từ `llm_calls` theo provider và model.

Truyền mọi mức giá bằng cùng một đơn vị tiền. --currency chỉ đặt nhãn, không quy đổi tỷ giá.
  --deepseek-in / --deepseek-cache-in / --deepseek-out   đơn giá mỗi triệu token trong cùng một khung giá
  --jev-in             đơn giá mỗi triệu token đầu vào (đầu ra miễn phí)
  --jev-call           ước tính cũ theo mỗi request, dùng thay cho --jev-in
  --gpu-cost           tổng chi phí hạ tầng GPU phân bổ cho trace đang đọc
  --qwen-in / --qwen-out   đơn giá mỗi triệu token nếu Qwen được tính theo token, dùng thay cho --gpu-cost
  --gen-in / --gen-out   giá dự phòng cho DeepSeek và trace generator cũ khi không phân bổ GPU
"""
import argparse
import json
import math
from collections import defaultdict


def parse_rate(value):
    price = float(value)
    if not math.isfinite(price) or price < 0:
        raise argparse.ArgumentTypeError("đơn giá và chi phí phải hữu hạn, không âm")
    return price


def token_cost(parts):
    known = sum(tokens * rate for tokens, rate in parts if tokens is not None and rate is not None) / 1e6
    complete = all(rate == 0 or (tokens is not None and (tokens == 0 or rate is not None)) for tokens, rate in parts)
    return known, complete


def deepseek_input_cost(entry, in_rate, cache_rate):
    total = entry.get("prompt_tokens")
    if in_rate == cache_rate or total == 0:
        return token_cost(((total, in_rate),))
    hit, miss = entry.get("prompt_cache_hit_tokens"), entry.get("prompt_cache_miss_tokens")
    if total is not None:
        if hit is None and miss is not None:
            hit = total - miss
        if miss is None and hit is not None:
            miss = total - hit
        if hit is not None and miss is not None and (min(hit, miss) < 0 or hit + miss != total):
            return 0.0, False
    return token_cost(((hit, cache_rate), (miss, in_rate)))


def entry_cost(entry, provider, a, rates):
    if provider == "jev":
        if a.jev_call is not None:
            return a.jev_call, True
        return token_cost(((entry.get("prompt_tokens"), a.jev_in),))
    if provider == "qwen" and a.gpu_cost is not None:
        return 0.0, True
    in_rate, out_rate = rates.get(provider, (None, None))
    output_cost, output_known = token_cost(((entry.get("completion_tokens"), out_rate),))
    if provider == "deepseek":
        input_cost, input_known = deepseek_input_cost(entry, in_rate, a.deepseek_cache_in)
    else:
        input_cost, input_known = token_cost(((entry.get("prompt_tokens"), in_rate),))
    return input_cost + output_cost, input_known and output_known


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--gen-in", type=parse_rate)
    ap.add_argument("--gen-out", type=parse_rate)
    ap.add_argument("--deepseek-in", type=parse_rate)
    ap.add_argument("--deepseek-out", type=parse_rate)
    ap.add_argument("--deepseek-cache-in", type=parse_rate)
    ap.add_argument("--qwen-in", type=parse_rate)
    ap.add_argument("--qwen-out", type=parse_rate)
    ap.add_argument("--gpu-cost", type=parse_rate)
    jev_rates = ap.add_mutually_exclusive_group()
    jev_rates.add_argument("--jev-in", type=parse_rate)
    jev_rates.add_argument("--jev-call", type=parse_rate)
    ap.add_argument("--currency", default="USD")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.gpu_cost is not None and (a.qwen_in is not None or a.qwen_out is not None):
        ap.error("--gpu-cost loại trừ --qwen-in và --qwen-out để tránh tính Qwen hai lần")
    rates = {"deepseek": (a.deepseek_in if a.deepseek_in is not None else a.gen_in,
                          a.deepseek_out if a.deepseek_out is not None else a.gen_out),
             "qwen": (a.qwen_in, a.qwen_out)}
    if a.gpu_cost is None:
        rates["legacy_generator"] = (a.gen_in, a.gen_out)
    calls = defaultdict(lambda: {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0, "jev_calls": 0, "llm_extract_calls": 0,
                                 "router_llm_calls": 0, "total_ms": 0})
    models = defaultdict(lambda: {"calls": 0, "local_cache_hits": 0, "calls_without_usage": 0, "prompt_tokens": 0,
                                  "completion_tokens": 0, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0,
                                  "by_stage": {}, "known_cost": 0.0, "calls_without_cost": 0})
    missing_jev_turns = incomplete_audit_turns = 0
    with open(a.trace, encoding="utf-8") as trace:
        for line in trace:
            if not line.strip():
                continue
            r = json.loads(line)
            c = calls[(r.get("run_id"), r.get("config"), r["scenario_id"], r["call"])]
            c["turns"] += 1
            entries = r.get("llm_calls") or []
            ex = r.get("extractor") or {}
            planner = r.get("planner") or {}
            legacy_jev = (ex.get("jev_label_requests") or 0) + (ex.get("jev_slot_requests") or 0)
            legacy_jev += int((planner.get("llm") or {}).get("backend") == "jev")
            if not entries and r.get("llm_usage"):
                entries = [{"provider": "legacy_generator", **r["llm_usage"]}]
            has_jev = any(u.get("provider") == "jev" for u in entries)
            if not has_jev:
                decisions = (planner.get("loop") or {}).get("decisions") or []
                question = (r.get("audit") or {}).get("question") or {}
                gate_events = (r.get("request_state") or {}).get("events") or []
                missing_jev_turns += bool(legacy_jev or any(str(d.get("backend", "")).startswith("jev:") for d in decisions)
                                          or any(e.get("event") == "jev_write_gate" and e.get("source") == "jev" for e in gate_events)
                                          or (str(question.get("backend", "")).startswith("jev:") and question.get("calls")))
                if legacy_jev:
                    m = models[("jev", "legacy")]
                    m["calls"] += legacy_jev
                    m["calls_without_usage"] += legacy_jev
                    if a.jev_call is None:
                        m["calls_without_cost"] += legacy_jev
                    else:
                        m["known_cost"] += legacy_jev * a.jev_call
                    c["jev_calls"] += legacy_jev
            incomplete_audit_turns += r.get("audit_task_status") in ("error", "timeout", "pending")
            for u in entries:
                provider, model = u.get("provider") or "unknown", u.get("model") or "unknown"
                m = models[(provider, model)]
                if u.get("local_cache"):
                    m["local_cache_hits"] += 1
                    continue
                m["calls"] += 1
                m["calls_without_usage"] += u.get("prompt_tokens") is None or u.get("completion_tokens") is None
                known, complete = entry_cost(u, provider, a, rates)
                m["known_cost"] += known
                m["calls_without_cost"] += not complete
                stage = m["by_stage"].setdefault(u.get("stage") or "unspecified",
                                                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
                stage["calls"] += 1
                for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                    m[key] += u.get(key) or 0
                    if key in stage:
                        stage[key] += u.get(key) or 0
                if provider == "jev":
                    c["jev_calls"] += 1
                else:
                    c["prompt_tokens"] += u.get("prompt_tokens") or 0
                    c["completion_tokens"] += u.get("completion_tokens") or 0
            c["llm_extract_calls"] += (ex.get("customer_llm_requests") or 0) + (ex.get("agent_llm_requests") or 0)
            c["router_llm_calls"] += int((r.get("router") or {}).get("backend") not in (None, "rules"))
            c["total_ms"] += (r.get("latency") or {}).get("total_ms") or 0
    n = len(calls)
    if not n:
        raise SystemExit("trace rỗng")
    tot = {k: sum(c[k] for c in calls.values()) for k in next(iter(calls.values()))}
    per = {k: round(v / n, 2) for k, v in tot.items()}
    known_total = (a.gpu_cost or 0) + sum(m["known_cost"] for m in models.values())
    complete = not (missing_jev_turns or incomplete_audit_turns or any(m["calls_without_cost"] for m in models.values()))
    by_model = []
    for (provider, model), m in sorted(models.items()):
        known_per_call = round(m["known_cost"] / n, 6)
        in_gpu_cost = provider == "qwen" and a.gpu_cost is not None
        model_complete = not m["calls_without_cost"] and not (provider == "jev" and missing_jev_turns)
        by_model.append({"provider": provider, "model": model, **m, "known_cost_per_call": known_per_call,
                         "cost_per_call": known_per_call if model_complete and not in_gpu_cost else None,
                         "included_in_gpu_cost": in_gpu_cost})
    known_per_call = round(known_total / n, 6)
    out = {"calls": n, "per_call": per, "cost_per_call": known_per_call if complete else None,
           "known_cost_per_call": known_per_call, "cost_complete": complete, "cost_scope": "turns_and_audit",
           "gpu_cost": a.gpu_cost, "gpu_cost_per_call": round(a.gpu_cost / n, 6) if a.gpu_cost is not None else None,
           "jev_billing": "per_request_estimate" if a.jev_call is not None else "input_tokens", "currency": a.currency,
           "by_model": by_model, "jev_turns_without_call_trace": missing_jev_turns, "incomplete_audit_turns": incomplete_audit_turns,
           "unit_prices": {"gen_in_per_1M": a.gen_in, "gen_out_per_1M": a.gen_out, "jev_per_call": a.jev_call,
                           "jev_in_per_1M": a.jev_in,
                           "deepseek_in_per_1M": rates["deepseek"][0], "deepseek_out_per_1M": rates["deepseek"][1],
                           "deepseek_cache_in_per_1M": a.deepseek_cache_in, "qwen_in_per_1M": a.qwen_in,
                           "qwen_out_per_1M": a.qwen_out}}
    print(f"{n} cuộc gọi · mỗi cuộc: {per['turns']} lượt, {per['prompt_tokens']:.0f} token vào / {per['completion_tokens']:.0f} ra "
          f"ngoài Jev, {per['jev_calls']} lần gọi Jev, {per['llm_extract_calls']} lần LLM extractor, "
          f"{per['total_ms'] / 1000:.1f}s tổng xử lý")
    for m in by_model:
        print(f"   {m['provider']}/{m['model']}: {m['calls']} lần gọi, {m['prompt_tokens']} token vào / "
              f"{m['completion_tokens']} token ra, {m['calls_without_usage']} lần thiếu số token, "
              f"{m['calls_without_cost']} lần chưa tính đủ chi phí")
    if missing_jev_turns or incomplete_audit_turns:
        print(f"   {missing_jev_turns} lượt thiếu bản ghi gọi Jev, {incomplete_audit_turns} lượt audit chưa đủ")
    if a.gpu_cost is not None:
        print(f"   GPU phân bổ: {out['gpu_cost_per_call']:.6f} {a.currency}/cuộc gọi")
    print(f"Chi phí đã tính trong lượt thoại và audit: {known_per_call:.6f} {a.currency}/cuộc gọi")
    if not complete:
        print("Tổng chi phí: chưa đủ dữ liệu")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
