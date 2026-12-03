"""Kiểm trạng thái đơn thực tế trong trace, bổ sung các điều kiện bộ chấm BTC chưa kiểm."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.tool_outcome import ok


def order_states(rows):
    orders = {}
    creates = {}
    for row in rows:
        for call in row.get("tool_calls") or []:
            args, result = call.get("args") or {}, call.get("result") or {}
            if not ok(call):
                continue
            oid = result.get("order_id")
            if call.get("name") == "order.create" and oid and result.get("status") == "created":
                orders[oid] = {"payment": args.get("payment", "COD"), "address": args.get("address")}
                creates[row.get("call")] = creates.get(row.get("call"), 0) + 1
            elif oid in orders and result.get("status") == "updated":
                if call.get("name") == "order.update_payment":
                    orders[oid]["payment"] = result["payment"]
                if call.get("name") == "order.update" and args.get("action") == "update_address" and "new_address" in args:
                    orders[oid]["address"] = result["address"]
    return orders, creates


def main():
    root = Path(__file__).resolve().parents[1]
    out = Path(sys.argv[1])
    expected = json.loads((root / "tests/cod_bank_expectations.json").read_text(encoding="utf-8"))
    results = []
    for trace in sorted(out.glob("*/cod_bank_followup/*.jsonl")) + sorted(out.glob("cod_bank_followup/*.jsonl")):
        rows = [json.loads(line) for line in trace.open(encoding="utf-8")]
        for sid, rule in expected.items():
            scenario = json.loads((root / "dataset/scenarios/dev" / f"{sid}.json").read_text(encoding="utf-8"))
            orders, creates = order_states([row for row in rows if row["scenario_id"] == sid])
            address = " ".join(scenario["_meta"]["address"].casefold().split())
            valid = (len(orders) == 1 and creates.get(rule["call"]) == 1
                     and all(order["payment"] == rule["payment"]
                             and " ".join((order.get("address") or "").casefold().split()) == address for order in orders.values()))
            results.append({"scenario": sid, "config": trace.stem, "passed": valid, "orders": orders})
    if len(results) != 2 * len(expected):
        raise RuntimeError("Missing Full/Baseline bank-followup traces")
    report = {"results": results, "passed": all(row["passed"] for row in results)}
    (out / "order-outcomes.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(int(not report["passed"]))


if __name__ == "__main__":
    main()
