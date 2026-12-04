# -*- coding: utf-8 -*-
"""저장된 실행 결과에서 논문의 통과 건수를 다시 센다.

모델을 부르지 않고 측정 데이터도 읽지 않는다. 표준 라이브러리만 쓴다.
실행: python scripts/summarize_results.py   (저장소 최상위에서)
"""
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "phd_experiment" / "results"

# 논문 표기 순서와 조건 이름
CONDS = [
    ("A", "VEA_full"),
    ("C", "VEA_without_verifier"),
    ("D", "Previous_rule_system"),
    ("E", "End_to_end_LLM"),
    ("B", "VEA_compute_by_LLM"),
]

# 논문에 실린 값(주 실험). 다르면 종료 코드 1.
EXPECTED_NPR = {"A": 204, "C": 162, "D": 30, "E": 19, "B": 12}
EXPECTED_NA = {"A": 204, "C": 162, "D": 30, "E": 16, "B": 12}
EXPECTED_SUPP = {"A": 234, "C": 183, "D": 30, "E": 19, "B": 12}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def truthy(v):
    return str(v).strip().lower() in ("true", "1")


def npr_table(records):
    total, passed = collections.Counter(), collections.Counter()
    for r in records:
        total[r["condition"]] += 1
        passed[r["condition"]] += bool(r["npr_response"]["passed"])
    return total, passed


def main():
    ok = True
    recs = load_jsonl(RES / "supported_checkpoint.jsonl")
    keys = {(r["eq_id"], r["condition"], r["run_id"]) for r in recs}
    queries = {r["eq_id"] for r in recs}
    print("주 실험: 기록 %d건, 고유 키 %d, 질의 %d문" % (len(recs), len(keys), len(queries)))

    total, npr_pass = npr_table(recs)

    na_total, na_pass = collections.Counter(), collections.Counter()
    differ = []
    with open(RES / "main68_na_results.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            na_total[row["condition"]] += 1
            a, b = truthy(row["na_passed"]), truthy(row["npr_passed"])
            na_pass[row["condition"]] += a
            if a != b:
                differ.append((row["eq_id"], row["condition"], row["run_id"]))

    print()
    print("| 조건 | NPR 통과 | NA 통과 |")
    print("|---|---:|---:|")
    for label, name in CONDS:
        print("| %s (%s) | %d/%d | %d/%d |" % (label, name, npr_pass[name], total[name], na_pass[name], na_total[name]))
        ok &= npr_pass[name] == EXPECTED_NPR[label] and na_pass[name] == EXPECTED_NA[label] and total[name] == 204

    print()
    print("NA와 NPR의 판정이 다른 실행: %d건 %s" % (len(differ), sorted(differ)))

    # 조건 A: 오프라인 판정과 런타임 제공 여부
    a_recs = [r for r in recs if r["condition"] == "VEA_full"]
    blocked = [r for r in a_recs if (r.get("verify") or {}).get("blocked")]
    deliverable = len(a_recs) - len(blocked)
    print()
    print("조건 A: 저장된 후보 응답의 오프라인 판정 통과 %d/%d" % (npr_pass["VEA_full"], len(a_recs)))
    print("조건 A: 런타임 검증에서 차단되지 않아 제공 가능한 응답 %d/%d" % (deliverable, len(a_recs)))
    print("조건 A: 차단된 실행 %s" % sorted((r["eq_id"], r["run_id"]) for r in blocked))
    ok &= deliverable == 201 and len(blocked) == 3

    # 조건 A와 C의 실행 단위 비교
    c_by_key = {(r["eq_id"], r["run_id"]): r for r in recs if r["condition"] == "VEA_without_verifier"}
    a_only = sum(
        1 for r in a_recs
        if r["npr_response"]["passed"] and not c_by_key[(r["eq_id"], r["run_id"])]["npr_response"]["passed"]
    )
    c_fail_q = sorted({k[0] for k, r in c_by_key.items() if not r["npr_response"]["passed"]})
    print("조건 A는 통과하고 조건 C는 실패한 실행: %d건 (조건 C 실패 질의 %d문)" % (a_only, len(c_fail_q)))
    ok &= a_only == 42 and len(c_fail_q) == 14

    # 라우팅 경로
    src = collections.Counter((r["condition"], r.get("router_source")) for r in recs if r["condition"] in ("VEA_full", "VEA_without_verifier"))
    print("조건 A·C의 라우팅 경로: %s" % dict(src))

    # 보충 실험
    supp = load_jsonl(RES / "supplementary78_checkpoint.jsonl")
    s_total, s_pass = npr_table(supp)
    main_by_key = {(r["eq_id"], r["condition"], r["run_id"]): r for r in recs}
    same = sum(
        1 for r in supp
        if (r["eq_id"], r["condition"], r["run_id"]) in main_by_key
        and main_by_key[(r["eq_id"], r["condition"], r["run_id"])]["response"] == r["response"]
        and main_by_key[(r["eq_id"], r["condition"], r["run_id"])]["timestamp"] == r["timestamp"]
    )
    print()
    print("보충 실험: 기록 %d건, 질의 %d문, 주 실험과 같은 기록 %d건, 신규 %d건" % (len(supp), len({r["eq_id"] for r in supp}), same, len(supp) - same))
    print("| 조건 | NPR 통과 |")
    print("|---|---:|")
    for label, name in CONDS:
        print("| %s | %d/%d |" % (label, s_pass[name], s_total[name]))
        ok &= s_pass[name] == EXPECTED_SUPP[label]

    # 실행 시각(UTC)
    span = collections.defaultdict(list)
    for r in recs:
        span[r["condition"]].append(r["timestamp"][:16])
    print()
    print("주 실험 실행 시각(UTC):")
    for label, name in CONDS:
        print("  %s: %s ~ %s" % (label, min(span[name]), max(span[name])))

    print()
    print("논문의 값과 일치" if ok else "논문의 값과 다름")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
