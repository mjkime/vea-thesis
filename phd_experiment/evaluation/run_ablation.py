"""Ablation 러너 — 조건 A~E × 질의 × 반복 (§6·§7).

이번 세션(§7.0) 범위: 조건 A(VEA_full)·C(VEA_without_verifier) × 스모크 6질의 × 1회.
B/D/E(legacy adapter 경유)는 다음 세션 wiring.

운영(§7.1):
- 체크포인트·resume: 매 (질의×조건×반복) 완료 시 JSONL append, 재시작 시 완료분 skip.
- 결과 CSV 의 condition 열은 canonical 명칭(Condition.value) 사용(§6 명칭 고정).
- 결정성: seed 고정(config). 진행률·경과 stdout 출력.

NPR 기록: npr_compute(compute vs GT, 항상 exact 기대) + npr_response(응답수치 vs GT).
A vs C 의 npr_response 차이가 Verifier 필연성(§9 ③) 실증.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from phd_experiment import config
from phd_experiment.config import Condition
from phd_experiment.adapters import legacy_previous_system as legacy
from phd_experiment.evaluation import compute_gt, npr as npr_mod
from phd_experiment.vea import (
    compute_engine as ce,
    query_router as qr,
    response_synthesizer as rs,
    verifier as vf,
)

_OUT_DIR = config._REPO_ROOT / "phd_experiment" / "results"
_CKPT = _OUT_DIR / "smoke_checkpoint.jsonl"
_CSV = _OUT_DIR / "smoke_results.csv"

SMOKE_CONDITIONS = [Condition.A, Condition.B, Condition.C, Condition.D, Condition.E]  # A/C 신규 vea, B/D/E legacy.

# 확장 ablation 대표 30문 (SS·CA·RA·SE × 대기질·에너지·수질 × 다양한 연산).
EXTENDED_EQ_IDS = [
    # --- 1차 15문 ---
    "EQ001", "EQ081", "EQ041", "EQ046", "EQ087",   # SS
    "EQ011", "EQ092", "EQ052", "EQ019", "EQ012",   # CA
    "EQ031", "EQ111", "EQ071",                       # RA
    "EQ021", "EQ024",                                 # SE(대기질)
    # --- 2차 15문 확장 ---
    "EQ004", "EQ008", "EQ009", "EQ082", "EQ090",   # SS (std·Benzene·pH·주택·농사)
    "EQ043", "EQ050", "EQ042",                       # SS 수질 (mean·max·count)
    "EQ013", "EQ015", "EQ094", "EQ053",             # CA (topk·argmin·비교·수질topk)
    "EQ032", "EQ034", "EQ113",                       # RA (corr·부호·부호)
]
_EXT_CKPT = _OUT_DIR / "extended_checkpoint.jsonl"
_EXT_CSV = _OUT_DIR / "extended_results.csv"


_TIER_RANK = {"none": 0, "dir": 1, "approx": 2, "exact": 3}


def _response_npr(response: str, gt_report_values: list, npr_match: str) -> dict:
    """응답 수치가 GT 핵심 수치(report_values)를 **모두** 요구 tier 로 담았는지 병기 판정."""
    nums = vf.extract_numbers(response)
    required = npr_match
    req_rank = _TIER_RANK[required]
    details, all_pass, worst = [], True, _TIER_RANK["exact"]
    for gtv in gt_report_values:
        gtv = float(gtv)
        best_tier, best_val = "none", None
        for n in nums:
            r = npr_mod.evaluate(n, gtv, npr_match)
            t = "exact" if r.exact else "approx" if r.approx else "dir" if r.dir else "none"
            if _TIER_RANK[t] > _TIER_RANK[best_tier]:
                best_tier, best_val = t, n
        ok = _TIER_RANK[best_tier] >= req_rank and best_tier != "none"
        all_pass = all_pass and ok
        worst = min(worst, _TIER_RANK[best_tier])
        details.append({"expected": gtv, "matched": best_val, "tier": best_tier, "passed": ok})
    worst_tier = next(k for k, v in _TIER_RANK.items() if v == worst)
    return {"passed": all_pass, "tier": worst_tier, "required_tier": required,
            "exact": worst_tier == "exact", "approx": _TIER_RANK[worst_tier] >= 2,
            "dir": _TIER_RANK[worst_tier] >= 1, "details": details}


def _load_completed(ckpt=None) -> set[tuple[str, str, int]]:
    ckpt = ckpt or _CKPT
    done = set()
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["eq_id"], r["condition"], r["run_id"]))
    return done


def run_cell(eq_id: str, condition: Condition, run_id: int,
             query: str, npr_match: str, unit: str, gt_value: float,
             gt_report_values: list, query_meta: dict) -> dict:
    """단일 (질의×조건×반복) 실행. A/C=신규 vea, D/E=legacy adapter."""
    t0 = time.time()
    base = {
        "eq_id": eq_id, "condition": condition.value, "run_id": run_id,
        "query": query, "npr_match": npr_match, "gt_value": gt_value,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if condition in config.CONDITIONS_LEGACY:
        return _run_legacy(base, condition, query, query_meta, npr_match, gt_report_values, t0)
    return _run_new(base, condition, query, npr_match, unit, gt_value, gt_report_values, t0)


def _run_new(base: dict, condition: Condition, query: str, npr_match: str,
             unit: str, gt_value: float, gt_report_values: list, t0: float) -> dict:
    """신규 VEA 파이프라인(A/C): route → compute → synthesize → (verify)."""
    verifier_on = config.VERIFIER_ENABLED[condition]
    decision = qr.route(query)
    rec = {**base, "router_source": decision.source, "rejected": decision.rejected,
           "verifier_on": verifier_on}
    if decision.rejected or decision.request is None:
        rec.update({"status": "rejected", "reason": decision.reason,
                    "elapsed_s": round(time.time() - t0, 2)})
        return rec

    comp = ce.compute(decision.request)
    rec["compute_value"] = comp.get("value")
    rec["npr_compute"] = npr_mod.evaluate(comp["value"], gt_value, npr_match).as_dict()

    response = rs.synthesize(query, comp, unit=unit)
    verify_info = None
    if verifier_on:
        vr = vf.verify(response, comp, npr_match)
        if vr.regenerate:
            response = rs.synthesize(query, comp, unit=unit, regenerate=True)
            vr = vf.verify(response, comp, npr_match)
        verify_info = vr.as_dict()

    rec.update({
        "status": "ok", "response": response, "verify": verify_info,
        "npr_response": _response_npr(response, gt_report_values, npr_match),
        "elapsed_s": round(time.time() - t0, 2),
    })
    return rec


def _run_legacy(base: dict, condition: Condition, query: str, query_meta: dict,
                npr_match: str, gt_report_values: list, t0: float) -> dict:
    """비교군(D/E): legacy adapter 경유. verifier 미적용(legacy 그대로 평가)."""
    rec = {**base, "router_source": "legacy", "rejected": False, "verifier_on": False,
           "compute_value": None, "npr_compute": None, "verify": None}
    try:
        lr = legacy.run_condition(condition, query, query_meta)
        response = lr.get("response", "") or ""
        rec.update({
            "status": "ok", "response": response, "legacy_meta": lr.get("metadata"),
            "npr_response": _response_npr(response, gt_report_values, npr_match),
            "elapsed_s": round(time.time() - t0, 2),
        })
    except NotImplementedError as e:
        rec.update({"status": "skipped", "reason": str(e), "elapsed_s": round(time.time() - t0, 2)})
    except Exception as e:  # noqa: BLE001 — 해당 셀만 error, 전체 중단 금지(§7.1)
        rec.update({"status": "error", "reason": f"{type(e).__name__}: {e}",
                    "elapsed_s": round(time.time() - t0, 2)})
    return rec


def run_smoke(conditions=None, repeats=None, eq_ids=None, ckpt=None) -> list[dict]:
    conditions = conditions or SMOKE_CONDITIONS
    repeats = repeats or config.SMOKE_N_REPEATS
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    eq_ids = eq_ids or compute_gt.SMOKE_EQ_IDS
    ckpt = ckpt or _CKPT
    gt = compute_gt.compute(eq_ids)
    meta = compute_gt.load_query_meta()
    completed = _load_completed(ckpt)

    total = len(eq_ids) * len(conditions) * repeats
    done_n = 0
    results: list[dict] = []
    print(f"[ablation] 스모크런 시작: {len(eq_ids)}질의 × {len(conditions)}조건 × {repeats}회 = {total}셀")
    print(f"[ablation] 조건(canonical): {[c.value for c in conditions]}  (완료분 {len(completed)}건 skip)")

    for eq in eq_ids:
        g = gt.get(eq, {})
        if g.get("gt_status") != "computed":
            print(f"  [skip] {eq}: GT {g.get('gt_status')} (NPR 채점 불가)")
            continue
        q = meta[eq]["query_text"]; nm = meta[eq]["npr_match"]; unit = meta[eq]["gt_unit"]
        qmeta = {**meta[eq], "eq_id": eq}   # adapter(D/E)용 target_metric 등 포함
        for cond in conditions:
            for run_id in range(1, repeats + 1):
                done_n += 1
                key = (eq, cond.value, run_id)
                if key in completed:
                    print(f"  [{done_n}/{total}] {eq} {cond.value} r{run_id} — skip(완료)")
                    continue
                rvs = g.get("report_values") or [g["value"]]
                rec = run_cell(eq, cond, run_id, q, nm, unit, float(g["value"]), rvs, qmeta)
                with ckpt.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                results.append(rec)
                nr = rec.get("npr_response", {})
                print(f"  [{done_n}/{total}] {eq} {cond.value} r{run_id} "
                      f"src={rec.get('router_source')} status={rec.get('status')} "
                      f"npr_resp_pass={nr.get('passed')} ({rec.get('elapsed_s')}s)")
    return results


def write_csv(ckpt=None, csv_path=None) -> None:
    """체크포인트 → 평탄화 CSV (condition 은 canonical 명칭)."""
    ckpt = ckpt or _CKPT
    csv_path = csv_path or _CSV
    if not ckpt.exists():
        print("[ablation] 체크포인트 없음")
        return
    raw = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
    # (eq, condition, run_id) 중복 제거(동시 실행 append 대비, 값은 결정적이라 last 유지 안전)
    _ded = {(r["eq_id"], r["condition"], r["run_id"]): r for r in raw}
    rows = list(_ded.values())
    cols = ["eq_id", "condition", "run_id", "npr_match", "router_source", "rejected",
            "verifier_on", "status", "gt_value", "compute_value",
            "npr_compute_passed", "npr_response_passed", "npr_response_tier",
            "verify_passed", "elapsed_s"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            nr = r.get("npr_response") or {}
            nc = r.get("npr_compute") or {}
            vv = r.get("verify") or {}
            tier = nr.get("tier", "none")
            w.writerow({
                "eq_id": r["eq_id"], "condition": r["condition"], "run_id": r["run_id"],
                "npr_match": r.get("npr_match"), "router_source": r.get("router_source"),
                "rejected": r.get("rejected"), "verifier_on": r.get("verifier_on"),
                "status": r.get("status"), "gt_value": r.get("gt_value"),
                "compute_value": r.get("compute_value"),
                "npr_compute_passed": nc.get("passed"),
                "npr_response_passed": nr.get("passed"), "npr_response_tier": tier,
                "verify_passed": vv.get("passed"), "elapsed_s": r.get("elapsed_s"),
            })
    print(f"[ablation] CSV → {csv_path}")


def run_extended(repeats: int = 3) -> list[dict]:
    """확장 ablation: 15문 × 5조건 × repeats회 (별도 체크포인트/CSV).

    A/C 계산은 결정적 → 반복 불변. B/D/E·synthesizer 의 반복 변동(일관성)을 측정.
    """
    res = run_smoke(eq_ids=EXTENDED_EQ_IDS, ckpt=_EXT_CKPT, repeats=repeats)
    write_csv(ckpt=_EXT_CKPT, csv_path=_EXT_CSV)
    return res


# === 본 논문 핵심 실험(FROZEN) ===
# single compute boundary 기준 68문 ablation 이 확정된 핵심 실험이다(A 100%·C 79.4%·D·E·B).
# 결과는 supported_results.csv 에 동결. 아래 L2_SUPPORTED_EQ_IDS 확장(78)은 **보충(supplementary)**
# 커버리지이며 핵심 실험 수치를 대체하지 않는다. CORE_68 로 68문 집합을 별도 보존.
CORE_68_EQ_IDS = [
    "EQ001", "EQ002", "EQ003", "EQ004", "EQ005", "EQ006", "EQ007", "EQ008",
    "EQ009", "EQ010", "EQ011", "EQ012", "EQ013", "EQ014", "EQ015", "EQ016",
    "EQ017", "EQ018", "EQ019", "EQ020", "EQ021", "EQ022", "EQ023", "EQ024",
    "EQ025", "EQ026", "EQ027", "EQ028", "EQ029", "EQ030", "EQ031", "EQ032",
    "EQ033", "EQ034", "EQ035", "EQ041", "EQ042", "EQ043", "EQ044", "EQ045",
    "EQ046", "EQ047", "EQ050", "EQ051", "EQ052", "EQ053", "EQ055", "EQ071",
    "EQ074", "EQ075", "EQ081", "EQ082", "EQ083", "EQ084", "EQ087", "EQ088",
    "EQ089", "EQ090", "EQ091", "EQ092", "EQ093", "EQ094", "EQ095", "EQ097",
    "EQ098", "EQ111", "EQ112", "EQ113",
]

# L2 라이브 경로가 GT 와 일치하는 현재 커버리지 78문(2026-07-06 비-MQ 10문 편입, 결정적 dry-run 검증).
# CORE_68 + 비-MQ 10(EQ048·049 구어체·EQ057·072·085·086·096·099·100·115 복합 단일산출). 기존 68 회귀 0.
# 미포함: MQ 12(단일 compute 경계 밖) + 에너지 SE 5(EQ103·105·106·108·110, GT 산출됨·라우팅 미편입).
L2_SUPPORTED_EQ_IDS = [
    "EQ001", "EQ002", "EQ003", "EQ004", "EQ005", "EQ006", "EQ007", "EQ008",
    "EQ009", "EQ010", "EQ011", "EQ012", "EQ013", "EQ014", "EQ015", "EQ016",
    "EQ017", "EQ018", "EQ019", "EQ020", "EQ021", "EQ022", "EQ023", "EQ024",
    "EQ025", "EQ026", "EQ027", "EQ028", "EQ029", "EQ030", "EQ031", "EQ032",
    "EQ033", "EQ034", "EQ035", "EQ041", "EQ042", "EQ043", "EQ044", "EQ045",
    "EQ046", "EQ047", "EQ048", "EQ049", "EQ050", "EQ051", "EQ052", "EQ053",
    "EQ055", "EQ057", "EQ071", "EQ072", "EQ074", "EQ075", "EQ081", "EQ082",
    "EQ083", "EQ084", "EQ085", "EQ086", "EQ087", "EQ088", "EQ089", "EQ090",
    "EQ091", "EQ092", "EQ093", "EQ094", "EQ095", "EQ096", "EQ097", "EQ098",
    "EQ099", "EQ100", "EQ111", "EQ112", "EQ113", "EQ115",
]

_SUP_CKPT = _OUT_DIR / "supported_checkpoint.jsonl"
_SUP_CSV = _OUT_DIR / "supported_results.csv"
_SUP40_CKPT = _OUT_DIR / "supported40_checkpoint.jsonl"   # 40문 실행분(시드 소스)

_SUP78_CKPT = _OUT_DIR / "supplementary78_checkpoint.jsonl"
_SUP78_CSV = _OUT_DIR / "supplementary78_results.csv"

_FULL_CKPT = _OUT_DIR / "full_checkpoint.jsonl"
_FULL_CSV = _OUT_DIR / "full_results.csv"

# 모델2(gpt-4o-mini) 비교 — 핵심 68문. B(PoT)는 R1로 제외(legacy openai codegen 미구현).
_M2_CKPT = _OUT_DIR / "model2_gpt4omini_full_checkpoint.jsonl"
_M2_CSV = _OUT_DIR / "model2_gpt4omini_full_results.csv"
MODEL2_CONDITIONS = [Condition.A, Condition.C, Condition.D, Condition.E]


def run_model2(repeats: int = 1, eq_ids=None) -> list[dict]:
    """모델2(gpt-4o-mini) 비교 — 구조 일반성 검증(모델 우열 아님).

    - A/C: synthesizer(L4)만 gpt-4o-mini (계산 L2·verifier L5 결정적 불변).
    - D/E: legacy BASELINE/GPT_STANDALONE(chatgpt_client) — legacy 무수정.
    - B: R1로 제외(MODEL2_CONDITIONS 에서 배제).
    - 출력은 model2_gpt4omini_full_results.csv **전용**. 핵심 supported_results.csv 무손상.
    """
    from phd_experiment.vea import llm_client
    eq_ids = eq_ids or CORE_68_EQ_IDS
    llm_client.set_backend("openai")
    legacy.USE_GPT = True
    try:
        res = run_smoke(eq_ids=eq_ids, conditions=MODEL2_CONDITIONS,
                        ckpt=_M2_CKPT, repeats=repeats)
        write_csv(ckpt=_M2_CKPT, csv_path=_M2_CSV)
    finally:
        llm_client.set_backend("ollama")   # 원복(다른 실행 오염 방지)
        legacy.USE_GPT = False
    return res


def run_supplementary(repeats: int = 3) -> list[dict]:
    """보충(supplementary) 78문 ablation — **핵심 68 결과와 분리** 저장.

    - 핵심 supported_checkpoint(68문·동결)를 **복사**하여 시드 → 68 셀 재사용, 신규 10문(150셀)만 실행.
    - 출력은 supplementary78_results.csv **전용**. 핵심 supported_results.csv/checkpoint 는 읽기만(무손상).
    - 논문 메인 결과는 68문 기준 유지. 78문은 보충 분석으로만 사용.
    """
    import shutil
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not _SUP78_CKPT.exists():
        if not _SUP_CKPT.exists():
            raise RuntimeError("[ablation] 핵심 supported_checkpoint 없음 — 68문 실행 선행 필요.")
        shutil.copyfile(_SUP_CKPT, _SUP78_CKPT)   # 핵심 체크포인트는 원본 무손상(복사본에 append)
        n = sum(1 for l in _SUP78_CKPT.read_text(encoding="utf-8").splitlines() if l.strip())
        print(f"[ablation] 핵심 68 체크포인트 복사 → supplementary78 ({n}셀 재사용, 신규 10문만 실행)")
    res = run_smoke(eq_ids=L2_SUPPORTED_EQ_IDS, ckpt=_SUP78_CKPT, repeats=repeats)
    write_csv(ckpt=_SUP78_CKPT, csv_path=_SUP78_CSV)
    return res


def run_supported(repeats: int = 3) -> list[dict]:
    """L2 검증된 68문 × 5조건 × repeats회. 이전 40문 체크포인트로 시드(완료 재사용).

    A/C=신규 vea(로컬 Ollama), B/D/E=legacy adapter(로컬 Ollama) — API 비용 0.
    체크포인트 append/resume(§7.1). 전 조건 A-compute 가 GT 와 일치(정직한 A 성능).
    """
    import shutil
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not _SUP_CKPT.exists():
        seed = _SUP40_CKPT if _SUP40_CKPT.exists() else (_EXT_CKPT if _EXT_CKPT.exists() else None)
        if seed:
            shutil.copyfile(seed, _SUP_CKPT)
            n = sum(1 for l in _SUP_CKPT.read_text(encoding="utf-8").splitlines() if l.strip())
            print(f"[ablation] {seed.name} 시드 → supported_checkpoint ({n}셀 재사용)")
    res = run_smoke(eq_ids=L2_SUPPORTED_EQ_IDS, ckpt=_SUP_CKPT, repeats=repeats)
    write_csv(ckpt=_SUP_CKPT, csv_path=_SUP_CSV)
    return res


def run_full(repeats: int = 3) -> list[dict]:
    """90문(computed) × 5조건 × repeats회. GT pending 30문은 run_smoke 가 자동 skip.

    - full_checkpoint 를 extended_checkpoint 로 **시드**하여 이미 끝난 30문(450셀) 재실행 회피.
    - 전 조건 로컬 Ollama(8B) — API 비용 0, 제약은 VRAM·시간(순차, seed42/temp0).
    - 체크포인트 append/resume(§7.1): 중단해도 재시작 시 완료분 skip.
    """
    import shutil
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not _FULL_CKPT.exists() and _EXT_CKPT.exists():
        shutil.copyfile(_EXT_CKPT, _FULL_CKPT)
        n = sum(1 for l in _FULL_CKPT.read_text(encoding="utf-8").splitlines() if l.strip())
        print(f"[ablation] extended_checkpoint 시드 → full_checkpoint ({n}셀 재사용)")
    res = run_smoke(eq_ids=compute_gt.FULL_EQ_IDS, ckpt=_FULL_CKPT, repeats=repeats)
    write_csv(ckpt=_FULL_CKPT, csv_path=_FULL_CSV)
    return res


def main() -> int:
    import sys
    reps = 3
    for a in sys.argv:
        if a.startswith("--repeats="):
            reps = int(a.split("=")[1])
    if "--model2" in sys.argv:
        run_model2(repeats=reps)
    elif "--supplementary" in sys.argv:
        run_supplementary(repeats=reps)
    elif "--supported" in sys.argv:
        run_supported(repeats=reps)
    elif "--full" in sys.argv:
        run_full(repeats=reps)
    elif "--extended" in sys.argv:
        run_extended(repeats=reps)
    else:
        run_smoke()
        write_csv()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
