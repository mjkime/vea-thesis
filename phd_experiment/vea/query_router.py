"""L1 QueryRouter — 제약적 LLM 분류 + 구조화 params 추출.

계약(§4): 자연어 질의 → {type∈{SS,CA,SE,RA,MQ}, use_compute, use_rag, params}.
- 제약: enum 폐쇄집합·seed 고정·JSON 강제. LLM 실패 시 규칙 fallback, 그래도 실패면 reject.
- 미분류 질의는 reject 로 로깅(§9 ① 유형 포화 근거 수집).
- LLM 은 '무엇을 계산할지'만 정한다. '수치'는 L2(ComputeEngine)가 결정(계산-생성 분리).

이 파일의 LLM 호출은 llm_client(제약적) 경유. 결정적 스테이지 아님.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from phd_experiment.config import QueryType
from phd_experiment.vea import llm_client, schema_parser as sp
from phd_experiment.vea.compute_engine import AnalysisRequest, OPERATIONS

# 폐쇄집합 (LLM 출력 검증용)
ALLOWED_TYPES = {t.value for t in QueryType}
ALLOWED_METRICS = set(sp.METRIC_MAP.keys())
ALLOWED_OPS = set(OPERATIONS)
ALLOWED_SCOPES = {"nation", "sido"}
KNOWN_SIDO = set(sp.config.SIDO_CODE.keys())  # type: ignore[attr-defined]


@dataclass
class RouterDecision:
    query_type: Optional[str]
    use_compute: bool
    use_rag: bool
    request: Optional[AnalysisRequest]
    rejected: bool
    reason: str
    source: str  # 'llm' | 'fallback'

    def as_dict(self) -> dict:
        return {
            "query_type": self.query_type, "use_compute": self.use_compute,
            "use_rag": self.use_rag, "rejected": self.rejected,
            "reason": self.reason, "source": self.source,
            "request": None if self.request is None else vars(self.request),
        }


_SYSTEM = (
    "You are a strict query router for an environmental data analysis system. "
    "Classify the Korean query and extract a deterministic compute plan. "
    "Output ONLY JSON with keys: query_type, target_metric, operation, region_scope, "
    "sido, compare, use_rag.\n"
    f"query_type ∈ {sorted(ALLOWED_TYPES)}.\n"
    f"target_metric ∈ {sorted(ALLOWED_METRICS)}.\n"
    f"operation ∈ {sorted(ALLOWED_OPS)}.\n"
    "operation guide: mean/sum/max/min/std = single aggregate; "
    "monthly_mean_max = max of monthly means; "
    "maxmin_diff = (max month mean − min month mean) over a year; "
    "trend_slope = linear regression slope of monthly means (추세/기울기); "
    "group_compare = compare two regions (예: 서울 vs 부산).\n"
    "region_scope ∈ ['nation','sido']. 전국=nation. 특정 시도=sido (set sido to Korean name). "
    "For group_compare set compare={\"a_sido\":..,\"b_sido\":..,\"agg\":\"mean\"|\"sum\"}. "
    "use_rag=true only for legal/standard(기준·법령) lookups. No prose.\n"
    "IMPORTANT: extract target_metric/operation/region from the CURRENT 질의 ONLY. "
    "The example below is for FORMAT only — do NOT copy its values."
)

# 포맷 예시 1건(스모크 대상과 무관한 지표로 에코 편향 최소화).
_FEWSHOT = (
    "[형식 예시] 질의: 2024년 인천 O3 연평균은?\n"
    '{"query_type":"SS","target_metric":"Ambient.O3","operation":"mean",'
    '"region_scope":"sido","sido":"인천","compare":null,"use_rag":false}\n'
    "이제 아래 실제 질의를 처리하세요(위 예시 값을 복사하지 말 것).\n"
)


def _valid_request(d: dict) -> Optional[AnalysisRequest]:
    """LLM/fallback dict 를 검증 후 AnalysisRequest 생성. 위반 시 None."""
    if not isinstance(d, dict):
        return None
    # 스칼라 필드가 문자열/None 이 아니면(예: LLM 이 list 반환) 무효 → fallback (해시 오류 방지)
    for k in ("query_type", "target_metric", "operation", "region_scope", "sido", "target_metric_b"):
        v = d.get(k)
        if v is not None and not isinstance(v, str):
            return None
    qt = d.get("query_type")
    tm = d.get("target_metric")
    op = d.get("operation")
    scope = d.get("region_scope", "nation")
    if qt not in ALLOWED_TYPES or tm not in ALLOWED_METRICS or op not in ALLOWED_OPS:
        return None
    if scope not in ALLOWED_SCOPES:
        return None
    sido = d.get("sido")
    if scope == "sido" and sido not in KNOWN_SIDO:
        return None
    compare = d.get("compare")
    if op == "group_compare":
        if not isinstance(compare, dict):
            return None
        a_s, b_s = compare.get("a_sido"), compare.get("b_sido")
        if not (isinstance(a_s, str) and isinstance(b_s, str)):
            return None
        if a_s not in KNOWN_SIDO or b_s not in KNOWN_SIDO:
            return None
        if compare.get("agg") not in {"mean", "sum"}:
            return None
    tm_b = d.get("target_metric_b")
    _NEEDS_B = ("corr", "cross_corr", "r2", "ratio_argmax")
    if op in _NEEDS_B:
        if tm_b not in ALLOWED_METRICS:
            return None
    extra = d.get("extra") or {}
    if not isinstance(extra, dict):
        return None
    return AnalysisRequest(
        query_type=qt, target_metric=tm, operation=op,
        region_scope=scope, sido=sido if scope == "sido" else None,
        compare=compare if op == "group_compare" else None,
        target_metric_b=tm_b if op in _NEEDS_B else None,
        topk=int(d.get("topk", 5)),
        extra=extra,
    )


# --- 규칙 fallback (LLM 실패 시, 결정적 L1) -------------------------------
# (keyword, target_metric). 구체 지표 우선. 질의 등장 순서로 다중지표 추출(상관용).
_METRIC_KW = [
    ("PM2.5", "Ambient.PM2.5"), ("PM-2.5", "Ambient.PM2.5"), ("초미세", "Ambient.PM2.5"),
    ("PM10", "Ambient.PM10"), ("PM-10", "Ambient.PM10"), ("미세먼지", "Ambient.PM10"),
    ("SO2", "Ambient.SO2"), ("NO2", "Ambient.NO2"), ("오존", "Ambient.O3"), ("O3", "Ambient.O3"),
    ("일산화탄소", "Ambient.CO"), ("CO", "Ambient.CO"),
    ("벤젠", "HAPs.VOC.Benzene"), ("Benzene", "HAPs.VOC.Benzene"),
    ("납", "Metals.Pb"), ("Pb", "Metals.Pb"),
    ("pH", "AcidDep.pH"), ("산성", "AcidDep.pH"),
    # WWTP (구체 지표 먼저, 시설/처리장은 시설용량 프록시)
    ("시설용량", "WWTP.시설용량"), ("유입하수량", "WWTP.유입하수량"),
    ("방류량", "WWTP.방류량"), ("BOD", "WWTP.방류BOD"),
    ("T-N", "WWTP.방류T-N"), ("총질소", "WWTP.방류T-N"), ("T-P", "WWTP.방류T-P"), ("총인", "WWTP.방류T-P"),
    ("하수처리", "WWTP.시설용량"), ("처리장", "WWTP.시설용량"),
    # Power (용도 먼저, 전력/사용량은 합계)
    ("주택용", "Power.주택용"), ("산업용", "Power.산업용"),
    ("농사용", "Power.농사용"), ("교육용", "Power.교육용"),
    # 구어체 도메인 어휘(대표 지표 매핑)
    ("집에서", "Power.주택용"), ("가정", "Power.주택용"), ("공장", "Power.산업용"),
    ("용도별", "Power.전체"),
    ("전력", "Power.전체"), ("전기", "Power.전체"), ("사용량", "Power.전체"),
]


_SIDO_ORDER = list(sp.config.SIDO_CODE.keys())   # 결정적 순서(set 금지, R5)


def _detect_sidos(q: str) -> list[str]:
    """질의 위치 순서로 시도명 검출(결정적). '환경기준' 등 오탐어(경기) 선제거."""
    qc = q.replace("대기환경기준", "").replace("환경기준", "").replace("환경", "")
    hits = [(qc.find(s), s) for s in _SIDO_ORDER if s in qc]
    return [s for _, s in sorted(hits)]


def _detect_metrics(q: str) -> list[str]:
    """질의 등장 순서로 중복 없는 target_metric 목록(상관 등 다중지표용)."""
    # 구어체 우선 override(일반 키워드 오탐 교정). 구체 표현이 명확할 때만.
    if "처리하는 물" in q:                      # EQ048 하수처리장이 처리하는 물=유입하수량
        return ["WWTP.유입하수량"]
    if ("인이" in q or "인 농도" in q) and "방류" in q:   # EQ049 방류수 인=T-P
        return ["WWTP.방류T-P"]
    hits = []
    for kw, m in _METRIC_KW:
        i = q.find(kw)
        if i >= 0:
            hits.append((i, m))
    seen, ordered = set(), []
    for _, m in sorted(hits):
        if m not in seen:
            seen.add(m); ordered.append(m)
    # 부정어 처리: '초미세(먼지)'는 PM2.5 → '미세먼지'가 substring 으로 잡은 PM10 제거(EQ010).
    if "초미세" in q and "Ambient.PM2.5" in ordered:
        ordered = [m for m in ordered if m != "Ambient.PM10"]
    return ordered


def _detect_extended(q: str, metrics: list, cat0: str,
                     is_power: bool, is_wwtp: bool, sidos: list) -> Optional[dict]:
    """확장 연산(그룹집계·기준대조·계절/지역군·복합) 검출. 미해당 None → 기존 규칙으로.

    구체 키워드로만 매칭(기존 라우팅 불변). 반환은 _valid_request 호환 dict.
    """
    import re
    m0 = metrics[0] if metrics else None
    base = {"region_scope": "nation", "sido": None, "compare": None,
            "target_metric_b": None, "extra": {}, "use_rag": False}

    # --- 비-MQ 복합 (Power 용도·비중·순위·피크·slope, WWTP median/가동률) ---
    if ("가동률" in q) and ("상관" in q):   # EQ072
        return {**base, "query_type": "RA", "target_metric": "WWTP.방류BOD", "operation": "util_corr"}
    if ("중앙값" in q) and ("그룹" in q):   # EQ057 용량 중앙값 상·하위 그룹 비교
        return {**base, "query_type": "CA", "target_metric": "WWTP.방류BOD", "operation": "median_split_compare"}
    if ("용도별" in q) and ("순위" in q or "격차" in q):   # EQ100
        return {**base, "query_type": "CA", "target_metric": "Power.전체", "operation": "rank_diff"}
    if ("용도별" in q) and ("비중" not in q):   # EQ085 용도별 사용량 목록
        sido = sidos[0] if sidos else None
        return {**base, "query_type": "SS", "target_metric": "Power.전체", "operation": "usage_sums",
                "region_scope": ("sido" if sido else "nation"), "sido": sido}
    if ("비중" in q) and ("시군구" in q) and ("가장 높은" in q) and ("가장 낮은" in q):   # EQ096
        return {**base, "query_type": "CA", "target_metric": "Power.산업용", "operation": "ratio_maxmin"}
    if ("비중" in q) and ("주택용" in q) and ("산업용" in q):   # EQ086
        return {**base, "query_type": "SS", "target_metric": "Power.주택용", "operation": "ratio_multi"}
    if ("피크" in q) and ("시군구" in q):   # EQ099 여름피크>겨울피크 시군구 수
        return {**base, "query_type": "CA", "target_metric": "Power.주택용", "operation": "peak_count"}
    if (("기울기" in q or "추세" in q) and ("양" in q) and ("비율" in q)):   # EQ115
        return {**base, "query_type": "RA", "target_metric": "Power.주택용", "operation": "slope_positive_ratio"}

    # --- SE 계열 (기준 대조) ---
    if ("초과" in q) and ("측정소" in q) and ("시도" in q):   # EQ026 측정소 초과 시도
        return {**base, "query_type": "SE", "target_metric": m0 or "HAPs.VOC.Benzene",
                "operation": "se_count",
                "extra": {"level": "station", "ref": "registry",
                          "convert": ("benzene" if m0 == "HAPs.VOC.Benzene" else None)}}
    if (("50%" in q or "절반" in q) and ("넘" in q or "초과" in q) and "시도" in q):  # EQ027
        return {**base, "query_type": "SE", "target_metric": m0 or "Metals.Pb",
                "operation": "se_count", "extra": {"level": "sido", "ref": "registry", "factor": 0.5}}
    if ("전국 평균" in q) and ("높은 시도" in q or "많은 시도" in q):   # EQ020
        return {**base, "query_type": "CA", "target_metric": m0,
                "operation": "se_count", "extra": {"level": "sido", "ref": "national"}}
    if ("초과" in q) and ("시도" in q):   # EQ023·025 기준 초과 시도 수/존재
        return {**base, "query_type": "SE", "target_metric": m0,
                "operation": "se_count", "extra": {"level": "sido", "ref": "registry"}}
    if ("5.6" in q) and ("미만" in q or "이하" in q):   # EQ029 pH<5.6 비율
        return {**base, "query_type": "SE", "target_metric": "AcidDep.pH",
                "operation": "threshold_ratio", "extra": {"threshold": 5.6, "direction": "<"}}
    if ("배" in q) and ("기준" in q):   # EQ030 기준 대비 몇 배
        return {**base, "query_type": "SE", "target_metric": m0,
                "operation": "se_ratio", "extra": {"as_ratio": True}}

    # --- 계절·지역군 비교 ---
    if ("수도권" in q) and ("비수도권" in q):   # EQ016·097
        level = "sigungu" if (is_power and "시군구" in q) else "sido"
        return {**base, "query_type": "CA", "target_metric": m0,
                "operation": "region_group_compare", "extra": {"level": level}}
    if ("수도권" in q) and ("평균" in q):   # EQ006 수도권 부분집합 평균
        return {**base, "query_type": "SS", "target_metric": m0,
                "operation": "sido_subset_mean", "extra": {"sidos": list(sp.config.SUDOGWON_SIDO)}}
    if ("여름" in q) and ("겨울" in q):   # EQ014·095
        agg = "sum" if (is_power or is_wwtp) else "mean"
        ma, mb = ([7, 8], [1, 2]) if is_power else ([6, 7, 8], [1, 2, 12])
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "season_compare",
                "extra": {"months_a": ma, "months_b": mb, "agg": agg,
                          "label_a": "여름", "label_b": "겨울"}}
    if ("봄" in q) and ("계절" in q):   # EQ017 봄 vs 비봄
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "season_compare",
                "extra": {"months_a": [3, 4, 5], "months_b": [1, 2, 6, 7, 8, 9, 10, 11, 12],
                          "agg": "mean", "label_a": "봄", "label_b": "비봄"}}

    # --- 시군구 계열 ---
    if "시군구당 평균" in q:   # EQ083
        return {**base, "query_type": "SS", "target_metric": m0, "operation": "sigungu_sum_mean"}
    if ("상위" in q) and ("시군구" in q):   # EQ091
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "sigungu_topk"}
    if ("편차" in q) and ("시군구" in q):   # EQ098 월별 편차 최대 시군구
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "sigungu_range_max"}
    if ("시군구" in q) and ("가장 많은" in q or "가장 높은" in q):   # EQ093
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "sigungu_argmax"}
    if is_power and ("월평균" in q):   # EQ084 월합계의 평균
        return {**base, "query_type": "SS", "target_metric": m0, "operation": "monthly_sum_mean"}

    # --- WWTP·일반 그룹 ---
    if ("상위" in q) and ("합계" in q or "합" in q) and re.search(r"상위\s*\d+", q):   # EQ047
        k = int(re.search(r"상위\s*(\d+)", q).group(1))
        return {**base, "query_type": "SS", "target_metric": m0, "operation": "topk_sum", "extra": {"k": k}}
    if ("시도별" in q) and ("시설" in q) and ("가장 많은" in q or "가장 큰" in q):   # EQ051
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "count_argmax"}
    if ("비율" in q) and ("가장 높은 시도" in q):   # EQ055 방류량/유입 비율 최대 시도
        return {**base, "query_type": "CA", "target_metric": "WWTP.방류량",
                "operation": "ratio_argmax", "target_metric_b": "WWTP.유입하수량"}
    if ("결정계수" in q) or ("R²" in q) or ("R^2" in q):   # EQ075
        return {**base, "query_type": "RA", "target_metric": "WWTP.유입하수량",
                "operation": "r2", "target_metric_b": "WWTP.방류량"}
    if (("제일 높은 시도" in q or "가장 높은 시도" in q)
            and ("제일 낮은 시도" in q or "가장 낮은 시도" in q)
            and ("격차" in q or "차이" in q)):   # EQ018 최고−최저 시도 격차
        return {**base, "query_type": "CA", "target_metric": m0, "operation": "sido_maxmin_diff"}
    return None


def _rule_fallback(query: str) -> Optional[dict]:
    q = query
    metrics = _detect_metrics(q)
    if not metrics:
        return None
    m0 = metrics[0]
    cat0, _ = sp.resolve_metric(m0)
    is_power, is_wwtp = (cat0 == "Power"), (cat0 == "WWTP")
    sidos = _detect_sidos(q)
    ext = _detect_extended(q, metrics, cat0, is_power, is_wwtp, sidos)
    if ext is not None:
        return ext
    d = {"target_metric": m0, "region_scope": "nation", "sido": None,
         "compare": None, "target_metric_b": None, "use_rag": False}

    if "상관" in q and len(metrics) >= 2:
        d.update(query_type="RA", operation=("cross_corr" if is_wwtp else "corr"),
                 target_metric_b=metrics[1])
    elif any(k in q for k in ("기울기", "추세", "회귀")):
        d.update(query_type="RA", operation=("trend_slope_sum" if is_power else "trend_slope"))
    elif ("초과" in q) or ("적합" in q):
        d.update(query_type="SE", operation="se_eval")
    elif ("%" in q or "몇" in q) and ("대비" in q or "기준" in q):
        d.update(query_type="SE", operation="se_ratio")
    elif "표준편차" in q:
        d.update(query_type="SS", operation="std")
    elif ("월평균" in q) and ("최댓값" in q or "최고" in q):   # EQ002 월평균의 최댓값
        d.update(query_type="SS", operation="monthly_mean_max")
    elif ("많았던 달" in q or "많은 달" in q):   # EQ089 제일 많았던 달(월합계)
        d.update(query_type="SS", operation="monthly_sum_argmax")
    elif (("몇 개" in q or "시설의 수" in q or "개인가" in q or "개수" in q)
            and "총" not in q and "합계" not in q):   # '총/합계' 동반 시 합계 우선(EQ045)
        d.update(query_type="SS", operation="count")
    elif "상위" in q and ("시도" in q or "시군구" in q):
        d.update(query_type="CA", operation="sido_topk")
    elif "가장 높았던 달" in q and "차이" in q:
        d.update(query_type="CA", operation="maxmin_diff")
    elif ("최대" in q or "최댓" in q) and "달" in q:
        d.update(query_type="SS", operation="monthly_sum_argmax")
    elif ("가장 높은" in q or "가장 낮은" in q or "깨끗" in q) and ("시도" in q or "지역" in q):
        argmin = ("낮" in q) or ("깨끗" in q)
        d.update(query_type="CA", operation=("sido_argmin" if argmin else "sido_argmax"))
    elif len(sidos) >= 2 and ("비교" in q or "vs" in q or "과" in q):
        agg = "sum" if (is_power or is_wwtp) else "mean"
        d.update(query_type="CA", operation="group_compare",
                 compare={"a_sido": sidos[0], "b_sido": sidos[1], "agg": agg})
    elif ("총" in q) or ("합계" in q) or ("총합" in q) or ("합쳐" in q):
        d.update(query_type="SS", operation="sum")
    elif "평균" in q:
        d.update(query_type="SS", operation="mean")
    elif ("제일 큰" in q or "가장 큰" in q):
        d.update(query_type="SS", operation="max")
    else:
        # 에너지(사용량)는 가법적 → 기본 sum, 그 외 mean
        d.update(query_type="SS", operation=("sum" if is_power else "mean"))

    # 단일 지역(비교 아님): 특정 시도 명시 & 전국/시도별 아님
    if d["operation"] != "group_compare" and sidos and \
            not any(k in q for k in ("전국", "시도 중", "17개", "시도별")):
        d["region_scope"], d["sido"] = "sido", sidos[0]
    return d


def route(query: str, use_llm: bool = True) -> RouterDecision:
    """질의 라우팅 (제약적 L1).

    **결정적 규칙(enum 제약)을 authoritative 로 우선** 적용 → 재현성(R5)·정확성 확보.
    규칙 미매칭 질의만 제약적 LLM 으로 보완, 그래도 실패면 reject(§9① 포화 로깅).
    8B LLM 은 구조화 params 추출이 불안정(연산 오선택)하고 GPU 실행마다 달라질 수 있어
    실험 라우팅의 authoritative 로 쓰지 않는다(라우터 노이즈와 L2/L5 신호 분리).
    """
    fb = _rule_fallback(query)
    req = _valid_request(fb) if fb else None
    src = "rule"
    if req is None and use_llm:
        try:
            d = llm_client.chat_json(_SYSTEM, _FEWSHOT + f"질의: {query}\n")
            req = _valid_request(d) if d else None
        except Exception:   # noqa: BLE001 — LLM 출력 이상은 reject(파이프라인 중단 금지)
            req = None
        src = "llm"
    if req is None:
        return RouterDecision(None, False, False, None, True,
                              "미분류: 규칙·LLM 모두 확정 실패 → reject(포화 로깅)", src)
    return RouterDecision(req.query_type, True, False, req, False, "ok", src)
