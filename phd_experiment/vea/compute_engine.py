"""L2 ComputeEngine — 결정적 수치 연산 (LLM 절대 금지, §4 불변식).

계약(§4): 정규화 레코드 + 분석요청 → 수치 결과 JSON(값·요약통계·플래그).
- 조건 A(VEA_full)·C(VEA_without_verifier)의 계산 스테이지.
- GT(compute_gt)와 **동일** 프리미티브(gt_executor)·매핑(schema_parser)을 사용 →
  동일 질의에 대해 GT 와 바이트 동일 수치 산출(§7[3][4] 상호 대조).
- 분석요청은 QueryRouter(L1)가 생성한 구조화 params. 자연어 파싱 없음(그건 L1 소관).

이 파일에는 ollama/openai/transformers/llm 호출이 없다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from phd_experiment import config
from phd_experiment.evaluation import gt_executor as gx
from phd_experiment.evaluation import thresholds as th
from phd_experiment.vea import schema_parser as sp

_STD_SIDOS = tuple(config.SIDO_CODE.keys())
_CAPITAL = tuple(config.SUDOGWON_SIDO)                          # 수도권=서울·인천·경기
_NONCAPITAL = tuple(s for s in _STD_SIDOS if s not in _CAPITAL)  # 비수도권

# 지원 연산 (폐쇄집합). 미지원 연산은 reject(임의 처리 금지).
OPERATIONS = {
    "mean", "sum", "max", "min", "std", "count",
    "monthly_mean_max", "monthly_sum_argmax", "monthly_sum_mean", "maxmin_diff",
    "trend_slope", "trend_slope_sum", "sido_argmax", "sido_argmin", "sido_topk",
    "group_compare", "corr", "cross_corr", "se_eval", "se_ratio",
    # 확장(2026-07-06): gt_executor 프리미티브 재사용, GT와 동일 수치.
    "se_count", "threshold_ratio", "sido_maxmin_diff", "topk_sum", "count_argmax",
    "sigungu_sum_mean", "sigungu_topk", "sigungu_argmax", "sigungu_range_max",
    "r2", "ratio_argmax", "season_compare", "region_group_compare", "sido_subset_mean",
    # 비-MQ 복합 단일산출 연산(2026-07-06): 각 1 compute→1 answer(엔티티 교차바인딩 아님).
    "usage_sums", "ratio_multi", "ratio_maxmin", "rank_diff", "peak_count",
    "slope_positive_ratio", "median_split_compare", "util_corr",
}

# Power 용도 구분(compute_gt 와 동일 순서·표기).
_POWER_USAGES = ("주택용", "일반용", "교육용", "산업용", "농사용", "가로등", "심 야")
_WWTP_BOD = "방류_생화학적 산소요구량(BOD)"


@dataclass
class AnalysisRequest:
    """QueryRouter(L1) 출력 구조. 자연어→params 는 L1, 여기선 실행만."""
    query_type: str                    # SS|CA|RA|SE
    target_metric: str                 # 예: 'Ambient.PM2.5' (schema_parser.resolve_metric 로 해석)
    operation: str                     # OPERATIONS 중 하나
    region_scope: str = "nation"       # 'nation' | 'sido'
    sido: Optional[str] = None         # region_scope='sido' 일 때
    compare: Optional[dict] = None     # group_compare: {'a_sido','b_sido','agg'}
    target_metric_b: Optional[str] = None  # corr/cross_corr 의 두 번째 지표
    topk: int = 5                      # sido_topk
    extra: dict = field(default_factory=dict)


class ComputeError(RuntimeError):
    pass


def _base(df: pd.DataFrame, req: AnalysisRequest) -> pd.DataFrame:
    cat, met = sp.resolve_metric(req.target_metric)
    sido = req.sido if req.region_scope == "sido" else None
    return sp.filter_records(df, cat, met, sido=sido)


def report_values(operation: str, value, aux) -> list:
    """정답이 반드시 담아야 할 핵심 수치 목록(NPR·verifier 대상).

    - group_compare(비교): 두 비교 값 [a, b] (diff·higher 제외).
    - 그 외(mean/sum/maxmin_diff(차이)/trend_slope 등): 단일 [value].
    GT(compute_gt)와 Compute 가 동일 규칙을 쓰도록 단일 출처(§7[3][4]).
    """
    if operation == "group_compare" and isinstance(aux, dict):
        vals = [v for k, v in aux.items()
                if k not in ("diff", "higher") and isinstance(v, (int, float))]
        if vals:
            return vals
    return [value]


def _finalize(result: dict) -> dict:
    if "report_values" not in result:   # 핸들러가 명시 설정했으면 존중(topk 등)
        result["report_values"] = report_values(
            result.get("operation"), result.get("value"), result.get("aux"))
    return result


def compute(req: AnalysisRequest, df: Optional[pd.DataFrame] = None) -> dict:
    """분석요청 실행 → 수치 결과 JSON. 결정적."""
    if req.operation not in OPERATIONS:
        raise ComputeError(f"[compute_engine] 미지원 operation={req.operation} (reject).")
    if df is None:
        df = sp.load_normalized()

    cat, met = sp.resolve_metric(req.target_metric)
    result: dict[str, Any] = {
        "query_type": req.query_type, "target_metric": req.target_metric,
        "category": cat, "metric_id": met, "operation": req.operation,
        "region_scope": req.region_scope, "sido": req.sido,
    }

    if req.operation == "group_compare":
        cmp = req.compare or {}
        agg_name = cmp.get("agg", "mean")
        agg_fn = {"mean": gx.agg_mean, "sum": gx.agg_sum}.get(agg_name)
        if agg_fn is None:
            raise ComputeError(f"[compute_engine] group_compare 미지원 agg={agg_name}")
        a = sp.filter_records(df, cat, met, sido=cmp.get("a_sido"))
        b = sp.filter_records(df, cat, met, sido=cmp.get("b_sido"))
        r = gx.two_group_compare(a, b, cmp["a_sido"], cmp["b_sido"], agg=agg_fn)
        result["value"] = r["diff"]
        result["aux"] = r
        result["n_rows"] = int(len(a) + len(b))
        return _finalize(result)

    if req.operation in ("corr", "cross_corr"):
        cat_b, met_b = sp.resolve_metric(req.target_metric_b)
        if req.operation == "cross_corr":   # WWTP 시설 간 횡단 상관
            wdf = df[df["category"] == cat]
            r = gx.cross_corr(wdf, met, met_b)
            result["value"] = r["r"]; result["aux"] = r; result["n_rows"] = r["n"]
        else:                                # 월별 시계열 상관(대기질=월평균, 에너지=월합계)
            agg = gx.monthly_sum if cat == "Power" else gx.monthly_mean
            sido = req.sido if req.region_scope == "sido" else None
            sa = agg(sp.filter_records(df, cat, met, sido=sido))
            sb = agg(sp.filter_records(df, cat_b, met_b, sido=sido))
            r = gx.pearson_corr(sa, sb)
            result["value"] = r["r"]; result["aux"] = r; result["n_rows"] = r["n"]
        return _finalize(result)

    if req.operation in ("sido_argmax", "sido_argmin", "sido_topk"):
        means = gx.sido_means(sp.filter_records(df, cat, met), _STD_SIDOS)
        if req.operation == "sido_argmax":
            r = gx.sido_argmax(means); result["value"] = r["value"]; result["aux"] = r
        elif req.operation == "sido_argmin":
            r = gx.sido_argmin(means); result["value"] = r["value"]; result["aux"] = r
        else:
            top = gx.sido_topk(means, req.topk)
            result["value"] = top[0]["value"]; result["aux"] = {"top": top}
            result["report_values"] = [t["value"] for t in top]
        result["n_rows"] = int(len(means))
        return _finalize(result)

    # ---- 확장 연산(2026-07-06): 그룹 집계·기준대조·계절/지역군 비교 ----
    #   compute_gt 의 행별 로직을 동일 gx 프리미티브로 미러(§7[3][4] GT-Compute 파리티).
    if req.operation == "se_count":
        ex = req.extra
        level = ex.get("level", "sido"); ref = ex.get("ref", "registry")
        factor = float(ex.get("factor", 1.0)); convert = ex.get("convert")
        base = sp.filter_records(df, cat, met)
        if ref == "registry":
            theta, _ = th.annual_threshold(met); limit = factor * theta
        else:  # 전국 평균 기준(EQ020)
            limit = gx.agg_mean(base)
        if level == "station":
            st = base.groupby("station_id")["value"].mean()
            if convert == "benzene":
                st = st * gx.PPB_TO_UGM3_BENZENE
            exc = st[st > limit]
            s2s = base.drop_duplicates("station_id").set_index("station_id")["sido"]
            sidos = sorted({s2s.get(i) for i in exc.index if s2s.get(i) is not None})
        else:
            means = gx.sido_means(base, _STD_SIDOS)
            sidos = sorted(means[means > limit].index.tolist())
        result["value"] = float(len(sidos))
        result["aux"] = {"limit": limit, "exceeding_sidos": sidos, "n_exceed": len(sidos)}
        return _finalize(result)

    if req.operation == "threshold_ratio":   # 레코드 비율 %(EQ029 pH<5.6)
        ex = req.extra; thr = float(ex["threshold"]); direction = ex.get("direction", "<")
        sub = sp.filter_records(df, cat, met); n = len(sub)
        cnt = int((sub["value"] < thr).sum()) if direction == "<" else int((sub["value"] > thr).sum())
        result["value"] = cnt / n * 100 if n else float("nan")
        result["aux"] = {"threshold": thr, "count": cnt, "total": n}
        return _finalize(result)

    if req.operation == "sido_maxmin_diff":   # 시도평균 max−min(EQ018)
        means = gx.sido_means(sp.filter_records(df, cat, met), _STD_SIDOS)
        result["value"] = float(means.max() - means.min())
        result["aux"] = {"max": float(means.max()), "min": float(means.min())}
        return _finalize(result)

    if req.operation == "topk_sum":           # 상위 k 값 합(EQ047)
        k = int(req.extra.get("k", 10))
        v = sp.filter_records(df, cat, met)["value"].nlargest(k)
        result["value"] = float(v.sum()); result["aux"] = {"k": k}
        return _finalize(result)

    if req.operation == "count_argmax":       # 시도별 시설수 최대(EQ051)
        sub = sp.filter_records(df, cat, met)
        c = sub[sub["sido"].isin(_STD_SIDOS)].groupby("sido")["station_id"].nunique()
        result["value"] = float(c.max()); result["aux"] = {"sido": str(c.idxmax())}
        return _finalize(result)

    if req.operation == "sigungu_sum_mean":   # 시군구합계의 평균(EQ083)
        ss = gx.sigungu_sums(sp.filter_records(df, cat, met))
        result["value"] = float(ss.mean()); result["aux"] = {"n_sigungu": int(len(ss))}
        return _finalize(result)

    if req.operation == "sigungu_argmax":     # 시군구합계 최대(EQ093)
        ss = gx.sigungu_sums(sp.filter_records(df, cat, met))
        result["value"] = float(ss.max()); result["aux"] = {"admin": str(ss.idxmax())}
        return _finalize(result)

    if req.operation == "sigungu_topk":       # 시군구합계 상위 k(EQ091)
        top = gx.sigungu_sums(sp.filter_records(df, cat, met)).sort_values(ascending=False).head(req.topk)
        result["value"] = float(top.iloc[0])
        result["aux"] = {"top": [{"admin": str(i), "value": float(v)} for i, v in top.items()]}
        result["report_values"] = [float(v) for v in top.values]
        return _finalize(result)

    if req.operation == "sigungu_range_max":  # 시군구 월(max−min) 중 최대(EQ098)
        sub = sp.filter_records(df, cat, met)
        best_admin, best = None, float("-inf")
        for a, g in sub.groupby("admin_code"):
            ms = g.groupby("time_key")["value"].sum()
            d = float(ms.max() - ms.min())
            if d > best:
                best, best_admin = d, str(a)
        result["value"] = best; result["aux"] = {"admin": best_admin}
        return _finalize(result)

    if req.operation == "monthly_sum_mean":   # 월합계의 평균(EQ084)
        result["value"] = float(gx.monthly_sum(sp.filter_records(df, cat, met)).mean())
        result["aux"] = None
        return _finalize(result)

    if req.operation == "r2":                 # 시설간 회귀 결정계수(EQ075)
        cat_b, met_b = sp.resolve_metric(req.target_metric_b)
        r = gx.cross_linregress(df[df["category"] == cat], met, met_b)
        result["value"] = r["r2"]; result["aux"] = r
        return _finalize(result)

    if req.operation == "ratio_argmax":       # 시도별 (a/b) 비율 최대(EQ055)
        cat_b, met_b = sp.resolve_metric(req.target_metric_b)
        ds = gx.sido_sums(sp.filter_records(df, cat, met), _STD_SIDOS)
        ins = gx.sido_sums(sp.filter_records(df, cat_b, met_b), _STD_SIDOS)
        ratio = (ds / ins).replace([float("inf"), float("-inf")], pd.NA).dropna()
        result["value"] = float(ratio.max()); result["aux"] = {"sido": str(ratio.idxmax())}
        return _finalize(result)

    if req.operation == "season_compare":     # 계절 2그룹 비교(EQ014·017·095)
        ex = req.extra
        r = gx.season_compare(sp.filter_records(df, cat, met),
                              ex["months_a"], ex["months_b"],
                              ex.get("label_a", "A"), ex.get("label_b", "B"),
                              ex.get("agg", "mean"))
        result["value"] = r["diff"]; result["aux"] = r
        result["report_values"] = [r[ex.get("label_a", "A")], r[ex.get("label_b", "B")]]
        return _finalize(result)

    if req.operation == "region_group_compare":  # 수도권 vs 비수도권(EQ016·097)
        ex = req.extra; level = ex.get("level", "sido")
        if level == "sigungu":
            ss = gx.sigungu_sums(sp.filter_records(df, cat, met))
            cw = sp._crosswalk()["power_prefix_to_sido"]
            sido = pd.Series([cw.get(str(a)[:2]) for a in ss.index], index=ss.index)
            cap = float(ss[sido.isin(_CAPITAL)].mean())
            non = float(ss[sido.isin(_NONCAPITAL)].mean())
        else:
            sub = sp.filter_records(df, cat, met)
            cap = float(sub[sub["sido"].isin(_CAPITAL)]["value"].mean())
            non = float(sub[sub["sido"].isin(_NONCAPITAL)]["value"].mean())
        result["value"] = cap - non
        result["aux"] = {"수도권": cap, "비수도권": non, "diff": cap - non,
                         "higher": "수도권" if cap >= non else "비수도권"}
        result["report_values"] = [cap, non]
        return _finalize(result)

    if req.operation == "sido_subset_mean":   # 시도 부분집합 평균(EQ006 수도권)
        sub = sp.filter_records(df, cat, met)
        sel = sub[sub["sido"].isin(req.extra.get("sidos", []))]
        result["value"] = gx.agg_mean(sel); result["aux"] = {"sidos": req.extra.get("sidos")}
        result["n_rows"] = int(len(sel))
        return _finalize(result)

    # ---- 비-MQ 복합 단일산출(2026-07-06): usage 목록·비중·순위·피크·slope비율·median split ----
    if req.operation == "usage_sums":         # EQ085 용도별 sum 목록
        pw = df[df["category"] == "Power"]
        if req.region_scope == "sido" and req.sido:
            pw = pw[pw["sido"] == req.sido]
        sums = {u: float(pw[pw["metric_id"] == u]["value"].sum()) for u in _POWER_USAGES}
        vals = list(sums.values())
        result["value"] = max(vals); result["aux"] = {"usage_sums": sums}
        result["report_values"] = vals
        return _finalize(result)

    if req.operation == "ratio_multi":        # EQ086 주택용·산업용 전국 비중
        tot = gx.agg_sum(sp.filter_records(df, *sp.resolve_metric("Power.전체")))
        home = gx.agg_sum(sp.filter_records(df, *sp.resolve_metric("Power.주택용")))
        ind = gx.agg_sum(sp.filter_records(df, *sp.resolve_metric("Power.산업용")))
        result["value"] = home / tot
        result["aux"] = {"주택용_비중": home / tot, "산업용_비중": ind / tot}
        result["report_values"] = [home / tot, ind / tot]
        return _finalize(result)

    if req.operation == "ratio_maxmin":       # EQ096 시군구 산업/전체 비중 max·min
        ind = gx.sigungu_sums(sp.filter_records(df, *sp.resolve_metric("Power.산업용")))
        tot = gx.sigungu_sums(sp.filter_records(df, *sp.resolve_metric("Power.전체")))
        ratio = (ind / tot).replace([float("inf"), float("-inf")], pd.NA).dropna()
        result["value"] = float(ratio.max())
        result["aux"] = {"max_admin": str(ratio.idxmax()), "max": float(ratio.max()),
                         "min_admin": str(ratio.idxmin()), "min": float(ratio.min())}
        result["report_values"] = [float(ratio.max()), float(ratio.min())]
        return _finalize(result)

    if req.operation == "rank_diff":          # EQ100 용도별 순위 상위2 격차
        pw = df[df["category"] == "Power"]
        sums = {u: float(pw[pw["metric_id"] == u]["value"].sum()) for u in _POWER_USAGES}
        ranked = sorted(sums.items(), key=lambda x: -x[1])
        t1, t2 = ranked[0], ranked[1]
        result["value"] = t1[1] - t2[1]
        result["aux"] = {"top1": t1, "top2": t2}
        result["report_values"] = [t1[1], t2[1]]
        return _finalize(result)

    if req.operation == "peak_count":         # EQ099 여름피크>겨울피크 시군구 수(주택용)
        sub = sp.filter_records(df, *sp.resolve_metric("Power.주택용")).copy()
        sub["m"] = sub["time_key"].map(gx._month_of)
        g = sub.groupby(["admin_code", "m"])["value"].sum()
        cnt = 0
        for a in sub["admin_code"].unique():
            gm = g.loc[a]
            summer = gm[gm.index.isin([7, 8])].max() if gm.index.isin([7, 8]).any() else float("-inf")
            winter = gm[gm.index.isin([1, 2])].max() if gm.index.isin([1, 2]).any() else float("-inf")
            if summer > winter:
                cnt += 1
        result["value"] = float(cnt); result["aux"] = {"n_sigungu": int(sub["admin_code"].nunique())}
        return _finalize(result)

    if req.operation == "slope_positive_ratio":  # EQ115 시군구 주택용 slope 양(+) 비율
        sub = sp.filter_records(df, *sp.resolve_metric("Power.주택용"))
        pos = tot = 0
        for _, g in sub.groupby("admin_code"):
            ms = g.groupby("time_key")["value"].sum().sort_index()
            if len(ms) < 2:
                continue
            tot += 1
            if gx._slope_of(ms)["slope"] > 0:
                pos += 1
        result["value"] = (pos / tot) if tot else float("nan")
        result["aux"] = {"positive": pos, "total": tot}
        return _finalize(result)

    if req.operation == "median_split_compare":  # EQ057 WWTP 용량 중앙값 상·하위 BOD 차
        w = df[df["category"] == "WWTP"]
        cap = gx.facility_series(w, "시설용량"); bod = gx.facility_series(w, _WWTP_BOD)
        common = sorted(set(cap.index) & set(bod.index))
        cap, bod = cap.loc[common], bod.loc[common]
        med = cap.median()
        high = float(bod[cap > med].mean()); low = float(bod[cap <= med].mean())
        result["value"] = high - low
        result["aux"] = {"high_group": high, "low_group": low, "median": float(med)}
        result["report_values"] = [high, low]
        return _finalize(result)

    if req.operation == "util_corr":          # EQ072 가동률(유입/용량)×BOD 상관
        import numpy as np
        from scipy.stats import pearsonr
        w = df[df["category"] == "WWTP"]
        cap = gx.facility_series(w, "시설용량"); inf = gx.facility_series(w, "유입하수량")
        bod = gx.facility_series(w, _WWTP_BOD)
        common = sorted(set(cap.index) & set(inf.index) & set(bod.index))
        util = (inf.loc[common] / cap.loc[common]).to_numpy(dtype=float)
        b = bod.loc[common].to_numpy(dtype=float)
        m = np.isfinite(util) & np.isfinite(b)
        rr, pp = pearsonr(util[m], b[m])
        result["value"] = float(rr); result["aux"] = {"p": float(pp), "n": int(m.sum())}
        return _finalize(result)

    sub = _base(df, req)
    result["n_rows"] = int(len(sub))
    if len(sub) == 0:
        result["value"] = float("nan")
        result["flag"] = "empty_selection"
        return _finalize(result)

    if req.operation == "mean":
        result["value"] = gx.agg_mean(sub); result["aux"] = None
    elif req.operation == "sum":
        result["value"] = gx.agg_sum(sub); result["aux"] = None
    elif req.operation == "max":
        result["value"] = gx.agg_max(sub); result["aux"] = None
    elif req.operation == "min":
        result["value"] = gx.agg_min(sub); result["aux"] = None
    elif req.operation == "std":
        result["value"] = gx.agg_std(sub, ddof=req.extra.get("ddof", 1)); result["aux"] = None
    elif req.operation == "count":
        result["value"] = float(sub["station_id"].nunique()); result["aux"] = None
    elif req.operation == "monthly_mean_max":
        result["value"] = gx.monthly_mean_max(sub); result["aux"] = None
    elif req.operation == "monthly_sum_argmax":
        r = gx.monthly_sum_argmax(sub); result["value"] = r["max_value"]; result["aux"] = r
    elif req.operation == "maxmin_diff":
        r = gx.monthly_mean_maxmin_diff(sub); result["value"] = r["diff"]; result["aux"] = r
    elif req.operation == "trend_slope":
        r = gx.trend_slope(sub); result["value"] = r["slope"]; result["aux"] = r
    elif req.operation == "trend_slope_sum":
        r = gx.trend_slope_sum(sub); result["value"] = r["slope"]; result["aux"] = r
    elif req.operation in ("se_eval", "se_ratio"):
        mean = gx.agg_mean(sub)
        theta, _ = th.annual_threshold(met)   # confirmed 연간 Θ (미확정이면 G1PendingError)
        if req.operation == "se_eval":
            result["value"] = mean
            result["aux"] = {"threshold": theta, "exceed": bool(mean > theta),
                             "ratio_pct": mean / theta * 100}
        else:
            as_ratio = bool(req.extra.get("as_ratio"))   # True=배(mean/Θ), False=%(×100)
            result["value"] = mean / theta if as_ratio else mean / theta * 100
            result["aux"] = {"threshold": theta, "mean": mean, "as_ratio": as_ratio}
    return _finalize(result)
