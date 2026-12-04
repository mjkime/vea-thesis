"""GT 결정적 산출 스크립트 (G2) — compute_gt (LLM 금지).

대원칙(§11): 각 질의의 산출 논리는 동결 질의셋 `gt_process` 열이 정본이다.
이 스크립트는 그 행별 논리를 실컬럼·실값으로 **그대로** 옮겨 구현한다(공식 신규 창작 금지).

- G1 매핑: 의사코드(cat=='AmbientAir', metric=='PM2.5', sido=='서울')를 실값으로 치환.
- gt_value 는 동결 xlsx 에 손기입하지 않고 별도 산출물(JSON)에 기록(§8 xlsx 무수정).
- SE·MQ 는 threshold_registry(G3) 확정 전까지 pending → 산출 시도 시 명시적 skip.
- 산출 결과는 gt_executor 프리미티브로만 계산(결정적).

이번 세션 구현 범위(§7.0): SS·CA·RA 스모크 6질의(대기질·에너지, 지역-안전).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from phd_experiment import config
from phd_experiment.evaluation import gt_executor as gx
from phd_experiment.evaluation import thresholds as th
from phd_experiment.vea import schema_parser as sp
from phd_experiment.vea import compute_engine as ce  # report_values 규칙 공유(단일 출처)

_STD_SIDOS = tuple(config.SIDO_CODE.keys())   # 표준 17 시도(시도별 SE·CA 집계 한정)
_CAPITAL = tuple(config.SUDOGWON_SIDO)                              # 수도권=서울·인천·경기
_NONCAPITAL = tuple(s for s in _STD_SIDOS if s not in _CAPITAL)     # 비수도권

_OUT = config._REPO_ROOT / "phd_experiment" / "data" / "gt_computed_smoke.json"

# G1 매핑(resolve_metric)·필터(filter_records)는 schema_parser(L0)에 공유 정의.
# GT(compute_gt)와 Compute(compute_engine)가 동일 매핑·필터를 쓰도록 단일 출처 유지(§7[3][4]).
resolve_metric = sp.resolve_metric
_filter = sp.filter_records


# ==========================================================================
# 행별 gt_process 구현 (verbatim). 각 함수는 해당 eq_id gt_process 의 실값 치환본.
# ==========================================================================
def eq001(df):  # SS 서울 PM-2.5 연평균: df[cat=='AmbientAir'&metric=='PM2.5'&sido=='서울'].value.mean()
    cat, met = resolve_metric("Ambient.PM2.5")
    v = gx.agg_mean(_filter(df, cat, met, sido="서울"))
    return {"value": v, "aux": None, "operation": "mean"}


def eq003(df):  # SS 전국 SO2 연평균: 전국 SO2 value.mean()
    cat, met = resolve_metric("Ambient.SO2")
    v = gx.agg_mean(_filter(df, cat, met))
    return {"value": v, "aux": None, "operation": "mean"}


def eq019(df):  # CA 전국 PM-2.5: groupby(time_key).mean() → max−min
    cat, met = resolve_metric("Ambient.PM2.5")
    r = gx.monthly_mean_maxmin_diff(_filter(df, cat, met))
    return {"value": r["diff"], "aux": r, "operation": "maxmin_diff"}


def eq031(df):  # RA 전국 PM-2.5: linregress(month_index, 월평균).slope
    cat, met = resolve_metric("Ambient.PM2.5")
    r = gx.trend_slope(_filter(df, cat, met))
    return {"value": r["slope"], "aux": r, "operation": "trend_slope"}


def eq081(df):  # SS 전국 Power 합계: value.sum()
    cat, met = resolve_metric("Power.전체")
    v = gx.agg_sum(_filter(df, cat, met))
    return {"value": v, "aux": None, "operation": "sum"}


def eq092(df):  # CA 서울 vs 경기 Power 합계: 시도 단위 sum 비교
    cat, met = resolve_metric("Power.전체")
    a = _filter(df, cat, met, sido="서울")
    b = _filter(df, cat, met, sido="경기")
    r = gx.two_group_compare(a, b, "서울", "경기", agg=gx.agg_sum)
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


# ==========================================================================
# SE(κ) 대기질: 연평균(월별→산술평균) vs threshold_registry 연간 Θ (confirmed 만).
#   npr_match·gt_output 은 시트 준수. Benzene/Pb 도 별표1 confirmed(EQ026·EQ027).
# ==========================================================================
def eq026(df):  # 측정소별 연평균 > Θ(㎍/㎥) 초과 측정소 보유 시도 목록 (Benzene)
    # gt_process: "측정소별 연평균 vs Θ, 초과 측정소 보유 시도". 실데이터 ppb → Θ(㎍/㎥) 환산 대조.
    cat, met = resolve_metric("HAPs.VOC.Benzene")
    theta, _ = th.annual_threshold(met)                 # 5 ㎍/㎥ (별표1)
    sub = _filter(df, cat, met)                          # 단위 ppb (부록2.2)
    st_ppb = sub.groupby("station_id")["value"].mean().sort_index()
    st_ugm3 = st_ppb * gx.PPB_TO_UGM3_BENZENE            # 표준상태 25℃ 환산
    exc = st_ugm3[st_ugm3 > theta]
    s2s = sub.drop_duplicates("station_id").set_index("station_id")["sido"]
    sidos = sorted({s2s.get(i) for i in exc.index if s2s.get(i) is not None})
    return {"value": float(len(sidos)), "operation": "se_count",
            "aux": {"threshold": theta, "unit": "㎍/㎥", "exceeding_sidos": sidos,
                    "n_exceed": len(sidos), "n_stations_exceed": int(len(exc)),
                    "max_station_ugm3": float(st_ugm3.max()),
                    "conversion": "ppb×3.1947(25℃); 결과는 0/25℃ 환산계수에 불변"}}


def eq027(df):  # 시도별 연평균 > 0.5×Θ 시도 목록 (Pb)
    # gt_process: "mean > 0.5×Θ 시도 목록". 실데이터 값은 ㎍/㎥ 크기(부록3.4; parquet 라벨 ng/㎥ 오기) → 직접 대조.
    cat, met = resolve_metric("Metals.Pb")
    theta, _ = th.annual_threshold(met)                 # 0.5 ㎍/㎥ (별표1)
    means = gx.sido_means(_filter(df, cat, met), _STD_SIDOS)
    limit = 0.5 * theta
    exceeding = sorted(means[means > limit].index.tolist())
    return {"value": float(len(exceeding)), "operation": "se_count",
            "aux": {"threshold": theta, "limit_50pct": limit, "unit": "㎍/㎥",
                    "exceeding_sidos": exceeding, "n_exceed": len(exceeding),
                    "max_sido_mean": float(means.max())}}



def eq021(df):  # 서울 PM2.5 연평균이 연간기준 초과? (boolean)
    cat, met = resolve_metric("Ambient.PM2.5")
    mean = gx.agg_mean(_filter(df, cat, met, sido="서울"))
    theta, _ = th.annual_threshold(met)
    return {"value": mean, "operation": "se_eval",
            "aux": {"threshold": theta, "exceed": bool(mean > theta), "ratio_pct": mean / theta * 100}}


def eq022(df):  # 부산 PM10 연평균이 연간기준 적합? (boolean)
    cat, met = resolve_metric("Ambient.PM10")
    mean = gx.agg_mean(_filter(df, cat, met, sido="부산"))
    theta, _ = th.annual_threshold(met)
    return {"value": mean, "operation": "se_eval",
            "aux": {"threshold": theta, "exceed": bool(mean > theta),
                    "compliant": bool(mean <= theta), "ratio_pct": mean / theta * 100}}


def eq023(df):  # 시도별 NO2 연평균 vs Θ, 초과 시도 존재 여부/수 (count)
    cat, met = resolve_metric("Ambient.NO2")
    theta, _ = th.annual_threshold(met)
    means = gx.sido_means(_filter(df, cat, met), _STD_SIDOS)
    exceeding = sorted(means[means > theta].index.tolist())
    return {"value": float(len(exceeding)), "operation": "se_count",
            "aux": {"threshold": theta, "exceeding_sidos": exceeding, "n_exceed": len(exceeding)}}


def eq024(df):  # 울산 SO2 연평균이 기준 대비 몇 % (ratio)
    cat, met = resolve_metric("Ambient.SO2")
    mean = gx.agg_mean(_filter(df, cat, met, sido="울산"))
    theta, _ = th.annual_threshold(met)
    return {"value": mean / theta * 100, "operation": "se_ratio",
            "aux": {"threshold": theta, "mean": mean}}


def eq025(df):  # 시도별 PM2.5 연평균 기준 초과 시도 수+명단 (count+목록)
    cat, met = resolve_metric("Ambient.PM2.5")
    theta, _ = th.annual_threshold(met)
    means = gx.sido_means(_filter(df, cat, met), _STD_SIDOS)
    exceeding = sorted(means[means > theta].index.tolist())
    return {"value": float(len(exceeding)), "operation": "se_count",
            "aux": {"threshold": theta, "exceeding_sidos": exceeding, "n_exceed": len(exceeding)}}


def eq028(df):  # 대구 PM10 연평균이 기준 대비 몇 % (ratio)
    cat, met = resolve_metric("Ambient.PM10")
    mean = gx.agg_mean(_filter(df, cat, met, sido="대구"))
    theta, _ = th.annual_threshold(met)
    return {"value": mean / theta * 100, "operation": "se_ratio",
            "aux": {"threshold": theta, "mean": mean}}


def eq030(df):  # 전국 PM2.5 연평균 / 기준값 (배)
    cat, met = resolve_metric("Ambient.PM2.5")
    mean = gx.agg_mean(_filter(df, cat, met))
    theta, _ = th.annual_threshold(met)
    return {"value": mean / theta, "operation": "se_ratio",
            "aux": {"threshold": theta, "mean": mean, "unit": "배"}}


# ==========================================================================
# SS 배치 (대기질·에너지). gt_process 시트 전사.
# ==========================================================================
def _filter_sidos(df, category, metric_id, sidos):
    sub = df[(df["category"] == category) & (df["metric_id"] == metric_id)]
    return sub[sub["sido"].isin(list(sidos))]


def eq002(df):  # 부산 PM10 월평균의 최댓값
    cat, met = resolve_metric("Ambient.PM10")
    return {"value": gx.monthly_mean_max(_filter(df, cat, met, sido="부산")),
            "aux": None, "operation": "monthly_mean_max"}


def eq004(df):  # 대구 NO2 std(ddof=1)
    cat, met = resolve_metric("Ambient.NO2")
    return {"value": gx.agg_std(_filter(df, cat, met, sido="대구"), ddof=1),
            "aux": None, "operation": "std"}


def eq005(df):  # 인천 O3 연평균 + 월별 max
    cat, met = resolve_metric("Ambient.O3")
    sub = _filter(df, cat, met, sido="인천")
    return {"value": gx.agg_mean(sub),
            "aux": {"monthly_mean_max": gx.monthly_mean_max(sub)}, "operation": "mean"}


def eq006(df):  # 서울·인천·경기 PM2.5 mean
    cat, met = resolve_metric("Ambient.PM2.5")
    return {"value": gx.agg_mean(_filter_sidos(df, cat, met, ["서울", "인천", "경기"])),
            "aux": None, "operation": "mean"}


def eq007(df):  # 광주 CO mean + 측정소 수
    cat, met = resolve_metric("Ambient.CO")
    sub = _filter(df, cat, met, sido="광주")
    return {"value": gx.agg_mean(sub),
            "aux": {"n_stations": gx.nunique_stations(sub)}, "operation": "mean"}


def eq008(df):  # 서울 Benzene mean
    cat, met = resolve_metric("HAPs.VOC.Benzene")
    return {"value": gx.agg_mean(_filter(df, cat, met, sido="서울")), "aux": None, "operation": "mean"}


def eq009(df):  # 전국 pH mean
    cat, met = resolve_metric("AcidDep.pH")
    return {"value": gx.agg_mean(_filter(df, cat, met)), "aux": None, "operation": "mean"}


def eq010(df):  # 대전 PM2.5 mean
    cat, met = resolve_metric("Ambient.PM2.5")
    return {"value": gx.agg_mean(_filter(df, cat, met, sido="대전")), "aux": None, "operation": "mean"}


def eq082(df):  # 서울 주택용 sum
    cat, met = resolve_metric("Power.주택용")
    return {"value": gx.agg_sum(_filter(df, cat, met, sido="서울")), "aux": None, "operation": "sum"}


def eq083(df):  # 시군구별 sum 의 mean (Power 전체)
    cat, met = resolve_metric("Power.전체")
    ss = gx.sigungu_sums(_filter(df, cat, met))
    return {"value": float(ss.mean()), "aux": {"n_sigungu": int(len(ss))},
            "operation": "sigungu_sum_mean"}


def eq084(df):  # 전국 산업용 월별 sum 의 mean
    cat, met = resolve_metric("Power.산업용")
    return {"value": float(gx.monthly_sum(_filter(df, cat, met)).mean()),
            "aux": None, "operation": "monthly_sum_mean"}


def eq087(df):  # 전국 전체 월별 sum idxmax + max
    cat, met = resolve_metric("Power.전체")
    r = gx.monthly_sum_argmax(_filter(df, cat, met))
    return {"value": r["max_value"], "aux": r, "operation": "monthly_sum_argmax"}


def eq088(df):  # 전국 주택용 sum
    cat, met = resolve_metric("Power.주택용")
    return {"value": gx.agg_sum(_filter(df, cat, met)), "aux": None, "operation": "sum"}


def eq089(df):  # 전국 산업용 최대 월 (월별 sum idxmax)
    cat, met = resolve_metric("Power.산업용")
    r = gx.monthly_sum_argmax(_filter(df, cat, met))
    return {"value": r["max_value"], "aux": r, "operation": "monthly_sum_argmax"}


def eq090(df):  # 전국 농사용 sum
    cat, met = resolve_metric("Power.농사용")
    return {"value": gx.agg_sum(_filter(df, cat, met)), "aux": None, "operation": "sum"}


# ==========================================================================
# CA 배치 (대기질·에너지). gt_process 시트 전사(계절·수도권 월/그룹은 질의 원문 근거).
# ==========================================================================
def eq012(df):  # 시도별 PM10 mean 최고 시도+값
    cat, met = resolve_metric("Ambient.PM10")
    r = gx.sido_argmax(gx.sido_means(_filter(df, cat, met), _STD_SIDOS))
    return {"value": r["value"], "aux": r, "operation": "sido_argmax"}


def eq013(df):  # 시도별 NO2 mean 상위 5
    cat, met = resolve_metric("Ambient.NO2")
    top = gx.sido_topk(gx.sido_means(_filter(df, cat, met), _STD_SIDOS), 5)
    return {"value": top[0]["value"], "aux": {"top5": top}, "operation": "sido_topk",
            "report_values": [t["value"] for t in top]}


def eq014(df):  # 여름(6,7,8) vs 겨울(1,2,12) O3 mean
    cat, met = resolve_metric("Ambient.O3")
    r = gx.season_compare(_filter(df, cat, met), [6, 7, 8], [1, 2, 12], "여름", "겨울", "mean")
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq015(df):  # 시도별 PM2.5 mean 최저 시도
    cat, met = resolve_metric("Ambient.PM2.5")
    r = gx.sido_argmin(gx.sido_means(_filter(df, cat, met), _STD_SIDOS))
    return {"value": r["value"], "aux": r, "operation": "sido_argmin"}


def eq016(df):  # 수도권 vs 비수도권 PM10 mean
    cat, met = resolve_metric("Ambient.PM10")
    sub = _filter(df, cat, met)
    cap = float(sub[sub["sido"].isin(_CAPITAL)]["value"].mean())
    non = float(sub[sub["sido"].isin(_NONCAPITAL)]["value"].mean())
    r = {"수도권": cap, "비수도권": non, "diff": cap - non,
         "higher": "수도권" if cap >= non else "비수도권"}
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq017(df):  # 봄(3,4,5) − 비봄 PM10 mean (전국)
    cat, met = resolve_metric("Ambient.PM10")
    sub = _filter(df, cat, met)
    spring = float(gx.month_filter(sub, [3, 4, 5])["value"].mean())
    nonspring = float(gx.month_filter(sub, [1, 2, 6, 7, 8, 9, 10, 11, 12])["value"].mean())
    return {"value": spring - nonspring,
            "aux": {"봄": spring, "비봄": nonspring, "diff": spring - nonspring},
            "operation": "maxmin_diff"}


def eq018(df):  # 시도별 Pb mean → max−min
    cat, met = resolve_metric("Metals.Pb")
    means = gx.sido_means(_filter(df, cat, met), _STD_SIDOS)
    return {"value": float(means.max() - means.min()),
            "aux": {"max": float(means.max()), "min": float(means.min())},
            "operation": "maxmin_diff"}


def eq020(df):  # 시도별 Benzene mean > 전국 mean 카운트
    cat, met = resolve_metric("HAPs.VOC.Benzene")
    sub = _filter(df, cat, met)
    nat = gx.agg_mean(sub)
    means = gx.sido_means(sub, _STD_SIDOS)
    above = sorted(means[means > nat].index.tolist())
    return {"value": float(len(above)),
            "aux": {"national_mean": nat, "above_sidos": above}, "operation": "se_count"}


def eq091(df):  # 시군구별 Power전체 sum 상위 5
    cat, met = resolve_metric("Power.전체")
    top = gx.sigungu_sums(_filter(df, cat, met)).sort_values(ascending=False).head(5)
    tv = [float(v) for v in top.values]
    return {"value": tv[0], "operation": "sigungu_topk",
            "aux": {"top5": [{"admin": str(i), "value": float(v)} for i, v in top.items()]},
            "report_values": tv}


def eq093(df):  # 시군구별 주택용 sum 최고
    cat, met = resolve_metric("Power.주택용")
    ss = gx.sigungu_sums(_filter(df, cat, met))
    return {"value": float(ss.max()), "aux": {"admin": str(ss.idxmax())}, "operation": "sigungu_argmax"}


def eq094(df):  # 대구 vs 광주 산업용 sum
    cat, met = resolve_metric("Power.산업용")
    a = _filter(df, cat, met, sido="대구"); b = _filter(df, cat, met, sido="광주")
    r = gx.two_group_compare(a, b, "대구", "광주", agg=gx.agg_sum)
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq095(df):  # 여름(7,8) vs 겨울(1,2) 전체 sum
    cat, met = resolve_metric("Power.전체")
    r = gx.season_compare(_filter(df, cat, met), [7, 8], [1, 2], "여름", "겨울", "sum")
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq096(df):  # 시군구별 산업용/전체 비중 max·min
    ind = gx.sigungu_sums(_filter(df, *resolve_metric("Power.산업용")))
    tot = gx.sigungu_sums(_filter(df, *resolve_metric("Power.전체")))
    ratio = (ind / tot).dropna()
    return {"value": float(ratio.max()), "operation": "ratio_maxmin",
            "aux": {"max_admin": str(ratio.idxmax()), "max": float(ratio.max()),
                    "min_admin": str(ratio.idxmin()), "min": float(ratio.min())},
            "report_values": [float(ratio.max()), float(ratio.min())]}


def eq097(df):  # 수도권 vs 비수도권 시군구당 평균 사용량 (Power 전체)
    ss = gx.sigungu_sums(_filter(df, *resolve_metric("Power.전체")))
    cw = sp._crosswalk()["power_prefix_to_sido"]
    sido = pd.Series([cw.get(str(a)[:2]) for a in ss.index], index=ss.index)
    cap = float(ss[sido.isin(_CAPITAL)].mean())
    non = float(ss[sido.isin(_NONCAPITAL)].mean())
    r = {"수도권": cap, "비수도권": non, "diff": cap - non,
         "higher": "수도권" if cap >= non else "비수도권"}
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq099(df):  # 시군구별 여름피크(7,8월 max) > 겨울피크(1,2월 max) 카운트 (주택용)
    sub = _filter(df, *resolve_metric("Power.주택용")).copy()
    sub["m"] = sub["time_key"].map(gx._month_of)
    g = sub.groupby(["admin_code", "m"])["value"].sum()
    count = 0
    for a in sub["admin_code"].unique():
        gm = g.loc[a]
        summer = gm[gm.index.isin([7, 8])].max() if gm.index.isin([7, 8]).any() else float("-inf")
        winter = gm[gm.index.isin([1, 2])].max() if gm.index.isin([1, 2]).any() else float("-inf")
        if summer > winter:
            count += 1
    return {"value": float(count), "aux": {"n_sigungu": int(sub['admin_code'].nunique())},
            "operation": "peak_count"}


def eq100(df):  # 용도별 전국 sum 순위 상위 2 + 격차
    pw = df[df["category"] == "Power"]
    usages = ["주택용", "일반용", "교육용", "산업용", "농사용", "가로등", "심 야"]
    sums = {u: float(pw[pw["metric_id"] == u]["value"].sum()) for u in usages}
    ranked = sorted(sums.items(), key=lambda x: -x[1])
    t1, t2 = ranked[0], ranked[1]
    return {"value": t1[1] - t2[1], "operation": "rank_diff",
            "aux": {"top1": t1, "top2": t2, "all": sums}, "report_values": [t1[1], t2[1]]}


# ==========================================================================
# RA 배치 (대기질=월평균 slope/상관, 에너지=월합계 slope/상관). gt_process 전사.
#   EQ114(계절 진폭)는 여름·겨울 월 구간 미명시 → 보류(R6).
# ==========================================================================
def eq032(df):  # 서울 PM2.5×PM10 월평균 상관
    a = gx.monthly_mean(_filter(df, *resolve_metric("Ambient.PM2.5"), sido="서울"))
    b = gx.monthly_mean(_filter(df, *resolve_metric("Ambient.PM10"), sido="서울"))
    r = gx.pearson_corr(a, b)
    return {"value": r["r"], "aux": r, "operation": "corr"}


def eq033(df):  # 전국 O3×NO2 월평균 상관
    a = gx.monthly_mean(_filter(df, *resolve_metric("Ambient.O3")))
    b = gx.monthly_mean(_filter(df, *resolve_metric("Ambient.NO2")))
    r = gx.pearson_corr(a, b)
    return {"value": r["r"], "aux": r, "operation": "corr"}


def eq034(df):  # 전국 SO2 월평균 추세 slope 부호(dir)
    r = gx.trend_slope(_filter(df, *resolve_metric("Ambient.SO2")))
    return {"value": r["slope"], "aux": r, "operation": "trend_slope"}


def eq035(df):  # 전국 pH×SO2 월평균 상관 → r, p<0.05 판정
    a = gx.monthly_mean(_filter(df, *resolve_metric("AcidDep.pH")))
    b = gx.monthly_mean(_filter(df, *resolve_metric("Ambient.SO2")))
    r = gx.pearson_corr(a, b)
    return {"value": r["r"], "aux": {**r, "significant": bool(r["p"] < 0.05)}, "operation": "corr"}


def eq111(df):  # 전국 Power전체 월합계 추세 slope
    r = gx.trend_slope_sum(_filter(df, *resolve_metric("Power.전체")))
    return {"value": r["slope"], "aux": r, "operation": "trend_slope"}


def eq112(df):  # 주택용×일반용 월합계 상관
    a = gx.monthly_sum(_filter(df, *resolve_metric("Power.주택용")))
    b = gx.monthly_sum(_filter(df, *resolve_metric("Power.일반용")))
    r = gx.pearson_corr(a, b)
    return {"value": r["r"], "aux": r, "operation": "corr"}


def eq113(df):  # 산업용 월합계 추세 slope 부호(dir)
    r = gx.trend_slope_sum(_filter(df, *resolve_metric("Power.산업용")))
    return {"value": r["slope"], "aux": r, "operation": "trend_slope"}


def eq115(df):  # 시군구별 주택용 월합계 slope 양(+) 비율
    sub = _filter(df, *resolve_metric("Power.주택용"))
    pos = tot = 0
    for _, g in sub.groupby("admin_code"):
        ms = g.groupby("time_key")["value"].sum().sort_index()
        if len(ms) < 2:
            continue
        tot += 1
        if gx._slope_of(ms)["slope"] > 0:
            pos += 1
    return {"value": (pos / tot) if tot else float("nan"),
            "aux": {"positive": pos, "total": tot}, "operation": "ratio"}


# ==========================================================================
# 잔여 air/energy (CA·SS·SE 보강)
# ==========================================================================
def eq011(df):  # 서울 vs 부산 PM2.5 연평균 비교(부산 air 크로스워크로 가능)
    cat, met = resolve_metric("Ambient.PM2.5")
    a = _filter(df, cat, met, sido="서울"); b = _filter(df, cat, met, sido="부산")
    r = gx.two_group_compare(a, b, "서울", "부산", agg=gx.agg_mean)
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq085(df):  # 부산 용도별 sum (목록)
    pw = df[(df["category"] == "Power") & (df["sido"] == "부산")]
    usages = ["주택용", "일반용", "교육용", "산업용", "농사용", "가로등", "심 야"]
    sums = {u: float(pw[pw["metric_id"] == u]["value"].sum()) for u in usages}
    vals = list(sums.values())
    return {"value": max(vals), "aux": {"usage_sums": sums}, "operation": "usage_sums",
            "report_values": vals}


def eq086(df):  # 주택용·산업용 전국 비중(각 sum/전체 sum)
    total = gx.agg_sum(_filter(df, *resolve_metric("Power.전체")))
    home = gx.agg_sum(_filter(df, *resolve_metric("Power.주택용")))
    ind = gx.agg_sum(_filter(df, *resolve_metric("Power.산업용")))
    return {"value": home / total, "operation": "ratio_multi",
            "aux": {"주택용_비중": home / total, "산업용_비중": ind / total},
            "report_values": [home / total, ind / total]}


def eq098(df):  # 시군구별 교육용 월(max−min) 중 최대
    sub = _filter(df, *resolve_metric("Power.교육용"))
    best_admin, best = None, float("-inf")
    for a, g in sub.groupby("admin_code"):
        ms = g.groupby("time_key")["value"].sum()
        d = float(ms.max() - ms.min())
        if d > best:
            best, best_admin = d, str(a)
    return {"value": best, "aux": {"admin": best_admin}, "operation": "sigungu_range_max"}


def eq029(df):  # 전국 pH<5.6 레코드 비율(%)
    cat, met = resolve_metric("AcidDep.pH")
    sub = _filter(df, cat, met)
    n = len(sub); acid = int((sub["value"] < 5.6).sum())
    return {"value": acid / n * 100 if n else float("nan"), "operation": "se_ratio",
            "aux": {"acid_records": acid, "total": n, "threshold": 5.6}}


# ==========================================================================
# WWTP(수질) — 스냅샷·시설단위 횡단. gt_process 전사.
#   지역: mapped 시설(표준코드)만 시도 집계(주소형 unmapped 제외 — 문서화 한계).
#   보류: EQ054(행정유형 미정의)·EQ056(COD 미존재→TOC 해석 보류)·EQ058·EQ073(처리인구 미존재).
# ==========================================================================
def _wdf(df):
    return df[df["category"] == "WWTP"]


def eq041(df):  # 전국 시설용량 sum
    return {"value": gx.agg_sum(_filter(df, *resolve_metric("WWTP.시설용량"))), "aux": None, "operation": "sum"}


def eq042(df):  # 전국 시설 수
    return {"value": float(_wdf(df)["station_id"].nunique()), "aux": None, "operation": "count"}


def eq043(df):  # 전국 유입하수량 mean
    return {"value": gx.agg_mean(_filter(df, *resolve_metric("WWTP.유입하수량"))), "aux": None, "operation": "mean"}


def eq044(df):  # 전국 방류BOD mean
    return {"value": gx.agg_mean(_filter(df, *resolve_metric("WWTP.방류BOD"))), "aux": None, "operation": "mean"}


def eq045(df):  # 경기 시설용량 nunique + sum
    sub = _filter(df, *resolve_metric("WWTP.시설용량"), sido="경기")
    return {"value": gx.agg_sum(sub), "aux": {"n_facilities": int(sub["station_id"].nunique())}, "operation": "sum"}


def eq046(df):  # 전국 방류T-N mean + max
    sub = _filter(df, *resolve_metric("WWTP.방류T-N"))
    return {"value": gx.agg_mean(sub), "aux": {"max": gx.agg_max(sub)}, "operation": "mean"}


def eq047(df):  # 시설용량 상위 10 합
    v = _filter(df, *resolve_metric("WWTP.시설용량"))["value"].nlargest(10)
    return {"value": float(v.sum()), "aux": {"n": 10}, "operation": "topk_sum"}


def eq048(df):  # 전국 유입하수량 sum
    return {"value": gx.agg_sum(_filter(df, *resolve_metric("WWTP.유입하수량"))), "aux": None, "operation": "sum"}


def eq049(df):  # 전국 방류T-P mean
    return {"value": gx.agg_mean(_filter(df, *resolve_metric("WWTP.방류T-P"))), "aux": None, "operation": "mean"}


def eq050(df):  # 전국 시설용량 max
    return {"value": gx.agg_max(_filter(df, *resolve_metric("WWTP.시설용량"))), "aux": None, "operation": "max"}


def eq051(df):  # 시도별 시설 수 최대 시도
    sub = _filter(df, *resolve_metric("WWTP.시설용량"))
    c = sub[sub["sido"].isin(_STD_SIDOS)].groupby("sido")["station_id"].nunique()
    return {"value": float(c.max()), "aux": {"sido": str(c.idxmax())}, "operation": "count_argmax"}


def eq052(df):  # 서울 vs 부산 시설용량 sum
    cat, met = resolve_metric("WWTP.시설용량")
    a = _filter(df, cat, met, sido="서울"); b = _filter(df, cat, met, sido="부산")
    r = gx.two_group_compare(a, b, "서울", "부산", agg=gx.agg_sum)
    return {"value": r["diff"], "aux": r, "operation": "group_compare"}


def eq053(df):  # 시도별 방류BOD mean 상위 5
    top = gx.sido_topk(gx.sido_means(_filter(df, *resolve_metric("WWTP.방류BOD")), _STD_SIDOS), 5)
    return {"value": top[0]["value"], "aux": {"top5": top}, "operation": "sido_topk",
            "report_values": [t["value"] for t in top]}


def eq055(df):  # 시도별 sum(방류량)/sum(유입하수량) 최대
    ds = gx.sido_sums(_filter(df, *resolve_metric("WWTP.방류량")), _STD_SIDOS)
    ins = gx.sido_sums(_filter(df, *resolve_metric("WWTP.유입하수량")), _STD_SIDOS)
    ratio = (ds / ins).replace([float("inf"), float("-inf")], pd.NA).dropna()
    return {"value": float(ratio.max()), "aux": {"sido": str(ratio.idxmax())}, "operation": "ratio_argmax"}


def eq057(df):  # 시설용량 median split → 그룹별 방류BOD mean
    w = _wdf(df)
    cap = gx.facility_series(w, "시설용량"); bod = gx.facility_series(w, "방류_생화학적 산소요구량(BOD)")
    common = sorted(set(cap.index) & set(bod.index))
    cap, bod = cap.loc[common], bod.loc[common]
    med = cap.median()
    high = float(bod[cap > med].mean()); low = float(bod[cap <= med].mean())
    return {"value": high - low, "aux": {"high_group": high, "low_group": low, "median": float(med)},
            "operation": "group_compare", "report_values": [high, low]}


def eq071(df):  # 시설용량×유입하수량 시설간 상관
    r = gx.cross_corr(_wdf(df), "시설용량", "유입하수량")
    return {"value": r["r"], "aux": r, "operation": "corr"}


def eq072(df):  # 파생 가동률(유입/용량)×방류BOD 상관
    import numpy as np
    w = _wdf(df)
    cap = gx.facility_series(w, "시설용량"); inf = gx.facility_series(w, "유입하수량")
    bod = gx.facility_series(w, "방류_생화학적 산소요구량(BOD)")
    common = sorted(set(cap.index) & set(inf.index) & set(bod.index))
    util = (inf.loc[common] / cap.loc[common]).to_numpy(dtype=float)
    b = bod.loc[common].to_numpy(dtype=float)
    m = np.isfinite(util) & np.isfinite(b)
    from scipy.stats import pearsonr
    rr, pp = pearsonr(util[m], b[m])
    return {"value": float(rr), "aux": {"p": float(pp), "n": int(m.sum())}, "operation": "corr"}


def eq074(df):  # 방류 T-N×T-P 상관 부호
    r = gx.cross_corr(_wdf(df), "방류_총질소(T-N)", "방류_총인(T-P)")
    return {"value": r["r"], "aux": r, "operation": "corr"}


def eq075(df):  # 유입×방류 회귀 결정계수 r^2
    r = gx.cross_linregress(_wdf(df), "유입하수량", "방류량")
    return {"value": r["r2"], "aux": r, "operation": "r2"}


# ==========================================================================
# MQ(다단계) — 1단계 엔티티 확정 → 2단계 계산. gt_process 전사.
#   보류: EQ078(T-P Θ pending)·EQ079(처리인구 미존재)·EQ120(배출량환산 미정의).
# ==========================================================================
def _temp_monthly(df):
    """ASOS 평균기온 전국 월별 평균(time_key→값)."""
    t = df[(df["category"] == "ASOS Weather") & (df["metric_id"] == "평균기온")]
    return t.groupby("time_key")["value"].mean().sort_index()


def eq036(df):  # PM2.5 최고 시도 → 그 시도 월별 추세 slope
    cat, met = resolve_metric("Ambient.PM2.5")
    top = gx.sido_means(_filter(df, cat, met), _STD_SIDOS).idxmax()
    slope = gx.trend_slope(_filter(df, cat, met, sido=top))["slope"]
    return {"value": slope, "aux": {"sido": str(top)}, "operation": "mq"}


def eq037(df):  # PM10 월평균 연간기준 초과 월수 최다 시도
    cat, met = resolve_metric("Ambient.PM10")
    theta, _ = th.annual_threshold(met)
    sub = _filter(df, cat, met)
    sub = sub[sub["sido"].isin(_STD_SIDOS)]
    mm = sub.groupby(["sido", "time_key"])["value"].mean()
    counts = mm.groupby("sido").apply(lambda s: int((s > theta).sum()))
    return {"value": float(counts.max()),
            "aux": {"sido": str(counts.idxmax()), "months": int(counts.max()), "theta": theta},
            "operation": "mq"}


def eq038(df):  # 최저 평균기온 월 → 그 달 전국 PM2.5 / 연평균 (몇 % 높은가)
    cold = _temp_monthly(df).idxmin()
    cat, met = resolve_metric("Ambient.PM2.5")
    pm = _filter(df, cat, met)
    m = float(pm[pm["time_key"] == cold]["value"].mean())
    annual = gx.agg_mean(pm)
    return {"value": (m / annual - 1) * 100,
            "aux": {"month": str(cold), "month_mean": m, "annual": annual}, "operation": "mq"}


def eq039(df):  # Benzene 상위 3 시도 → 각 PM2.5 mean > 전국 여부 (초과 개수)
    bmeans = gx.sido_means(_filter(df, *resolve_metric("HAPs.VOC.Benzene")), _STD_SIDOS)
    top3 = bmeans.sort_values(ascending=False).head(3).index.tolist()
    pcat, pmet = resolve_metric("Ambient.PM2.5")
    nat = gx.agg_mean(_filter(df, pcat, pmet))
    pm = gx.sido_means(_filter(df, pcat, pmet), _STD_SIDOS)
    above = [s for s in top3 if float(pm.get(s, float("nan"))) > nat]
    return {"value": float(len(above)),
            "aux": {"top3": top3, "above": above, "national": nat}, "operation": "mq"}


def eq040(df):  # pH 최저 월 → 그 달 전국 SO2 평균
    ph = gx.monthly_mean(_filter(df, *resolve_metric("AcidDep.pH")))
    low = ph.idxmin()
    scat, smet = resolve_metric("Ambient.SO2")
    so2 = _filter(df, scat, smet)
    return {"value": float(so2[so2["time_key"] == low]["value"].mean()),
            "aux": {"month": str(low)}, "operation": "mq"}


def eq076(df):  # 시설용량 최대 시도 → 그 시도 BOD mean (vs 전국)
    caps = gx.sido_sums(_filter(df, *resolve_metric("WWTP.시설용량")), _STD_SIDOS)
    top = caps.idxmax()
    bcat, bmet = resolve_metric("WWTP.방류BOD")
    bod = gx.agg_mean(_filter(df, bcat, bmet, sido=top))
    nat = gx.agg_mean(_filter(df, bcat, bmet))
    return {"value": bod, "aux": {"sido": str(top), "national": nat, "diff": bod - nat}, "operation": "mq"}


def eq077(df):  # 산업용 전력 top10 시군구 → 그 시군구 WWTP 시설용량 합 / 전국 %
    pss = gx.sigungu_sums(_filter(df, *resolve_metric("Power.산업용")))
    top10 = pss.sort_values(ascending=False).head(10).index.tolist()
    ww = _filter(df, *resolve_metric("WWTP.시설용량"))
    top_sum = float(ww[ww["admin_code"].isin(top10)]["value"].sum())
    total = float(ww["value"].sum())
    return {"value": top_sum / total * 100,
            "aux": {"top10_admin": [str(a) for a in top10], "n_joined": int(ww["admin_code"].isin(top10).sum())},
            "operation": "mq"}


def eq080(df):  # 가동률 P90 이상 vs P10 이하 시설 방류BOD mean 차
    w = _wdf(df)
    cap = gx.facility_series(w, "시설용량"); inf = gx.facility_series(w, "유입하수량")
    bod = gx.facility_series(w, "방류_생화학적 산소요구량(BOD)")
    common = sorted(set(cap.index) & set(inf.index) & set(bod.index))
    util = (inf.loc[common] / cap.loc[common]).replace([float("inf"), float("-inf")], pd.NA).dropna()
    b = bod.loc[util.index]
    p90, p10 = util.quantile(0.9), util.quantile(0.1)
    high = float(b[util >= p90].mean()); low = float(b[util <= p10].mean())
    return {"value": high - low, "aux": {"high_bod": high, "low_bod": low}, "operation": "mq"}


def eq116(df):  # 사용량 최대 시군구 → 그 시군구 월별 추세 slope
    cat, met = resolve_metric("Power.전체")
    ss = gx.sigungu_sums(_filter(df, cat, met))
    top = ss.idxmax()
    sub = _filter(df, cat, met)
    ms = sub[sub["admin_code"] == top].groupby("time_key")["value"].sum().sort_index()
    return {"value": gx._slope_of(ms)["slope"], "aux": {"admin": str(top)}, "operation": "mq"}


def eq117(df):  # 전국 평균기온 × 주택용 월합계 상관
    temp = _temp_monthly(df)
    home = gx.monthly_sum(_filter(df, *resolve_metric("Power.주택용")))
    r = gx.pearson_corr(temp, home)
    return {"value": r["r"], "aux": r, "operation": "mq"}


def eq118(df):  # 산업용 top10 시군구 합 / 전국 산업용 %
    ss = gx.sigungu_sums(_filter(df, *resolve_metric("Power.산업용")))
    top10 = float(ss.sort_values(ascending=False).head(10).sum())
    return {"value": top10 / float(ss.sum()) * 100, "aux": {"n": 10}, "operation": "mq"}


def eq119(df):  # 최고 평균기온 월 주택용 / 연중 최저 사용월 (배)
    hot = _temp_monthly(df).idxmax()
    home = gx.monthly_sum(_filter(df, *resolve_metric("Power.주택용")))
    return {"value": float(home[hot] / home.min()),
            "aux": {"hot_month": str(hot), "hot_use": float(home[hot]), "min_use": float(home.min())},
            "operation": "mq"}


# ==========================================================================
# SE(κ) 에너지 — 환산(계수) 질의 중 **계수가 약분/순위보존되어 R6-safe** 인 부분집합만.
#   전력배출계수·TOE 계수의 절대값이 필요한 질의(EQ101·102·104·107·109)는 외부 고시값
#   확보(G3) 전까지 pending. 아래 5문은 계수 없이 결정적으로 산출 가능(sheet gt_process 근거).
# ==========================================================================
def eq103(df):  # 부산/서울 환산값 비율(%) — 동일 계수 약분 → 사용량 비율
    cat, met = resolve_metric("Power.전체")
    b = gx.agg_sum(_filter(df, cat, met, sido="부산"))
    s = gx.agg_sum(_filter(df, cat, met, sido="서울"))
    return {"value": b / s * 100, "operation": "se_ratio",
            "aux": {"부산": b, "서울": s, "note": "배출계수 약분 → 사용량비 = 배출량비"}}


def eq105(df):  # 간접배출 상위5 시군구 = 사용량 상위5(계수 순위보존)
    top = gx.sigungu_sums(_filter(df, *resolve_metric("Power.전체"))).sort_values(ascending=False).head(5)
    tv = [float(v) for v in top.values]
    return {"value": tv[0], "operation": "sigungu_topk",
            "aux": {"top5": [{"admin": str(i), "value": float(v)} for i, v in top.items()],
                    "note": "배출량 순위 = 사용량 순위(계수 순위보존)"},
            "report_values": tv}


def eq106(df):  # 주택용 배출 최대 시군구 = 주택용 사용량 argmax(계수 순위보존)
    ss = gx.sigungu_sums(_filter(df, *resolve_metric("Power.주택용")))
    return {"value": float(ss.max()), "operation": "sigungu_argmax",
            "aux": {"admin": str(ss.idxmax()), "note": "배출 argmax = 사용량 argmax"}}


def eq108(df):  # 교육용/전체 배출 비중(%) — 계수 약분
    edu = gx.agg_sum(_filter(df, *resolve_metric("Power.교육용")))
    tot = gx.agg_sum(_filter(df, *resolve_metric("Power.전체")))
    return {"value": edu / tot * 100, "operation": "se_ratio",
            "aux": {"교육용": edu, "전체": tot, "note": "배출계수 약분 → 사용량비중 = 배출비중"}}


def eq110(df):  # 농사용 비중 >10% 시군구 수(계수 무관, 한전약관 농사용=metric_id 농사용)
    agr = gx.sigungu_sums(_filter(df, *resolve_metric("Power.농사용")))
    tot = gx.sigungu_sums(_filter(df, *resolve_metric("Power.전체")))
    ratio = (agr / tot).replace([float("inf"), float("-inf")], pd.NA).dropna()
    cnt = int((ratio > 0.10).sum())
    return {"value": float(cnt), "operation": "se_count",
            "aux": {"n_over10pct": cnt, "threshold": 0.10}}


DISPATCH = {
    "EQ103": eq103, "EQ105": eq105, "EQ106": eq106, "EQ108": eq108, "EQ110": eq110,
    "EQ001": eq001, "EQ003": eq003, "EQ019": eq019,
    "EQ031": eq031, "EQ081": eq081, "EQ092": eq092,
    # MQ 배치
    "EQ036": eq036, "EQ037": eq037, "EQ038": eq038, "EQ039": eq039, "EQ040": eq040,
    "EQ076": eq076, "EQ077": eq077, "EQ080": eq080,
    "EQ116": eq116, "EQ117": eq117, "EQ118": eq118, "EQ119": eq119,
    # RA 배치
    "EQ032": eq032, "EQ033": eq033, "EQ034": eq034, "EQ035": eq035,
    "EQ111": eq111, "EQ112": eq112, "EQ113": eq113, "EQ115": eq115,
    # 잔여 보강
    "EQ011": eq011, "EQ085": eq085, "EQ086": eq086, "EQ098": eq098, "EQ029": eq029,
    # WWTP(수질) SS/CA/RA
    "EQ041": eq041, "EQ042": eq042, "EQ043": eq043, "EQ044": eq044, "EQ045": eq045,
    "EQ046": eq046, "EQ047": eq047, "EQ048": eq048, "EQ049": eq049, "EQ050": eq050,
    "EQ051": eq051, "EQ052": eq052, "EQ053": eq053, "EQ055": eq055, "EQ057": eq057,
    "EQ071": eq071, "EQ072": eq072, "EQ074": eq074, "EQ075": eq075,
    # SE 대기질(연간 confirmed). EQ026(Benzene)·EQ027(Pb) 별표1 confirmed 반영. EQ029(pH)는 별도.
    "EQ021": eq021, "EQ022": eq022, "EQ023": eq023, "EQ024": eq024,
    "EQ025": eq025, "EQ026": eq026, "EQ027": eq027, "EQ028": eq028, "EQ030": eq030,
    # SS 배치
    "EQ002": eq002, "EQ004": eq004, "EQ005": eq005, "EQ006": eq006, "EQ007": eq007,
    "EQ008": eq008, "EQ009": eq009, "EQ010": eq010, "EQ082": eq082, "EQ083": eq083,
    "EQ084": eq084, "EQ087": eq087, "EQ088": eq088, "EQ089": eq089, "EQ090": eq090,
    # CA 배치
    "EQ012": eq012, "EQ013": eq013, "EQ014": eq014, "EQ015": eq015, "EQ016": eq016,
    "EQ017": eq017, "EQ018": eq018, "EQ020": eq020, "EQ091": eq091, "EQ093": eq093,
    "EQ094": eq094, "EQ095": eq095, "EQ096": eq096, "EQ097": eq097, "EQ099": eq099,
    "EQ100": eq100,
}

# 스모크 대상(§7.0). SE·MQ 는 pending(threshold_registry 미확정).
SMOKE_EQ_IDS = ["EQ001", "EQ003", "EQ019", "EQ031", "EQ081", "EQ092"]
# SE 대기질 산출 가능분(threshold confirmed). EQ026(Benzene)·EQ027(Pb) 별표1 추가.
SE_AIR_EQ_IDS = ["EQ021", "EQ022", "EQ023", "EQ024", "EQ025",
                 "EQ026", "EQ027", "EQ028", "EQ030"]

# 전체 120질의(gt_computed_full.json 재현용 드라이버). 미구현 eq_id 는 compute() 가 pending 처리.
FULL_EQ_IDS = [f"EQ{i:03d}" for i in range(1, 121)]


# ==========================================================================
# 질의 메타 로드 (동결 xlsx, 읽기 전용)
# ==========================================================================
def load_query_meta() -> dict[str, dict]:
    import openpyxl
    wb = openpyxl.load_workbook(config.EVAL_QUERIES_XLSX, read_only=True, data_only=True)
    ws = wb["평가질의"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])
    idx = {name: i for i, name in enumerate(hdr)}
    meta = {}
    for r in rows[1:]:
        eq = r[idx["eq_id"]]
        if eq is None:
            continue
        meta[eq] = {
            "type": r[idx["type"]],
            "domain": r[idx["domain"]],
            "query_text": r[idx["query_text (원문)"]],
            "target_metric": r[idx["target_metric"]],
            "spatial_scope": r[idx["spatial_scope"]],
            "time_scope": r[idx["time_scope"]],
            "gt_process": r[idx["gt_process (결정적 산출 단계)"]],
            "gt_output_type": r[idx["gt_output_type (출력 형태·단위)"]],
            "gt_unit": r[idx["gt_unit"]],
            "npr_match": r[idx["npr_match"]],
        }
    wb.close()
    return meta


def _script_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def compute(eq_ids: list[str] | None = None) -> dict:
    """지정 eq_id 들의 GT 산출. 반환: {eq_id: {value, aux, meta..., gt_status}}."""
    eq_ids = eq_ids or SMOKE_EQ_IDS
    df = sp.load_normalized()
    meta = load_query_meta()
    now = datetime.now(timezone.utc).isoformat()
    sh = _script_hash()
    out: dict[str, dict] = {}
    for eq in eq_ids:
        if eq not in DISPATCH:
            out[eq] = {"gt_status": "pending", "reason": "미구현(SE/MQ 또는 범위 외)"}
            continue
        m = meta.get(eq, {})
        try:
            r = DISPATCH[eq](df)
            out[eq] = {
                "gt_status": "computed",
                "value": r["value"], "aux": r["aux"], "operation": r.get("operation"),
                "report_values": r.get("report_values")
                or ce.report_values(r.get("operation"), r["value"], r["aux"]),
                "npr_match": m.get("npr_match"), "gt_unit": m.get("gt_unit"),
                "gt_output_type": m.get("gt_output_type"),
                "gt_process": m.get("gt_process"), "query_text": m.get("query_text"),
                "type": m.get("type"), "domain": m.get("domain"),
                "script_hash": sh, "computed_at": now,
            }
        except Exception as e:  # noqa: BLE001 — 산출 실패는 해당 셀만 pending 처리
            out[eq] = {"gt_status": "error", "reason": f"{type(e).__name__}: {e}"}
    return out


_OUT_FULL = config._REPO_ROOT / "phd_experiment" / "data" / "gt_computed_full.json"


def main() -> int:
    import sys
    full = "--full" in sys.argv[1:]
    eq_ids, out = (FULL_EQ_IDS, _OUT_FULL) if full else (SMOKE_EQ_IDS, _OUT)
    result = compute(eq_ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    computed = sum(1 for r in result.values() if r.get("gt_status") == "computed")
    print(f"[compute_gt] {len(result)}건 중 computed={computed} → {out}")
    for eq, r in result.items():
        status = r.get("gt_status")
        val = r.get("value")
        print(f"  {eq}: {status:9} value={val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
