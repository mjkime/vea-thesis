"""정답 수치 결정적 산출기 (gt_executor) — NPR 기준값 프리미티브 (LLM 금지).

GT(compute_gt)와 Compute(compute_engine)가 **동일하게** 호출하는 결정적 연산 집합.
두 경로가 같은 프리미티브를 쓰므로 상호 대조로 검증된다(§7[3][4]).

원칙(§11.1):
- 입력 DataFrame 은 이미 category/metric/qc 필터가 적용된 상태를 가정.
- 난수·비결정 금지. groupby 는 정렬 후 집계. std 는 ddof 명시.
- 반환은 스칼라 또는 결정적 dict.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd
from scipy import stats

_VALUE = "value"
_TIME = "time_key"

# ppb→㎍/㎥ 환산 (기체상 대기오염물질). 표준상태 25℃·1atm 몰부피 Vm=24.45 L/mol —
# 대기오염공정시험기준(ES 01000). ㎍/㎥ = ppb × MW / Vm. Θ(회귀 상수) 아닌 물리 환산상수라
# 코드 상수 허용(§11.2). EQ026 벤젠 초과판정은 0/25℃ 환산계수 선택에 불변(최대치가 Θ의 절반 수준).
_MOLAR_VOLUME_25C = 24.45
_MW_BENZENE = 78.11
PPB_TO_UGM3_BENZENE = _MW_BENZENE / _MOLAR_VOLUME_25C   # ≈ 3.1947


def _values(df: pd.DataFrame) -> pd.Series:
    if _VALUE not in df.columns:
        raise KeyError("[gt_executor] 'value' 컬럼 없음")
    return df[_VALUE].astype(float)


# --- 집계 (SS) -------------------------------------------------------------
def agg_mean(df: pd.DataFrame) -> float:
    return float(_values(df).mean())


def agg_sum(df: pd.DataFrame) -> float:
    return float(_values(df).sum())


def agg_max(df: pd.DataFrame) -> float:
    return float(_values(df).max())


def agg_min(df: pd.DataFrame) -> float:
    return float(_values(df).min())


def agg_std(df: pd.DataFrame, ddof: int = 1) -> float:
    return float(_values(df).std(ddof=ddof))


# --- 시간 그룹 집계 (SS·CA) ------------------------------------------------
def monthly_mean(df: pd.DataFrame) -> pd.Series:
    """time_key 별 value 평균, time_key 오름차순 정렬(결정적)."""
    return df.groupby(_TIME)[_VALUE].mean().sort_index()


def monthly_mean_max(df: pd.DataFrame) -> float:
    """groupby(time_key).mean().max() — 월평균의 최댓값."""
    return float(monthly_mean(df).max())


def monthly_mean_maxmin_diff(df: pd.DataFrame) -> dict:
    """groupby(time_key).mean() → (max, min, max−min) 및 해당 월."""
    mm = monthly_mean(df)
    return {
        "max_month": str(mm.idxmax()), "max_value": float(mm.max()),
        "min_month": str(mm.idxmin()), "min_value": float(mm.min()),
        "diff": float(mm.max() - mm.min()),
    }


# --- 추세 (RA) -------------------------------------------------------------
def _slope_of(series: pd.Series) -> dict:
    x = list(range(1, len(series) + 1))
    lr = stats.linregress(x, series.values)
    return {"slope": float(lr.slope), "intercept": float(lr.intercept),
            "rvalue": float(lr.rvalue), "n_points": int(len(series))}


def trend_slope(df: pd.DataFrame) -> dict:
    """linregress(month_index, 월평균).slope — 농도(대기질)용."""
    return _slope_of(monthly_mean(df))


def trend_slope_sum(df: pd.DataFrame) -> dict:
    """linregress(month_index, 월합계).slope — 사용량(에너지)용(kWh/월)."""
    return _slope_of(monthly_sum(df))


def pearson_corr(series_a: pd.Series, series_b: pd.Series) -> dict:
    """두 월별 시계열의 pearson 상관 (공통 time_key 정렬). r·p·n 반환."""
    common = sorted(set(series_a.index) & set(series_b.index))
    a = series_a.loc[common].to_numpy()
    b = series_b.loc[common].to_numpy()
    r, p = stats.pearsonr(a, b)
    return {"r": float(r), "p": float(p), "n": int(len(common))}


# --- 시설 단위 횡단 (WWTP 스냅샷) ------------------------------------------
def facility_series(df_cat: pd.DataFrame, metric_id: str,
                    id_col: str = "global_station_id") -> pd.Series:
    """category 필터된 df 에서 metric 의 **시설당 1값**(중복 행은 평균) Series.

    일부 시설은 metric 당 복수 행 → '시설별' 정의에 맞게 시설 단위로 집계(mean).
    """
    return df_cat[df_cat["metric_id"] == metric_id].groupby(id_col)["value"].mean()


def facility_pair(df_cat: pd.DataFrame, metric_a: str, metric_b: str):
    """두 metric 의 공통 시설 정렬 값 (a, b) numpy. 비유한값 제거."""
    import numpy as np
    a = facility_series(df_cat, metric_a)
    b = facility_series(df_cat, metric_b)
    common = sorted(set(a.index) & set(b.index))
    av, bv = a.loc[common].to_numpy(dtype=float), b.loc[common].to_numpy(dtype=float)
    m = np.isfinite(av) & np.isfinite(bv)
    return av[m], bv[m]


def cross_corr(df_cat: pd.DataFrame, metric_a: str, metric_b: str) -> dict:
    """시설 간 pearson 상관(r·p·n)."""
    a, b = facility_pair(df_cat, metric_a, metric_b)
    r, p = stats.pearsonr(a, b)
    return {"r": float(r), "p": float(p), "n": int(len(a))}


def cross_linregress(df_cat: pd.DataFrame, x_metric: str, y_metric: str) -> dict:
    """시설 간 linregress(x_metric, y_metric). slope·rvalue·r2 반환."""
    a, b = facility_pair(df_cat, x_metric, y_metric)
    lr = stats.linregress(a, b)
    return {"slope": float(lr.slope), "rvalue": float(lr.rvalue),
            "r2": float(lr.rvalue ** 2), "n": int(len(a))}


def nunique_stations(df: pd.DataFrame) -> int:
    return int(df["station_id"].nunique())


# --- 월별 합계 (에너지 SS·CA) ----------------------------------------------
def monthly_sum(df: pd.DataFrame) -> pd.Series:
    """time_key 별 value 합계, time_key 오름차순."""
    return df.groupby(_TIME)[_VALUE].sum().sort_index()


def monthly_sum_argmax(df: pd.DataFrame) -> dict:
    """groupby(time_key).sum() → (idxmax 월, 최댓값)."""
    ms = monthly_sum(df)
    return {"max_month": str(ms.idxmax()), "max_value": float(ms.max())}


# --- 시도/시군구 집계 (CA·SE) ----------------------------------------------
def sido_means(df: pd.DataFrame, valid_sidos) -> pd.Series:
    """표준 시도(valid_sidos)로 한정한 sido별 value 평균, sido 정렬. sido 컬럼 필요."""
    sub = df[df["sido"].isin(list(valid_sidos))]
    return sub.groupby("sido")["value"].mean().sort_index()


def sido_sums(df: pd.DataFrame, valid_sidos) -> pd.Series:
    """표준 시도별 value 합계(에너지). sido 컬럼 필요."""
    sub = df[df["sido"].isin(list(valid_sidos))]
    return sub.groupby("sido")["value"].sum().sort_index()


def sigungu_sums(df: pd.DataFrame) -> pd.Series:
    """admin_code(시군구) 별 value 합계, 정렬(에너지 시군구별)."""
    return df.groupby("admin_code")[_VALUE].sum().sort_index()


def sido_argmax(means: pd.Series) -> dict:
    """sido별 집계 Series에서 최대 시도·값."""
    return {"sido": str(means.idxmax()), "value": float(means.max())}


def sido_argmin(means: pd.Series) -> dict:
    return {"sido": str(means.idxmin()), "value": float(means.min())}


def sido_topk(means: pd.Series, k: int = 5) -> list:
    """상위 k 시도 (값 내림차순). [(sido, value), ...]."""
    top = means.sort_values(ascending=False).head(k)
    return [{"sido": str(i), "value": float(v)} for i, v in top.items()]


# --- 월/계절 필터 (CA·RA) --------------------------------------------------
def _month_of(tk) -> int:
    return int(str(tk).split("-")[1])


def month_filter(df: pd.DataFrame, months) -> pd.DataFrame:
    return df[df[_TIME].map(_month_of).isin(list(months))]


def season_compare(df: pd.DataFrame, months_a, months_b,
                   label_a: str, label_b: str, agg: str = "mean") -> dict:
    """월 필터 2그룹에 mean|sum 적용 후 차·대소(계절 비교)."""
    fa = getattr(month_filter(df, months_a)[_VALUE], agg)()
    fb = getattr(month_filter(df, months_b)[_VALUE], agg)()
    fa, fb = float(fa), float(fb)
    return {label_a: fa, label_b: fb, "diff": fa - fb, "higher": label_a if fa >= fb else label_b}


# --- 2그룹 비교 (CA) -------------------------------------------------------
def two_group_compare(
    df_a: pd.DataFrame, df_b: pd.DataFrame,
    label_a: str, label_b: str,
    agg: Callable[[pd.DataFrame], float] = agg_mean,
) -> dict:
    """두 그룹에 동일 집계 적용 후 차·대소. agg 기본 mean(SS형 비교는 sum 지정)."""
    va, vb = agg(df_a), agg(df_b)
    return {
        label_a: va, label_b: vb,
        "diff": va - vb,
        "higher": label_a if va >= vb else label_b,
    }
