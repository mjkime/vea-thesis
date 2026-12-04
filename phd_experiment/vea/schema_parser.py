"""L0 SchemaParser — raw parquet → 공통 스키마 정규화 (결정적, LLM 금지).

계약(§4): raw DataFrame + 원천 메타 → 공통 스키마 정규화 레코드.
- 전 유형 공통 선필터 qc_flag=='OK' (GT·Compute·NPR 동일 적용, §8).
- 단위 표기 정규화(㎍/㎥ → µg/m³ 표시). 수치 value 는 변형하지 않는다.
- 지역(sido) 파생: admin_code 는 소스별 체계가 다르므로 '검증된 매핑'만 부여, 그 외 None.
  (Ambient Air = AirKorea 코드, Power = 표준 행정코드 — G1 매핑 §11.)

이 파일에는 LLM 호출이 없다(§4 불변식).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from phd_experiment import config

# 공통 스키마 9필드 (정규화 출력). qc_flag 는 필터 후 제거, mapping_* 는 분석 비사용.
COMMON_SCHEMA_FIELDS = [
    "time_key", "global_station_id", "station_id", "admin_code", "sido",
    "category", "metric_id", "value", "unit", "spatial_level",
]

# 단위 표기 정규화 (표시용. 수치 불변).
UNIT_DISPLAY = {
    "㎍/㎥": "µg/m³",
    "": None,
}


class G1PendingError(RuntimeError):
    """검증되지 않은 지역/매핑 사용 시도 (R6 — 임의 매핑 금지)."""


# ==========================================================================
# G1 지역 매핑 (검증된 항목만. 데이터 실측으로 확인된 prefix 만 등록.)
#   category_group: 'air'(Ambient Air/HAPs/Metals/AcidDep) vs 'power'(Power)
#   값 근거: datasets/inventory_long.parquet 실측 admin_code prefix (2026-07-03 검증).
#   미등록 (sido, group) 조합은 G1PendingError → NPR 채점 불가(정직한 실패).
# ==========================================================================
_CROSSWALK_PATH = config._REPO_ROOT / "phd_experiment" / "data" / "region_crosswalk.json"


@lru_cache(maxsize=1)
def _crosswalk() -> dict:
    """G1 지역 크로스워크 로드(build_region_crosswalk 산출물).

    air_station_to_sido: 대기질 station_id(6자리)→시도 (legacy 부록1.6 근거, authoritative).
    power_prefix_to_sido: 에너지 admin_code[:2]→시도 (행정표준코드).
    """
    if not _CROSSWALK_PATH.exists():
        raise RuntimeError(
            "[G1] region_crosswalk.json 없음. "
            "`python -m phd_experiment.evaluation.build_region_crosswalk` 실행 필요."
        )
    return json.loads(_CROSSWALK_PATH.read_text(encoding="utf-8"))


_AIR_CATEGORIES = {"Ambient Air", "HAPs (VOCs)", "HAPs (PAHs)", "Heavy Metals", "Acid Deposition"}

# G1 metric 매핑 (target_metric → 실 category/metric_id). 검증된 항목만(§11).
#   의사코드 metric(PM2.5, 전체 …) → 실값(PM-2.5, '합 계'). 미등록은 G1PendingError.
METRIC_MAP = {
    "Ambient.PM2.5": ("Ambient Air", "PM-2.5"),
    "Ambient.PM10": ("Ambient Air", "PM-10"),
    "Ambient.SO2": ("Ambient Air", "SO2"),
    "Ambient.NO2": ("Ambient Air", "NO2"),
    "Ambient.O3": ("Ambient Air", "O3"),
    "Ambient.CO": ("Ambient Air", "CO"),
    "HAPs.VOC.Benzene": ("HAPs (VOCs)", "Benzene"),
    "AcidDep.pH": ("Acid Deposition", "pH"),
    "Metals.Pb": ("Heavy Metals", "납(Pb)"),        # 실값 한글형
    "Power.전체": ("Power", "합 계"),                 # '전체' → '합 계'(공백 포함 실값)
    "Power.주택용": ("Power", "주택용"),
    "Power.산업용": ("Power", "산업용"),
    "Power.교육용": ("Power", "교육용"),
    "Power.농사용": ("Power", "농사용"),
    "Power.일반용": ("Power", "일반용"),
    # WWTP(수질) — 총계 지표(물리/생물/고도 세부 아님). 실값 정확 표기.
    "WWTP.시설용량": ("WWTP", "시설용량"),
    "WWTP.유입하수량": ("WWTP", "유입하수량"),
    "WWTP.방류량": ("WWTP", "방류량"),
    "WWTP.방류BOD": ("WWTP", "방류_생화학적 산소요구량(BOD)"),
    "WWTP.방류TOC": ("WWTP", "방류_총유기탄소(TOC)"),
    "WWTP.방류SS": ("WWTP", "방류_부유물질량(SS)"),
    "WWTP.방류T-N": ("WWTP", "방류_총질소(T-N)"),
    "WWTP.방류T-P": ("WWTP", "방류_총인(T-P)"),
}


def resolve_metric(target_metric: str) -> tuple[str, str]:
    """target_metric → (category, metric_id). 미등록이면 G1PendingError(임의 매핑 금지)."""
    if target_metric not in METRIC_MAP:
        raise G1PendingError(
            f"[G1] 미등록 target_metric={target_metric}. 실 category/metric_id 매핑 확정 필요."
        )
    return METRIC_MAP[target_metric]


def category_group(category: str) -> str:
    if category in _AIR_CATEGORIES:
        return "air"
    if category == "Power":
        return "power"
    if category == "WWTP":
        return "wwtp"
    return "other"


def filter_records(df: pd.DataFrame, category: str, metric_id: str,
                   sido: str | None = None) -> pd.DataFrame:
    """category+metric_id (+옵션 지역) 필터. qc 는 normalized 단계에서 이미 OK.

    지역은 크로스워크로 파생된 sido 컬럼 == sido_name 으로 필터(§4·§11 G1).
    WWTP(주소 혼재 등) 미지원 도메인에 sido 요청 시 G1PendingError(임의 매핑 금지, R6).
    """
    m = (df["category"] == category) & (df["metric_id"] == metric_id)
    sub = df[m]
    if sido is not None:
        grp = category_group(category)
        if grp not in ("air", "power", "wwtp"):
            raise G1PendingError(f"[G1] {grp} 도메인 지역매핑 미지원. sido={sido}")
        if "sido" not in sub.columns:
            sub = sub.assign(sido=_derive_sido(sub))
        # WWTP 시도 필터는 mapped 시설 기준(주소형 unmapped 제외 — 문서화된 한계).
        sub = sub[sub["sido"] == sido]
    return sub


# ==========================================================================
# 로드·필터·정규화
# ==========================================================================
@lru_cache(maxsize=1)
def load_raw() -> pd.DataFrame:
    """DATA_ROOT parquet 로드 + 12컬럼 검증. legacy·신규 동일 파일(§8)."""
    path = config.data_root()
    df = pd.read_parquet(path)
    missing = [c for c in config.SCHEMA_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"[schema_parser] 스키마 컬럼 누락: {missing}")
    return df


def apply_qc_filter(df: pd.DataFrame) -> pd.DataFrame:
    """공통 선필터 qc_flag=='OK' (GT·Compute·NPR 동일, §8)."""
    return df[df[config.QC_FILTER_COLUMN] == config.QC_FILTER_VALUE].copy()


def _derive_sido(df: pd.DataFrame) -> pd.Series:
    """크로스워크로 sido 라벨 파생. 대기질=station_id(6)→시도, 에너지=admin_code[:2]→시도.

    매핑 불가(WWTP·해양배경·미등록)는 None. 근거: region_crosswalk.json(G1 산출물).
    """
    cw = _crosswalk()
    air_map = cw["air_station_to_sido"]
    pow_map = cw["power_prefix_to_sido"]   # 표준 행정코드 2자리 (Power·WWTP 공용)
    groups = df["category"].map(category_group)
    result = pd.Series(None, index=df.index, dtype="object")
    is_air = (groups == "air").to_numpy()
    is_pow = (groups == "power").to_numpy()
    is_wwtp = (groups == "wwtp").to_numpy()
    if "station_id" in df.columns:
        result[is_air] = df.loc[is_air, "station_id"].astype("string").map(air_map)
    adm = df["admin_code"].astype("string")
    adm2 = adm.str[:2]
    result[is_pow] = adm2[is_pow].map(pow_map)
    # WWTP: mapping_status='mapped' ⟺ 순수 5자리 표준코드. 주소형(unmapped)은 None.
    adm5_ok = adm.str.match(r"^\d{5}$")
    wwtp_mapped = is_wwtp & adm5_ok.to_numpy()
    result[wwtp_mapped] = adm2[wwtp_mapped].map(pow_map)
    return result


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """공통 스키마 9필드 정규화. 수치 불변, 표시단위·sido 파생만 추가."""
    out = df.copy()
    out["sido"] = _derive_sido(out)
    out["unit_display"] = out["unit"].map(lambda u: UNIT_DISPLAY.get(u, u))
    cols = [c for c in COMMON_SCHEMA_FIELDS if c in out.columns]
    return out[cols + [c for c in ["unit_display"] if c in out.columns]]


def load_normalized() -> pd.DataFrame:
    """편의: 로드 → qc 필터 → 정규화."""
    return normalize(apply_qc_filter(load_raw()))
