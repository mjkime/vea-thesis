"""VEA 실험 전역 설정 (CLAUDE.md 정본).

- NPR 동결 상수(§5): ε=0.01 · 유효숫자 2자리 · 부호 규칙. 변경 시 v2.0 브랜치+사유 로그.
- 조건 A~E canonical enum(§6): 결과 CSV/러너/router 에 이 값 그대로 사용.
- 실데이터 스키마 12컬럼(§4).
- 미결 파라미터(R6): REQUIRED 센티넬로 표시, 미설정 접근 시 raise (임의값 금지).

주의: 이 파일에는 LLM 호출을 넣지 않는다(문자열 상수 model id 만 보유).
"""
from __future__ import annotations

import os
from enum import Enum
from pathlib import Path

# ==========================================================================
# 0. 경로 (.env 로부터) — 하드코딩 금지, 미설정 시 명시적 실패
# ==========================================================================
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """의존성 없는 최소 .env 로더 (python-dotenv 미설치 대비). 기존 os.environ 우선."""
    env_path = _REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


_load_dotenv()


def _get_path(env_key: str, default: str | None = None) -> Path:
    val = os.environ.get(env_key, default)
    if not val:
        raise RuntimeError(
            f"[config] 환경변수 {env_key} 가 설정되지 않았습니다. .env 를 확인하세요 (R6)."
        )
    p = Path(val)
    if not p.is_absolute():
        p = (_REPO_ROOT / p).resolve()
    return p


# LEGACY_ROOT / DATA_ROOT 는 접근 시점에 검증 (import 만으로 실패하지 않도록 lazy)
def legacy_root() -> Path:
    return _get_path("LEGACY_ROOT")


def data_root() -> Path:
    """inventory_long.parquet 경로. legacy·신규가 동일 파일을 읽어야 A vs D/E 비교 유효."""
    return _get_path("DATA_ROOT")


EVAL_QUERIES_XLSX = _REPO_ROOT / "data" / "eval_queries_v1.0_freeze.xlsx"  # 동결 v1.0 (수정 금지)
THRESHOLD_REGISTRY_XLSX = _REPO_ROOT / "data" / "threshold_registry_v0.1.xlsx"
THRESHOLD_REGISTRY_JSON = _REPO_ROOT / "phd_experiment" / "data" / "threshold_registry.json"  # G3 생성 대상

# ==========================================================================
# 1. 재현성 (§2.2, R5)
# ==========================================================================
SEED = 42
TEMPERATURE = 0
NUM_CTX = 8192  # Ollama 로컬 LLM (VRAM 여유 확보, 8192 이하)

# ==========================================================================
# 2. 모델 구성 (§2.1 정본·선행연구 승계)
# ==========================================================================
LOCAL_LLM_MODEL = "llama3.1:8b-instruct-q4_K_M"       # Proposed/A — Ollama, ~5GB
OLLAMA_API_BASE = "http://localhost:11434/v1"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"      # RAG — CPU 강제(GPU 점유 회피)
EMBEDDING_DEVICE = "cpu"                                # §2.2 절대 CPU
BASELINE_LLM_MODEL = "gpt-4o-mini-2024-07-18"          # Baseline 응답 — OpenAI
JUDGE_MODEL = "gpt-4o-2024-08-06"                       # Faithfulness 판정(blind) — OpenAI

OLLAMA_OPTIONS = {"seed": SEED, "temperature": TEMPERATURE, "num_ctx": NUM_CTX}

# ==========================================================================
# 3. NPR 동결 정의 (§5 — 질의셋 v1.0 FREEZE 확정. 임의 변경 금지)
#     NPR_exact  : ||v_Ỹ - v_X|| < ε,  ε = 0.01
#     NPR_approx : 유효숫자 2자리 일치
#     NPR_dir    : sign(v_Ỹ) = sign(v_X)
#     포함관계    : exact ⊆ approx ⊆ dir
# ==========================================================================
NPR_FROZEN_VERSION = "v1.0"
NPR_EPS_EXACT = 0.01          # exact 절대오차 임계 (동결)
NPR_APPROX_SIGFIGS = 2        # approx 유효숫자 자리수 (동결)
# 부호 규칙: 0 은 부호 0 으로 취급. 부호 일치 시 dir 통과.
NPR_ZERO_SIGN_TOL = 0.0       # |v| <= tol 이면 sign=0 (동결값 0.0 = 정확히 0만 0)


class NPRTier(str, Enum):
    """NPR 판정 계층 (평가질의 시트 npr_match 열)."""
    EXACT = "exact"
    APPROX = "approx"
    DIR = "dir"


# ==========================================================================
# 4. 질의 5유형 (§4 L1 폐쇄집합 enum, ①번 방어: 미분류는 reject)
# ==========================================================================
class QueryType(str, Enum):
    SS = "SS"   # Simple Statistics (집계, 직접관찰)     — npr 기본 exact
    CA = "CA"   # Comparative Analysis (비교·순위)       — 행별
    SE = "SE"   # Standard Evaluation (기준 대조 Θ)      — approx(환산)  [threshold_registry 필요]
    RA = "RA"   # Regression/Trend (회귀·상관·추세)      — dir(부호)
    MQ = "MQ"   # Multi-step Query (다단계 조합)          — 행별


# ==========================================================================
# 5. Ablation 조건 A~E canonical 명칭 (§6 — 명칭 고정 규칙)
#     결과 CSV condition 열·러너·router 에 이 value 그대로 사용.
#     legacy enum(BASELINE/PROPOSED/*_STANDALONE)은 결과에 노출 금지 → 아래 매핑으로 기록.
# ==========================================================================
class Condition(str, Enum):
    A = "VEA_full"                 # 신규 vea 전체 + Verifier (본체)
    B = "VEA_compute_by_LLM"       # 계산을 LLM 으로 (PoT 유사) — legacy POT 경로 adapter 경유 (비교군)
    C = "VEA_without_verifier"     # A 에서 Verifier off (대조)
    D = "Previous_rule_system"     # 선행연구 rule 시스템 — legacy coordinator adapter 경유 (비교군)
    E = "End_to_end_LLM"           # 단일 LLM 직접 처리 — legacy standalone adapter 경유 (비교군)


# canonical → legacy enum 문자열 매핑 (adapter 내부에서만 사용).
# B(PoT)는 legacy POT_ENABLED 경로(coordinator+PoT), 별도 enum 아님 → 표식 문자열.
CONDITION_TO_LEGACY = {
    Condition.B: "POT_ENABLED",       # legacy coordinator + PoT 경로
    Condition.D: "PROPOSED",          # legacy 멀티에이전트 rule 파이프라인
    Condition.E: "LLAMA_STANDALONE",  # legacy 단일 LLM 직접 (로컬). GPT 변형은 GPT_STANDALONE
}
CONDITIONS_LEGACY = (Condition.B, Condition.D, Condition.E)   # adapter 경유(비교군)
CONDITIONS_NEW = (Condition.A, Condition.C)                    # 신규 vea
VERIFIER_ENABLED = {Condition.A: True, Condition.C: False}     # C 는 Verifier off

# ==========================================================================
# 6. 실데이터 스키마 (§4 — inventory_long.parquet 실측 12컬럼)
# ==========================================================================
SCHEMA_COLUMNS = [
    "time_key", "global_station_id", "station_id", "admin_code",
    "category", "metric_id", "value", "unit", "qc_flag",
    "spatial_level", "mapping_status", "mapping_confidence",
]
# 전 유형 공통 선필터 (GT·Compute·NPR 모두 동일 적용 — §8 체크리스트)
QC_FILTER_COLUMN = "qc_flag"
QC_FILTER_VALUE = "OK"

# spatial_level 값 (정본 spatial_unit ↔ 실데이터 spatial_level 통일 명칭)
SPATIAL_LEVELS = ("station", "sido", "sigungu", "facility")

# 값 정합 주의(§4): category 공백형, metric_id 하이픈형
CATEGORY_AMBIENT_AIR = "Ambient Air"   # 공백 포함
METRIC_PM10 = "PM-10"                  # 하이픈
METRIC_PM25 = "PM-2.5"                 # 하이픈

# ==========================================================================
# 7. 지역 admin_code 매핑 (§4·§11 G1 — sido 컬럼 없음 → admin_code 집합 매핑)
#     출처: 행정표준코드(시도 2자리). legacy config/settings.REGION_CODES 승계.
#     주의: 실제 admin_code 자릿수/prefix 는 G1 단계에서 parquet 실값으로 검증 후 확정.
# ==========================================================================
SIDO_CODE = {
    "서울": "11", "부산": "26", "대구": "27", "인천": "28", "광주": "29",
    "대전": "30", "울산": "31", "세종": "36", "경기": "41", "강원": "42",
    "충북": "43", "충남": "44", "전북": "45", "전남": "46", "경북": "47",
    "경남": "48", "제주": "50",
}
# spatial_scope('전국'·'수도권'·'시도=서울')를 admin_code prefix 집합으로 결정적 변환.
# G1 에서 실데이터 admin_code 로 검증한다(추정 하드코딩 아님 — 표준코드 근거).
SUDOGWON_SIDO = ("서울", "인천", "경기")   # 수도권 = 서울+인천+경기


# ==========================================================================
# 8. 미결 파라미터 가드 (R6 — 임의값 금지)
# ==========================================================================
class _Required:
    """미결 파라미터 센티넬. 접근/사용 시 raise. 절대 임의값으로 대체 금지."""
    def __init__(self, note: str):
        self.note = note

    def __repr__(self) -> str:  # pragma: no cover
        return f"<REQUIRED: {self.note}>"


def require(value, note: str):
    """미결 파라미터가 채워졌는지 확인. 미설정(_Required/None)이면 fail-fast."""
    if isinstance(value, _Required) or value is None:
        raise RuntimeError(f"[config] 미결 파라미터 사용 시도 (R6): {note}. [결정 필요] — 임의값 금지.")
    return value


# SE 임계값 Θ 는 threshold_registry(G3) 에서 로드. 코드 상수 하드코딩 금지(§11 SE).
SE_THRESHOLD_SOURCE = _Required("SE Θ 는 threshold_registry.json(G3)에서 로드 — 코드 상수 금지")

# ==========================================================================
# 9. 실험 규모 (정본 S15)
# ==========================================================================
N_QUERIES = 120          # 5유형 × 3도메인 균형
N_REPEATS = 3            # 반복
N_CONDITIONS = 5         # A~E
TOTAL_RUNS = N_QUERIES * N_CONDITIONS * N_REPEATS  # 1,800

# 스모크런 (§7.0 오늘 스코프) — SS·CA·RA 위주 6질의 × 5조건 × 1반복
SMOKE_N_QUERIES = 6
SMOKE_N_REPEATS = 1
