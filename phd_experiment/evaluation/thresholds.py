"""SE(κ) 임계값 Θ 로더 (threshold_registry.json 경유, LLM 금지).

- Θ 코드 상수 하드코딩 금지(§11 SE) — confirmed 레지스트리 항목에서만 로드.
- pending/미등록 metric 은 G1PendingError → SE GT 산출 보류(R6, 근거 없는 기준값 금지).
"""
from __future__ import annotations

import json
from functools import lru_cache

from phd_experiment import config
from phd_experiment.vea.schema_parser import G1PendingError

_PATH = config._REPO_ROOT / "phd_experiment" / "data" / "threshold_registry.json"


@lru_cache(maxsize=1)
def _registry() -> dict:
    if not _PATH.exists():
        raise RuntimeError(
            "[SE] threshold_registry.json 없음. "
            "`python -m phd_experiment.evaluation.build_threshold_registry` 실행 필요."
        )
    return json.loads(_PATH.read_text(encoding="utf-8"))["thresholds"]


def annual_threshold(metric_id: str) -> tuple[float, dict]:
    """metric_id 의 confirmed '연간' 기준값 Θ 반환. 미확정/미등록이면 G1PendingError.

    metric_id 는 실데이터 하이픈형('PM-2.5','PM-10','SO2' 등).
    """
    for tid, e in _registry().items():
        if (e.get("metric_id") == metric_id and e.get("적용조건") == "연간"
                and e.get("검증상태") == "confirmed" and e.get("기준값_num") is not None):
            return float(e["기준값_num"]), e
    raise G1PendingError(
        f"[SE] metric={metric_id} 의 confirmed 연간 기준값 없음(레지스트리 pending/미등록). "
        f"threshold_registry 확정 전까지 SE GT 산출 보류(R6)."
    )
