"""L5 Verifier — 응답수치 ↔ 계산결과 대조·차단·재생성 (LLM 절대 금지, §4).

계약(§4): 응답 텍스트 + Compute JSON → {npr_tier, pass/block, 재생성 트리거}.
- 조건 A(VEA_full)에서 활성, C(VEA_without_verifier)에서 비활성(토글).
- 결정적: 응답에서 수치를 추출해 Compute 의 권위 수치와 NPR 대조.
- 주장 필연성 실증(§9 ③): C 제거 시 NPR 하락을 정량화하기 위한 게이트.

이 파일에는 ollama/openai/transformers/llm 호출이 없다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from phd_experiment.evaluation import npr as npr_mod

# 지표명에 박힌 숫자(PM2.5·PM-10 등)를 값으로 오추출하지 않도록 선제거.
_METRIC_TOKEN_RE = re.compile(r"PM-?2\.5|PM-?10", re.IGNORECASE)
# 수치 토큰: 부호·천단위콤마·소수·지수. 선행이 단어문자/점이면 제외(토큰 내부 숫자 방지).
# 후행 가드는 두지 않는다(한글이 숫자 뒤에 바로 붙는 '22.25이고' 에서 소수 절단 방지).
_NUM_RE = re.compile(
    r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
)


def extract_numbers(text: str) -> list[float]:
    """응답 텍스트에서 수치 후보 추출(콤마 제거, 지표명 숫자 제외). 결정적."""
    cleaned = _METRIC_TOKEN_RE.sub(" ", text or "")
    out: list[float] = []
    for tok in _NUM_RE.findall(cleaned):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


@dataclass
class VerifyResult:
    passed: bool                 # 응답이 모든 핵심 수치(report_values)를 요구 tier 로 담았는가
    blocked: bool                # 차단 여부(= not passed)
    regenerate: bool             # 재생성 트리거
    npr_tier: str                # 최약 tier (모든 값 중 가장 낮은 달성)
    required_tier: str
    matched_value: Optional[float]
    expected_value: float
    reason: str
    details: list                # 값별 [{expected, matched, tier, passed}]

    def as_dict(self) -> dict:
        return {
            "passed": self.passed, "blocked": self.blocked, "regenerate": self.regenerate,
            "npr_tier": self.npr_tier, "required_tier": self.required_tier,
            "matched_value": self.matched_value, "expected_value": self.expected_value,
            "reason": self.reason, "details": self.details,
        }


def _best_tier(pred: float, gt: float) -> str:
    """두 수치의 최고 달성 tier."""
    if npr_mod.npr_exact(pred, gt):
        return "exact"
    if npr_mod.npr_approx(pred, gt):
        return "approx"
    if npr_mod.npr_dir(pred, gt):
        return "dir"
    return "none"


_TIER_ORDER = {"none": 0, "dir": 1, "approx": 2, "exact": 3}


def verify(response_text: str, compute_result: dict, npr_match: str) -> VerifyResult:
    """응답이 Compute 의 핵심 수치(report_values)를 **모두** 요구 tier 로 담고 있는지 검증.

    - report_values(예: 비교형은 두 값)의 각 값마다 응답 수치 중 최선 매칭을 찾고,
      모든 값이 요구 tier(npr_match) 이상이면 pass.
    - 하나라도 못 맞추면 block + regenerate(수치 변형/누락/환각).
    """
    report_vals = compute_result.get("report_values") or [compute_result.get("value")]
    required = npr_mod.config.NPRTier(npr_match).value   # 유효 tier 검증(잘못된 값이면 raise)
    req_rank = _TIER_ORDER[required]
    candidates = extract_numbers(response_text)

    details = []
    all_pass = True
    worst_rank = _TIER_ORDER["exact"]
    for gtv in report_vals:
        gtv = float(gtv)
        best_tier, best_val = "none", None
        for c in candidates:
            t = _best_tier(c, gtv)
            if _TIER_ORDER[t] > _TIER_ORDER[best_tier]:
                best_tier, best_val = t, c
                if best_tier == "exact":
                    break
        ok = _TIER_ORDER[best_tier] >= req_rank and best_tier != "none"
        all_pass = all_pass and ok
        worst_rank = min(worst_rank, _TIER_ORDER[best_tier])
        details.append({"expected": gtv, "matched": best_val, "tier": best_tier, "passed": ok})

    worst_tier = next(k for k, v in _TIER_ORDER.items() if v == worst_rank)
    if all_pass:
        reason = f"핵심 수치 {len(report_vals)}개 모두 요구 tier({required}) 이상 일치."
    elif not candidates:
        reason = "응답에 수치 없음 → 계산값 미주입."
    else:
        miss = [d["expected"] for d in details if not d["passed"]]
        reason = f"요구 tier({required}) 미충족 값 {miss} (응답 최약 tier={worst_tier})."

    return VerifyResult(
        passed=all_pass, blocked=not all_pass, regenerate=not all_pass,
        npr_tier=worst_tier, required_tier=required,
        matched_value=details[0]["matched"] if details else None,
        expected_value=float(report_vals[0]), reason=reason, details=details,
    )
