"""NPR (Numeric Precision Rate) — §5 질의셋 v1.0 FREEZE 동결 정의 (LLM 금지).

    NPR_exact  : |v_Ỹ − v_X| < ε,  ε = 0.01
    NPR_approx : 유효숫자 2자리 일치 (상관·비율·환산·목록형)
    NPR_dir    : sign(v_Ỹ) = sign(v_X)
    포함관계    : exact ⊆ approx ⊆ dir  → 3종 병기 보고

- 파라미터는 config 동결 상수. 미설정 시 raise(R6 — 임의값 금지).
- 질의별 판정 계층은 평가질의 시트 npr_match(exact/approx/dir)를 따른다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from phd_experiment import config
from phd_experiment.config import NPRTier

# fail-fast: 동결 파라미터가 채워졌는지 import 시점 검증(R6).
_EPS = config.require(config.NPR_EPS_EXACT, "NPR_EPS_EXACT")
_SIGFIGS = config.require(config.NPR_APPROX_SIGFIGS, "NPR_APPROX_SIGFIGS")
_ZERO_TOL = config.require(config.NPR_ZERO_SIGN_TOL, "NPR_ZERO_SIGN_TOL") if config.NPR_ZERO_SIGN_TOL is not None else 0.0


def _sign(v: float) -> int:
    if abs(v) <= _ZERO_TOL:
        return 0
    return 1 if v > 0 else -1


def _round_sig(v: float, sig: int) -> float:
    """유효숫자 sig 자리 반올림."""
    if v == 0 or not math.isfinite(v):
        return 0.0 if v == 0 else v
    from math import floor, log10
    d = sig - int(floor(log10(abs(v)))) - 1
    return round(v, d)


# --- 단일 스칼라 3-tier 판정 ------------------------------------------------
def npr_exact(v_pred: float, v_gt: float) -> bool:
    if not (math.isfinite(v_pred) and math.isfinite(v_gt)):
        return False
    return abs(v_pred - v_gt) < _EPS


def npr_approx(v_pred: float, v_gt: float) -> bool:
    if not (math.isfinite(v_pred) and math.isfinite(v_gt)):
        return False
    return _round_sig(v_pred, _SIGFIGS) == _round_sig(v_gt, _SIGFIGS)


def npr_dir(v_pred: float, v_gt: float) -> bool:
    if not (math.isfinite(v_pred) and math.isfinite(v_gt)):
        return False
    return _sign(v_pred) == _sign(v_gt)


@dataclass
class NPRResult:
    exact: bool
    approx: bool
    dir: bool
    passed: bool          # 질의 요구 tier(npr_match) 통과 여부
    required_tier: str

    def as_dict(self) -> dict:
        return {"exact": self.exact, "approx": self.approx, "dir": self.dir,
                "passed": self.passed, "required_tier": self.required_tier}


def _enforce_containment(exact: bool, approx: bool, dir_: bool) -> tuple[bool, bool, bool]:
    """포함관계 exact ⊆ approx ⊆ dir 강제(병기 보고 일관성)."""
    if exact:
        approx = True
    if approx:
        dir_ = True
    return exact, approx, dir_


def evaluate_scalar(v_pred: float, v_gt: float, npr_match: str) -> NPRResult:
    """스칼라 한 쌍에 대해 3-tier 병기 + 요구 tier 통과 판정."""
    tier = NPRTier(npr_match)
    ex = npr_exact(v_pred, v_gt)
    ap = npr_approx(v_pred, v_gt)
    di = npr_dir(v_pred, v_gt)
    ex, ap, di = _enforce_containment(ex, ap, di)
    passed = {NPRTier.EXACT: ex, NPRTier.APPROX: ap, NPRTier.DIR: di}[tier]
    return NPRResult(ex, ap, di, passed, tier.value)


def evaluate(pred: float | Sequence[float], gt: float | Sequence[float],
             npr_match: str) -> NPRResult:
    """스칼라 또는 목록형. 목록형은 요소별 판정을 AND 결합(모두 통과해야 tier 통과)."""
    if isinstance(pred, (list, tuple)) or isinstance(gt, (list, tuple)):
        pred_l, gt_l = list(pred), list(gt)  # type: ignore[arg-type]
        if len(pred_l) != len(gt_l):
            # 길이 불일치 = 목록 불일치 → 전 tier 실패
            return NPRResult(False, False, False, False, str(NPRTier(npr_match).value))
        results = [evaluate_scalar(p, g, npr_match) for p, g in zip(pred_l, gt_l)]
        ex = all(r.exact for r in results)
        ap = all(r.approx for r in results)
        di = all(r.dir for r in results)
        ex, ap, di = _enforce_containment(ex, ap, di)
        tier = NPRTier(npr_match)
        passed = {NPRTier.EXACT: ex, NPRTier.APPROX: ap, NPRTier.DIR: di}[tier]
        return NPRResult(ex, ap, di, passed, tier.value)
    return evaluate_scalar(float(pred), float(gt), npr_match)
