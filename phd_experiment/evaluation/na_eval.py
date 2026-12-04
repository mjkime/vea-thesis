"""NA (Numerical Accuracy) evaluator — 최종 응답 수치 vs GT 대조 (LLM 금지, 결정적).

Canonical 정의 (2026-07-20 확정, 근거: legacy standard_metrics.py L128·L866 + 본 논문 동결 상수):
    NA(q, r) = 1  iff  응답 r에서 추출한 수치 집합이 GT report_values 의 **모든** 값과
               절대오차 ε = 0.01 (config.NPR_EPS_EXACT, 동결) 이내로 **일대일** 매칭됨.

- 비교 대상: 최종 시스템 응답(재생성 후 최종본) — legacy KCI NA 와 동일(자기참조 방지).
- 허용오차: legacy 는 상대 1%였으나 본 논문은 동결 상수 절대 ε=0.01 로 통일(더 엄격).
  차이는 na_definition_and_protocol.md 에 명시.
- 일대일 매칭: 응답의 한 수치는 하나의 GT 값에만 매칭(greedy: GT 값 순서대로
  미사용 후보 중 |차|가 최소인 것을 취함). 동일 값 중복 요구 시 응답에도 복수 필요.
- 수치 추출: verifier.extract_numbers 재사용(콤마 제거·지표명 내 숫자 제외) — NPR 과
  동일 추출기를 써서 지표 간 차이가 '판정 규칙'에서만 나오도록 통제.
- 부수 숫자(연도 등)는 별도 제외하지 않음 — ε=0.01 절대 기준이 오매칭을 사실상 차단
  (GT 가 정수 연도와 우연히 일치하는 경우는 매칭 허용; 68문 GT 에 해당 사례 없음 확인).

이 파일에는 ollama/openai/transformers/llm 호출이 없다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from phd_experiment import config
from phd_experiment.vea.verifier import extract_numbers

_EPS = config.require(config.NPR_EPS_EXACT, "NPR_EPS_EXACT")


@dataclass
class NAResult:
    passed: bool                # 모든 report_values 가 1:1 exact(ε) 매칭
    n_expected: int
    n_matched: int
    matches: list               # [{expected, matched, abs_err}] 매칭 실패 시 matched=None
    candidates: list            # 응답에서 추출된 수치 전체

    def as_dict(self) -> dict:
        return {"passed": self.passed, "n_expected": self.n_expected,
                "n_matched": self.n_matched, "matches": self.matches,
                "candidates": self.candidates}


def evaluate_na(response_text: str, report_values: Sequence[float],
                eps: Optional[float] = None) -> NAResult:
    """최종 응답 vs GT report_values — 절대오차 ε 이내 일대일 전값 매칭."""
    eps = _EPS if eps is None else eps
    expected = [float(v) for v in report_values]
    candidates = extract_numbers(response_text or "")
    used = [False] * len(candidates)
    matches = []
    n_matched = 0
    for gtv in expected:
        best_i, best_err = None, None
        for i, c in enumerate(candidates):
            if used[i]:
                continue
            err = abs(c - gtv)
            if err < eps and (best_err is None or err < best_err):
                best_i, best_err = i, err
        if best_i is not None:
            used[best_i] = True
            n_matched += 1
            matches.append({"expected": gtv, "matched": candidates[best_i],
                            "abs_err": best_err})
        else:
            matches.append({"expected": gtv, "matched": None, "abs_err": None})
    return NAResult(passed=(n_matched == len(expected)), n_expected=len(expected),
                    n_matched=n_matched, matches=matches, candidates=candidates)
