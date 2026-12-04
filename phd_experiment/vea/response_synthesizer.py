"""L4 ResponseSynthesizer — 계산 수치 주입 + 자연어 해석 (LLM 사용).

계약(§4): Compute JSON (+RAG 청크) → 자연어 응답. 수치는 **주입만**, 생성·변형 금지.
- 권위 수치(compute_result['value'] 및 aux)를 프롬프트에 명시하고, LLM 은 그 값을
  그대로 써서 1~2문장 한국어 해석만 생성한다(재계산·반올림 지시 없음).
- Verifier(L5)가 주입 충실도를 검사(A 조건). regenerate=True 면 더 강한 제약 프롬프트.

temperature=0·seed=42 (llm_client). 이 스테이지는 L4 로 LLM 허용.
"""
from __future__ import annotations

import json

from phd_experiment.vea import llm_client

_SYSTEM = (
    "당신은 환경 데이터 분석 결과를 설명하는 어시스턴트입니다. "
    "제공된 '반드시 포함할 값'을 **모두 그대로** 사용해 1~2문장 한국어로 답하세요. "
    "수치를 재계산·반올림·변형하지 말고, 제공된 값만 인용하세요. "
    "차이·비교 질의면 요구된 값(차이 또는 두 비교값)을 반드시 문장에 넣으세요."
)


def _facts(compute_result: dict, unit: str | None) -> str:
    rv = compute_result.get("report_values") or [compute_result.get("value")]
    ustr = f" {unit}" if unit else ""
    lines = ["[반드시 포함할 값]"]
    for i, v in enumerate(rv, 1):
        lines.append(f"  - 값{i} = {v}{ustr}")
    aux = compute_result.get("aux")
    if isinstance(aux, dict):
        lines.append("보조 정보: " + json.dumps(aux, ensure_ascii=False))
    lines.append(f"연산 = {compute_result.get('operation')}, 지표 = {compute_result.get('target_metric')}")
    return "\n".join(lines)


def _facts_minimal(compute_result: dict, unit: str | None) -> str:
    """재생성(Verifier 차단 후) 전용 — 보조정보(p값·기준값 등 방해 수치) 제거하고
    필수 report_values 만 강제 노출. LLM 이 보조수치로 대체하는 실패를 차단."""
    rv = compute_result.get("report_values") or [compute_result.get("value")]
    ustr = f" {unit}" if unit else ""
    lines = ["[반드시 문장에 그대로 쓸 숫자 — 이 값들만 사용]"]
    for i, v in enumerate(rv, 1):
        lines.append(f"  - {v}{ustr}")
    return "\n".join(lines)


def synthesize(query: str, compute_result: dict, unit: str | None = None,
               rag_context: str = "", regenerate: bool = False) -> str:
    """계산 수치를 주입한 자연어 응답 생성.

    regenerate=True(Verifier 차단 후 A 조건만): 보조정보 제거 + 강한 제약으로
    필수 수치(0 포함)를 반드시 방출. 최초 생성 경로는 불변(C 조건 결과 보존).
    """
    if regenerate:
        facts = _facts_minimal(compute_result, unit)
        strict = (
            "\n[중요] 위 숫자를 **각각 그대로**(소수점 포함) 문장에 반드시 넣으세요. "
            "값이 0이면 반드시 숫자 '0'으로 명시하세요(예: '해당 시도는 0개'). "
            "p값·기준값·연도 등 다른 숫자로 대체하거나 생략하지 마세요."
        )
        parts = [f"## 질의\n{query}", f"## 반드시 포함할 계산 수치\n{facts}"]
        user = "\n\n".join(parts) + strict + "\n\n위 숫자를 사용해 1~2문장으로 답하세요."
        return llm_client.chat(_SYSTEM, user).strip()

    facts = _facts(compute_result, unit)
    parts = [f"## 질의\n{query}", f"## 계산 결과(권위 수치)\n{facts}"]
    if rag_context.strip():
        parts.append(f"## 참고 문서\n{rag_context}")
    user = "\n\n".join(parts) + "\n\n위 계산 결과 수치를 사용해 답하세요."
    return llm_client.chat(_SYSTEM, user).strip()
