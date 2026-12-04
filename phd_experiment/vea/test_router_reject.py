# -*- coding: utf-8 -*-
"""미지원 질의 거부 경로 단위테스트 (2026-08-22 피드백 #3).

동결 실험 코드(query_router.py)는 수정하지 않는다 — 기존 rejected 플래그가
지시된 route_status 의미론(UNSUPPORTED/INVALID → Compute 미호출)을 이미
만족하는지 검증만 한다. LLM(use_llm=False) 없이 오프라인으로 실행 가능.
새로운 실험 결과가 아니라 설계 동작의 단위 검증이다.

실행: python -m unittest phd_experiment.vea.test_router_reject -v
"""
import unittest

from phd_experiment.vea.query_router import route


class TestRouterReject(unittest.TestCase):
    """규칙 1단계만으로(use_llm=False) 거부·확정 분기를 검증한다."""

    def test_unsupported_query_is_rejected(self):
        # 5개 분석 유형 어디에도 속하지 않는 질의 → rejected=True (UNSUPPORTED 상태에 대응)
        for q in ("오늘 점심 메뉴 추천해줘",
                  "대통령 선거 결과를 알려줘",
                  "asdf qwer zxcv"):
            d = route(q, use_llm=False)
            self.assertTrue(d.rejected, q)
            self.assertIsNone(d.query_type, q)        # 억지 유형 할당 없음
            self.assertIsNone(d.request, q)           # ComputeEngine 호출 계획 없음
            self.assertFalse(d.use_compute, q)        # Compute 미호출
            self.assertIn("미분류", d.reason)          # 거부 사유 로깅

    def test_underspecified_query_is_not_forced(self):
        # 필수 슬롯(지표) 부족 → 확정하지 못하면 거부(NEED_CLARIFICATION 상태에 대응)
        d = route("작년 평균 좀 알려줘", use_llm=False)
        if d.rejected:
            self.assertIsNone(d.request)
        else:
            # 규칙이 확정했다면 요청 구조는 완전해야 함(부분 확정 금지)
            self.assertIsNotNone(d.request)
            self.assertIsNotNone(d.request.target_metric)

    def test_supported_query_is_classified_by_rule(self):
        # 표준 어휘 질의 → 1단계 규칙에서 확정 (주 실험 68문 라우팅 경로와 동일)
        d = route("2024년 전국 PM10 연평균은 얼마인가?", use_llm=False)
        self.assertFalse(d.rejected)
        self.assertIn(d.query_type, {"SS", "CA", "SE", "RA", "MQ"})
        self.assertTrue(d.use_compute)
        self.assertEqual(d.source, "rule")


if __name__ == "__main__":
    unittest.main()
