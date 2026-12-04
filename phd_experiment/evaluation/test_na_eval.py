"""NA evaluator 최소 테스트 (지시서 §6 요구 케이스 전건). 실행: python -m phd_experiment.evaluation.test_na_eval"""
from phd_experiment.evaluation.na_eval import evaluate_na


def run():
    cases = []
    # 1) GT 35.42 / 응답 35.42 → Pass
    cases.append(("exact pass", evaluate_na("평균은 35.42 µg/m³입니다.", [35.42]).passed is True))
    # 2) GT 35.42 / 응답 35.4 → Fail (절대 ε=0.01)
    cases.append(("rounded fail", evaluate_na("평균은 35.4입니다.", [35.42]).passed is False))
    # 3) GT 35.42 / 응답 35 → Fail
    cases.append(("truncated fail", evaluate_na("약 35 수준입니다.", [35.42]).passed is False))
    # 4) GT -0.24 / 응답 -0.24 → Pass (음수)
    cases.append(("negative pass", evaluate_na("기울기는 -0.24로 감소 추세입니다.", [-0.24]).passed is True))
    # 5) 비교 GT [35.42, 29.18] / 두 값 모두 → Pass
    cases.append(("pair pass", evaluate_na("서울 35.42, 부산 29.18입니다.", [35.42, 29.18]).passed is True))
    # 6) 비교 GT 두 값 중 하나 누락 → Fail
    cases.append(("pair missing fail", evaluate_na("서울은 35.42입니다.", [35.42, 29.18]).passed is False))
    # 7) 동일 응답값 하나를 두 GT 에 중복 사용 → Fail (1:1 매칭)
    cases.append(("dup reuse fail", evaluate_na("두 지역 모두 35.42입니다.", [35.42, 35.421]).passed is False))
    #    (참고) 응답에 같은 값이 두 번 있으면 Pass
    cases.append(("dup twice pass", evaluate_na("서울 35.42, 부산 35.42입니다.", [35.42, 35.42]).passed is True))
    # 8) 연도 2024 가 GT 와 오매칭되지 않음
    r = evaluate_na("2024년 연평균은 55.583333333333336입니다.", [55.583333333333336])
    cases.append(("year no-mismatch", r.passed is True and abs(r.matches[0]["matched"] - 55.583333333333336) < 1e-9))
    cases.append(("year not GT", evaluate_na("2024년 자료가 없습니다.", [55.58]).passed is False))
    # 소수·백분율 표기
    cases.append(("percent pass", evaluate_na("비중은 43.397%입니다.", [43.397]).passed is True))
    # 천 단위 콤마
    cases.append(("comma pass", evaluate_na("합계는 21,774,045,689입니다.", [21774045689.0]).passed is True))

    failed = [name for name, ok in cases if not ok]
    for name, ok in cases:
        print(("PASS" if ok else "FAIL"), name)
    assert not failed, f"FAILED: {failed}"
    print(f"ALL {len(cases)} TESTS PASSED")


if __name__ == "__main__":
    run()
