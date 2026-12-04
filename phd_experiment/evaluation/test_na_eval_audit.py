"""NA evaluator 감사 테스트 (2026-07-20 후속 품질감사 §2 — 지시서 10케이스 전건).
실행: python -m phd_experiment.evaluation.test_na_eval_audit"""
from phd_experiment.evaluation.na_eval import evaluate_na


def run():
    cases = []
    # 1. GT 35.42 / response 35.42 → Pass
    cases.append(("1 exact", evaluate_na("평균은 35.42입니다.", [35.42]).passed is True))
    # 2. GT 35.42 / response 35.4 → Fail
    cases.append(("2 rounded", evaluate_na("평균은 35.4입니다.", [35.42]).passed is False))
    # 3. GT 35.42 / response 35 → Fail
    cases.append(("3 truncated", evaluate_na("약 35입니다.", [35.42]).passed is False))
    # 4. GT -0.24 / response -0.24 → Pass
    cases.append(("4 negative", evaluate_na("기울기는 -0.24입니다.", [-0.24]).passed is True))
    # 5. GT [35.42, 29.18] / 두 값 존재 → Pass
    cases.append(("5 pair both", evaluate_na("서울 35.42, 부산 29.18.", [35.42, 29.18]).passed is True))
    # 6. GT [35.42, 29.18] / 한 값 누락 → Fail
    cases.append(("6 pair missing", evaluate_na("서울 35.42만 있음.", [35.42, 29.18]).passed is False))
    # 7. GT [35.42, 35.43] / 응답 숫자 하나만 → Fail (1:1 — 35.42는 GT 35.43과 |차|=0.01로 ε 미만 아님)
    r7 = evaluate_na("값은 35.42입니다.", [35.42, 35.43])
    cases.append(("7 one-num two-gt", r7.passed is False and r7.n_matched == 1))
    #    7b. ε 이내로 겹치는 두 GT에 응답 숫자 하나 → 중복 사용 금지로 Fail
    cases.append(("7b dup-reuse", evaluate_na("값은 35.42입니다.", [35.42, 35.421]).passed is False))
    # 8. 부수 숫자(2024, n=669, p=0.03) 오매칭 방지
    r8 = evaluate_na("2024년 자료(n=669, p=0.03)에서 평균은 55.583333333333336입니다.", [55.583333333333336])
    ok8 = r8.passed is True and abs(r8.matches[0]["matched"] - 55.583333333333336) < 1e-9
    r8b = evaluate_na("2024년 자료(n=669, p=0.03)만 언급하고 정답 없음.", [55.58])
    cases.append(("8 side-numbers", ok8 and r8b.passed is False))
    # 9. 백분율 표기: 응답 "7.8%"는 7.8로 추출 — GT가 7.8(%)이면 Pass, GT가 0.078(원시비율)이면 Fail
    cases.append(("9a percent-as-GT-scale", evaluate_na("비율은 7.8%입니다.", [7.8]).passed is True))
    cases.append(("9b no-unit-conversion", evaluate_na("비율은 7.8%입니다.", [0.078]).passed is False))
    # 10. NaN·무한대·빈 응답
    cases.append(("10a empty resp", evaluate_na("", [35.42]).passed is False))
    cases.append(("10b none resp", evaluate_na(None, [35.42]).passed is False))
    cases.append(("10c nan gt", evaluate_na("값은 35.42입니다.", [float("nan")]).passed is False))
    cases.append(("10d inf gt", evaluate_na("값은 35.42입니다.", [float("inf")]).passed is False))

    failed = [n for n, ok in cases if not ok]
    for n, ok in cases:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(cases) - len(failed)}/{len(cases)} passed")
    assert not failed, failed


if __name__ == "__main__":
    run()
