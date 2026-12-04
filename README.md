# VEA: 측정 데이터 분석을 위한 실행 제약 구조

박사학위논문 「온프레미스 LLM 기반 측정 데이터 분석 시스템의 수치 신뢰성 보장을 위한 실행 제약 아키텍처에 관한 연구」(김명진 Kim Myeongjin, 숭실대학교 대학원 IT정책경영학과, 2026)의 소스코드와 실험 자료입니다.

VEA(Verifiable Execution Architecture)는 수치 계산을 사전에 정의한 결정적 함수가 수행하고, 언어 모델은 질의 해석의 보완과 응답 문장 생성에만 쓰이며, 생성된 응답의 수치를 계산 결과와 대조해 일치하지 않으면 한 차례 재생성한 뒤에도 불일치가 남을 때 응답을 제공하지 않는 구조입니다.

## 무엇이 들어 있는가

| 경로 | 내용 |
|---|---|
| `phd_experiment/vea/schema_parser.py` | 전처리와 정규화 |
| `phd_experiment/vea/query_router.py` | 질의 라우팅(규칙 우선, LLM 보완, 거부) |
| `phd_experiment/vea/compute_engine.py` | 결정적 계산. 연산 목록은 이 파일의 `OPERATIONS`(42종) |
| `phd_experiment/vea/response_synthesizer.py` | 응답 문장 생성과 재생성 요청 |
| `phd_experiment/vea/verifier.py` | 응답 수치와 계산 결과의 대조, 차단 |
| `phd_experiment/evaluation/npr.py`, `na_eval.py` | NPR, NA 판정 |
| `phd_experiment/evaluation/compute_gt.py`, `gt_executor.py` | 정답 산출 |
| `phd_experiment/evaluation/run_ablation.py` | 실행 러너 |
| `phd_experiment/config.py` | 모델명, 생성 설정, 판정 상수 |
| `phd_experiment/data/gt_computed_full.json` | 동결 정답(질의별 연산, 기준값 목록, 판정 수준) |
| `phd_experiment/data/threshold_registry.json` | 기준 대조 질의에 쓴 기준값과 출처 |
| `data/eval_queries.csv` | 평가 질의 120문의 문장, 유형, 연산, 판정 수준, 기준값, 실험 포함 여부 |
| `data/eval_queries_v1.0_freeze.xlsx` | 실험 전에 동결한 질의셋의 `평가질의` 시트. 러너가 질의 정보를 이 파일에서 읽는다 |
| `datasets/inventory_long.parquet` | 측정 데이터(2024년 1~12월, 392,707행, 품질 플래그 OK 364,524행) |
| `phd_experiment/results/supported_checkpoint.jsonl` | 주 실험 68문 × 5조건 × 3회 = 1,020건의 응답 원문과 판정 |
| `phd_experiment/results/main68_na_results.csv` | 같은 1,020건의 NA 판정 |
| `phd_experiment/results/supplementary78_checkpoint.jsonl` | 보충 실험 78문 1,170건 |
| `phd_experiment/results/supported40_checkpoint.jsonl` | 재생성 프롬프트 보강 전의 실행 기록(40문 범위) |
| `scripts/summarize_results.py` | 저장 결과에서 통과 건수를 다시 세는 스크립트 |

`compute_engine.py`에 등록된 연산은 42종이고, 주 실험 68문의 동결 정답에 나오는 연산은 26종입니다. 질의별 연산은 `data/eval_queries.csv`의 `operation` 열에 있습니다.

## 저장 결과로 논문의 수치를 다시 세기

언어 모델과 측정 데이터 없이 실행할 수 있습니다. 표준 라이브러리만 씁니다.

    python scripts/summarize_results.py

출력의 주 실험 표는 다음과 같습니다. 값이 논문과 다르면 스크립트가 종료 코드 1을 냅니다.

| 조건 | NPR 통과 | NA 통과 |
|---|---:|---:|
| A (VEA_full, 전체 구조) | 204/204 | 204/204 |
| C (VEA_without_verifier, Verifier 제거) | 162/204 | 162/204 |
| D (Previous_rule_system, 선행 규칙 시스템) | 30/204 | 30/204 |
| E (End_to_end_LLM, 단일 LLM) | 19/204 | 16/204 |
| B (VEA_compute_by_LLM, LLM 계산) | 12/204 | 12/204 |

읽는 법은 다음과 같습니다.

- 조건 A의 204건은 저장된 후보 응답을 동결 정답과 대조한 오프라인 판정입니다. 이 가운데 3건(EQ017의 세 실행)은 런타임 검증에서 차단되어, 제공 가능한 응답은 201건입니다. 차단 여부는 각 기록의 `verify.blocked`에 있습니다.
- 조건 E에서 NA가 NPR보다 3건 적은 것은 EQ013의 세 실행 때문입니다. NPR은 요구 수치마다 가장 잘 맞는 추출값을 허용하고, NA는 일대일 대응을 요구합니다.
- NPR의 통과는 요구 수치가 허용 범위 안의 값으로 응답에 있다는 뜻입니다. 값과 지역의 대응, 순위, 서술의 결론이 맞는지는 판정하지 않습니다.
- 보충 실험 1,170건 가운데 1,020건은 주 실험의 기록과 같고, 새로 실행한 것은 10문 150건입니다.

## 질의를 새로 실행하려면

조건 A와 C는 이 저장소의 코드, 측정 데이터, 질의셋으로 실행할 수 있습니다. 다음이 필요합니다.

- Ollama와 `llama3.1:8b-instruct-q4_K_M` 모델.
- `pip install -r requirements.txt`
- `.env.example`을 `.env`로 복사합니다. `DATA_ROOT=datasets/inventory_long.parquet`는 그대로 쓰면 됩니다.

러너는 결과 파일에 이미 있는 실행을 건너뜁니다. 저장된 결과를 덮어쓰지 않고 새로 실행하려면 결과 파일을 따로 지정합니다.

    from pathlib import Path
    from phd_experiment.config import Condition
    from phd_experiment.evaluation import run_ablation as ra

    ra.run_smoke(conditions=[Condition.A, Condition.C],
                 eq_ids=ra.CORE_68_EQ_IDS,
                 ckpt=Path("phd_experiment/results/rerun_checkpoint.jsonl"),
                 repeats=3)

`CORE_68_EQ_IDS`는 주 실험의 68문입니다. 같은 파일의 `L2_SUPPORTED_EQ_IDS`는 보충 실험의 78문입니다. 이 호출은 러너의 인자에 따라 적은 것이며, 공개용으로 정리한 뒤 다시 실행해 확인하지는 않았습니다. 조건 B, D, E는 선행 연구의 시스템으로 실행한 것이며 그 시스템은 이 저장소에 없습니다. `phd_experiment/adapters/legacy_previous_system.py`는 그 시스템을 부르는 연결 코드입니다. 세 조건은 저장된 응답과 판정으로만 확인할 수 있습니다.

언어 모델의 생성은 같은 설정에서도 같은 문장이 나온다는 보장이 없습니다. 다시 실행한 결과의 통과 건수는 논문의 값과 다를 수 있습니다. 논문이 재현 가능하다고 말하는 대상은 저장된 응답에 대한 판정과 집계입니다.

## 측정 데이터와 질의셋에 대하여

`datasets/inventory_long.parquet`는 공공기관이 공개한 2024년 측정 자료를 한 테이블로 정규화한 것입니다. 한 행은 한 관측 단위가 한 항목에 대해 한 달에 보고한 값 하나입니다.

| 카테고리 | 행 수 | 품질 플래그 OK | 관측 단위 |
|---|---:|---:|---|
| WWTP(공공하수처리시설) | 183,229 | 178,761 | 시설 |
| Ambient Air(일반 대기) | 47,892 | 46,185 | 측정소 |
| HAPs (VOCs) | 12,682 | 5,263 | 측정소 |
| HAPs (PAHs) | 11,936 | 6,672 | 측정소 |
| Heavy Metals(중금속) | 11,664 | 10,391 | 측정소 |
| Acid Deposition(산성강하물) | 504 | 420 | 측정소 |
| Power(전력 사용량) | 21,972 | 21,972 | 시도, 시군구 |
| Noise(환경소음) | 48,120 | 48,120 | 시도, 시군구 |
| ASOS Weather(종관기상) | 54,708 | 46,740 | 관측소 |

주 실험에 쓴 도메인은 대기질, 수질(공공하수처리시설), 에너지(전력)입니다. 원자료의 이용 조건은 각 제공 기관의 조건을 따릅니다.

`data/eval_queries_v1.0_freeze.xlsx`는 2026년 7월 3일에 동결한 질의셋 파일에서 `평가질의` 시트만 남긴 것입니다. 120문의 셀 값은 동결 원본과 같습니다. 설계 단계의 작업 메모가 담긴 다른 시트는 뺐으므로 파일 해시는 원본(SHA-256 `9370a5688f0c7743…`)과 다릅니다. 파일 이름은 코드가 읽는 경로에 맞춰 그대로 두었습니다.

`평가질의` 시트의 일부 열은 실험 전 설계 단계의 값입니다.

- `gt_value`와 `gt_status` 열은 동결 당시의 빈 값입니다. 정답은 `phd_experiment/data/gt_computed_full.json`에 있습니다.
- `tier(잠정)` 열은 잠정 표기이며 정식 라벨링이 아닙니다.
- `expected_failure_mode`, `why_this_query` 열은 질의를 구성할 때의 예상과 채택 사유이며 실험 결과가 아닙니다.
- 질의는 120문이고, 논문의 주 실험은 이 가운데 68문입니다. 포함 여부는 `data/eval_queries.csv`의 `in_main68` 열에 있습니다.

## 실행 이력

- 다섯 조건을 2026년 7월 5일과 6일에 실행했습니다.
- 조건 A에서 통과하지 못한 두 질의를 검토해 재생성 요청 프롬프트를 보강한 뒤, 7월 7일에 조건 A와 C를 다시 실행했습니다. 논문의 조건 A와 C의 결과는 이 재실행의 기록입니다.
- 조건 B, D, E의 결과는 처음 실행의 기록입니다.
- 보강 전 실행의 기록은 40문 범위가 `supported40_checkpoint.jsonl`에 남아 있습니다.

각 기록의 `timestamp`는 UTC입니다.

## 코드의 시점과 실행 환경

- 이 저장소의 코드는 공개 시점의 파일입니다. `compute_engine.py`, `query_router.py`, `compute_gt.py`, `llm_client.py`, `run_ablation.py`, `na_eval.py`는 주 실험 실행 뒤에 수정되었으며, 실행 당시의 코드와 같은지는 확인되지 않았습니다.
- 조건 A와 C의 408건에서 저장된 계산값의 대표 수치는 동결 정답과 모두 일치합니다. 이것은 대표 수치 한 개의 대조이며 기준값 목록 전체가 같다는 뜻은 아닙니다.
- 모델명과 생성 설정(시드 42, 온도 0)은 `config.py`에 있습니다. 실행 당시의 Ollama 버전, 모델 다이제스트, 운영체제, 패키지 버전은 기록되어 있지 않습니다.
- 코드의 주석과 문서 문자열은 개발 당시의 메모입니다. 논문의 서술과 다른 곳에서는 논문을 따릅니다. 예를 들어 `npr.py`의 "포함관계 강제"는 exact가 참이면 approx와 dir도 참으로 표시하는 처리이며, 논문은 세 판정 규칙 사이의 포함 관계를 주장하지 않습니다. `config.py`와 `run_ablation.py`에는 논문에 넣지 않은 보조 실험의 설정과 함수가 남아 있습니다.

## 평가하지 않은 것

다단계 조합 질의, 검색기(`retriever.py`)의 성능, LLM 보완 라우팅의 효과는 평가하지 않았습니다. 주 실험의 조건 A와 C에서는 408건 모두 규칙 단계에서 라우팅되었습니다. 실증 범위는 로컬 모델 한 종, 장비 한 대, 세 도메인(대기질, 수질, 에너지)입니다.

## 파일 해시

| 파일 | 크기(바이트) | SHA-256 |
|---|---:|---|
| `phd_experiment/results/supported_checkpoint.jsonl` | 1,201,235 | `6d11d33dce0a8c9efaf719d71a0256db1611f738976f980d83f2b89261886170` |
| `phd_experiment/results/supported_results.csv` | 97,949 | `3f6b2ceecb9e244651ba4118756aefb2269b20436132c0d6cbe170e6595f53de` |
| `phd_experiment/results/main68_na_results.csv` | 60,908 | `2d42d8cf3da32732f43b659991fd730151106e6f61c83cd9e325cb657f7e0f45` |
| `phd_experiment/results/supplementary78_checkpoint.jsonl` | 1,376,026 | `ee1bcd4a4e0b247a5584ea1bdf7dd0968c772bdcee7f903438f569d3d8858f94` |
| `phd_experiment/results/supported40_checkpoint.jsonl` | 702,622 | `c03d88210e3717b3cdc2b98ad98936298662cc4deae95d771e51e64251a577a0` |
| `phd_experiment/data/gt_computed_full.json` | 67,305 | `be6662ce852c4f6deee703348749f6243c5d7422f3f7a13abdac6250cfe340b7` |
| `phd_experiment/data/threshold_registry.json` | 13,028 | `b89c966da493b13a5434a12e304978e036924134d66bc1d53d3d952307e3fa4e` |
| `phd_experiment/data/region_crosswalk.json` | 18,506 | `6cf51a5f5b2fa66af5522e643f1a5bccc12c8cabe4ff208737c7d7b64bed650f` |
| `datasets/inventory_long.parquet` | 2,090,803 | `f08ccbd62ae9db83366714355024e035a25e60a95c3bb10b5403c9ae16003d4c` |
| `data/eval_queries_v1.0_freeze.xlsx` (`평가질의` 시트만) | 36,935 | `eb35914bfb2274726a9ba969969094ac1cada4a5adbaf489a7fd628ea61ed4fe` |

## 이용 조건

이 저장소의 코드와 저자가 만든 실험 자료(질의셋, 정답, 실행 결과)는 MIT 라이선스로 제공합니다. 전문은 `LICENSE`에 있습니다.

`datasets/inventory_long.parquet`에 담긴 측정값은 공공기관의 공개 자료이며, 원자료의 이용 조건은 각 제공 기관을 따릅니다.

`phd_experiment/data/threshold_registry.json`의 기준값은 법령과 고시에 실린 수치이며, 출처는 파일 안에 적혀 있습니다.
