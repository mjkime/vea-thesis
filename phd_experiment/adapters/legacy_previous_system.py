"""legacy 읽기 전용 어댑터 (R1·R2).

이 파일은 **legacy 모듈을 직접 import 할 수 있는 유일한 파일**이다(§8 R2 게이트).
다른 어떤 phd_experiment 파일도 legacy 를 import 하지 않는다.

역할: 비교군 조건 B(PoT)·D(rule 시스템)·E(단일 LLM)를 legacy 코드를 감싸 호출.
      legacy 는 신규 재구현 대상이 아니라 그대로 재사용한다(R1: 무수정).

원칙:
- legacy 디렉터리에 **어떤 쓰기도 하지 않는다**(읽기 전용).
- legacy import 는 함수 내부에서 lazy 로만 수행(모듈 import 부작용 최소화, path 오염 격리).
- 결과는 canonical Condition value 로만 기록(legacy enum 문자열 노출 금지, §6).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

from phd_experiment import config

_META_DIR = Path(__file__).resolve().parent.parent / "_meta"
_BASELINE_CHECKSUM_FILE = _META_DIR / "legacy_baseline_checksum.txt"


# ==========================================================================
# legacy path 격리
# ==========================================================================
def _ensure_legacy_on_path() -> Path:
    """LEGACY_ROOT 를 sys.path 앞에 추가(legacy 는 top-level 패키지 config/evaluation/agents 로 상대 import).

    반환: legacy 루트 경로.
    """
    root = config.legacy_root()
    if not root.exists():
        raise RuntimeError(f"[adapter] LEGACY_ROOT 경로 없음: {root}")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


# ==========================================================================
# R1 무결성 검증 (시작/종료 체크섬 동일 확인)
# ==========================================================================
def compute_legacy_checksum() -> str:
    """legacy **소스코드 무결성** 체크섬 (R1 = 코드 무수정).

    소스 .py 만 해시(생성물 __pycache__/*.pyc 및 legacy 자체 런타임 산출물
    -로그·chroma·experiment_output csv/json 등- 제외). legacy 실행 시 .pyc·로그가
    생성되어도 소스가 그대로면 통과하도록, R1 취지(코드 불변)에 정확히 대응.
    소스 .py 의 추가·수정·삭제는 즉시 검출된다.
    """
    root = config.legacy_root()
    lines: list[str] = []
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(root.parent.parent).as_posix()
        lines.append(f"{h}  {rel}")
    blob = "\n".join(sorted(lines)) + "\n"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def verify_legacy_unchanged() -> bool:
    """legacy 트리가 baseline 과 동일한지 검증. 다르면 raise(R1 위반 차단)."""
    if not _BASELINE_CHECKSUM_FILE.exists():
        raise RuntimeError("[adapter] legacy baseline 체크섬 파일 없음. scaffold 재생성 필요.")
    baseline = _BASELINE_CHECKSUM_FILE.read_text(encoding="utf-8").strip()
    current = compute_legacy_checksum()
    if current != baseline:
        raise RuntimeError(
            f"[adapter] R1 위반: legacy 트리가 변경됨.\n  baseline={baseline}\n  current ={current}"
        )
    return True


# ==========================================================================
# 비교군 조건 호출 인터페이스 (B·D·E)
#   실제 legacy 객체 구성/호출 wiring 은 run_ablation 단계(§7[10])에서 이 파일에 채운다.
#   scaffold 시점에는 인터페이스와 격리 경계만 확정한다.
# ==========================================================================
# legacy 객체 구성 (lazy, 1회) — legacy import 는 이 파일에서만(R2).
# ==========================================================================
class _DummyEval:
    """ExperimentRunner.__init__ 진단 로깅용 최소 evaluator. run_experiment 채점 미사용."""


_RUNNER = None
_LEGACY_COND = None
_RUNNER_GPT = None

# 모델2 비교 실험 토글: True 면 D/E 를 legacy BASELINE/GPT_STANDALONE(gpt-4o-mini)로 실행.
# legacy 소스 무수정 — chatgpt_client 구성 + 런타임 enum 매핑만 바꾼다(R1 유지).
USE_GPT = False


def _build_runner_gpt():
    """legacy ExperimentRunner를 chatgpt_client(gpt-4o-mini)와 함께 구성(모델2용).

    - D(Previous_rule_system) → BASELINE: 동일 파이프라인 + GPT interpreter(_chatgpt_interpreter).
    - E(End_to_end_LLM) → GPT_STANDALONE: GPT 단독.
    legacy `llm.chatgpt_client.ChatGPTClient`(DEFAULT gpt-4o-mini-2024-07-18, OPENAI_API_KEY) 재사용.
    """
    global _RUNNER_GPT
    if _RUNNER_GPT is not None:
        from evaluation.experiment_runner import ExperimentCondition
        return _RUNNER_GPT, ExperimentCondition
    _ensure_legacy_on_path()
    from agents import CoordinatorAgent, AnalyzerAgent, InterpreterAgent
    from evaluation.experiment_runner import ExperimentRunner, ExperimentCondition
    from llm.chatgpt_client import ChatGPTClient
    gpt = ChatGPTClient()   # gpt-4o-mini, temp=0 (generate 호출 시 지정)
    _RUNNER_GPT = ExperimentRunner(
        coordinator_agent=CoordinatorAgent(), analyzer_agent=AnalyzerAgent(),
        interpreter_agent=InterpreterAgent(), rag_module=None, evaluator=_DummyEval(),
        chatgpt_client=gpt,
    )
    return _RUNNER_GPT, ExperimentCondition


def _build_runner():
    """legacy ExperimentRunner 구성. rag=None(임베딩 e5-base GPU 로드 회피, §2 VRAM).

    D(PROPOSED)·E(LLAMA_STANDALONE)는 run_experiment 직접 호출 → evaluator 채점 불요.
    """
    global _RUNNER, _LEGACY_COND
    if _RUNNER is not None:
        return _RUNNER, _LEGACY_COND
    _ensure_legacy_on_path()
    from agents import CoordinatorAgent, AnalyzerAgent, InterpreterAgent
    from evaluation.experiment_runner import ExperimentRunner, ExperimentCondition
    coordinator = CoordinatorAgent()
    analyzer = AnalyzerAgent()
    interpreter = InterpreterAgent()   # 로컬 llama (localhost:11434), temperature=0
    _RUNNER = ExperimentRunner(
        coordinator_agent=coordinator, analyzer_agent=analyzer,
        interpreter_agent=interpreter, rag_module=None, evaluator=_DummyEval(),
        chatgpt_client=None,
    )
    _LEGACY_COND = ExperimentCondition
    return _RUNNER, _LEGACY_COND


# metric_id(하이픈형) → legacy 오염물질 코드
_LEGACY_POLLUTANT = {"PM-2.5": "PM2.5", "PM-10": "PM10",
                     "SO2": "SO2", "NO2": "NO2", "O3": "O3", "CO": "CO"}


def _to_legacy_records(target_metric: str) -> tuple[list[dict], str | None]:
    """parquet(normalized) → legacy List[Dict]. 반환 (records, legacy_pollutant).

    legacy 는 대기오염물질 스키마({time, region, value, pollutant, unit}) 기대.
    region 은 검증된 sido(한글, 대기질=서울만) — 그 외 None → 빈 문자열.
    """
    # 지연 import: schema_parser 는 legacy 아님(R2 무관), 여기서 데이터 변환만.
    from phd_experiment.vea import schema_parser as sp
    cat, met = sp.resolve_metric(target_metric)
    df = sp.load_normalized()
    sub = df[(df["category"] == cat) & (df["metric_id"] == met)]
    poll = _LEGACY_POLLUTANT.get(met)  # Power 등은 None
    records = []
    for r in sub.itertuples(index=False):
        region = getattr(r, "sido", None) or ""
        records.append({
            "time": f"{r.time_key}-15",
            "region": region,
            "value": float(r.value),
            "pollutant": poll or "PM10",   # Power 는 코드 없음 → 무해한 placeholder(값 통계엔 무관)
            "unit": r.unit,
        })
    return records, poll


def _unsupported(condition: config.Condition, query_meta: dict) -> dict | None:
    """legacy 가 처리 불가한 질의(복합지표 상관/비율 등)는 우아하게 미지원 응답 반환.

    반환 계약 유지(status=ok, 수치 없음 → NPR 자연 실패). 예: WWTP 상관 'A×B'.
    """
    tm = query_meta.get("target_metric") or ""
    if ("×" in tm) or ("/" in tm) or (tm not in _known_metrics()):
        return {"condition": condition.value,
                "response": "[legacy 미지원: 복합/미등록 지표 질의]",
                "numeric_results": None, "metadata": {"unsupported": True, "target_metric": tm}}
    return None


def _known_metrics():
    from phd_experiment.vea import schema_parser as sp
    return set(sp.METRIC_MAP.keys())


def run_condition(condition: config.Condition, query: str, query_meta: dict,
                  data: Any = None) -> dict:
    """canonical 비교군 조건(D/E)을 legacy 로 실행하고 canonical 결과 dict 반환.

    반환: {"condition": canonical value, "response": str, "numeric_results": None, "metadata": {...}}
    B(PoT)는 런타임 POT_ENABLED 토글 이슈로 미구현(다음 세션).
    """
    if condition not in config.CONDITIONS_LEGACY:
        raise ValueError(f"[adapter] 비교군 조건 아님: {condition}. (B/D/E 만 허용)")
    unsup = _unsupported(condition, query_meta)
    if unsup is not None:
        return unsup
    if condition == config.Condition.B:
        if USE_GPT:   # B(PoT)-GPT 제외: legacy openai codegen 미구현 → legacy 수정 불가(R1)
            raise NotImplementedError("B(PoT)-GPT 제외(R1: legacy openai codegen 미구현)")
        return _run_pot(query, query_meta)

    if USE_GPT:
        runner, LegacyCond = _build_runner_gpt()
        legacy_enum = {
            config.Condition.D: LegacyCond.BASELINE,        # 파이프라인 + GPT interpreter
            config.Condition.E: LegacyCond.GPT_STANDALONE,  # GPT 단독
        }[condition]
    else:
        runner, LegacyCond = _build_runner()
        legacy_enum = {
            config.Condition.D: LegacyCond.PROPOSED,          # rule 멀티에이전트 + 8B
            config.Condition.E: LegacyCond.LLAMA_STANDALONE,  # 단일 8B 직접
        }[condition]

    target_metric = query_meta.get("target_metric")
    # target_metric 은 시트 표기('Ambient.PM2.5'); schema_parser.resolve_metric 이 해석.
    records, poll = _to_legacy_records(target_metric)
    pollutant = poll or "PM10"

    result = runner.run_experiment(
        condition=legacy_enum, query=query, data=records,
        pollutant=pollutant, run_id=1,
        expected_analysis_type=query_meta.get("expected_analysis_type", "summary_statistics"),
        use_data_context=(condition == config.Condition.E),   # E: Table7 자유형식
        query_info={"id": query_meta.get("eq_id"), "region": None},
    )
    return {
        "condition": condition.value,                     # canonical 명칭(§6)
        "response": result.get("response", ""),
        "numeric_results": None,
        "metadata": {
            "legacy_enum": legacy_enum.value,
            "legacy_analysis_type": (result.get("metadata") or {}).get("analysis_type"),
            "n_records": len(records), "pollutant": pollutant,
        },
    }


def _run_pot(query: str, query_meta: dict) -> dict:
    """B(VEA_compute_by_LLM / PoT): legacy 계산을 LLM 생성 코드로 수행(PoT 유사).

    POT_ENABLED·POT_PROVIDER 를 런타임 모듈속성으로 토글(파일 무수정 → R1 유지).
    analyzer 는 import 시점 바인딩(`from config.settings import POT_ENABLED`)이므로
    `agents.analyzer_agent` 네임스페이스 속성을 직접 설정한다. try/finally 로 원복.
    coordinator+analyzer(PoT)+interpreter(LLaMA) = PROPOSED 파이프라인 + PoT.
    """
    runner, LegacyCond = _build_runner()
    _ensure_legacy_on_path()
    import agents.analyzer_agent as aa
    prev = (aa.POT_ENABLED, aa.POT_PROVIDER)
    aa.POT_ENABLED = True
    aa.POT_PROVIDER = "ollama"
    try:
        runner.analyzer.code_generator.provider = "ollama"  # is_available()/generate 가 ollama 사용
    except AttributeError:
        pass
    try:
        target_metric = query_meta.get("target_metric")
        records, poll = _to_legacy_records(target_metric)
        pollutant = poll or "PM10"
        result = runner.run_experiment(
            condition=LegacyCond.PROPOSED, query=query, data=records,
            pollutant=pollutant, run_id=1,
            expected_analysis_type=query_meta.get("expected_analysis_type", "summary_statistics"),
        )
        meta = result.get("metadata") or {}
        return {
            "condition": config.Condition.B.value,          # canonical(§6)
            "response": result.get("response", ""),
            "numeric_results": None,
            "metadata": {"pot": True, "legacy_enum": "proposed+POT",
                         "legacy_analysis_type": meta.get("analysis_type"),
                         "pot_provider": meta.get("pot_provider"),
                         "n_records": len(records), "pollutant": pollutant},
        }
    finally:
        aa.POT_ENABLED, aa.POT_PROVIDER = prev   # 원복 → D 등 다른 조건 비오염
