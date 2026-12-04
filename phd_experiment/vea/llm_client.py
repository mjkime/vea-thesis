"""로컬 LLM(Ollama) 클라이언트 — L1(제약적)·L4 전용 (§2.2 재현성).

- 모델: config.LOCAL_LLM_MODEL (llama3.1:8b-instruct-q4_K_M).
- 모든 호출 temperature=0, seed=42, num_ctx≤8192 (config.OLLAMA_OPTIONS).
- VRAM 순차: e5-base 임베딩과 동시 GPU 로드 금지(§2). 이 클라이언트는 LLM만.
- 이 파일은 L1/L4 지원용. 결정적 스테이지(§4 R4 목록)에서는 import 금지.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import ollama

from phd_experiment import config

_client: Optional[ollama.Client] = None

# --- 백엔드 스위치 (모델2 비교 실험용) ------------------------------------
# 기본은 로컬 Ollama(8B). 보충 실험에서 set_backend("openai")로 gpt-4o-mini 전환.
# L1/L4 전용이라 결정성 스테이지(R4 grep 목록)와 무관. temp=0·seed=42 고정 유지.
_BACKEND = "ollama"
_OPENAI_MODEL = "gpt-4o-mini-2024-07-18"   # 정본 §2.1 baseline 모델
_openai_client = None


def set_backend(name: str) -> None:
    global _BACKEND
    if name not in ("ollama", "openai"):
        raise ValueError(f"[llm_client] 미지원 backend: {name}")
    _BACKEND = name


def get_backend() -> str:
    return _BACKEND


def _get_client() -> ollama.Client:
    global _client
    if _client is None:
        # OLLAMA_API_BASE 는 '/v1' 접미 → native host 로 정규화
        host = config.OLLAMA_API_BASE.replace("/v1", "")
        _client = ollama.Client(host=host)
    return _client


def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("[llm_client] OPENAI_API_KEY 미설정 (openai backend 필요)")
        _openai_client = OpenAI(api_key=key)
    return _openai_client


def _chat_openai(system: str, user: str, json_mode: bool) -> str:
    kwargs = {
        "model": _OPENAI_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0, "seed": 42,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = _get_openai().chat.completions.create(**kwargs)
    return resp.choices[0].message.content


def chat(system: str, user: str, json_mode: bool = False) -> str:
    """단일 턴 chat. temperature=0·seed=42 고정. json_mode=True 면 JSON 강제.

    backend='openai' 면 gpt-4o-mini, 기본 'ollama' 면 로컬 8B.
    """
    if _BACKEND == "openai":
        return _chat_openai(system, user, json_mode)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kwargs = {
        "model": config.LOCAL_LLM_MODEL,
        "messages": messages,
        "options": dict(config.OLLAMA_OPTIONS),
    }
    if json_mode:
        kwargs["format"] = "json"
    resp = _get_client().chat(**kwargs)
    return resp["message"]["content"]


def chat_json(system: str, user: str) -> Optional[dict]:
    """JSON 응답 파싱. 실패 시 None(호출부에서 fallback/reject)."""
    raw = chat(system, user, json_mode=True)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
