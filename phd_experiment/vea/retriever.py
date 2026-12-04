"""L3 Retriever — [결정 D-RAG] 옵션 스테이지 (오늘은 adapter 스텁만).

정본 S10에서 RAG 는 옵션 분기. 신규 임베딩 인덱스를 다시 만들지 않고, legacy 의
chroma_db/RAG 를 adapter 경유로 재사용하는 얇은 래퍼로 둔다(§3).

이번 세션(§7.0) 스모크런은 SS·CA·RA(use_rag=False)로 RAG 불필요.
SE(기준·법령) 산출 시점(G3)에 adapter.retrieve 로 연결한다.
"""
from __future__ import annotations


def retrieve(query: str, k: int = 3):
    """기준/법령 top-k 조항. 오늘은 미연결(스텁). SE 단계에서 adapter 경유 구현."""
    raise NotImplementedError(
        "[retriever] D-RAG 미연결(스텁). SE(G3) 단계에서 adapters 경유 legacy RAG 래핑."
    )
