from __future__ import annotations
import os

import psycopg

from llm.client import chat
from retrieval.dense import dense_search
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.sparse import sparse_search
from agent.loop import answer as _agentic_answer

TOP_K = int(os.getenv("TOP_K", 8))

_SYSTEM = (
    "You are a technical assistant specializing in networking and computer systems. "
    "Answer questions using only the provided context. Cite sources by filename in brackets. "
    "If the context does not contain enough information to answer, say so clearly. "
    "Be precise and concise."
)

_NO_CONTEXT = {
    "answer": "No relevant context found in the ingested documents.",
    "sources": [],
    "reformulated_query": None,
    "chunks_used": 0,
}


def _build_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(f"[{c['source']}]\n{c['content']}" for c in chunks)


def _generate(query: str, chunks: list[dict]) -> tuple[str, list[str]]:
    context = _build_context(chunks)
    answer = chat([
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ])
    return answer, sorted({c["source"] for c in chunks})


def dense_only(query: str, conn: psycopg.Connection) -> dict:
    """Retrieval via dense (pgvector cosine) only — no BM25, no reformulation."""
    chunks = dense_search(query, conn, top_k=TOP_K)
    if not chunks:
        return {"query": query, **_NO_CONTEXT}
    answer, sources = _generate(query, chunks)
    return {
        "answer": answer,
        "sources": sources,
        "query": query,
        "reformulated_query": None,
        "chunks_used": len(chunks),
    }


def hybrid_single(query: str, conn: psycopg.Connection) -> dict:
    """Dense + sparse + RRF fusion, single-shot (no query reformulation)."""
    dense = dense_search(query, conn, top_k=TOP_K + 4)
    sparse = sparse_search(query, conn, top_k=TOP_K + 4)
    chunks = reciprocal_rank_fusion(dense, sparse, top_k=TOP_K)
    if not chunks:
        return {"query": query, **_NO_CONTEXT}
    answer, sources = _generate(query, chunks)
    return {
        "answer": answer,
        "sources": sources,
        "query": query,
        "reformulated_query": None,
        "chunks_used": len(chunks),
    }


def hybrid_agentic(query: str, conn: psycopg.Connection) -> dict:
    """Full system: dense + sparse + RRF + confidence-gated query reformulation."""
    return _agentic_answer(query, conn)
