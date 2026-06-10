from __future__ import annotations
import os
import psycopg

from agent.tools import retrieve
from llm.client import chat, complete

TOP_K = int(os.getenv("TOP_K", 8))
MIN_RRF = float(os.getenv("MIN_RRF", 0.020))
MAX_ITER = int(os.getenv("MAX_ITER", 2))

_SYSTEM = (
    "You are a technical assistant specializing in networking and computer systems. "
    "Answer questions using only the provided context. Cite sources by filename in brackets. "
    "If the context does not contain enough information to answer, say so clearly. "
    "Be precise and concise."
)


def _build_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[{c['source']}]\n{c['content']}" for c in chunks
    )


def _reformulate(query: str) -> str:
    prompt = (
        f"Rewrite the following query to be more specific and use precise networking terminology. "
        f"Respond with only the rewritten query.\n\nOriginal: {query}"
    )
    return complete(prompt).strip()


def answer(query: str, conn: psycopg.Connection) -> dict:
    current_query = query
    chunks: list[dict] = []

    for iteration in range(MAX_ITER):
        chunks = retrieve(current_query, conn, top_k=TOP_K)

        if not chunks:
            break

        top_score = chunks[0].get("rrf_score", 0.0)

        if iteration < MAX_ITER - 1 and top_score < MIN_RRF:
            current_query = _reformulate(query)
            continue

        break

    if not chunks:
        return {
            "answer": "No relevant context found in the ingested documents.",
            "sources": [],
            "query": query,
            "reformulated_query": None,
            "chunks_used": 0,
        }

    context = _build_context(chunks)
    response = chat([
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ])

    return {
        "answer": response,
        "sources": sorted({c["source"] for c in chunks}),
        "query": query,
        "reformulated_query": current_query if current_query != query else None,
        "chunks_used": len(chunks),
    }
