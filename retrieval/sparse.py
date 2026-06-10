from __future__ import annotations
import psycopg
from rank_bm25 import BM25Okapi

_index_cache: tuple[list[dict], BM25Okapi] | None = None


def invalidate_cache() -> None:
    global _index_cache
    _index_cache = None


def _build_index(conn: psycopg.Connection) -> tuple[list[dict], BM25Okapi]:
    global _index_cache
    if _index_cache is not None:
        return _index_cache

    with conn.cursor() as cur:
        cur.execute(
            "SELECT c.id, c.content, d.source FROM chunks c JOIN documents d ON d.id = c.doc_id"
        )
        rows = cur.fetchall()

    docs = [{"id": r[0], "content": r[1], "source": r[2]} for r in rows]
    _index_cache = (docs, BM25Okapi([d["content"].lower().split() for d in docs]))
    return _index_cache


def sparse_search(query: str, conn: psycopg.Connection, top_k: int = 12) -> list[dict]:
    docs, bm25 = _build_index(conn)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [
        {**docs[i], "score": float(scores[i])}
        for i in ranked
        if scores[i] > 0
    ]
