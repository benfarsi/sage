from __future__ import annotations
import os

import ollama
import psycopg

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

_client: ollama.Client | None = None


def _get_client() -> ollama.Client:
    global _client
    if _client is None:
        _client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    return _client


def _embed(text: str) -> list[float]:
    return _get_client().embeddings(model=EMBED_MODEL, prompt=text).embedding


def dense_search(query: str, conn: psycopg.Connection, top_k: int = 12) -> list[dict]:
    vec = _embed(query)
    vec_str = f"[{','.join(map(str, vec))}]"

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.content, d.source,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (vec_str, vec_str, top_k),
        )
        rows = cur.fetchall()

    return [
        {"id": r[0], "content": r[1], "source": r[2], "score": float(r[3])}
        for r in rows
    ]
