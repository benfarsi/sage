from __future__ import annotations
import psycopg
from retrieval.dense import dense_search
from retrieval.sparse import sparse_search
from retrieval.fusion import reciprocal_rank_fusion


def retrieve(query: str, conn: psycopg.Connection, top_k: int = 8) -> list[dict]:
    dense = dense_search(query, conn, top_k=top_k + 4)
    sparse = sparse_search(query, conn, top_k=top_k + 4)
    return reciprocal_rank_fusion(dense, sparse, top_k=top_k)
