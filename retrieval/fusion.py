from __future__ import annotations

_K = 60


def reciprocal_rank_fusion(*result_lists: list[dict], top_k: int = 8) -> list[dict]:
    scores: dict[int, float] = {}
    docs: dict[int, dict] = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            did = doc["id"]
            scores[did] = scores.get(did, 0.0) + 1.0 / (_K + rank + 1)
            docs[did] = doc

    ranked = sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]
    return [{**docs[i], "rrf_score": scores[i]} for i in ranked]
