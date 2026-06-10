from __future__ import annotations

_MAX_TOKENS = 200


def _lcs_length(a: list[str], b: list[str]) -> int:
    a, b = a[:_MAX_TOKENS], b[:_MAX_TOKENS]
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, 1):
            if token_a == token_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[len(b)]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 at the word level (0.0–1.0)."""
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def source_recall(sources: list[str], expected: str) -> float:
    """1.0 if expected source appears in retrieved sources, else 0.0."""
    return 1.0 if expected in sources else 0.0
