from __future__ import annotations
import re


def chunk_text(text: str, max_words: int = 400, overlap: int = 50) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []

    for para in paragraphs:
        words = para.split()
        if len(words) > max_words:
            for sent in re.split(r"(?<=[.!?:])\s+", para):
                sw = sent.split()
                if len(current) + len(sw) > max_words and current:
                    chunks.append(" ".join(current))
                    current = current[-overlap:]
                current.extend(sw)
        else:
            if len(current) + len(words) > max_words and current:
                chunks.append(" ".join(current))
                current = current[-overlap:]
            current.extend(words)

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c) > 80]
