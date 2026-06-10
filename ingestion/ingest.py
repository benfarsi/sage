from __future__ import annotations
import os
import sys
from pathlib import Path

import ollama
import psycopg
from dotenv import load_dotenv

from ingestion.chunker import chunk_text

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 400))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))


def _conn() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5432)),
        user=os.getenv("DB_USER", "sage"),
        password=os.getenv("DB_PASS", "sage"),
        dbname=os.getenv("DB_NAME", "sage"),
    )


def _extract(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _embed_all(texts: list[str]) -> list[list[float]]:
    client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    out = []
    for i, t in enumerate(texts):
        if i % 20 == 0:
            print(f"    embedding {i}/{len(texts)}...")
        out.append(client.embeddings(model=EMBED_MODEL, prompt=t).embedding)
    return out


def ingest_file(path: Path, conn: psycopg.Connection) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM documents WHERE source = %s", (path.name,))
        if cur.fetchone():
            print(f"  {path.name}: already ingested, skipping")
            return 0

    text = _extract(path)
    chunks = chunk_text(text, max_words=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    if not chunks:
        print(f"  {path.name}: no usable text, skipping")
        return 0

    embeddings = _embed_all(chunks)

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (source) VALUES (%s) RETURNING id",
            (path.name,),
        )
        doc_id = cur.fetchone()[0]
        cur.executemany(
            "INSERT INTO chunks (doc_id, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
            [
                (doc_id, i, chunk, f"[{','.join(map(str, emb))}]")
                for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
            ],
        )
    conn.commit()
    print(f"  {path.name}: {len(chunks)} chunks ingested")
    return len(chunks)


def main() -> None:
    docs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs")
    if not docs_dir.exists():
        print(f"directory not found: {docs_dir}")
        sys.exit(1)

    files = sorted(docs_dir.glob("*.pdf")) + sorted(docs_dir.glob("*.txt"))
    if not files:
        print("No .pdf or .txt files in docs/. Add some and re-run.")
        sys.exit(0)

    conn = _conn()
    total = sum(ingest_file(f, conn) for f in files)
    conn.close()
    print(f"\nDone. {len(files)} files, {total} chunks total.")


if __name__ == "__main__":
    main()
