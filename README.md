# Sage

Agentic RAG system for networking documentation. Drop in RFCs or course PDFs, ask natural-language questions, get cited answers. Runs fully local — no API keys, no cloud cost.

## Architecture

```mermaid
flowchart TD
    A["docs/\n(RFCs, PDFs, .txt)"] --> B[Ingestion]
    B --> |"pypdf + paragraph chunker\n400 words, 50-word overlap"| C[nomic-embed-text]
    C --> |768-dim vectors| D[(pgvector\nHNSW index)]

    Q[Query] --> E[Dense Search\npgvector cosine]
    Q --> F[Sparse Search\nBM25 in-memory]
    D --> E
    E --> G[RRF Fusion\ntop-8 chunks]
    F --> G
    G --> H{Top score\n< threshold?}
    H --> |yes, iter < MAX_ITER| I[Query Reformulation\nLlama 3.1 8B]
    I --> E
    H --> |no| J[Llama 3.1 8B\ngrounded answer]
    J --> K["Answer + sources\n{answer, sources, chunks_used}"]
```

## Stack

| Layer | Tool |
|---|---|
| LLM | Llama 3.1 8B (Ollama) |
| Embeddings | nomic-embed-text (Ollama) |
| Vector DB | pgvector on Postgres 16 |
| Sparse retrieval | rank-bm25 |
| Fusion | Reciprocal Rank Fusion (k=60) |
| API | Flask |
| Runtime | Docker Compose |

## Quick start

**1. Start Postgres and Ollama**
```bash
docker-compose up -d
```

**2. Pull models**
```bash
bash scripts/pull_models.sh
```
> First run takes a few minutes. nomic-embed-text is ~270 MB, llama3.1:8b is ~4.7 GB.

**3. Add docs and ingest**
```bash
# grab the four RFCs used in the eval
curl -o docs/rfc793.txt  https://www.rfc-editor.org/rfc/rfc793.txt
curl -o docs/rfc791.txt  https://www.rfc-editor.org/rfc/rfc791.txt
curl -o docs/rfc2328.txt https://www.rfc-editor.org/rfc/rfc2328.txt
curl -o docs/rfc4271.txt https://www.rfc-editor.org/rfc/rfc4271.txt

pip install -r requirements.txt
cp .env.example .env
python -m ingestion.ingest
```

**4. Run the API**
```bash
python -m api.app
```

**5. Query**
```bash
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does OSPF handle link-state flooding?"}'
```

Example response:
```json
{
  "answer": "OSPF floods LSAs by retransmitting on all interfaces and waiting for explicit acknowledgment from each neighbor... [rfc2328.txt]",
  "sources": ["rfc2328.txt"],
  "query": "How does OSPF handle link-state flooding?",
  "reformulated_query": null,
  "chunks_used": 8
}
```

## Eval — three-arm ablation

Sage includes an evaluation harness that compares three retrieval strategies on 20 factual questions across RFC 793, 791, 2328, and 4271.

| Arm | Retrieval | Reformulation |
|---|---|---|
| `dense_only` | pgvector cosine only | none |
| `hybrid_single` | dense + BM25 + RRF | none |
| `hybrid_agentic` | dense + BM25 + RRF | yes (up to 2 iterations) |

**Metrics:** Source Recall (did the correct RFC appear in retrieved chunks?) and ROUGE-L F1 (answer quality vs hand-written reference answers).

**Reproduce:**
```bash
# requires: docker-compose up -d, models pulled, RFCs ingested
python -m eval.run --out results/
```

Raw per-question outputs land in `results/raw/`. Summary table:

| Arm | Source Recall | ROUGE-L |
|---|---|---|
| dense_only | — | — |
| hybrid_single | — | — |
| hybrid_agentic | — | — |

> Run `python -m eval.run` to populate this table with real numbers.

## Configuration

All config via `.env` (copy from `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `CHAT_MODEL` | `llama3.1:8b` | Ollama LLM |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `TOP_K` | `8` | Chunks retrieved per query |
| `MIN_RRF` | `0.020` | RRF score threshold for reformulation trigger |
| `MAX_ITER` | `2` | Max agentic loop iterations |

## Project structure

```
sage/
├── ingestion/     # PDF/txt parsing, chunking, embedding, DB storage
├── retrieval/     # Dense (pgvector), sparse (BM25), RRF fusion
├── agent/         # Agentic loop: confidence check + query reformulation
├── llm/           # Ollama client wrapper
├── api/           # Flask REST API
├── eval/          # Eval harness: dataset, metrics, arms, runner
├── scripts/       # Model pull helper
├── sql/           # DB schema: pgvector extension, tables, HNSW index
└── docs/          # Drop PDFs/txts here (gitignored)
```

## Notes

- Ollama can run outside Docker (`ollama serve`) — just point `OLLAMA_HOST` in `.env` at it
- BM25 index is built in memory on first query and cached for the process lifetime; restart the API after ingesting new docs
- GPU passthrough in Docker requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Run ingest twice on the same files is safe — duplicate documents are detected and skipped
