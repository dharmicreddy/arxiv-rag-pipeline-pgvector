# arXiv RAG

A production-shaped Retrieval-Augmented Generation (RAG) pipeline over recent arXiv machine-learning papers. Built as a portfolio piece for AI Data Engineer roles — the kind of system you'd actually ship, not a notebook demo.

<p>
  <img alt="Python" src="https://img.shields.io/badge/python-3.11-blue">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688">
  <img alt="Postgres" src="https://img.shields.io/badge/Postgres-16%20%2B%20pgvector-336791">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

---

## What it does

Pulls recent papers from the arXiv API, chunks their titles + abstracts, embeds each chunk with a [sentence-transformers](https://www.sbert.net/) model, stores everything in Postgres + `pgvector` with an HNSW index, and serves semantic search over the corpus via a FastAPI endpoint.

```bash
$ curl -s -X POST http://localhost:8000/search \
    -H "Content-Type: application/json" \
    -d '{"query": "long context transformers without quadratic attention", "top_k": 3}' | jq
{
  "query": "long context transformers without quadratic attention",
  "hits": [
    {
      "paper_id": "2504.01234v1",
      "title": "Linear-Time Attention via State Space Mixing",
      "authors": ["J. Doe", "A. Smith"],
      "score": 0.81,
      "chunk": "We propose a state-space formulation that...",
      "url": "http://arxiv.org/abs/2504.01234v1",
      "categories": ["cs.LG", "cs.CL"],
      "published_at": "2025-04-02T00:00:00+00:00"
    }
  ],
  "took_ms": 42.7
}
```

---

## Architecture

```
           ┌──────────────┐
           │  arXiv API   │
           └──────┬───────┘
                  │  httpx + feedparser + retry
                  ▼
        ┌──────────────────┐
        │   ArxivClient    │   (pagination, 3s rate limit, retries)
        └────────┬─────────┘
                 │  ArxivPaper
                 ▼
          ┌─────────────┐
          │   chunker   │   (sliding window w/ overlap)
          └──────┬──────┘
                 │  Chunk[]
                 ▼
        ┌───────────────────┐
        │ sentence-          │
        │ transformers      │   all-MiniLM-L6-v2 (384 dim)
        └────────┬──────────┘
                 │  float32 vectors
                 ▼
        ┌───────────────────┐      ┌─────────────────────┐
        │   Postgres 16     │◄─────┤   psycopg3 pool     │
        │   + pgvector      │      │   (HNSW cosine)     │
        └────────┬──────────┘      └─────────────────────┘
                 │
                 ▼
           ┌──────────┐
           │ FastAPI  │   /health, /search
           └──────────┘
```

---

## Tech stack

| Layer             | Choice                                              | Why                                                                 |
| ----------------- | --------------------------------------------------- | ------------------------------------------------------------------- |
| Ingestion         | `httpx`, `feedparser`, `tenacity`                   | Sync pagination with exponential-backoff retries + rate limiting    |
| Embeddings        | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) | Fast, CPU-friendly, strong semantic search baseline                 |
| Vector store      | **Postgres 16 + pgvector** with HNSW index          | One database for metadata + vectors; SQL filters + ANN in one query |
| API               | FastAPI + Pydantic v2                               | Typed requests/responses, auto OpenAPI docs                         |
| DB driver         | `psycopg[binary,pool]` 3.x                          | Modern async-capable driver with built-in connection pooling        |
| Config            | `pydantic-settings`                                 | Typed settings from env vars / `.env`                               |
| Logging           | `structlog`                                         | JSON-ready structured logs                                          |
| Tests             | `pytest` + mocks + a Postgres service container     | Unit tests run offline; integration job spins up real pgvector      |
| CI                | GitHub Actions                                      | Lint + tests on every push                                          |
| Packaging         | `Dockerfile` + `docker-compose.yml`                 | `make up` and you're running                                        |

---

## Quickstart

### 1. Boot the stack

```bash
git clone https://github.com/<you>/arxiv-rag.git
cd arxiv-rag
cp .env.example .env
make up        # builds the API image, starts Postgres + pgvector + API
```

Postgres runs the migration in `migrations/001_init.sql` automatically on first boot (via the `docker-entrypoint-initdb.d` mount).

### 2. Ingest some papers

From your host machine (requires Python 3.11 + `pip install -r requirements.txt`):

```bash
make ingest                                       # 200 recent cs.LG papers
python scripts/ingest.py --query "cat:cs.CL" --max 100
python scripts/ingest.py --query "cat:cs.LG AND ti:retrieval" --max 50
```

The first run downloads the embedding model (~90 MB) and takes a minute or two for 200 papers (arXiv asks for ~3 s between requests).

### 3. Search

```bash
curl http://localhost:8000/health | jq

curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "retrieval augmented generation for scientific papers", "top_k": 5}' | jq

# Filter by arXiv category
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "instruction tuning", "top_k": 5, "category_filter": ["cs.CL"]}' | jq
```

Interactive OpenAPI docs at **http://localhost:8000/docs**.

---

## Project layout

```
arxiv-rag/
├── src/arxiv_rag/
│   ├── config.py              # pydantic-settings
│   ├── db.py                  # psycopg3 pool + pgvector type registration
│   ├── models.py              # Pydantic request/response schemas
│   ├── logging_config.py      # structlog setup
│   ├── ingest/
│   │   ├── arxiv_client.py    # arXiv API client (retries, pagination)
│   │   ├── chunker.py         # sliding-window chunker
│   │   └── pipeline.py        # arxiv -> chunk -> embed -> upsert
│   ├── embeddings/
│   │   └── embedder.py        # sentence-transformers wrapper (singleton)
│   ├── retrieval/
│   │   └── search.py          # pgvector cosine search
│   └── api/
│       └── main.py            # FastAPI app: /health, /search
├── migrations/001_init.sql    # schema + HNSW index
├── scripts/ingest.py          # CLI ingestion entry point
├── tests/                     # pytest: chunker, parser, API (mocked)
├── .github/workflows/ci.yml   # lint + tests + pgvector integration
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Design decisions

A few things that are worth calling out when an interviewer asks "why?":

**One Postgres database for both metadata and vectors.** You *can* reach for a dedicated vector DB (Pinecone, Weaviate, Qdrant), but `pgvector` lets the same row be filtered by arXiv category (`categories && ARRAY['cs.LG']`) and ranked by cosine distance (`embedding <=> $query`) in a single SQL query. Fewer moving pieces, real transactions, and every data engineer already knows SQL.

**HNSW over IVFFlat.** HNSW gives better recall at high QPS with no training step, at the cost of a larger index. For an abstract-sized corpus (< 1 M chunks) that trade-off is a no-brainer.

**Cosine distance with normalized embeddings.** `sentence-transformers` is configured to L2-normalize, so cosine distance is equivalent to dot product — and we use `vector_cosine_ops` in the index so the operator and index agree.

**`all-MiniLM-L6-v2` as the default model.** 384 dimensions, CPU-friendly, runs well inside a container without a GPU. Swap in `BAAI/bge-small-en-v1.5` or a larger model by changing `EMBEDDING_MODEL` + `EMBEDDING_DIM` in `.env` and updating the `vector(384)` column in the migration.

**Re-ingest strategy: delete-then-insert chunks per paper.** Simple, idempotent, and survives embedding-model changes. For much larger corpora you'd want incremental / versioned embeddings and a background reprocess job.

**Connection pool with pgvector adapter registered at connect time.** Every connection from the pool can bind `numpy.ndarray` → `vector` and vice versa, so ingestion and search both stay allocation-free on the Python side.

---

## Testing

```bash
# Unit tests (no DB, no model download) — run in CI
pytest tests/test_chunker.py tests/test_arxiv_client.py tests/test_api.py -v

# Embedder tests (downloads model; skipped by default)
RUN_EMBEDDER_TESTS=1 pytest tests/test_embedder.py -v

# Everything
make test
```

The API tests mock the DB pool and the search layer, so they exercise request validation and response shaping without a live Postgres. The integration job in `.github/workflows/ci.yml` spins up `pgvector/pgvector:pg16` as a service container and verifies the migration applies cleanly.

---

## Extending this

A few natural next steps — each is a good additional portfolio talking point:

- **Add an `/ask` endpoint** that stitches the top-k chunks into a prompt and calls an LLM (Anthropic / OpenAI / a local model via `vllm`) for grounded answers. The retrieval piece is already done.
- **Hybrid search**: combine pgvector cosine with a `tsvector` full-text index and a re-ranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Airflow / Prefect DAG** for scheduled ingestion of new papers each day.
- **Observability**: Prometheus metrics middleware, request-ID propagation, a Grafana dashboard.
- **Evaluation harness**: hold out a labelled set of (query, relevant-paper) pairs and track recall@k over time as you change chunker / model / index params.

---

## License

MIT
