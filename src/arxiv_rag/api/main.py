"""FastAPI application exposing the RAG retrieval layer."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from ..config import settings
from ..db import close_pool, get_conn, get_pool
from ..embeddings.embedder import get_embedder
from ..logging_config import configure_logging, get_logger
from ..models import HealthResponse, SearchHit, SearchRequest, SearchResponse
from ..retrieval.search import get_counts
from ..retrieval.search import search as do_search

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up model + DB pool on startup; tear down on shutdown."""
    configure_logging()
    logger.info("startup.begin", model=settings.embedding_model)
    get_embedder()  # preload model into memory
    get_pool()      # pre-open connection pool
    logger.info("startup.ready")
    yield
    logger.info("shutdown.begin")
    close_pool()


app = FastAPI(
    title="arXiv RAG",
    description=(
        "Semantic search over arXiv machine-learning papers.\n\n"
        "Built with FastAPI + sentence-transformers + pgvector."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    return {"service": "arxiv-rag", "version": "0.1.0", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    db_status = "ok"
    counts = {"papers": 0, "chunks": 0}
    try:
        with get_conn() as conn:
            conn.execute("SELECT 1")
        counts = get_counts()
    except Exception as e:  # noqa: BLE001
        db_status = f"error: {e}"

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        db=db_status,
        embedding_model=settings.embedding_model,
        papers_count=counts["papers"],
        chunks_count=counts["chunks"],
    )


@app.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search_endpoint(req: SearchRequest):
    """Return the top-k chunks most semantically similar to `query`."""
    t0 = time.perf_counter()
    try:
        rows = do_search(req.query, req.top_k, req.category_filter)
    except Exception as e:  # noqa: BLE001
        logger.exception("search.failed")
        raise HTTPException(status_code=500, detail=f"search failed: {e}") from e

    hits = [
        SearchHit(
            paper_id=r["paper_id"],
            title=r["title"],
            authors=r["authors"],
            chunk=r["chunk"],
            score=float(r["score"]),
            url=r["url"],
            categories=r["categories"],
            published_at=r["published_at"],
        )
        for r in rows
    ]
    took_ms = (time.perf_counter() - t0) * 1000
    return SearchResponse(query=req.query, hits=hits, took_ms=round(took_ms, 2))
