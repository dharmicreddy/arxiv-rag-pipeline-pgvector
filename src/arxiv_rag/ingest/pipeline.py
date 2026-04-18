"""End-to-end ingestion pipeline.

Pipeline stages:
    arXiv API  ->  parse papers  ->  chunk text  ->  embed chunks  ->  upsert to pgvector
"""
from __future__ import annotations

import time

from ..config import settings
from ..db import get_conn
from ..embeddings.embedder import get_embedder
from ..logging_config import get_logger
from .arxiv_client import ArxivClient, ArxivPaper
from .chunker import Chunk, chunk_text

logger = get_logger(__name__)


def _upsert_paper(conn, paper: ArxivPaper) -> None:
    conn.execute(
        """
        INSERT INTO papers (id, title, authors, abstract, categories, published_at, url)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            title        = EXCLUDED.title,
            authors      = EXCLUDED.authors,
            abstract     = EXCLUDED.abstract,
            categories   = EXCLUDED.categories,
            published_at = EXCLUDED.published_at,
            url          = EXCLUDED.url
        """,
        (
            paper.id,
            paper.title,
            paper.authors,
            paper.abstract,
            paper.categories,
            paper.published_at,
            paper.url,
        ),
    )


def _insert_chunks(conn, paper_id: str, chunks: list[Chunk], embeddings) -> None:
    """Replace all chunks for a paper with the new set (simple re-ingest strategy)."""
    conn.execute("DELETE FROM chunks WHERE paper_id = %s", (paper_id,))
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (paper_id, chunk_index, content, embedding, token_count)
            VALUES (%s, %s, %s, %s, %s)
            """,
            [
                (paper_id, c.index, c.content, emb, c.token_count)
                for c, emb in zip(chunks, embeddings, strict=True)
            ],
        )


def ingest(query: str = "cat:cs.LG", max_results: int = 100) -> dict:
    """Fetch arXiv papers, chunk, embed, and upsert into Postgres/pgvector.

    Args:
        query:       arXiv search query (e.g. "cat:cs.LG")
        max_results: max papers to ingest

    Returns:
        {"papers_ingested", "chunks_created", "duration_seconds"}
    """
    start = time.perf_counter()
    embedder = get_embedder()
    papers_count = 0
    chunks_count = 0

    with ArxivClient() as client, get_conn() as conn:
        for paper in client.search(query, max_results=max_results):
            text = f"{paper.title}\n\n{paper.abstract}"
            chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
            if not chunks:
                logger.warning("ingest.empty_chunks", paper_id=paper.id)
                continue

            embeddings = embedder.embed([c.content for c in chunks])

            with conn.transaction():
                _upsert_paper(conn, paper)
                _insert_chunks(conn, paper.id, chunks, embeddings)

            papers_count += 1
            chunks_count += len(chunks)
            logger.info("ingest.paper_done", paper_id=paper.id, chunks=len(chunks))

    duration = time.perf_counter() - start
    logger.info(
        "ingest.complete",
        papers=papers_count,
        chunks=chunks_count,
        duration_seconds=round(duration, 2),
    )
    return {
        "papers_ingested": papers_count,
        "chunks_created": chunks_count,
        "duration_seconds": round(duration, 2),
    }
