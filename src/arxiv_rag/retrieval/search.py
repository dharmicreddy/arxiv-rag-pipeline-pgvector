"""Vector similarity search via pgvector (cosine distance)."""
from __future__ import annotations

from ..db import get_conn
from ..embeddings.embedder import get_embedder
from ..logging_config import get_logger

logger = get_logger(__name__)


def search(
    query: str,
    top_k: int = 5,
    category_filter: list[str] | None = None,
) -> list[dict]:
    """Return top-k chunks most similar to `query`.

    Uses the pgvector `<=>` cosine-distance operator; score is converted back to
    cosine similarity in [0, 1] where higher is better. The HNSW index on
    chunks.embedding makes this an approximate NN search.
    """
    q_emb = get_embedder().embed_one(query)

    sql = """
        SELECT
            p.id           AS paper_id,
            p.title        AS title,
            p.authors      AS authors,
            p.categories   AS categories,
            p.url          AS url,
            p.published_at AS published_at,
            c.content      AS chunk,
            1 - (c.embedding <=> %s) AS score
        FROM chunks c
        JOIN papers p ON p.id = c.paper_id
    """
    params: list = [q_emb]

    if category_filter:
        sql += " WHERE p.categories && %s"
        params.append(category_filter)

    sql += " ORDER BY c.embedding <=> %s LIMIT %s"
    params.extend([q_emb, top_k])

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    logger.info("search.done", query=query, top_k=top_k, returned=len(rows))
    return rows


def get_counts() -> dict:
    """Return total counts of papers and chunks (for /health)."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM papers")
        papers = cur.fetchone()["n"]
        cur.execute("SELECT COUNT(*) AS n FROM chunks")
        chunks = cur.fetchone()["n"]
    return {"papers": papers, "chunks": chunks}
