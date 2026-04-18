"""Pydantic schemas for API requests/responses."""
from datetime import datetime

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="Natural language query")
    top_k: int = Field(5, ge=1, le=50, description="Number of results to return")
    category_filter: list[str] | None = Field(
        default=None,
        description="Optional arXiv category filter, e.g. ['cs.LG', 'cs.CL']",
    )


class SearchHit(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    chunk: str
    score: float = Field(..., description="Cosine similarity in [0, 1]; higher is better")
    url: str
    categories: list[str]
    published_at: datetime


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    took_ms: float


class IngestStats(BaseModel):
    papers_ingested: int
    chunks_created: int
    duration_seconds: float


class HealthResponse(BaseModel):
    status: str
    db: str
    embedding_model: str
    papers_count: int
    chunks_count: int
