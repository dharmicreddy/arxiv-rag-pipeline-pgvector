"""Client for the arXiv public API.

arXiv asks for at most 1 request every ~3 seconds. We respect that.
Docs: https://info.arxiv.org/help/api/user-manual.html
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

import feedparser
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from ..logging_config import get_logger

logger = get_logger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"

@dataclass(frozen=True)
class ArxivPaper:
    id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published_at: datetime
    url: str


class ArxivClient:
    """Paginated arXiv fetcher with retries + rate limiting."""

    def __init__(self, delay_seconds: float = 3.0, timeout: float = 30.0):
        self.delay_seconds = delay_seconds
        self._client = httpx.Client(timeout=timeout, follow_redirects=True)

    def __enter__(self) -> ArxivClient:
        return self

    def __exit__(self, *exc) -> None:
        self._client.close()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        reraise=True,
    )
    def _fetch(self, params: dict) -> str:
        resp = self._client.get(ARXIV_API, params=params)
        resp.raise_for_status()
        return resp.text

    def search(
        self,
        query: str,
        max_results: int = 100,
        batch_size: int = 50,
    ) -> Iterator[ArxivPaper]:
        """Yield papers matching an arXiv search query.

        Example queries:
          - "cat:cs.LG"                      (all machine learning)
          - "cat:cs.CL AND ti:retrieval"     (NLP + 'retrieval' in title)
        """
        fetched = 0
        start = 0

        while fetched < max_results:
            n = min(batch_size, max_results - fetched)
            params = {
                "search_query": query,
                "start": start,
                "max_results": n,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            logger.info("arxiv.fetch", start=start, batch=n, query=query)
            xml = self._fetch(params)
            feed = feedparser.parse(xml)

            if not feed.entries:
                logger.info("arxiv.no_more_results", start=start)
                return

            for entry in feed.entries:
                try:
                    yield self._parse_entry(entry)
                except Exception as e:  # noqa: BLE001
                    logger.warning("arxiv.parse_error", error=str(e))

            fetched += len(feed.entries)
            start += len(feed.entries)

            # Politeness: arXiv asks for ~3s between requests
            if fetched < max_results:
                time.sleep(self.delay_seconds)

    @staticmethod
    def _parse_entry(entry) -> ArxivPaper:
        # entry.id looks like "http://arxiv.org/abs/2501.12345v1"
        arxiv_id = entry.id.rsplit("/", 1)[-1]
        return ArxivPaper(
            id=arxiv_id,
            title=" ".join(entry.title.split()),
            authors=[a.name for a in entry.authors],
            abstract=" ".join(entry.summary.split()),
            categories=[t.term for t in entry.tags],
            published_at=datetime(*entry.published_parsed[:6]),
            url=entry.link,
        )
