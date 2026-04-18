"""Tests for arxiv_client parsing logic (no network calls)."""
from datetime import datetime
from types import SimpleNamespace

from arxiv_rag.ingest.arxiv_client import ArxivClient


def _fake_entry():
    return SimpleNamespace(
        id="http://arxiv.org/abs/2501.12345v1",
        title="  Attention   Is   All   You   Need  ",
        summary="A\nnovel architecture\nbased on attention.",
        authors=[SimpleNamespace(name="Alice"), SimpleNamespace(name="Bob")],
        tags=[SimpleNamespace(term="cs.LG"), SimpleNamespace(term="cs.CL")],
        published_parsed=(2025, 1, 15, 10, 30, 0, 0, 0, 0),
        link="http://arxiv.org/abs/2501.12345v1",
    )


def test_parse_entry_extracts_id_from_url():
    paper = ArxivClient._parse_entry(_fake_entry())
    assert paper.id == "2501.12345v1"


def test_parse_entry_normalizes_whitespace():
    paper = ArxivClient._parse_entry(_fake_entry())
    assert paper.title == "Attention Is All You Need"
    assert "\n" not in paper.abstract
    assert paper.abstract == "A novel architecture based on attention."


def test_parse_entry_extracts_authors_and_categories():
    paper = ArxivClient._parse_entry(_fake_entry())
    assert paper.authors == ["Alice", "Bob"]
    assert paper.categories == ["cs.LG", "cs.CL"]


def test_parse_entry_published_at_is_datetime():
    paper = ArxivClient._parse_entry(_fake_entry())
    assert isinstance(paper.published_at, datetime)
    assert paper.published_at.year == 2025
