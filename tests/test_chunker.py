"""Tests for the chunker (pure logic, no external deps)."""
import dataclasses

import pytest

from arxiv_rag.ingest.chunker import Chunk, chunk_text


def test_empty_text_returns_empty_list():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_single_chunk(sample_abstract):
    chunks = chunk_text(sample_abstract, chunk_size=512, overlap=64)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].content == sample_abstract.strip()
    assert chunks[0].token_count == len(sample_abstract.split())


def test_long_text_multiple_chunks(long_text):
    # 500 words, chunk_size=200, overlap=50 -> step=150
    # starts at 0, 150, 300 -> last chunk reaches word 500, so 3 chunks? Let's verify:
    # i=0: window [0..200), i+chunk_size=200 < 500, advance
    # i=150: window [150..350), 350<500, advance
    # i=300: window [300..500), 300+200=500 >= 500, break
    # -> 3 chunks
    chunks = chunk_text(long_text, chunk_size=200, overlap=50)
    assert len(chunks) == 3
    assert all(c.token_count <= 200 for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2]


def test_overlap_between_consecutive_chunks(long_text):
    chunks = chunk_text(long_text, chunk_size=100, overlap=20)
    assert len(chunks) >= 2
    first_words = chunks[0].content.split()
    second_words = chunks[1].content.split()
    # Last 20 words of chunk 0 should equal first 20 words of chunk 1
    assert first_words[-20:] == second_words[:20]


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("hello world foo", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("hello world foo", chunk_size=5, overlap=10)


def test_chunk_is_frozen():
    c = Chunk(content="hi", index=0, token_count=1)
    # dataclass(frozen=True) raises FrozenInstanceError (subclass of AttributeError)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.content = "changed"  # type: ignore[misc]


def test_indices_are_sequential():
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert [c.index for c in chunks] == list(range(len(chunks)))
