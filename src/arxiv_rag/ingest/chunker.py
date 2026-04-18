"""Sliding-window chunker.

We approximate tokens as whitespace-separated words. In production you'd
use the embedding model's tokenizer, but for titles+abstracts the
difference is negligible and word-count is easier to test.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    content: str
    index: int
    token_count: int


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split text into overlapping word windows.

    Args:
        text: input text
        chunk_size: max words per chunk
        overlap: number of words shared between consecutive chunks

    Returns:
        List of Chunk. Empty list if text is empty/whitespace.

    Raises:
        ValueError: if chunk_size <= overlap
    """
    if chunk_size <= overlap:
        raise ValueError(f"chunk_size ({chunk_size}) must be greater than overlap ({overlap})")

    if not text or not text.strip():
        return []

    words = text.split()
    if len(words) <= chunk_size:
        return [Chunk(content=text.strip(), index=0, token_count=len(words))]

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    i = 0
    idx = 0
    while i < len(words):
        window = words[i : i + chunk_size]
        chunks.append(
            Chunk(
                content=" ".join(window),
                index=idx,
                token_count=len(window),
            )
        )
        if i + chunk_size >= len(words):
            break
        i += step
        idx += 1
    return chunks
