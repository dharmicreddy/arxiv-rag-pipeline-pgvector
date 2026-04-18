"""Shared pytest fixtures."""
import pytest


@pytest.fixture
def sample_abstract() -> str:
    return (
        "Large language models have demonstrated strong few-shot learning abilities. "
        "Retrieval-augmented generation (RAG) combines parametric memory with an "
        "external index to reduce hallucination and incorporate fresh knowledge. "
        "We study how chunk size, embedding quality, and re-ranking affect downstream "
        "question-answering accuracy on scientific literature."
    )


@pytest.fixture
def long_text() -> str:
    """500 words - enough to require chunking."""
    return " ".join(f"word{i}" for i in range(500))
