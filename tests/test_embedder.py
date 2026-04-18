"""Tests for the embedder.

These download a small (~90MB) sentence-transformer model on first run,
so they're skipped in the default CI job. Run locally with:

    pytest tests/test_embedder.py -v
"""
import os

import numpy as np
import pytest

# Skip in CI unless RUN_EMBEDDER_TESTS=1 is set
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_EMBEDDER_TESTS") != "1",
    reason="Set RUN_EMBEDDER_TESTS=1 to run (downloads model).",
)


@pytest.fixture(scope="module")
def embedder():
    from arxiv_rag.embeddings.embedder import Embedder
    return Embedder()


def test_embed_one_shape_and_dtype(embedder):
    v = embedder.embed_one("hello world")
    assert v.shape == (embedder.dim,)
    assert v.dtype == np.float32


def test_embed_batch_shape(embedder):
    mat = embedder.embed(["alpha", "beta", "gamma"])
    assert mat.shape == (3, embedder.dim)


def test_empty_input_returns_empty_matrix(embedder):
    mat = embedder.embed([])
    assert mat.shape == (0, embedder.dim)


def test_normalized_embeddings_have_unit_norm(embedder):
    v = embedder.embed_one("retrieval augmented generation")
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4


def test_semantic_similarity(embedder):
    """Sanity check: related phrases are closer than unrelated ones."""
    cat = embedder.embed_one("a cat purring on the couch")
    kitten = embedder.embed_one("a kitten meowing at home")
    airplane = embedder.embed_one("boeing 747 jet engine takeoff")
    # With normalized embeddings, dot product == cosine similarity
    assert float(cat @ kitten) > float(cat @ airplane)
