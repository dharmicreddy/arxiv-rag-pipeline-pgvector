"""Sentence-transformer based embedder with a singleton accessor."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import settings
from ..logging_config import get_logger

logger = get_logger(__name__)


class Embedder:
    """Thin wrapper around SentenceTransformer for batched, normalized embeddings."""

    def __init__(self, model_name: str | None = None):
        name = model_name or settings.embedding_model
        logger.info("embedder.loading", model=name)
        self.model = SentenceTransformer(name)
        self.dim: int = self.model.get_sentence_embedding_dimension()
        if self.dim != settings.embedding_dim:
            logger.warning(
                "embedder.dim_mismatch",
                model_dim=self.dim,
                configured_dim=settings.embedding_dim,
            )

    def embed(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Embed a list of texts, returning a (len(texts), dim) float32 array."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        ).astype(np.float32)

    def embed_one(self, text: str, normalize: bool = True) -> np.ndarray:
        return self.embed([text], normalize=normalize)[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide singleton. Model loaded lazily on first call."""
    return Embedder()
