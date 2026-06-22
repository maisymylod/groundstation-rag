"""Embeddings for RAG.

Two embedders share one interface:

- ``TfidfEmbedder`` (default): a TF-IDF vector space fit on the corpus. Fully
  deterministic, needs no model download or network, so retrieval is reproducible
  and runs the same offline, in CI, and in the container. The embeddings are real
  and the similarity is real cosine similarity; only the vectoriser is
  lightweight. This is the embedder the CI quality gate measures, exactly like
  the embedder ``groundstation`` uses over its ops playbooks.
- ``SbertEmbedder`` (optional, ``RAG_EMBEDDING=sbert``): a small, pinned,
  CPU-friendly sentence-transformers model. Supplementary: it lets you compare a
  neural embedding against the deterministic one, but the enforced gate stays on
  TF-IDF so CI never depends on a model download.
"""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    def fit(self, texts: list[str]) -> "Embedder": ...
    def transform(self, texts: list[str]) -> np.ndarray: ...
    def embed_one(self, text: str) -> np.ndarray: ...


class TfidfEmbedder:
    def __init__(self, max_features: int = 4096):
        self._max_features = max_features
        self._vec = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            norm="l2",
        )
        self.dim: int = 0

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self._vec.fit(texts)
        self.dim = len(self._vec.vocabulary_)
        if self.dim >= self._max_features:
            logger.warning(
                "TF-IDF vocabulary hit the max_features cap (%d); rare terms may be "
                "dropped from retrieval. Raise TFIDF_MAX_FEATURES to widen it.",
                self._max_features,
            )
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.transform([text])[0]


class SbertEmbedder:  # pragma: no cover - optional path, needs a model download
    """Optional sentence-transformers embedder (supplementary, not CI-gated)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def fit(self, texts: list[str]) -> "SbertEmbedder":  # no fitting needed
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def embed_one(self, text: str) -> np.ndarray:
        return self.transform([text])[0]


def build_embedder(
    kind: str = "tfidf", sbert_model: str | None = None, max_features: int | None = None
) -> Embedder:
    if kind == "sbert":  # pragma: no cover - optional path, needs a model download
        from ..config import sbert_model as default_sbert

        return SbertEmbedder(sbert_model or default_sbert())
    from ..config import tfidf_max_features

    return TfidfEmbedder(tfidf_max_features() if max_features is None else max_features)
