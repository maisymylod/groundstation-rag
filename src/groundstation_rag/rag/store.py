"""Pluggable vector stores for RAG.

Two backends share one interface and the *same* embeddings:

- ``InMemoryVectorStore``: numpy cosine similarity. Default; runs offline and in
  CI with no infrastructure.
- ``QdrantVectorStore``: a Qdrant collection with cosine distance. Exercised in
  the docker compose demo and a service-gated test.

Retrieval results are identical between them because the embedding is identical
and both rank by cosine similarity; the backend only changes where the vectors
live. This mirrors how ``groundstation`` offers an in-memory store and a pgvector
store that return the same cited chunks.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def add(self, ids: list[str], vectors: np.ndarray, metadatas: list[dict]) -> None: ...
    def search(self, vector: np.ndarray, k: int) -> list[tuple[dict, float]]: ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vecs: np.ndarray | None = None
        self._meta: list[dict] = []

    def add(self, ids: list[str], vectors: np.ndarray, metadatas: list[dict]) -> None:
        self._ids = list(ids)
        self._vecs = np.asarray(vectors, dtype=np.float32)
        self._meta = list(metadatas)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[dict, float]]:
        v = np.asarray(vector, dtype=np.float32)
        norms = np.linalg.norm(self._vecs, axis=1) * (np.linalg.norm(v) or 1e-9)
        sims = (self._vecs @ v) / np.where(norms == 0, 1e-9, norms)
        # Rank by descending similarity, breaking ties by ascending chunk id.
        # np.argsort is not stable, so equal-scoring chunks would otherwise come
        # back in an order that depends on array position, making the top-1
        # citation metric flaky on synonymous chunks.
        order = sorted(range(len(self._ids)), key=lambda i: (-float(sims[i]), self._ids[i]))[:k]
        return [(self._meta[i], float(sims[i])) for i in order]


class QdrantVectorStore:
    """Qdrant-backed store. Requires the optional `qdrant` extra.

    Uses cosine distance; Qdrant returns a cosine *similarity* score directly, so
    results match the in-memory cosine ranking for identical vectors.
    """

    def __init__(self, url: str, dim: int, collection: str = "heliosnet_rag"):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self._collection = collection
        self._client = QdrantClient(url=url)
        self._client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def add(self, ids: list[str], vectors: np.ndarray, metadatas: list[dict]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(id=i, vector=np.asarray(v, dtype=np.float32).tolist(), payload=m)
            for i, (v, m) in enumerate(zip(vectors, metadatas))
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[dict, float]]:
        hits = self._client.search(
            collection_name=self._collection,
            query_vector=np.asarray(vector, dtype=np.float32).tolist(),
            limit=k,
        )
        return [(h.payload, float(h.score)) for h in hits]
