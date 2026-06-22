"""Vector-store ranking, including deterministic tie-breaking."""
from __future__ import annotations

import numpy as np

from groundstation_rag.rag.store import InMemoryVectorStore


def test_search_breaks_ties_by_id_deterministically() -> None:
    store = InMemoryVectorStore()
    # Two identical vectors (equal similarity to the query) with ids out of
    # order, plus one unrelated vector.
    ids = ["chunk-b", "chunk-a", "chunk-c"]
    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.add(ids, vecs, [{"id": i} for i in ids])

    query = np.array([1.0, 0.0], dtype=np.float32)
    got = [m["id"] for m, _ in store.search(query, k=2)]

    # Both tied chunks match; the tie must resolve to ascending id, repeatably.
    assert got == ["chunk-a", "chunk-b"]
    assert [m["id"] for m, _ in store.search(query, k=2)] == got
