"""Retriever: routing to the right source, determinism, citations."""
from __future__ import annotations

from groundstation_rag.rag.embed import TfidfEmbedder
from groundstation_rag.rag.retriever import Retriever
from groundstation_rag.rag.store import InMemoryVectorStore


def test_embedder_is_deterministic():
    texts = ["bus voltage limit", "star tracker mounting", "downlink throughput"]
    e1 = TfidfEmbedder().fit(texts)
    e2 = TfidfEmbedder().fit(texts)
    assert (e1.transform(texts) == e2.transform(texts)).all()
    assert e1.dim > 0


def test_retriever_routes_to_a_relevant_doc(corpus):
    r = Retriever.build(corpus_dir=corpus["dir"], backend="memory")
    hits = r.query("reaction wheel attitude error abort threshold", k=5)
    assert hits
    # Top hit should be an ADCS document (the subsystem the query is about).
    assert any("adcs" in h.doc for h in hits[:3])
    assert all(h.citation == f"{h.doc}#{h.section}" for h in hits)
    # Scores are sorted descending.
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_retriever_is_deterministic(corpus):
    r1 = Retriever.build(corpus_dir=corpus["dir"], backend="memory")
    r2 = Retriever.build(corpus_dir=corpus["dir"], backend="memory")
    q = "what acceptance test verifies the radiator panel"
    a = [(h.citation, h.score) for h in r1.query(q, k=5)]
    b = [(h.citation, h.score) for h in r2.query(q, k=5)]
    assert a == b


def test_in_memory_store_cosine_ranking():
    import numpy as np

    store = InMemoryVectorStore()
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], dtype=np.float32)
    store.add(["a", "b", "c"], vecs, [{"doc": x, "section": "s", "text": x} for x in "abc"])
    out = store.search(np.array([1.0, 0.0], dtype=np.float32), k=2)
    assert out[0][0]["doc"] == "a"  # exact match ranks first
    assert out[1][0]["doc"] == "c"  # nearest neighbour second


def test_build_raises_on_empty_corpus(tmp_path):
    import pytest

    # An empty corpus directory must fail fast, not build an unusable index.
    with pytest.raises(RuntimeError, match="empty corpus"):
        Retriever.build(corpus_dir=tmp_path, backend="memory")


def test_build_raises_on_missing_corpus_dir(tmp_path):
    import pytest

    missing = tmp_path / "does-not-exist"
    with pytest.raises(RuntimeError, match="empty corpus"):
        Retriever.build(corpus_dir=missing, backend="memory")
