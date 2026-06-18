"""RAG retriever: builds embeddings over the corpus and returns cited chunks.

LlamaIndex is used as the node/document model for the corpus (each chunk becomes a
``TextNode`` carrying its ``doc`` and ``section`` metadata); embedding and vector
search are pluggable so the same nodes can be served from an in-memory store or
from Qdrant with identical, cited results.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..corpus.loader import load_chunks
from .embed import build_embedder
from .store import InMemoryVectorStore, QdrantVectorStore, VectorStore


@dataclass
class RetrievedChunk:
    doc: str
    section: str
    text: str
    score: float

    @property
    def citation(self) -> str:
        return f"{self.doc}#{self.section}"


def _to_nodes(chunks):
    """Wrap chunks as LlamaIndex TextNodes (the platform's document model)."""
    from llama_index.core.schema import TextNode

    return [
        TextNode(
            id_=c.chunk_id,
            text=c.text,
            metadata={"doc": c.doc, "section": c.section},
        )
        for c in chunks
    ]


class Retriever:
    def __init__(self, embedder, store: VectorStore):
        self._embedder = embedder
        self._store = store

    @classmethod
    def build(
        cls,
        corpus_dir: Path | None = None,
        backend: str = "memory",
        embedding: str = "tfidf",
        url: str | None = None,
    ) -> "Retriever":
        chunks = load_chunks(corpus_dir)
        if not chunks:
            raise RuntimeError("empty corpus")
        # LlamaIndex nodes carry text + metadata; we embed node text and index it.
        nodes = _to_nodes(chunks)
        texts = [n.text for n in nodes]

        embedder = build_embedder(embedding).fit(texts)
        vectors = embedder.transform(texts)
        metas = [
            {"doc": n.metadata["doc"], "section": n.metadata["section"], "text": n.text}
            for n in nodes
        ]
        ids = [n.node_id for n in nodes]

        if backend == "qdrant":  # pragma: no cover - needs a running Qdrant service
            from ..config import qdrant_url

            store: VectorStore = QdrantVectorStore(url or qdrant_url(), dim=embedder.dim)
        else:
            store = InMemoryVectorStore()
        store.add(ids, vectors, metas)
        return cls(embedder, store)

    def query(self, text: str, k: int = 5) -> list[RetrievedChunk]:
        vec = self._embedder.embed_one(text)
        return [
            RetrievedChunk(
                doc=m["doc"], section=m["section"], text=m["text"], score=round(s, 4)
            )
            for m, s in self._store.search(vec, k)
        ]
