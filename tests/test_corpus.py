"""Corpus generator: determinism, size, and held-out integrity."""
from __future__ import annotations

import json

from groundstation_rag.corpus import generate as gen
from groundstation_rag.corpus.loader import load_chunks


def test_generates_a_large_corpus(corpus):
    chunks = load_chunks(corpus["dir"])
    docs = {c.doc for c in chunks}
    # Synthetic docs plus the four copied seed playbooks would be present in the
    # real corpus dir; the temp dir holds only the synthetic set.
    assert corpus["summary"]["synthetic_docs"] >= 200
    assert len(chunks) >= 1000  # honest "large corpus": >1k chunks
    assert all(c.citation == f"{c.doc}#{c.section}" for c in chunks)


def test_generation_is_deterministic(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    gen.generate(corpus_dir=a / "c", evalset_path=a / "qa.jsonl")
    gen.generate(corpus_dir=b / "c", evalset_path=b / "qa.jsonl")
    files_a = sorted((a / "c").glob("*.md"))
    files_b = sorted((b / "c").glob("*.md"))
    assert [f.name for f in files_a] == [f.name for f in files_b]
    for fa, fb in zip(files_a, files_b):
        assert fa.read_text() == fb.read_text()
    assert (a / "qa.jsonl").read_text() == (b / "qa.jsonl").read_text()


def test_gold_citations_resolve_to_real_chunks(corpus):
    chunks = {c.citation: c for c in load_chunks(corpus["dir"])}
    with open(corpus["evalset"], encoding="utf-8") as fh:
        qa = [json.loads(line) for line in fh if line.strip()]
    assert len(qa) >= 60
    for row in qa:
        assert row["gold_citation"] in chunks, row["gold_citation"]
        # The gold answer the question asks for is actually present in the gold
        # chunk text (this is what makes faithfulness measurable, not invented).
        assert str(row["answer"]).lower() in chunks[row["gold_citation"]].text.lower()


def test_questions_are_not_indexed_text(corpus):
    """Held-out integrity: a question string is never copied verbatim into the
    corpus, so retrieval cannot trivially match on the question itself."""
    chunks = load_chunks(corpus["dir"])
    blob = "\n".join(c.text for c in chunks).lower()
    with open(corpus["evalset"], encoding="utf-8") as fh:
        qa = [json.loads(line) for line in fh if line.strip()]
    for row in qa:
        assert row["question"].lower() not in blob
