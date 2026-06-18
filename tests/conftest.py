"""Shared fixtures: a small generated corpus + QA set in a temp dir.

The whole suite runs against a freshly generated corpus so the tests assert the
real generator and the real retriever, not a committed snapshot.
"""
from __future__ import annotations

import pytest

from groundstation_rag.corpus import generate as gen


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    corpus_dir = root / "corpus"
    evalset = root / "evalset" / "qa.jsonl"
    summary = gen.generate(corpus_dir=corpus_dir, evalset_path=evalset)
    return {"dir": corpus_dir, "evalset": evalset, "summary": summary}
