"""Config defaults and env switches, plus the generator CLI summary."""
from __future__ import annotations

from groundstation_rag import config
from groundstation_rag.corpus import generate as gen


def test_defaults(monkeypatch):
    for var in ("RAG_BACKEND", "QDRANT_URL", "RAG_EMBEDDING", "RAG_SBERT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    assert config.rag_backend() == "memory"
    assert config.embedding_kind() == "tfidf"
    assert config.qdrant_url().startswith("http")
    assert "MiniLM" in config.sbert_model()


def test_env_switches(monkeypatch):
    monkeypatch.setenv("RAG_BACKEND", "qdrant")
    monkeypatch.setenv("RAG_EMBEDDING", "sbert")
    assert config.rag_backend() == "qdrant"
    assert config.embedding_kind() == "sbert"


def test_generate_main_prints_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "CORPUS_DIR", tmp_path / "corpus")
    monkeypatch.setattr(config, "EVALSET_PATH", tmp_path / "evalset" / "qa.jsonl")
    # Seed the dir with a copy of one seed playbook so the seed count is non-zero.
    (tmp_path / "corpus").mkdir(parents=True)
    (tmp_path / "corpus" / "ops-manual.md").write_text("# Ops\n\n## A\n\nbody\n")
    gen.main()
    out = capsys.readouterr().out
    assert "corpus:" in out and "held-out QA:" in out
