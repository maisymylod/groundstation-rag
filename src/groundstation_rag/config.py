"""Central configuration and seeds for groundstation-rag.

Everything that affects determinism lives here so corpus generation, indexing,
the eval harness, and the tests reproduce on any machine. The defaults run fully
offline with no infrastructure; environment variables switch on the Qdrant
backend and the optional sentence-transformers embedding for parity checks.
"""
from __future__ import annotations

import os
from pathlib import Path

# Data root. For editable/dev installs this is the repo root
# (src/groundstation_rag/config.py -> parents[2]); in a packaged container the
# corpus lives at a known path, set via GROUNDSTATION_RAG_ROOT.
_ROOT_ENV = os.environ.get("GROUNDSTATION_RAG_ROOT")
REPO_ROOT = Path(_ROOT_ENV) if _ROOT_ENV else Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "corpus"
EVALSET_DIR = REPO_ROOT / "evalset"
EVALSET_PATH = EVALSET_DIR / "qa.jsonl"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

# Determinism. One seed drives the synthetic corpus generator and the held-out
# QA split so a clean clone reproduces the same corpus, the same questions, and
# the same retrieval-quality numbers.
SEED = 42
SPLIT_SEED = 7

# Synthetic corpus size. Honest "large corpus": the generator emits this many
# standards / spec / procedure documents on top of the seed playbooks. Each doc
# is multi-section, so the chunk count is several times this number.
N_SYNTHETIC_DOCS = 240

# Default retrieval depth used by the eval harness.
TOP_K = 5

# TF-IDF vocabulary cap. The embedder keeps the top terms by frequency; if the
# corpus has more unique 1-2grams than this, rare terms are dropped and the
# embedder logs a warning. Override with TFIDF_MAX_FEATURES. Changing it changes
# the embeddings (and thus the gated metrics), so the default is held at 4096.
TFIDF_MAX_FEATURES = 4096

# Enforced CI gate thresholds. A regression below any of these fails the build.
# They are the *deterministic, gold-citation* metrics, not an LLM judge.
# Thresholds are set below the real measured numbers (see README / artifacts/
# EVAL.md) with headroom, so an honest regression trips the gate while normal
# determinism does not.
GATE_RECALL_AT_K = 0.95       # gold doc present in the top-k results
GATE_CITATION_ACCURACY = 0.90  # top-1 citation equals the gold citation
GATE_MRR = 0.90               # mean reciprocal rank of the gold citation
GATE_CONTEXT_RELEVANCE = 0.40  # mean lexical overlap of top-k context vs gold chunk


def artifacts_dir() -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


def rag_backend() -> str:
    """'memory' (default, infra-free) or 'qdrant' (docker compose demo)."""
    return os.environ.get("RAG_BACKEND", "memory")


def qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", "http://localhost:6633")


def embedding_kind() -> str:
    """'tfidf' (default, deterministic, CI-safe) or 'sbert' (optional, supplementary)."""
    return os.environ.get("RAG_EMBEDDING", "tfidf")


def tfidf_max_features() -> int:
    """TF-IDF vocabulary cap; override with TFIDF_MAX_FEATURES."""
    return int(os.environ.get("TFIDF_MAX_FEATURES", TFIDF_MAX_FEATURES))


def sbert_model() -> str:
    """Small, CPU-friendly sentence-transformers model for the optional path."""
    return os.environ.get("RAG_SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
