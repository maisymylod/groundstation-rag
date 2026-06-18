"""Deterministic retrieval-quality metrics over a held-out QA set.

Every metric here is computed from gold citations that the corpus generator
emitted alongside the text, with no LLM judge and no network. That is what makes
them the enforced CI gate: the same clean clone reproduces the same numbers.

Metrics:

- **citation_accuracy** (top-1): fraction of questions whose top-ranked retrieved
  chunk has exactly the gold citation (`doc#section`). This is the strictest
  signal and the headline gate.
- **recall_at_k**: fraction of questions where the gold *document* appears in the
  top-k results. Proxy for "did we surface the right source at all".
- **mrr**: mean reciprocal rank of the gold citation across the top-k (1/rank of
  the first exact-citation hit, else 0). Rewards ranking the right chunk high.
- **context_relevance**: mean, over questions, of the token-overlap between the
  retrieved top-k context and the gold chunk text (Jaccard on lowercased word
  sets). A deterministic stand-in for "is the retrieved context on-topic",
  computed against ground-truth context rather than an LLM judge.
- **faithfulness (gold-grounded)**: fraction of questions whose gold *answer*
  string appears verbatim in the retrieved top-k context. If the answer the
  question is asking for is present in what we retrieved, an answer generated from
  that context can be faithful to a real source. Deterministic and gate-enforced;
  an optional LLM-judge faithfulness score (see harness `--llm-judge`) is
  supplementary only.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_question(retrieved: list, gold: dict, k: int) -> dict:
    """Score one question. `retrieved` is a list of RetrievedChunk (len <= k)."""
    top = retrieved[:k]
    gold_citation = gold["gold_citation"]
    gold_doc = gold["gold_doc"]
    gold_text = gold.get("gold_text", "")
    answer = str(gold.get("answer", ""))

    citations = [r.citation for r in top]
    docs = [r.doc for r in top]

    citation_hit = 1.0 if citations and citations[0] == gold_citation else 0.0
    recall_hit = 1.0 if gold_doc in docs else 0.0

    rr = 0.0
    for rank, c in enumerate(citations, 1):
        if c == gold_citation:
            rr = 1.0 / rank
            break

    context = "\n".join(r.text for r in top)
    relevance = _jaccard(_tokens(context), _tokens(gold_text)) if gold_text else 0.0
    faithful = 1.0 if answer and answer.lower() in context.lower() else 0.0

    return {
        "citation_accuracy": citation_hit,
        "recall_at_k": recall_hit,
        "mrr": rr,
        "context_relevance": relevance,
        "faithfulness": faithful,
    }


def aggregate(per_question: list[dict]) -> dict:
    if not per_question:
        return {
            "citation_accuracy": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "context_relevance": 0.0,
            "faithfulness": 0.0,
        }
    keys = ["citation_accuracy", "recall_at_k", "mrr", "context_relevance", "faithfulness"]
    n = len(per_question)
    return {key: round(sum(q[key] for q in per_question) / n, 4) for key in keys}
