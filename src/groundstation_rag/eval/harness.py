"""Run retrieval over the held-out QA set, score it, and enforce the CI gate.

One command (`make eval`, or `python -m groundstation_rag.eval.harness`):
1. Builds the retriever over the corpus (in-memory or Qdrant, identical results).
2. Resolves each question's gold chunk text from the corpus (for the overlap
   metric) so `evalset/qa.jsonl` stays small and gold stays single-sourced.
3. Scores every question with the deterministic gold-citation metrics.
4. Writes `artifacts/EVAL.md` + `artifacts/metrics.json`, appends a history row.
5. With `--gate`, exits non-zero if any enforced metric is below threshold, so CI
   fails the build on a retrieval regression (the same idea the `aegis` sibling
   uses to gate safety).
"""
from __future__ import annotations

import argparse
import json
import sys

from .. import config
from ..corpus.loader import load_chunks
from ..rag.retriever import Retriever
from . import metrics as M
from . import report


def _load_qa(path=None) -> list[dict]:
    path = path or config.EVALSET_PATH
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _gold_text_index(corpus_dir=None) -> dict:
    return {c.citation: c.text for c in load_chunks(corpus_dir)}


def run(
    backend: str = "memory",
    embedding: str = "tfidf",
    k: int = config.TOP_K,
    tag: str = "tfidf-memory",
    history: bool = True,
    llm_judge: bool = False,
) -> dict:
    qa = _load_qa()
    gold_text = _gold_text_index()
    retriever = Retriever.build(backend=backend, embedding=embedding)

    per_question = []
    for row in qa:
        row = dict(row)
        row["gold_text"] = gold_text.get(row["gold_citation"], "")
        retrieved = retriever.query(row["question"], k=k)
        per_question.append(M.score_question(retrieved, row, k))

    agg = M.aggregate(per_question)

    if llm_judge:
        agg.update(_llm_judge(qa, retriever, k))

    # Corpus stats for the report.
    chunks = load_chunks()
    docs = {c.doc for c in chunks}
    synthetic = {d for d in docs if d.split("-")[0] in ("std", "icd", "proc")}
    corpus = {
        "docs": len(docs),
        "synthetic": len(synthetic),
        "seed": len(docs) - len(synthetic),
        "chunks": len(chunks),
        "qa": len(qa),
        "k": k,
    }
    gate = {
        "citation_accuracy": config.GATE_CITATION_ACCURACY,
        "recall_at_k": config.GATE_RECALL_AT_K,
        "mrr": config.GATE_MRR,
        "context_relevance": config.GATE_CONTEXT_RELEVANCE,
    }

    if history:
        report.append_history(agg, tag=tag)
    md = report.render_eval_md(agg, tag=tag, corpus=corpus, gate=gate)
    art = config.artifacts_dir()
    (art / "EVAL.md").write_text(md)
    report.render_history_chart()
    payload = {"tag": tag, "backend": backend, "embedding": embedding, **agg, "corpus": corpus}
    (art / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    return agg


def _llm_judge(qa: list[dict], retriever, k: int) -> dict:  # pragma: no cover - optional, needs API key
    """Optional, supplementary LLM-judge faithfulness over a small sample.

    Not part of the gate. Requires `ANTHROPIC_API_KEY`; if unset, returns nothing
    so the deterministic metrics stand alone.
    """
    import os

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return {}
    try:
        from anthropic import Anthropic
    except Exception:
        return {}

    client = Anthropic()
    sample = qa[:10]
    judged = 0
    faithful = 0
    for row in sample:
        ctx = "\n".join(r.text for r in retriever.query(row["question"], k=k))
        prompt = (
            "You judge whether the answer is supported by the context. "
            "Reply with only YES or NO.\n\n"
            f"Question: {row['question']}\nContext:\n{ctx}\n\n"
            f"Proposed answer: {row['answer']}\nSupported by context?"
        )
        try:
            resp = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=5,
                messages=[{"role": "user", "content": prompt}],
            )
            verdict = resp.content[0].text.strip().upper()
        except Exception:
            continue
        judged += 1
        if verdict.startswith("YES"):
            faithful += 1
    if not judged:
        return {}
    return {"llm_faithfulness": round(faithful / judged, 4), "llm_judged": judged}


def _enforce_gate(agg: dict) -> int:
    checks = [
        ("citation_accuracy", config.GATE_CITATION_ACCURACY),
        ("recall_at_k", config.GATE_RECALL_AT_K),
        ("mrr", config.GATE_MRR),
        ("context_relevance", config.GATE_CONTEXT_RELEVANCE),
    ]
    failed = [(name, agg[name], floor) for name, floor in checks if agg[name] < floor]
    if failed:
        for name, val, floor in failed:
            print(f"GATE FAIL: {name}={val} < {floor}", file=sys.stderr)
        return 1
    print("GATE PASS: all retrieval-quality thresholds met")
    return 0


def main() -> None:  # pragma: no cover - CLI entrypoint, exercised by `make eval`
    p = argparse.ArgumentParser(description="Run the retrieval-quality eval.")
    p.add_argument("--backend", default=config.rag_backend(), choices=["memory", "qdrant"])
    p.add_argument("--embedding", default=config.embedding_kind(), choices=["tfidf", "sbert"])
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--tag", default=None)
    p.add_argument("--no-history", action="store_true")
    p.add_argument("--gate", action="store_true", help="exit non-zero on a regression")
    p.add_argument("--llm-judge", action="store_true", help="add supplementary LLM faithfulness")
    args = p.parse_args()

    tag = args.tag or f"{args.embedding}-{args.backend}"
    agg = run(
        backend=args.backend,
        embedding=args.embedding,
        k=args.k,
        tag=tag,
        history=not args.no_history,
        llm_judge=args.llm_judge,
    )
    print(json.dumps(agg, indent=2))
    if args.gate:
        sys.exit(_enforce_gate(agg))


if __name__ == "__main__":
    main()
