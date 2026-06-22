# groundstation-rag: cited retrieval with a CI-gated quality bar

[![CI](https://github.com/maisymylod/groundstation-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/maisymylod/groundstation-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The retrieval layer of the Heliosnet ground system. It indexes a large
engineering / standards corpus and answers questions with **cited sources**
(`doc#section`), and it **gates its own retrieval quality in CI**: a regression in
citation accuracy, recall, or ranking below threshold fails the build, the same
way the `aegis` sibling gates safety. Retrieval is built on LlamaIndex nodes and
served from either an in-memory store (default, CI) or **Qdrant** (docker), with
identical cited results.

It uses the same `doc#section` citation shape as the
[`groundstation`](https://github.com/maisymylod/groundstation) mission-ops
copilot, so a citation here means the same thing in the agent graph there.

## Quickstart (CPU, no GPU, no services)

```bash
make install        # core + dev (numpy, scikit-learn, llama-index-core, pytest)
make corpus         # regenerate the synthetic standards corpus + held-out QA
make eval           # run the eval -> artifacts/EVAL.md (+ a history row)
make eval-gate      # run the eval and FAIL if any metric is below its threshold
make test           # tests + quality gate (metric calibration + coverage >= 90%)
```

The default path needs no infrastructure and no model download. To serve the same
results from a real vector database, `make demo-up` (starts Qdrant in docker and
indexes into it), then `make demo-down`.

## Real results

Measured by `make eval` on the committed corpus and held-out QA set, in-memory
backend, TF-IDF embedding, k=5. These are deterministic and reproduce on a clean
clone; the full report is in [`artifacts/EVAL.md`](artifacts/EVAL.md).

| Metric | Value | CI gate (fails build below) |
|---|---|---|
| Citation accuracy (top-1) | **0.9667** | 0.90 |
| Recall@k (gold doc in top-k) | **1.0** | 0.95 |
| MRR (gold citation) | **0.9764** | 0.90 |
| Context relevance (overlap vs gold chunk) | **0.4841** | 0.40 |
| Faithfulness (gold answer present in context) | **1.0** | reported |

Corpus: **244 documents** (240 synthetic standards / ICDs / procedures + 4 seed
playbooks), **1216 chunks**. Held-out QA: **60 questions** with known gold
citations. The gate thresholds sit below the measured numbers with headroom, so a
genuine retrieval regression trips the gate while normal determinism does not.

## How the metrics work (and why they are trustworthy)

Every enforced metric is deterministic and computed against gold citations the
corpus generator emitted alongside the text, with **no LLM judge**:

- **Citation accuracy**: top-1 retrieved chunk equals the gold `doc#section`.
- **Recall@k**: the gold document appears in the top-k results.
- **MRR**: reciprocal rank of the gold citation.
- **Context relevance**: token overlap of the retrieved top-k context against the
  gold chunk text (a deterministic stand-in for "is the context on topic",
  measured against ground-truth context, not an LLM).
- **Faithfulness (gold-grounded)**: the answer string the question asks for is
  present verbatim in the retrieved context, so an answer generated from that
  context can cite a real source.

The metric calibration tests (`tests/test_metrics.py`) prove the scorer scores
**1.0 for perfect retrieval and 0.0 for completely wrong retrieval**, which is the
evidence the gate measures retrieval quality rather than rubber-stamping any
result. An optional LLM-judge faithfulness score (`--llm-judge`, needs
`ANTHROPIC_API_KEY`) is **supplementary only** and never part of the gate.

## What's real vs simulated

- **Real:** the retrieval pipeline (LlamaIndex chunking, embeddings, both vector
  stores, cosine ranking, cited results), and the retrieval-quality numbers, which
  are computed by a deterministic harness over a held-out QA set and reproduce
  with one command. The CI gate is real: a metric below threshold fails the build.
- **Synthetic corpus:** there is no real standards library. The corpus is
  deterministically generated so it is honestly large (>1k chunks) and so the gold
  citations are verifiable ground truth. The four seed playbooks are copied
  verbatim from `groundstation`.
- **Embedding is pluggable.** The default TF-IDF embedder is deterministic and
  CI-safe. With `RAG_EMBEDDING=sbert` a small, pinned, CPU-only
  sentence-transformers model is used instead; the enforced gate stays on the
  deterministic embedder so CI never depends on a model download.

## Architecture

```
corpus/*.md ->  load_chunks() -> LlamaIndex nodes -> embedder -> vector store -> Retriever.query()
 (synthetic       (split on H2)    (text + doc/      (TF-IDF,     (in-memory OR    (top-k cited
  standards +                       section meta)     determ.)     Qdrant; same     chunks)
  seed playbooks)                                                  cited results)

           config.py thresholds  --gate-->  CI fails the build on a retrieval regression
```

The corpus generator is the single source of truth for the documents *and* the
eval gold. See [docs/architecture.md](docs/architecture.md) and
[docs/assumptions.md](docs/assumptions.md).

## How it fits the rest of Heliosnet

```
constellation        groundstation                 groundstation-rag (this repo)
(telemetry plane) -> (agent graph + RAG)  <------  retrieval over the standards corpus,
   schema, anomalies     ops playbooks                 same doc#section citations,
                                                        CI-gated retrieval quality
```

## Continuous improvement

- **CI** (`.github/workflows/ci.yml`) runs the tests + the coverage floor, then
  regenerates the corpus and enforces the retrieval-quality gate on every push and
  PR.
- **Nightly reproduce** (`.github/workflows/reproduce.yml`) re-derives the
  committed corpus and report from a clean checkout under the `heliosnet-ci[bot]`
  identity; it commits only if the report genuinely drifted, never an empty
  commit. Because the corpus and metrics are deterministic, a change means a real
  drift to investigate.
- **History.** Each `make eval` run appends to `artifacts/history.jsonl`; the eval
  report renders a metric-over-time sparkline so the quality story stays current
  and backed by reproducible numbers.

## Limitations / what can go wrong

- **Empty or missing corpus.** If the corpus directory has no `*.md` files (or
  does not exist), `Retriever.build` fails fast with `RuntimeError("empty
  corpus")` rather than building an unusable index. Regenerate it with
  `make corpus`.
- **TF-IDF vocabulary cap.** The default embedder keeps the top 4096 terms by
  frequency (`TFIDF_MAX_FEATURES`). On a larger corpus, rare-but-relevant terms
  can be dropped; the embedder logs a warning when the cap is hit. Raise the cap
  to widen the vocabulary, at the cost of changing the (gated) metrics.

## Capabilities demonstrated

Retrieval-augmented generation over a large corpus (LlamaIndex nodes, embeddings,
a pluggable vector store); a deterministic, gold-citation retrieval-quality eval
with no LLM judge; a CI build gate that fails on a retrieval regression, with
calibration tests proving the metric measures what it claims; a dual vector-store
backend (in-memory and Qdrant) with identical cited results; and a reproducible,
documented synthetic corpus generator that is the single source of truth for both
the documents and the evaluation gold.

## Layout

```
src/groundstation_rag/
  config.py              paths, seeds, and the enforced gate thresholds
  corpus/loader.py       chunk on H2 sections, carry doc#section citations
  corpus/generate.py     synthetic standards corpus + held-out QA (single source of truth)
  rag/embed.py           TF-IDF (default, deterministic) + optional sentence-transformers
  rag/store.py           in-memory + Qdrant vector stores (identical results)
  rag/retriever.py       LlamaIndex nodes -> embed -> store -> cited top-k
  eval/metrics.py        deterministic gold-citation metrics
  eval/report.py         EVAL.md + metric-over-time history (sparklines)
  eval/harness.py        run the eval, write the report, enforce the gate
corpus/                  generated docs + the four seed playbooks (committed)
evalset/qa.jsonl         held-out questions with gold citations (committed)
artifacts/EVAL.md        the committed real-numbers report
```

## License

[MIT](LICENSE). Copyright (c) 2026 Maisy Mylod.
