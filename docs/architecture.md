# Architecture

`groundstation-rag` is the retrieval layer of the Heliosnet ground system. It
indexes a large engineering / standards corpus and answers questions with cited
sources, and it gates its own retrieval quality in CI so a regression fails the
build.

## Data flow

```
corpus/*.md  ->  load_chunks()  ->  LlamaIndex TextNodes  ->  embedder  ->  vector store  ->  Retriever.query()
  (synthetic        (split on            (text + doc/section      (TF-IDF,        (in-memory  OR     (top-k cited
   standards +       H2 sections)         metadata)               deterministic)   Qdrant)            chunks)
   seed playbooks)
```

Every chunk keeps its `doc` and `section`, so a result cites `doc#section`. That
is the same citation shape the `groundstation` mission-ops copilot uses over its
ops playbooks, so a citation here means the same thing there.

## Single source of ground truth

The corpus generator (`corpus/generate.py`) is the single source of truth for
both the documents and the evaluation gold. When it writes a section, it records
the question that section answers and the exact answer string. The held-out QA
set (`evalset/qa.jsonl`) is a deterministic sample of those records. This is what
makes the eval honest: the gold citations are emitted by the same code that wrote
the text, not guessed afterwards. Held-out means the questions are never part of
the indexed corpus (a test enforces this).

## Two backends, identical results

```
                  same deterministic embedding
                 /                              \
   InMemoryVectorStore (default, CI)      QdrantVectorStore (docker demo)
        numpy cosine                          cosine collection
                 \                              /
                  rank by cosine similarity -> identical top-k
```

Both stores rank by cosine similarity over identical vectors, so they return the
same cited chunks. The default needs no infrastructure; the Qdrant path exists to
show the same results served from a real vector database. This mirrors the
in-memory / pgvector split in `groundstation`.

## The CI gate

`config.py` holds the enforced thresholds. The harness computes deterministic,
gold-citation metrics (citation accuracy, recall@k, MRR, context relevance) and
`--gate` exits non-zero if any metric is below its floor. The metric calibration
tests (`tests/test_metrics.py`) prove the scorer rewards correct retrieval and
penalises wrong retrieval, so the gate measures what it claims. This is the same
"regression below threshold fails the build" idea the `aegis` sibling uses for
safety.

An optional LLM-judge faithfulness score is available (`--llm-judge`,
`ANTHROPIC_API_KEY`) but is supplementary only and never part of the gate.

## How it fits the rest of Heliosnet

```
constellation        groundstation                 groundstation-rag (this repo)
(telemetry plane) -> (agent graph + RAG)  <------  retrieval over the standards corpus,
   schema, anomalies     ops playbooks                 same doc#section citations,
                                                        CI-gated retrieval quality
```
