# Assumptions: what is real vs simulated

## Real

- **The retrieval pipeline is real.** Chunking, embeddings, the vector stores,
  cosine ranking, and cited results all run as written, offline, in CI, and in
  the container.
- **The embeddings and similarity are real.** The default embedder is a TF-IDF
  vector space fit on the corpus and ranked by real cosine similarity. It is
  deterministic by design so the numbers reproduce; the optional
  sentence-transformers path is a real neural embedding, kept supplementary.
- **The retrieval-quality numbers are real and reproducible.** They are computed
  by the harness over a held-out QA set with known gold citations, by one command
  (`make eval`), with no LLM judge and no network. The numbers in the README come
  from running that harness, not from prose.
- **The gate is real.** CI regenerates the corpus and runs `--gate`; a metric
  below its threshold fails the build. The metric calibration tests prove the
  scorer separates correct from incorrect retrieval.

## Simulated

- **The corpus is synthetic.** There is no real standards library. The corpus is
  deterministically generated (`corpus/generate.py`) so it is genuinely large
  (hundreds of documents, >1k chunks) and so the gold citations are verifiable
  ground truth. The four seed playbooks are copied verbatim from `groundstation`.
- **The domain is fictional.** "Heliosnet" is a fictional satellite-constellation
  mission-operations platform. No real organisations, vehicles, or products are
  referenced.

## What a run produces

`make eval` writes `artifacts/EVAL.md` and `artifacts/metrics.json` and appends a
row to `artifacts/history.jsonl`. The EVAL.md renders the headline metrics, the
gate thresholds, and a metric-over-time sparkline. The committed EVAL.md is the
output of a real run on this corpus; rerunning reproduces the same numbers.
