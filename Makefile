.PHONY: help install corpus index eval eval-gate test demo-up demo-down clean

PY ?= python
COMPOSE ?= docker compose

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install core + dev (CPU; covers corpus synthesis, indexing, eval, tests)
	$(PY) -m pip install -e ".[dev]"

corpus: ## Regenerate the synthetic Heliosnet standards corpus + held-out QA set
	$(PY) -m groundstation_rag.corpus.generate

index: ## Build the retriever over the corpus (smoke check, in-memory backend)
	$(PY) -c "from groundstation_rag.rag import Retriever; r=Retriever.build(); print(len(r.query('reaction wheel limit', k=5)), 'hits')"

eval: corpus ## Run the retrieval-quality eval -> artifacts/EVAL.md (+ history row)
	$(PY) -m groundstation_rag.eval.harness

eval-gate: corpus ## Run the eval and FAIL if any metric is below its CI threshold
	$(PY) -m groundstation_rag.eval.harness --gate --no-history

test: ## Tests + quality gate (metric calibration + coverage floor)
	$(PY) -m pytest --cov=groundstation_rag --cov-report=term-missing --cov-fail-under=90

demo-up: ## Start Qdrant and index the corpus into it (docker)
	$(COMPOSE) up -d qdrant
	RAG_BACKEND=qdrant $(PY) -m groundstation_rag.eval.harness --backend qdrant --tag tfidf-qdrant --no-history

demo-down: ## Stop the Qdrant demo stack and remove volumes
	$(COMPOSE) down -v

clean: ## Remove build / test artifacts and the regenerated metrics file
	rm -rf .pytest_cache .coverage src/*.egg-info artifacts/metrics.json
