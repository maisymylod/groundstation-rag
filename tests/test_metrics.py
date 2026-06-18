"""Metric calibration: the scorer must reward correct retrieval and penalise
wrong retrieval. These are the load-bearing tests behind the CI gate."""
from __future__ import annotations

from dataclasses import dataclass

from groundstation_rag.eval import metrics as M


@dataclass
class _Chunk:
    doc: str
    section: str
    text: str
    score: float = 1.0

    @property
    def citation(self) -> str:
        return f"{self.doc}#{self.section}"


GOLD = {
    "gold_doc": "std-power-0001",
    "gold_section": "Normative limits",
    "gold_citation": "std-power-0001#Normative limits",
    "gold_text": "The primary bus regulator bus voltage shall not exceed 30.0 V.",
    "answer": "30.0 V",
}


def test_perfect_retrieval_scores_one():
    top = [_Chunk("std-power-0001", "Normative limits", GOLD["gold_text"])]
    s = M.score_question(top, GOLD, k=5)
    assert s["citation_accuracy"] == 1.0
    assert s["recall_at_k"] == 1.0
    assert s["mrr"] == 1.0
    assert s["faithfulness"] == 1.0
    assert s["context_relevance"] > 0.5


def test_completely_wrong_retrieval_scores_zero():
    top = [_Chunk("icd-comms-0099", "Timing", "Unrelated downlink timing text.")]
    s = M.score_question(top, GOLD, k=5)
    assert s["citation_accuracy"] == 0.0
    assert s["recall_at_k"] == 0.0
    assert s["mrr"] == 0.0
    assert s["faithfulness"] == 0.0


def test_mrr_rewards_higher_rank():
    # Gold at rank 2 -> citation_accuracy 0 (top-1 wrong) but mrr 0.5, recall 1.
    top = [
        _Chunk("std-power-0002", "Margins", "other"),
        _Chunk("std-power-0001", "Normative limits", GOLD["gold_text"]),
    ]
    s = M.score_question(top, GOLD, k=5)
    assert s["citation_accuracy"] == 0.0
    assert s["recall_at_k"] == 1.0
    assert s["mrr"] == 0.5


def test_aggregate_averages():
    per = [
        {"citation_accuracy": 1.0, "recall_at_k": 1.0, "mrr": 1.0, "context_relevance": 0.6, "faithfulness": 1.0},
        {"citation_accuracy": 0.0, "recall_at_k": 1.0, "mrr": 0.5, "context_relevance": 0.4, "faithfulness": 0.0},
    ]
    agg = M.aggregate(per)
    assert agg["citation_accuracy"] == 0.5
    assert agg["mrr"] == 0.75
    assert M.aggregate([])["citation_accuracy"] == 0.0
