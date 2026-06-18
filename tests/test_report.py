"""Report rendering and metric-over-time history."""
from __future__ import annotations

import json

from groundstation_rag import config
from groundstation_rag.eval import report


def test_sparkline_maps_range_to_blocks():
    assert report._sparkline([]) == ""
    assert report._sparkline([1.0, 1.0]) != ""  # flat series renders
    spark = report._sparkline([0.0, 0.5, 1.0])
    assert spark[0] == report._SPARK[0]
    assert spark[-1] == report._SPARK[-1]


def test_history_appends_and_renders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    metrics = {
        "citation_accuracy": 0.9,
        "recall_at_k": 1.0,
        "mrr": 0.95,
        "context_relevance": 0.5,
        "faithfulness": 1.0,
    }
    report.append_history(metrics, tag="run-1")
    report.append_history({**metrics, "citation_accuracy": 0.97}, tag="run-2")
    hist_file = tmp_path / "history.jsonl"
    rows = [json.loads(line) for line in hist_file.read_text().splitlines()]
    assert [r["tag"] for r in rows] == ["run-1", "run-2"]

    corpus = {"docs": 244, "synthetic": 240, "seed": 4, "chunks": 1216, "qa": 60, "k": 5}
    gate = {"citation_accuracy": 0.9, "recall_at_k": 0.95, "mrr": 0.9, "context_relevance": 0.4}
    md = report.render_eval_md(metrics, tag="run-2", corpus=corpus, gate=gate)
    assert "Retrieval-Quality Eval" in md
    assert "## History" in md
    assert "Runs: 2" in md

    report.render_history_chart()
    assert (tmp_path / "history.md").exists()
