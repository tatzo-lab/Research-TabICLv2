from __future__ import annotations

import numpy as np

from ..evaluation import binary_scores, measure
from ..reporting import markdown_table


def test_binary_scores_on_a_perfect_split() -> None:
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    scores = binary_scores(y_true, proba)
    assert scores["roc_auc"] == 1.0
    assert scores["accuracy"] == 1.0
    assert scores["log_loss"] < 0.3


def test_measure_discards_warmup_and_reports_peak() -> None:
    calls = []

    def call():
        calls.append(len(calls))
        return "value"

    stats = measure(call, repeats=3, warmup=1)
    assert len(calls) == 4
    assert len(stats["seconds_all"]) == 3
    assert stats["peak_rss_mb"] >= stats["rss_baseline_mb"] * 0.5
    assert stats["result"] == "value"


def test_markdown_table_keeps_column_count() -> None:
    table = markdown_table(["a", "b"], [[1, 2], [3, 4]])
    rows = table.splitlines()
    assert all(row.count("|") == 3 for row in rows)
