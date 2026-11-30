import json

import pytest

from src.eval.rag_eval import EVAL_DATASET_PATH, mean_with_ci, out_of_scope_diagnostics


def test_mean_with_ci_brackets_the_mean():
    stats = mean_with_ci([1, 0, 1, 1, 0, 1, 1, 1], n_boot=200)

    assert stats["mean"] == pytest.approx(0.75)
    assert stats["ci95_low"] <= 0.75 <= stats["ci95_high"]
    assert stats["n"] == 8


def test_out_of_scope_diagnostics_measures_refusals_and_separation():
    results = [
        {"out_of_scope": False, "retrieved_sources": ["a.md"], "top_lexical_score": 9.0},
        {"out_of_scope": False, "retrieved_sources": ["b.md"], "top_lexical_score": 7.0},
        {"out_of_scope": True, "retrieved_sources": [], "top_lexical_score": 0.0},
        {"out_of_scope": True, "retrieved_sources": ["a.md"], "top_lexical_score": 8.0},
    ]

    diagnostics = out_of_scope_diagnostics(results)

    assert diagnostics["refusal_rate"] == 0.5
    assert diagnostics["separation_auc_top_lexical_score"] == pytest.approx(0.75)
    assert diagnostics["max_top_lexical_score_out_of_scope"] == 8.0


def test_eval_dataset_is_well_formed():
    rows = [json.loads(line) for line in EVAL_DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = {p.name for p in (EVAL_DATASET_PATH.parent / "reglementation").glob("*.md")}

    assert len(rows) >= 40
    assert len({r["question"] for r in rows}) == len(rows)  # pas de doublon
    for row in rows:
        if row.get("out_of_scope"):
            assert row["expected_sources"] == []
        else:
            assert row["expected_sources"] and set(row["expected_sources"]) <= corpus
