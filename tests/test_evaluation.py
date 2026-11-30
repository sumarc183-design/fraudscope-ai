import numpy as np
import pytest

from src.ml.evaluation import (
    bootstrap_ci,
    calibration_table,
    evaluate_test_scores,
    expected_calibration_error,
    lift_first_decile,
)


def _calibrated(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < scores).astype(int)  # P(fraude | score) = score
    return y, scores


def test_bootstrap_ci_brackets_the_point_estimate():
    from sklearn.metrics import roc_auc_score

    y, scores = _calibrated()
    result = bootstrap_ci(y, scores, roc_auc_score, n_boot=200)

    assert result["ci95_low"] < result["value"] < result["ci95_high"]
    assert result["ci95_high"] - result["ci95_low"] < 0.05


def test_calibrated_scores_have_small_ece_and_shifted_scores_do_not():
    y, scores = _calibrated()

    good = expected_calibration_error(calibration_table(y, scores))
    shifted = expected_calibration_error(calibration_table(y, np.clip(scores + 0.3, 0, 1)))

    assert good < 0.03
    assert shifted > 0.2


def test_calibration_table_uses_equal_size_bins():
    y, scores = _calibrated(1000)
    table = calibration_table(y, scores, n_bins=10)

    assert [row["n"] for row in table] == [100] * 10
    assert table[0]["mean_score"] < table[-1]["mean_score"]


def test_lift_first_decile_of_a_perfect_ranking():
    y = np.array([1] * 10 + [0] * 90)
    scores = np.linspace(1, 0, 100)

    assert lift_first_decile(y, scores) == pytest.approx(10.0)


def test_evaluate_test_scores_reports_all_metrics():
    y, scores = _calibrated(500)
    report = evaluate_test_scores(y, scores, n_boot=50)

    assert set(report["ci95"]) == {"roc_auc", "lift_first_decile", "brier"}
    assert len(report["calibration"]["bins"]) == 10
