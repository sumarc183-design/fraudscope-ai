"""
Uncertainty and calibration of the scores on the test set.

- `bootstrap_ci`: 95% confidence interval of a metric (AUC, first-decile lift,
  Brier), by resampling the test claims.
- `calibration_table`: are the scores reliable probabilities? For each score
  bin, actual fraud rate against mean score.
- `expected_calibration_error`: mean gap between score and observed frequency,
  weighted by bin size (0 = perfectly calibrated).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def lift_first_decile(y_true, scores) -> float:
    y_true = np.asarray(y_true)
    order = np.argsort(np.asarray(scores))[::-1]
    top = y_true[order][: max(1, len(y_true) // 10)]
    return float(top.mean() / y_true.mean())


METRICS = {
    "roc_auc": roc_auc_score,
    "lift_first_decile": lift_first_decile,
    "brier": brier_score_loss,
}


def bootstrap_ci(y_true, scores, metric, n_boot: int = 1000, seed: int = 42) -> dict:
    """Point estimate and 95% percentile CI; draws without any fraud are skipped."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if 0 < y_true[idx].sum() < n:
            samples.append(metric(y_true[idx], scores[idx]))
    return {
        "value": round(float(metric(y_true, scores)), 4),
        "ci95_low": round(float(np.percentile(samples, 2.5)), 4),
        "ci95_high": round(float(np.percentile(samples, 97.5)), 4),
        "n_boot": len(samples),
    }


def calibration_table(y_true, scores, n_bins: int = 10) -> list[dict]:
    """Equal-size score bins (quantiles): mean score against fraud rate."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    order = np.argsort(scores)
    rows = []
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        rows.append({
            "n": len(chunk),
            "score_min": round(float(scores[chunk].min()), 4),
            "score_max": round(float(scores[chunk].max()), 4),
            "mean_score": round(float(scores[chunk].mean()), 4),
            "fraud_rate": round(float(y_true[chunk].mean()), 4),
        })
    return rows


def expected_calibration_error(table: list[dict]) -> float:
    total = sum(row["n"] for row in table)
    return round(sum(row["n"] * abs(row["mean_score"] - row["fraud_rate"]) for row in table) / total, 4)


def evaluate_test_scores(y_true, scores, n_boot: int = 1000) -> dict:
    table = calibration_table(y_true, scores)
    return {
        "ci95": {name: bootstrap_ci(y_true, scores, fn, n_boot=n_boot) for name, fn in METRICS.items()},
        "calibration": {"bins": table, "ece": expected_calibration_error(table)},
    }


def save_calibration_plot(table: list[dict], path) -> None:
    """Reliability diagram: the diagonal stands for perfectly calibrated scores."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean_score = [row["mean_score"] for row in table]
    fraud_rate = [row["fraud_rate"] for row in table]
    upper = max(max(mean_score), max(fraud_rate)) * 1.05
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, upper], [0, upper], linestyle="--", color="grey", label="perfect calibration")
    ax.plot(mean_score, fraud_rate, marker="o", label="selected model (score deciles)")
    ax.set_xlabel("mean score of the bin")
    ax.set_ylabel("actual fraud rate")
    ax.set_title("Calibration on the test set (synthetic data)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
