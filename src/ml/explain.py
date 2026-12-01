"""
Scoring explainability and cost-based decision threshold.

- `local_contributions`: why THIS claim gets this score. For XGBoost, exact SHAP
  contributions computed by the booster itself (`pred_contribs=True`, TreeSHAP),
  with no extra dependency; for a linear model, coefficient x value.
  Contributions are in log-odds and grouped by readable variable
  (the one-hot columns of the age class are summed).
- `global_permutation_importance`: which variables matter to the model, measured
  by the AUC loss when each input variable is shuffled.
- `cost_optimal_threshold`: threshold that minimises the expected cost of an
  "investigate if score >= threshold" policy. Costs are demo ASSUMPTIONS
  (synthetic data): an investigation costs `investigation_cost`; an undetected
  fraud costs the claim amount (frame + lenses).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Raw input variables of a claim (before feature engineering)
RAW_FEATURES = [
    "age", "frame_price", "lens_price", "dpec_declared", "rc_declared",
    "claim_day_of_week", "days_since_last_claim", "provider_claim_count_30d",
    "phone_number_valid",
]

FEATURE_LABELS = {
    "age": "policyholder age",
    "frame_price": "frame price",
    "lens_price": "lens price",
    "dpec_declared": "declared DPEC",
    "rc_declared": "declared RC",
    "delta_dpec_rc": "DPEC / RC gap",
    "days_since_last_claim": "days since the last claim",
    "provider_claim_count_30d": "provider claims over 30 days",
    "flag_dimanche": "claim on a Sunday",
    "frame_price_above_q90": "frame above the 90th percentile",
    "lens_price_above_q90": "lenses above the 90th percentile",
    "flag_phone_invalid": "invalid phone number",
    "flag_provider_burst": "provider with more than 5 claims over 30 days",
    "age_class": "age class",
    "claim_day_of_week": "claim day",
    "phone_number_valid": "valid phone number",
}

INVESTIGATION_COST_EUR = 50.0  # assumption: cost of one human investigation


def _readable_group(transformed_name: str) -> str:
    """'num__age' -> 'age'; 'cat__age_class_adulte' -> 'age_class'."""
    name = transformed_name.split("__", 1)[-1]
    return "age_class" if name.startswith("age_class") else name


def local_contributions(pipeline, claim: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """Factors pushing the claim's score, sorted by absolute importance.

    Returns an empty list when the model is neither XGBoost nor linear.
    """
    model = pipeline[-1]
    transformed = pipeline[:-1].transform(claim)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    matrix = np.asarray(transformed, dtype=float)
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()

    if hasattr(model, "get_booster"):
        import xgboost as xgb

        contributions = model.get_booster().predict(xgb.DMatrix(matrix), pred_contribs=True)[0][:-1]
    elif hasattr(model, "coef_"):
        contributions = matrix[0] * np.asarray(model.coef_)[0]
    else:
        return []

    grouped: dict[str, float] = {}
    for name, value in zip(names, contributions, strict=True):
        group = _readable_group(name)
        grouped[group] = grouped.get(group, 0.0) + float(value)

    top = sorted(grouped.items(), key=lambda item: -abs(item[1]))[:top_k]
    return [
        {
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "contribution": round(value, 4),
            "direction": "increases the risk" if value > 0 else "decreases the risk",
        }
        for feature, value in top
        if value != 0
    ]


def global_permutation_importance(pipeline, X: pd.DataFrame, y, n_repeats: int = 5,
                                  random_state: int = 42) -> list[dict]:
    """Mean AUC loss when each input variable is shuffled (higher = more useful)."""
    from sklearn.inspection import permutation_importance

    columns = [c for c in RAW_FEATURES if c in X.columns]
    result = permutation_importance(
        pipeline, X, y, scoring="roc_auc", n_repeats=n_repeats,
        random_state=random_state, n_jobs=1,
    )
    position = {c: i for i, c in enumerate(X.columns)}
    rows = [
        {
            "feature": c,
            "label": FEATURE_LABELS.get(c, c),
            "auc_drop_mean": round(float(result.importances_mean[position[c]]), 4),
            "auc_drop_std": round(float(result.importances_std[position[c]]), 4),
        }
        for c in columns
    ]
    return sorted(rows, key=lambda r: -r["auc_drop_mean"])


def policy_cost(y_true, scores, amounts, threshold: float,
                investigation_cost: float = INVESTIGATION_COST_EUR) -> float:
    """Total cost of a policy: investigations carried out + amounts of undetected frauds."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    missed = (~flagged) & (y_true == 1)
    return float(investigation_cost * flagged.sum() + np.asarray(amounts, dtype=float)[missed].sum())


def cost_optimal_threshold(y_true, scores, amounts,
                           investigation_cost: float = INVESTIGATION_COST_EUR,
                           grid: np.ndarray | None = None) -> dict:
    """Threshold that minimises the mean cost per claim, over a grid of thresholds."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else grid
    n = len(np.asarray(y_true))
    costs = [policy_cost(y_true, scores, amounts, t, investigation_cost) / n for t in grid]
    best = int(np.argmin(costs))
    return {
        "threshold": float(grid[best]),
        "cost_per_claim": round(float(costs[best]), 2),
        "investigation_cost": investigation_cost,
        "curve": [(float(t), round(float(c), 2)) for t, c in zip(grid, costs, strict=True)],
    }


def bootstrap_saving_ci(y_true, scores, amounts, threshold: float,
                        investigation_cost: float = INVESTIGATION_COST_EUR,
                        n_boot: int = 1000, seed: int = 42) -> dict:
    """Saving per claim of the policy, compared with "no investigation", with a 95% CI."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    amounts = np.asarray(amounts, dtype=float)
    n = len(y_true)

    def saving(idx):
        baseline = amounts[idx][y_true[idx] == 1].sum()  # no investigation: every fraud goes through
        return (baseline - policy_cost(y_true[idx], scores[idx], amounts[idx], threshold,
                                       investigation_cost)) / len(idx)

    rng = np.random.default_rng(seed)
    samples = [saving(rng.integers(0, n, n)) for _ in range(n_boot)]
    return {
        "saving_per_claim": round(float(saving(np.arange(n))), 2),
        "ci95_low": round(float(np.percentile(samples, 2.5)), 2),
        "ci95_high": round(float(np.percentile(samples, 97.5)), 2),
        "n_boot": n_boot,
    }
