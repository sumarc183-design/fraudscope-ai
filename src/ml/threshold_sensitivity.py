"""
How the cost-based threshold moves with the cost of an investigation.

The published threshold (13%) assumes that an investigation costs 50 EUR and
that a missed fraud costs the claim amount, on synthetic data. This script
replays the same selection (out-of-fold predictions of a 5-fold
cross-validation on the training set, same split and model as
train_model.py) for several investigation costs, and measures each threshold
on the test set. It does not register a model or change the champion.

Writes reports/threshold_sensitivity.json.
Run: python -m src.ml.threshold_sensitivity
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.ml.explain import cost_optimal_threshold, policy_cost
from src.ml.train_model import (
    DATA_PATH,
    PROJECT_ROOT,
    build_pipeline,
    candidate_models,
    claim_amounts,
)

OUTPUT = PROJECT_ROOT / "reports" / "threshold_sensitivity.json"
INVESTIGATION_COSTS = [20.0, 50.0, 100.0, 200.0]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    y = df["is_fraud"]
    X = df.drop(columns=["is_fraud"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    model = candidate_models()["xgboost"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(build_pipeline(model), X_train, y_train, cv=skf,
                            method="predict_proba")[:, 1]
    pipeline = build_pipeline(model).fit(X_train, y_train)
    test_scores = pipeline.predict_proba(X_test)[:, 1]
    amounts_test = claim_amounts(X_test)
    y_test_arr = np.asarray(y_test)
    n = len(y_test_arr)

    rows = []
    for cost in INVESTIGATION_COSTS:
        threshold = cost_optimal_threshold(y_train, oof, claim_amounts(X_train), cost)["threshold"]
        flagged = test_scores >= threshold
        no_investigation = amounts_test[y_test_arr == 1].sum() / n
        policy = policy_cost(y_test_arr, test_scores, amounts_test, threshold, cost) / n
        rows.append({
            "investigation_cost_eur": cost,
            "threshold": threshold,
            "share_investigated_test": round(float(flagged.mean()), 4),
            "recall_test": round(float(flagged[y_test_arr == 1].mean()), 4),
            "saving_per_claim_vs_no_investigation_eur": round(float(no_investigation - policy), 2),
        })
        print(rows[-1])

    OUTPUT.write_text(json.dumps({
        "data": "synthetic (data/generate_synthetic_data.py, fixed seed)",
        "missed_fraud_cost": "claim amount (frame + lenses)",
        "prevalence_train": round(float(np.mean(y_train)), 4),
        "rows": rows,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
