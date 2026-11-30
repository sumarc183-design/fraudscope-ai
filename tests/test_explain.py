import numpy as np
import pandas as pd
import pytest

from src.ml.explain import (
    bootstrap_saving_ci,
    cost_optimal_threshold,
    local_contributions,
    policy_cost,
)
from src.ml.features import FraudFeatureEngineer


def _claims(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "claim_id": [f"c{i}" for i in range(n)],
        "age": rng.integers(18, 80, n),
        "frame_price": rng.uniform(50, 600, n).round(),
        "lens_price": rng.uniform(50, 500, n).round(),
        "dpec_declared": rng.uniform(0, 3, n).round(1),
        "rc_declared": rng.uniform(0, 3, n).round(1),
        "claim_day_of_week": rng.integers(0, 7, n),
        "days_since_last_claim": rng.integers(0, 400, n),
        "provider_claim_count_30d": rng.integers(0, 10, n),
        "phone_number_valid": rng.integers(0, 2, n),
        "free_text_note": ["ras"] * n,
    })
    logit = -2 + 0.004 * X["frame_price"] + 0.3 * X["provider_claim_count_30d"] - 1.0 * X["phone_number_valid"]
    y = pd.Series((rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


def test_price_quantiles_are_learned_at_fit_not_recomputed_per_batch():
    X, _ = _claims(500)
    engineer = FraudFeatureEngineer().fit(X)
    expensive = X.iloc[[0]].assign(frame_price=10_000)

    # Avant correction, le 90e centile d'un lot d'une ligne valait son propre prix : toujours 0.
    assert engineer.transform(expensive)["frame_price_above_q90"].iloc[0] == 1
    assert engineer.price_q90_["frame_price"] == pytest.approx(X["frame_price"].quantile(0.9))


def test_policy_cost_counts_investigations_and_missed_frauds():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    amounts = np.array([500, 300, 400, 200])

    # seuil 0.5 : 2 enquêtes (2 x 50 €) + 1 fraude ratée (400 €)
    assert policy_cost(y, scores, amounts, 0.5, investigation_cost=50) == 500


def test_cost_optimal_threshold_flags_more_when_missed_fraud_is_expensive():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    scores = np.array([0.30, 0.25, 0.20, 0.10, 0.90, 0.05, 0.02, 0.01])
    amounts = np.full(8, 1_000.0)

    cheap_investigation = cost_optimal_threshold(y, scores, amounts, investigation_cost=10)
    dear_investigation = cost_optimal_threshold(y, scores, amounts, investigation_cost=5_000)

    assert cheap_investigation["threshold"] <= 0.30  # attrape la fraude à 0.30
    assert dear_investigation["threshold"] > 0.90   # n'enquête plus du tout


def test_bootstrap_saving_ci_contains_point_estimate():
    y = np.array([1, 0] * 50)
    scores = np.array([0.9, 0.1] * 50)
    amounts = np.full(100, 300.0)

    result = bootstrap_saving_ci(y, scores, amounts, threshold=0.5, investigation_cost=50, n_boot=200)

    assert result["saving_per_claim"] == pytest.approx(125.0)  # (50 x 300 - 50 x 50) / 100
    assert result["ci95_low"] <= result["saving_per_claim"] <= result["ci95_high"]


def test_xgboost_contributions_are_exact_shap_values():
    from xgboost import XGBClassifier

    from src.ml.train_model import build_pipeline

    X, y = _claims(600)
    model = XGBClassifier(n_estimators=30, max_depth=3, random_state=42, n_jobs=1)
    pipe = build_pipeline(model).fit(X, y)
    claim = X.iloc[[3]]

    factors = local_contributions(pipe, claim, top_k=20)

    # propriété d'additivité de SHAP : somme des contributions + biais = marge du modèle
    import xgboost as xgb

    matrix = np.asarray(pipe[:-1].transform(claim), dtype=float)
    booster = model.get_booster()
    bias = booster.predict(xgb.DMatrix(matrix), pred_contribs=True)[0][-1]
    margin = booster.predict(xgb.DMatrix(matrix), output_margin=True)[0]
    assert sum(f["contribution"] for f in factors) + bias == pytest.approx(margin, abs=1e-3)
    assert all(f["label"] and f["direction"] in {"augmente le risque", "diminue le risque"} for f in factors)
    assert len({f["feature"] for f in factors}) == len(factors)  # classes d'âge regroupées


def test_report_lists_top_factors_and_recommendation():
    pytest.importorskip("langchain_core")
    from src.agent.tools import generate_investigation_report

    score = {
        "fraud_probability": 0.68, "risk_level": "moyen", "decision_threshold": 0.12,
        "investigation_recommended": True,
        "top_factors": [{"label": "réclamation un dimanche", "direction": "augmente le risque",
                         "contribution": 0.81, "feature": "flag_dimanche"}],
    }
    report = generate_investigation_report.invoke({
        "claim_id": "C-1", "score": score, "regulation_context": "[Source: x.md]", "claim_summary": "test",
    })

    assert "Enquête recommandée : oui" in report
    assert "réclamation un dimanche : augmente le risque (+0.81 log-odds)" in report
