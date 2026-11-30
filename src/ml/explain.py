"""
Explicabilité du scoring et seuil de décision fondé sur les coûts.

- `local_contributions` : pourquoi CE dossier a ce score. Pour XGBoost, contributions
  SHAP exactes calculées par le booster lui-même (`pred_contribs=True`, TreeSHAP),
  sans dépendance supplémentaire ; pour un modèle linéaire, coefficient x valeur.
  Les contributions sont en log-odds et regroupées par variable lisible
  (les colonnes one-hot de la classe d'âge sont additionnées).
- `global_permutation_importance` : quelles variables comptent pour le modèle,
  mesurées par la perte d'AUC quand on mélange chaque variable d'entrée.
- `cost_optimal_threshold` : seuil qui minimise le coût attendu d'une politique
  « on enquête si score >= seuil ». Les coûts sont des HYPOTHÈSES de démonstration
  (données synthétiques) : une enquête coûte `investigation_cost` ; une fraude non
  détectée coûte le montant du dossier (monture + verres).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Variables d'entrée brutes du dossier (avant feature engineering)
RAW_FEATURES = [
    "age", "frame_price", "lens_price", "dpec_declared", "rc_declared",
    "claim_day_of_week", "days_since_last_claim", "provider_claim_count_30d",
    "phone_number_valid",
]

FEATURE_LABELS = {
    "age": "âge de l'assuré",
    "frame_price": "prix de la monture",
    "lens_price": "prix des verres",
    "dpec_declared": "DPEC déclaré",
    "rc_declared": "RC déclaré",
    "delta_dpec_rc": "écart DPEC / RC",
    "days_since_last_claim": "jours depuis la dernière réclamation",
    "provider_claim_count_30d": "réclamations du prestataire sur 30 jours",
    "flag_dimanche": "réclamation un dimanche",
    "frame_price_above_q90": "monture au-dessus du 90e centile",
    "lens_price_above_q90": "verres au-dessus du 90e centile",
    "flag_phone_invalid": "numéro de téléphone invalide",
    "flag_provider_burst": "prestataire à plus de 5 réclamations sur 30 jours",
    "age_class": "classe d'âge",
    "claim_day_of_week": "jour de la réclamation",
    "phone_number_valid": "numéro de téléphone valide",
}

INVESTIGATION_COST_EUR = 50.0  # hypothèse : coût d'une enquête humaine


def _readable_group(transformed_name: str) -> str:
    """'num__age' -> 'age' ; 'cat__age_class_adulte' -> 'age_class'."""
    name = transformed_name.split("__", 1)[-1]
    return "age_class" if name.startswith("age_class") else name


def local_contributions(pipeline, claim: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """Facteurs qui poussent le score du dossier, triés par importance absolue.

    Retourne une liste vide si le modèle n'est ni XGBoost ni linéaire.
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
            "direction": "augmente le risque" if value > 0 else "diminue le risque",
        }
        for feature, value in top
        if value != 0
    ]


def global_permutation_importance(pipeline, X: pd.DataFrame, y, n_repeats: int = 5,
                                  random_state: int = 42) -> list[dict]:
    """Perte moyenne d'AUC quand chaque variable d'entrée est mélangée (plus = plus utile)."""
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
    """Coût total d'une politique : enquêtes menées + montants des fraudes non détectées."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    missed = (~flagged) & (y_true == 1)
    return float(investigation_cost * flagged.sum() + np.asarray(amounts, dtype=float)[missed].sum())


def cost_optimal_threshold(y_true, scores, amounts,
                           investigation_cost: float = INVESTIGATION_COST_EUR,
                           grid: np.ndarray | None = None) -> dict:
    """Seuil qui minimise le coût moyen par dossier, sur une grille de seuils."""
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
    """Économie par dossier de la politique, comparée à « aucune enquête », avec IC 95 %."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    amounts = np.asarray(amounts, dtype=float)
    n = len(y_true)

    def saving(idx):
        baseline = amounts[idx][y_true[idx] == 1].sum()  # aucune enquête : toutes les fraudes passent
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
