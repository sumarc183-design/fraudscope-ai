"""
Feature engineering pour le scoring de fraude optique.

Transformers sklearn-compatibles, dans l'esprit du pipeline lunettes/lentilles
(indicateurs de prix, delta DPEC/RC, flags cliniques, classes d'âge).
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PRICE_COLUMNS = ["frame_price", "lens_price"]


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Ajoute les indicateurs dérivés utilisés par le modèle de scoring.

    Les seuils de prix « hors norme » (90e centile) sont appris dans `fit`, sur les
    données d'entraînement. Les recalculer dans `transform` faisait dépendre un
    dossier des autres dossiers du lot : pour un dossier scoré seul (agent, API),
    le 90e centile valait son propre prix et l'indicateur restait toujours à 0.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.price_q90_ = {col: float(X[col].quantile(0.90)) for col in PRICE_COLUMNS}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Delta DPEC/RC (écart entre puissance déclarée et référence)
        X["delta_dpec_rc"] = (X["dpec_declared"] - X["rc_declared"]).abs()

        # Flag dimanche (jour à risque, dans l'esprit de Flag_dimanche)
        X["flag_dimanche"] = (X["claim_day_of_week"] == 6).astype(int)

        # Indicateur de prix hors norme : seuil appris à l'entraînement (fit)
        for col in PRICE_COLUMNS:
            X[f"{col}_above_q90"] = (X[col] > self.price_q90_[col]).astype(int)

        # Classe d'âge
        X["age_class"] = pd.cut(
            X["age"],
            bins=[0, 18, 30, 50, 65, 120],
            labels=["mineur", "jeune_adulte", "adulte", "senior", "grand_senior"],
        )

        # Flag numéro de téléphone suspect
        X["flag_phone_invalid"] = 1 - X["phone_number_valid"]

        # Réclamations répétées chez le même prestataire sur 30j
        X["flag_provider_burst"] = (X["provider_claim_count_30d"] > 5).astype(int)

        return X.drop(columns=["free_text_note", "claim_id"], errors="ignore")


NUMERIC_FEATURES = [
    "age", "frame_price", "lens_price", "dpec_declared", "rc_declared",
    "delta_dpec_rc", "days_since_last_claim", "provider_claim_count_30d",
]

BINARY_FEATURES = [
    "flag_dimanche", "frame_price_above_q90", "lens_price_above_q90",
    "flag_phone_invalid", "flag_provider_burst",
]

CATEGORICAL_FEATURES = ["age_class"]
