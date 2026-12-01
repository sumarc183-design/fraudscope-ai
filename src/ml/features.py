"""
Feature engineering for optical fraud scoring.

sklearn-compatible transformers, in the spirit of the glasses/lenses pipeline
(price indicators, DPEC/RC delta, clinical flags, age classes).
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PRICE_COLUMNS = ["frame_price", "lens_price"]


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds the derived indicators used by the scoring model.

    The "out of range" price thresholds (90th percentile) are learned in `fit`, on
    the training data. Recomputing them in `transform` made a claim depend on the
    other claims of the batch: for a claim scored on its own (agent, API), the
    90th percentile was its own price and the indicator always stayed at 0.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.price_q90_ = {col: float(X[col].quantile(0.90)) for col in PRICE_COLUMNS}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # DPEC/RC delta (gap between declared and reference correction)
        X["delta_dpec_rc"] = (X["dpec_declared"] - X["rc_declared"]).abs()

        # Sunday flag (risk day, in the spirit of Flag_dimanche)
        X["flag_dimanche"] = (X["claim_day_of_week"] == 6).astype(int)

        # Out-of-range price indicator: threshold learned at training time (fit)
        for col in PRICE_COLUMNS:
            X[f"{col}_above_q90"] = (X[col] > self.price_q90_[col]).astype(int)

        # Age class (category values kept in French: they are model feature names)
        X["age_class"] = pd.cut(
            X["age"],
            bins=[0, 18, 30, 50, 65, 120],
            labels=["mineur", "jeune_adulte", "adulte", "senior", "grand_senior"],
        )

        # Suspicious phone number flag
        X["flag_phone_invalid"] = 1 - X["phone_number_valid"]

        # Repeated claims at the same provider over 30 days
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
