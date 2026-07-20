"""Tests de base — à étoffer au fil des phases du projet."""

import pandas as pd

from src.ml.features import FraudFeatureEngineer


def test_feature_engineer_adds_expected_columns():
    df = pd.DataFrame({
        "claim_id": ["a"], "age": [40], "frame_price": [300], "lens_price": [250],
        "dpec_declared": [1.5], "rc_declared": [1.2], "claim_day_of_week": [6],
        "days_since_last_claim": [10], "provider_claim_count_30d": [2],
        "phone_number_valid": [1], "free_text_note": ["ras"],
    })
    transformed = FraudFeatureEngineer().fit_transform(df)

    for col in ["delta_dpec_rc", "flag_dimanche", "age_class", "flag_phone_invalid"]:
        assert col in transformed.columns

    assert transformed["flag_dimanche"].iloc[0] == 1
