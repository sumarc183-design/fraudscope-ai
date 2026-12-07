"""Offline tests of the public benchmark: the Kaggle file is not needed."""

import numpy as np
import pandas as pd
import pytest

from src.ml import public_benchmark as benchmark


def _claims() -> pd.DataFrame:
    return pd.DataFrame({
        "Year": [1994, 1995, 1995, 1996, 1996],
        "Fault": ["Policy Holder", "Policy Holder", "Third Party", "Policy Holder", "Third Party"],
        "BasePolicy": ["Collision", "Collision", "Liability", "Collision", "All Perils"],
        "Age": [30, 0, 45, 50, 0],
        "PolicyNumber": range(5), "RepNumber": 1, "Sex": "Male", "MaritalStatus": "Single",
        benchmark.TARGET: [1, 0, 0, 1, 0],
    })


def test_training_claims_come_from_years_before_the_test_year():
    train, test = benchmark.split_by_year(_claims())

    assert train["Year"].max() < test["Year"].min()
    assert len(train) == 3 and len(test) == 2


def test_features_leave_out_the_label_identifiers_and_personal_fields():
    X = benchmark.features(_claims())

    assert not set(X.columns) & {benchmark.TARGET, *benchmark.EXCLUDED}
    assert X["age_unknown"].tolist() == [0, 1, 0, 0, 1]


def test_baseline_uses_training_rates_and_the_mean_for_an_unseen_pair():
    train, test = benchmark.split_by_year(_claims())

    assert benchmark.baseline_scores(train, test) == pytest.approx([0.5, 1 / 3])


def test_capture_counts_tied_claims_for_their_expected_value():
    y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])

    assert benchmark.capture_at(y_true, np.ones(10), 0.20)["share_of_frauds_found"] == 0.2
    assert benchmark.capture_at(y_true, y_true, 0.20)["share_of_frauds_found"] == 1.0


def test_missing_or_altered_file_is_refused(tmp_path):
    path = tmp_path / "fraud_oracle.csv"
    with pytest.raises(FileNotFoundError, match="kaggle"):
        benchmark.load_claims(path)

    path.write_text("Year\n1994\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected content"):
        benchmark.load_claims(path)
