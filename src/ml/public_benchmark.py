"""
Same scoring method, on a public dataset of car insurance claims.

The figures of the project come from synthetic claims, whose generator writes
the fraud signal. This benchmark trains the same three candidates, with the
same selection rule, on 15,420 car claims (1994-1996, 6% labelled as fraud)
that the author did not generate. It tests the METHOD: the optical model
itself cannot score car claims, and these results say nothing about optics.

Protocol, fixed before looking at any score:
- training on 1994 and 1995, where the model is selected by cross-validation;
- a single test on 1996, the following year;
- baseline: the fraud rate of 1994-1995 per (Fault, BasePolicy) pair, i.e. a
  rule with two fields and no machine learning;
- a random split of the same size, only to show what ignoring time changes.

Left out of the features: PolicyNumber (row identifier), RepNumber (employee
number), Year (defines the split), Sex and MaritalStatus (personal
characteristics that should not drive an investigation).

There is no claim amount in the data, so no cost-based threshold: the report
gives the share of frauds found for a given investigation capacity.

Data: "Vehicle Insurance Claim Fraud Detection", published on Kaggle as CC0.
The file goes to data/public/ (not versioned); its SHA-256 is checked.

    curl -L --create-dirs -o data/public/vehicle.zip         https://www.kaggle.com/api/v1/datasets/download/shivamb/vehicle-claim-fraud-detection
    unzip data/public/vehicle.zip -d data/public
    python -m src.ml.public_benchmark
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.evaluation import evaluate_test_scores
from src.ml.train_model import candidate_models, robust_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "public" / "fraud_oracle.csv"
OUTPUT = PROJECT_ROOT / "reports" / "public_benchmark.json"
DATA_PAGE = "https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection"
DATA_SHA256 = "8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baebb5ccfa9a6"

TARGET = "FraudFound_P"
TEST_YEAR = 1996
EXCLUDED = ["PolicyNumber", "RepNumber", "Year", "Sex", "MaritalStatus"]
NUMERIC = ["Age", "Deductible", "DriverRating", "WeekOfMonth", "WeekOfMonthClaimed"]
BASELINE_FIELDS = ["Fault", "BasePolicy"]
CAPACITIES = [0.05, 0.10, 0.20]


def load_claims(path: Path = DATA_PATH) -> pd.DataFrame:
    """Public claims; a missing file or another content is refused."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: download it from {DATA_PAGE}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != DATA_SHA256:
        raise ValueError(f"{path.name}: unexpected content, the published figures would not apply")
    return pd.read_csv(io.BytesIO(content))


def split_by_year(df: pd.DataFrame, test_year: int = TEST_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every training claim comes from a year before the test year."""
    return df[df["Year"] < test_year], df[df["Year"] == test_year]


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[TARGET, *EXCLUDED])
    # 320 claims have Age = 0, which means "unknown": AgeOfPolicyHolder keeps the age band.
    known = X["Age"] > 0
    return X.assign(Age=X["Age"].where(known, 0), age_unknown=(~known).astype(int))


def build_pipeline(model, X: pd.DataFrame) -> Pipeline:
    numeric = [*NUMERIC, "age_unknown"]
    categorical = [column for column in X.columns if column not in numeric]
    return Pipeline([
        ("preprocessing", ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])),
        ("model", model),
    ])


def baseline_scores(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Training fraud rate of the (Fault, BasePolicy) pair of each test claim."""
    rates = train.groupby(BASELINE_FIELDS)[TARGET].mean()
    pairs = pd.MultiIndex.from_frame(test[BASELINE_FIELDS])
    return rates.reindex(pairs).fillna(train[TARGET].mean()).to_numpy()


def capture_at(y_true, scores, capacity: float) -> dict:
    """Frauds found when only the `capacity` highest-scored share is investigated.

    Claims tied at the cut-off count for their expected value (random choice
    among them): a rule with six distinct scores has no order inside a group.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    n = max(1, int(len(y_true) * capacity))
    cutoff = np.sort(scores)[::-1][n - 1]
    above, tied = scores > cutoff, scores == cutoff
    found = y_true[above].sum() + (n - above.sum()) * y_true[tied].mean()
    return {
        "capacity": capacity,
        "claims_investigated": n,
        "share_of_frauds_found": round(float(found / y_true.sum()), 4),
        "precision": round(float(found / n), 4),
    }


def bootstrap_auc_gain(y_true, scores, reference, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap of the AUC difference, on the same resampled claims."""
    y_true, scores, reference = map(np.asarray, (y_true, scores, reference))
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if 0 < y_true[idx].sum() < len(idx):
            gains.append(roc_auc_score(y_true[idx], scores[idx])
                         - roc_auc_score(y_true[idx], reference[idx]))
    return {
        "value": round(float(roc_auc_score(y_true, scores) - roc_auc_score(y_true, reference)), 4),
        "ci95_low": round(float(np.percentile(gains, 2.5)), 4),
        "ci95_high": round(float(np.percentile(gains, 97.5)), 4),
    }


def compare(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Selection on `train` only, then every candidate and the baseline on `test`."""
    X_train, X_test = features(train), features(test)
    y_train, y_test = train[TARGET], test[TARGET]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    reference = baseline_scores(train, test)
    scores, models = {}, {}
    for name, model in candidate_models().items():
        pipeline = build_pipeline(model, X_train)
        cv = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="roc_auc")
        scores[name] = pipeline.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        models[name] = {"cv_auc_mean": round(float(cv.mean()), 4),
                        "robust_score": round(float(robust_score(list(cv))), 4)}
    selected = max(models, key=lambda name: models[name]["robust_score"])

    for name, values in [*scores.items(), ("baseline", reference)]:
        evaluation = evaluate_test_scores(y_test, values)
        models.setdefault(name, {}).update({
            "test_ci95": {k: v for k, v in evaluation["ci95"].items() if k != "lift_first_decile"},
            "test_ece": evaluation["calibration"]["ece"],
            "test_capture": [capture_at(y_test, values, capacity) for capacity in CAPACITIES],
        })
    return {
        "train": {"claims": len(train), "fraud_rate": round(float(y_train.mean()), 4)},
        "test": {"claims": len(test), "frauds": int(y_test.sum()),
                 "fraud_rate": round(float(y_test.mean()), 4)},
        "selected": selected,
        "selected_minus_baseline_auc": bootstrap_auc_gain(y_test, scores[selected], reference),
        "models": models,
    }


def main() -> None:
    df = load_claims()
    train, test = split_by_year(df)
    random_train, random_test = train_test_split(
        df, test_size=len(test), stratify=df[TARGET], random_state=42
    )
    report = {
        "data": {"page": DATA_PAGE, "licence": "CC0 (as published on Kaggle)", "sha256": DATA_SHA256,
                 "claims": len(df), "excluded_features": EXCLUDED},
        "selection_rule": "highest robust score (5-fold cross-validated AUC, penalised), training set only",
        "temporal_split": compare(train, test),
        "random_split": compare(random_train, random_test),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for split in ("temporal_split", "random_split"):
        result = report[split]
        print(f"\n{split}: {result['train']['claims']} train / {result['test']['claims']} test, "
              f"selected: {result['selected']}, AUC gain over the baseline: "
              f"{result['selected_minus_baseline_auc']}")
        for name, values in result["models"].items():
            auc = values["test_ci95"]["roc_auc"]
            found = " / ".join(f"{c['share_of_frauds_found']:.0%}" for c in values["test_capture"])
            print(f"  {name:20} robust {values.get('robust_score', '-')} | AUC {auc['value']} "
                  f"[{auc['ci95_low']}; {auc['ci95_high']}] | ECE {values['test_ece']} | "
                  f"frauds found at 5/10/20%: {found}")


if __name__ == "__main__":
    main()
