"""
Can the scoring method rank practitioners by their risk of exclusion for fraud?

Data, label and limits: see src/ml/medicare_data.py.

Protocol, fixed before looking at any score:
- development: activity years 2018, 2019 and 2020 are each scored by a model
  trained on years whose label window was already closed (year - 3 and before).
  The model and the feature set are chosen there, on the mean AUC;
- final test, run once: the choice is trained on 2013-2020 (exclusions known by
  the end of 2023) and scores the 2023 activity (exclusions from 2024 on). The
  LEIE file is from November 2026, so the third year is not quite complete;
- baselines: the amount paid by Medicare, and the past exclusion rate per
  specialty and amount band (no machine learning).

About one practitioner in 10,000 is positive. Training keeps every positive and
a fixed random sample of the others, so the scores rank practitioners but are
not probabilities. Evaluation always uses every practitioner of the year.

Run: python -m src.ml.medicare_benchmark           (development only)
     python -m src.ml.medicare_benchmark --final   (adds the 2023 test)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.ml.medicare_data import DATA_DIR, HORIZON_YEARS, PROJECT_ROOT, RANKED
from src.ml.public_benchmark import capture_at
from src.ml.train_model import candidate_models

OUTPUT = PROJECT_ROOT / "reports" / "medicare_benchmark.json"
DEVELOPMENT_YEARS = [2018, 2019, 2020]
FIRST_YEAR, LAST_TRAINING_YEAR, TEST_YEAR = 2013, 2020, 2023
NEGATIVES_PER_YEAR = 50_000
CAPACITIES = [0.01, 0.05, 0.10]

RANKS = [f"{column}_rank" for column in RANKED]
AMOUNTS = [*RANKED, "charged", "allowed", "drug_share"]
FEATURE_SETS = {"amounts": AMOUNTS, "ranks": [*RANKS, "drug_share"], "both": [*AMOUNTS, *RANKS]}


def load_year(year: int) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / f"practitioners_{year}.parquet")


def training_years(scored_year: int) -> list[int]:
    """Years whose label window is closed when `scored_year` ends."""
    return list(range(FIRST_YEAR, min(scored_year - HORIZON_YEARS, LAST_TRAINING_YEAR) + 1))


def sample_training(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    negatives = df[df["label"] == 0]
    kept = negatives.sample(min(NEGATIVES_PER_YEAR, len(negatives)), random_state=seed)
    return pd.concat([df[df["label"] == 1], kept])


def models() -> dict:
    """The three candidates of the project, and a smaller XGBoost for rare positives."""
    return {
        **candidate_models(),
        "xgboost_small": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, min_child_weight=5, reg_lambda=10, random_state=42, n_jobs=-1,
        ),
    }


def build_pipeline(model, numeric: list[str]):
    return make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("specialty", OneHotEncoder(handle_unknown="ignore", min_frequency=200), ["specialty"]),
        ]),
        model,
    )


def amount_band(df: pd.DataFrame) -> pd.Series:
    return np.ceil(df["paid_rank"].fillna(0.5) * 5).clip(1, 5).astype(int)


def rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Positives and practitioners per specialty and amount band, for the baseline."""
    return df.assign(band=amount_band(df)).groupby(["specialty", "band"])["label"].agg(["sum", "count"])


def baseline_scores(table: pd.DataFrame, df: pd.DataFrame, prior_size: int = 10_000) -> np.ndarray:
    """Past rate of the group, pulled towards the overall rate when the group is small."""
    overall = table["sum"].sum() / table["count"].sum()
    rates = (table["sum"] + prior_size * overall) / (table["count"] + prior_size)
    groups = pd.MultiIndex.from_arrays([df["specialty"], amount_band(df)])
    return rates.reindex(groups).fillna(overall).to_numpy()


def positive_percentiles(y_true, scores) -> np.ndarray:
    """For each positive, share of negatives scored below it (ties count half).

    Their mean is the AUC.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    negatives = np.sort(scores[y_true == 0])
    positives = scores[y_true == 1]
    below = np.searchsorted(negatives, positives, "left")
    up_to = np.searchsorted(negatives, positives, "right")
    return (below + up_to) / (2 * len(negatives))


def mean_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    """Mean and 95% bootstrap CI over the positives.

    With a hundred positives for a million negatives, the positives carry
    almost all the uncertainty: the negatives are not resampled.
    """
    draws = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    means = values[draws].mean(axis=1)
    return {"value": round(float(values.mean()), 4),
            "ci95_low": round(float(np.percentile(means, 2.5)), 4),
            "ci95_high": round(float(np.percentile(means, 97.5)), 4)}


def baselines_for(year: int, scored: pd.DataFrame) -> dict[str, np.ndarray]:
    tables = [rate_table(load_year(past)) for past in training_years(year)]
    table = pd.concat(tables).groupby(level=[0, 1]).sum()
    return {"baseline_amount_paid": scored["paid"].fillna(0).to_numpy(),
            "baseline_specialty_and_amount": baseline_scores(table, scored)}


def training_set(year: int) -> pd.DataFrame:
    return pd.concat([sample_training(load_year(past), seed=past) for past in training_years(year)])


def fit_and_score(train: pd.DataFrame, scored: pd.DataFrame, name: str, feature_set: str) -> np.ndarray:
    numeric = FEATURE_SETS[feature_set]
    pipeline = build_pipeline(models()[name], numeric)
    columns = [*numeric, "specialty"]
    return pipeline.fit(train[columns], train["label"]).predict_proba(scored[columns])[:, 1]


def develop() -> dict:
    results: dict[str, list[float]] = {}
    positives = {}
    for year in DEVELOPMENT_YEARS:
        scored, train = load_year(year), training_set(year)
        positives[year] = int(scored["label"].sum())
        scores = baselines_for(year, scored)
        for name in models():
            for feature_set in FEATURE_SETS:
                scores[f"{name}/{feature_set}"] = fit_and_score(train, scored, name, feature_set)
        for key, values in scores.items():
            results.setdefault(key, []).append(
                round(float(positive_percentiles(scored["label"], values).mean()), 4))
        print(f"{year}: trained on {training_years(year)}, {positives[year]} positives", flush=True)
    table = {key: {"auc_by_year": aucs, "auc_mean": round(float(np.mean(aucs)), 4)}
             for key, aucs in results.items()}
    candidates = [key for key in table if not key.startswith("baseline")]
    references = [key for key in table if key.startswith("baseline")]
    return {
        "years": DEVELOPMENT_YEARS,
        "positives_by_year": positives,
        "results": dict(sorted(table.items(), key=lambda item: -item[1]["auc_mean"])),
        "selected": max(candidates, key=lambda key: table[key]["auc_mean"]),
        "best_baseline": max(references, key=lambda key: table[key]["auc_mean"]),
    }


def final_test(selected: str, best_baseline: str) -> dict:
    scored = load_year(TEST_YEAR)
    scores = baselines_for(TEST_YEAR, scored)
    scores[selected] = fit_and_score(training_set(TEST_YEAR), scored, *selected.split("/"))
    percentiles = {key: positive_percentiles(scored["label"], values) for key, values in scores.items()}
    return {
        "year": TEST_YEAR,
        "trained_on": training_years(TEST_YEAR),
        "practitioners": len(scored),
        "positives": int(scored["label"].sum()),
        "results": {key: {"auc": mean_ci(percentiles[key]),
                          "capture": [capture_at(scored["label"], values, capacity)
                                      for capacity in CAPACITIES]}
                    for key, values in scores.items()},
        "auc_gain_over_best_baseline": mean_ci(percentiles[selected] - percentiles[best_baseline]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="also run the 2023 test")
    args = parser.parse_args()
    report = {"horizon_years": HORIZON_YEARS, "development": develop()}
    if args.final:
        development = report["development"]
        report["final_test"] = final_test(development["selected"], development["best_baseline"])
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
