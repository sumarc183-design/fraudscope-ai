"""
Trains and compares several fraud scoring models (Logistic Regression,
Random Forest, XGBoost) with MLflow tracking.

Reproduces the methodology of a real health insurance fraud detection project
(internship), applied here to a SYNTHETIC dataset:
- model selection by a penalised robust score (cross-validated AUC penalised
  by the spread between folds and the inter-fold variance — avoids selecting
  a model that is unstable across cross-validation)
- full metrics on train AND test: AUC, F1, precision, recall, accuracy,
  false positive/negative rates, Brier score, log loss
- lift for every decile (1st to 10th), not only lift@10%, to see how well
  claims are ranked over the whole score distribution, not only at the top
- train/test gap on AUC and F1, a direct overfitting indicator

No figure from this script comes from real data — the dataset is generated
by data/generate_synthetic_data.py with a deliberately noisy signal, to stay
within a realistic AUC range (~0.75-0.85).
"""

import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.ml.evaluation import evaluate_test_scores, save_calibration_plot
from src.ml.explain import (
    bootstrap_saving_ci,
    cost_optimal_threshold,
    global_permutation_importance,
    policy_cost,
)
from src.ml.features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FraudFeatureEngineer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_claims.csv"
POLICY_REPORT_PATH = PROJECT_ROOT / "reports" / "decision_policy.json"
CALIBRATION_FIGURE_PATH = PROJECT_ROOT / "reports" / "figures" / "calibration.png"
ALPHA, BETA = 5, 1.5  # robust score penalties: train/CV gap, inter-fold variance
N_DECILES = 10
LEGACY_FILE_TRACKING_URIS = {"mlruns", "./mlruns"}


def resolve_mlflow_tracking_uri(
    configured_uri: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """Returns an MLflow backend compatible with the Model Registry."""
    uri = configured_uri if configured_uri is not None else os.getenv("MLFLOW_TRACKING_URI")
    if uri and uri.strip() not in LEGACY_FILE_TRACKING_URIS:
        return uri.strip()
    database_path = (project_root / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{database_path}"


def configure_mlflow() -> str:
    """Loads .env, then configures tracking before any MLflow operation."""
    load_dotenv(PROJECT_ROOT / ".env")
    tracking_uri = resolve_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def decile_lifts(y_true: np.ndarray, y_score: np.ndarray, n_deciles: int = N_DECILES) -> dict:
    """
    Computes the lift for each score decile (1st decile = the 10% of claims
    with the highest score, ..., 10th decile = the 10% with the lowest score).
    A good model shows a decreasing, monotonic lift.
    """
    base_rate = np.mean(y_true)
    order = np.argsort(y_score)[::-1]  # from the highest to the lowest score
    y_sorted = np.asarray(y_true)[order]

    n = len(y_true)
    lifts = {}
    for d in range(1, n_deciles + 1):
        start = int(n * (d - 1) / n_deciles)
        end = int(n * d / n_deciles)
        decile_rate = y_sorted[start:end].mean() if end > start else np.nan
        lifts[f"lift_at_{d}{_ordinal_suffix(d)}_decile"] = (
            decile_rate / base_rate if base_rate > 0 else np.nan
        )
    return lifts


def _ordinal_suffix(d: int) -> str:
    return {1: "st", 2: "nd", 3: "rd"}.get(d, "th")


def false_positive_rate(y_true, y_pred) -> float:
    fp = np.sum((y_pred == 1) & (y_true == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    return fp / (fp + tn) if (fp + tn) > 0 else np.nan


def false_negative_rate(y_true, y_pred) -> float:
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tp = np.sum((y_pred == 1) & (y_true == 1))
    return fn / (fn + tp) if (fn + tp) > 0 else np.nan


def compute_metrics(y_true, y_score, threshold: float = 0.5, prefix: str = "") -> dict:
    y_pred = (y_score >= threshold).astype(int)
    metrics = {
        "roc_auc_score": roc_auc_score(y_true, y_score),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": false_positive_rate(y_true, y_pred),
        "false_negative_rate": false_negative_rate(y_true, y_pred),
        "brier_score_loss": brier_score_loss(y_true, y_score),
        "log_loss": log_loss(y_true, y_score),
        "nb_rows": len(y_true),
    }
    metrics.update(decile_lifts(np.asarray(y_true), np.asarray(y_score)))
    if prefix:
        metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}
    return metrics


def robust_score(auc_cv_scores: list) -> float:
    """Selection score: mean CV AUC penalised by the spread and the variance."""
    mean_auc = np.mean(auc_cv_scores)
    gap = np.max(auc_cv_scores) - np.min(auc_cv_scores)
    var = np.var(auc_cv_scores)
    return mean_auc - ALPHA * gap - BETA * var


# ---------------------------------------------------------------------------
# Candidate pipelines
# ---------------------------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=20,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
            random_state=42, n_jobs=1,
        ),
    }


def build_pipeline(model) -> Pipeline:
    return Pipeline([
        ("feature_engineering", FraudFeatureEngineer()),
        ("preprocessing", build_preprocessor()),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# Training + selection
# ---------------------------------------------------------------------------

def cross_validate_model(model, X_train, y_train, n_splits: int = 5) -> list:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        pipe = build_pipeline(model)
        pipe.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        preds = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
        aucs.append(roc_auc_score(y_train.iloc[val_idx], preds))
    return aucs


def claim_amounts(X: pd.DataFrame) -> np.ndarray:
    """Claim amount (frame + lenses), lost when a fraud goes undetected."""
    return (X["frame_price"] + X["lens_price"]).to_numpy(dtype=float)


def decision_policy(best_name: str, best_pipeline, X_train, y_train, X_test, y_test) -> dict:
    """Cost-based threshold, selected out of sample on training data, evaluated on the test set.

    The threshold is learned on the out-of-fold predictions of cross-validation (never on
    the test set); the test set only measures the cost and the saving, with a bootstrap CI.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(build_pipeline(candidate_models()[best_name]), X_train, y_train,
                            cv=skf, method="predict_proba")[:, 1]
    policy = cost_optimal_threshold(y_train, oof, claim_amounts(X_train))
    threshold = policy["threshold"]

    test_scores = best_pipeline.predict_proba(X_test)[:, 1]
    amounts = claim_amounts(X_test)
    n_test = len(y_test)
    flagged = test_scores >= threshold

    def per_claim(t):
        return round(policy_cost(y_test, test_scores, amounts, t) / n_test, 2)

    return {
        "model": best_name,
        "hypotheses": {
            "investigation_cost_eur": policy["investigation_cost"],
            "missed_fraud_cost": "claim amount (frame + lenses)",
            "data": "synthetic (data/generate_synthetic_data.py, fixed seed)",
        },
        "threshold": threshold,
        "threshold_selected_on": "out-of-fold predictions, 5-fold cross-validation on the training set",
        "test": {
            "n_claims": n_test,
            "share_investigated": round(float(flagged.mean()), 4),
            "recall": round(float(flagged[np.asarray(y_test) == 1].mean()), 4),
            "precision": round(float(np.asarray(y_test)[flagged].mean()), 4) if flagged.any() else None,
            "cost_per_claim": {
                "policy": per_claim(threshold),
                "threshold_0_5": per_claim(0.5),
                "no_investigation": per_claim(1.01),
                "investigate_all": per_claim(0.0),
            },
            "saving_vs_no_investigation": bootstrap_saving_ci(y_test, test_scores, amounts, threshold),
            **evaluate_test_scores(y_test, test_scores),
        },
        "permutation_importance_test": global_permutation_importance(best_pipeline, X_test, y_test),
    }


def main():
    tracking_uri = configure_mlflow()
    df = pd.read_csv(DATA_PATH)
    y = df["is_fraud"]
    X = df.drop(columns=["is_fraud"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    mlflow.set_experiment("fraudscope-ai-scoring")
    print(f"MLflow backend: {tracking_uri}")

    results = {}
    with mlflow.start_run(run_name="model_comparison"):
        for name, model in candidate_models().items():
            with mlflow.start_run(run_name=name, nested=True):
                cv_aucs = cross_validate_model(model, X_train, y_train)
                score = robust_score(cv_aucs)

                final_pipe = build_pipeline(model)
                final_pipe.fit(X_train, y_train)

                train_score = final_pipe.predict_proba(X_train)[:, 1]
                test_score = final_pipe.predict_proba(X_test)[:, 1]

                train_metrics = compute_metrics(y_train, train_score, prefix="train")
                test_metrics = compute_metrics(y_test, test_score, prefix="test")

                gap_metrics = {
                    "gap_train_test_auc": train_metrics["train_roc_auc_score"] - test_metrics["test_roc_auc_score"],
                    "gap_train_test_f1": train_metrics["train_f1"] - test_metrics["test_f1"],
                    "lift_10_percent": test_metrics["test_lift_at_1st_decile"],
                    "auc_cv_mean": np.mean(cv_aucs),
                    "robust_score": score,
                }

                all_metrics = {**gap_metrics, **train_metrics, **test_metrics}
                mlflow.log_metrics({k: v for k, v in all_metrics.items() if isinstance(v, (int, float))})
                mlflow.log_params({"model_name": name})

                results[name] = {"robust_score": score, "metrics": all_metrics, "pipeline": final_pipe}
                print(f"\n[{name}] robust_score={score:.4f} | "
                      f"test_auc={test_metrics['test_roc_auc_score']:.4f} | "
                      f"gap_auc={gap_metrics['gap_train_test_auc']:.4f} | "
                      f"lift@10%={gap_metrics['lift_10_percent']:.4f}")

        best_name = max(results, key=lambda k: results[k]["robust_score"])
        best = results[best_name]

        mlflow.log_param("best_model_name", best_name)
        mlflow.log_metrics({k: v for k, v in best["metrics"].items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(
            best["pipeline"], name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            registered_model_name="fraudscope-scoring",
        )
        # MLflow "stages" (e.g. /latest) are deprecated since MLflow 2.9+ in
        # favour of aliases. The "champion" alias points to the version just
        # registered, so that the rest of the project (agent, API) can always
        # load "models:/fraudscope-scoring@champion" without knowing the exact
        # version number.
        client = mlflow.MlflowClient()
        versions = client.search_model_versions("name='fraudscope-scoring'")
        registered_version = max(int(v.version) for v in versions)
        client.set_registered_model_alias("fraudscope-scoring", "champion", registered_version)

        print(f"\n=== Selected model: {best_name} (robust_score={best['robust_score']:.4f}) ===")

        # Cost-based decision threshold + variable importance
        report = decision_policy(best_name, best["pipeline"], X_train, y_train, X_test, y_test)
        client.set_model_version_tag("fraudscope-scoring", registered_version,
                                     "decision_threshold", str(report["threshold"]))
        mlflow.log_dict(report, "decision_policy.json")
        mlflow.log_metrics({
            "decision_threshold": report["threshold"],
            "test_cost_per_claim_policy": report["test"]["cost_per_claim"]["policy"],
            "test_saving_per_claim": report["test"]["saving_vs_no_investigation"]["saving_per_claim"],
        })
        POLICY_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
        CALIBRATION_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_calibration_plot(report["test"]["calibration"]["bins"], CALIBRATION_FIGURE_PATH)
        mlflow.log_artifact(str(CALIBRATION_FIGURE_PATH))
        ci = report["test"]["ci95"]
        print(f"Test AUC: {ci['roc_auc']['value']} [95% CI {ci['roc_auc']['ci95_low']}; "
              f"{ci['roc_auc']['ci95_high']}] | ECE: {report['test']['calibration']['ece']}")
        saving = report["test"]["saving_vs_no_investigation"]
        print(f"Cost-optimal threshold: {report['threshold']} | claims to investigate: "
              f"{report['test']['share_investigated']:.1%} | recall: {report['test']['recall']:.1%}")
        print(f"Saving per claim vs no investigation: EUR {saving['saving_per_claim']} "
              f"[95% CI {saving['ci95_low']}; {saving['ci95_high']}]")

    return results


if __name__ == "__main__":
    main()
