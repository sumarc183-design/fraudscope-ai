"""
Entraîne le modèle de scoring de fraude (XGBoost) avec tracking MLflow.

Reprend l'approche du pipeline lunettes/lentilles : split 80/20, métriques
AUC / F1 / recall / lift@10%, sélection par score robuste pénalisé
(AUC CV pénalisé par l'écart train/CV et la variance).
"""

import mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, recall_score
from xgboost import XGBClassifier

from src.ml.features import (
    FraudFeatureEngineer, NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES,
)

DATA_PATH = Path(__file__).parent.parent.parent / "data" / "synthetic_claims.csv"
ALPHA, BETA = 5, 1.5  # pénalités overfitting gap / variance, cf. pipeline réel


def lift_at_k(y_true, y_score, k=0.10):
    n_top = int(len(y_true) * k)
    order = np.argsort(y_score)[::-1][:n_top]
    top_rate = y_true.iloc[order].mean() if hasattr(y_true, "iloc") else y_true[order].mean()
    base_rate = np.mean(y_true)
    return top_rate / base_rate if base_rate > 0 else np.nan


def robust_score(auc_cv_scores):
    mean_auc = np.mean(auc_cv_scores)
    gap = np.max(auc_cv_scores) - np.min(auc_cv_scores)
    var = np.var(auc_cv_scores)
    return mean_auc - ALPHA * gap - BETA * var


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("feature_engineering", FraudFeatureEngineer()),
        ("preprocessing", preprocessor),
        ("model", XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
            random_state=42,
        )),
    ])


def main():
    df = pd.read_csv(DATA_PATH)
    y = df["is_fraud"]
    X = df.drop(columns=["is_fraud"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    mlflow.set_experiment("fraudscope-ai-scoring")
    with mlflow.start_run():
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_aucs = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            pipe = build_pipeline()
            pipe.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            preds = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            cv_aucs.append(roc_auc_score(y_train.iloc[val_idx], preds))

        score = robust_score(cv_aucs)
        mlflow.log_metric("auc_cv_mean", np.mean(cv_aucs))
        mlflow.log_metric("robust_score", score)

        final_pipe = build_pipeline()
        final_pipe.fit(X_train, y_train)
        test_preds = final_pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "auc_test": roc_auc_score(y_test, test_preds),
            "f1_test": f1_score(y_test, (test_preds > 0.5).astype(int)),
            "recall_test": recall_score(y_test, (test_preds > 0.5).astype(int)),
            "lift_at_10": lift_at_k(y_test, test_preds, k=0.10),
        }
        mlflow.log_metrics(metrics)
        # cloudpickle requis : le pipeline contient un transformer custom
        # que le format par défaut MLflow (skops) refuse de charger.
        mlflow.sklearn.log_model(
            final_pipe, "model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        print("Résultats test:", metrics)


if __name__ == "__main__":
    main()
