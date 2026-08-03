from pathlib import Path

from src.ml.train_model import candidate_models, resolve_mlflow_tracking_uri


PROJECT_ROOT = Path("test-project-root")


def test_default_mlflow_backend_uses_sqlite():
    uri = resolve_mlflow_tracking_uri(
        configured_uri="./mlruns",
        project_root=PROJECT_ROOT,
    )

    assert uri.startswith("sqlite:///")
    assert uri.endswith("/mlflow.db")


def test_explicit_mlflow_server_is_preserved():
    uri = resolve_mlflow_tracking_uri(
        configured_uri="http://localhost:5000",
        project_root=PROJECT_ROOT,
    )

    assert uri == "http://localhost:5000"


def test_xgboost_reproducibility_settings_are_explicit():
    params = candidate_models()["xgboost"].get_params()

    assert params["random_state"] == 42
    assert params["n_jobs"] == 1
