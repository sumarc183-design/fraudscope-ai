import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from src.api import main

VALID_CLAIM = {
    "age": 35,
    "frame_price": 320,
    "lens_price": 280,
    "dpec_declared": 1.8,
    "rc_declared": 1.2,
    "claim_day_of_week": 6,
    "days_since_last_claim": 15,
    "provider_claim_count_30d": 6,
    "phone_number_valid": 1,
}


def _payload(**claim_overrides):
    return {
        "claim_id": "CLAIM-42",
        "claim_data": {**VALID_CLAIM, **claim_overrides},
        "claim_summary": "Claim with a high frame price.",
        "offline": True,
    }


def test_health_endpoint_returns_ok():
    client = TestClient(main.app)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["offline_mode"] is True
    assert body["version"] == main.app.version


def test_investigate_endpoint_returns_agent_report(monkeypatch):
    def fake_run_investigation(claim_id: str, claim_data: dict, claim_summary: str,
                               offline: bool | None = None) -> str:
        assert claim_id == "CLAIM-42"
        assert claim_data == VALID_CLAIM
        assert "frame" in claim_summary
        assert offline is True
        return "Synthetic report for CLAIM-42"

    monkeypatch.setattr(main, "run_investigation", fake_run_investigation)
    client = TestClient(main.app)

    response = client.post("/investigate", json=_payload())

    assert response.status_code == 200
    assert response.json() == {"claim_id": "CLAIM-42", "report": "Synthetic report for CLAIM-42"}


def test_investigate_endpoint_runs_offline_without_external_services():
    client = TestClient(main.app)

    response = client.post("/investigate", json=_payload())

    assert response.status_code == 200
    payload = response.json()
    assert payload["claim_id"] == "CLAIM-42"
    assert "Offline demo mode, synthetic data" in payload["report"]
    assert ".md`" in payload["report"]


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"frame_price": -10}, "frame_price"),            # out of range
        ({"claim_day_of_week": 7}, "claim_day_of_week"),  # 0 to 6 only
        ({"phone_number_valid": 2}, "phone_number_valid"),
        ({"age": "35"}, "age"),                           # no silent conversion
        ({"frame_prise": 320}, "frame_prise"),            # unknown field (typo)
    ],
)
def test_malformed_claim_is_rejected_with_422(overrides, field):
    client = TestClient(main.app)

    response = client.post("/investigate", json=_payload(**overrides))

    assert response.status_code == 422
    assert any(field in error["loc"] for error in response.json()["detail"])


def test_missing_field_is_rejected_with_422():
    client = TestClient(main.app)
    payload = _payload()
    del payload["claim_data"]["lens_price"]

    response = client.post("/investigate", json=payload)

    assert response.status_code == 422
    assert any("lens_price" in error["loc"] for error in response.json()["detail"])


def test_invalid_claim_id_is_rejected_with_422():
    client = TestClient(main.app)

    response = client.post("/investigate", json={**_payload(), "claim_id": "CLAIM 42; DROP"})

    assert response.status_code == 422


def test_backend_failure_returns_explicit_503(monkeypatch):
    def broken(**_kwargs):
        raise ConnectionError("LLM injoignable")

    monkeypatch.setattr(main, "run_investigation", broken)
    client = TestClient(main.app)

    response = client.post("/investigate", json={**_payload(), "offline": False})

    assert response.status_code == 503
    assert "ConnectionError" in response.json()["detail"]
    assert "offline=true" in response.json()["detail"]


def test_dependency_failure_returns_503(monkeypatch):
    from src.agent.errors import ServiceUnavailableError

    def broken(**_kwargs):
        raise ServiceUnavailableError("MLflow champion model unavailable (MlflowException)")

    monkeypatch.setattr(main, "run_investigation", broken)
    response = TestClient(main.app).post("/investigate", json={**_payload(), "offline": False})

    assert response.status_code == 503


def test_programming_error_returns_500_without_details(monkeypatch):
    def buggy(**_kwargs):
        raise KeyError("fraud_probability")

    monkeypatch.setattr(main, "run_investigation", buggy)
    response = TestClient(main.app, raise_server_exceptions=False).post(
        "/investigate", json={**_payload(), "offline": False}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal error."
