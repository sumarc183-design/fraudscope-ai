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
        "claim_summary": "Dossier avec monture élevée.",
        "offline": True,
    }


def test_health_endpoint_returns_ok():
    client = TestClient(main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_investigate_endpoint_returns_agent_report(monkeypatch):
    def fake_run_investigation(claim_id: str, claim_data: dict, claim_summary: str,
                               offline: bool | None = None) -> str:
        assert claim_id == "CLAIM-42"
        assert claim_data == VALID_CLAIM
        assert "monture" in claim_summary
        assert offline is True
        return "Rapport synthetique pour CLAIM-42"

    monkeypatch.setattr(main, "run_investigation", fake_run_investigation)
    client = TestClient(main.app)

    response = client.post("/investigate", json=_payload())

    assert response.status_code == 200
    assert response.json() == {"claim_id": "CLAIM-42", "report": "Rapport synthetique pour CLAIM-42"}


def test_investigate_endpoint_runs_offline_without_external_services():
    client = TestClient(main.app)

    response = client.post("/investigate", json=_payload())

    assert response.status_code == 200
    payload = response.json()
    assert payload["claim_id"] == "CLAIM-42"
    assert "Mode démo offline" in payload["report"]
    assert ".md`" in payload["report"]


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"frame_price": -10}, "frame_price"),            # hors bornes
        ({"claim_day_of_week": 7}, "claim_day_of_week"),  # 0 à 6 seulement
        ({"phone_number_valid": 2}, "phone_number_valid"),
        ({"age": "35"}, "age"),                           # pas de conversion silencieuse
        ({"frame_prise": 320}, "frame_prise"),            # champ inconnu (faute de frappe)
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
