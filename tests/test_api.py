import pytest

pytest.importorskip("langchain_anthropic")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from src.api import main


def test_health_endpoint_returns_ok():
    client = TestClient(main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_investigate_endpoint_returns_agent_report(monkeypatch):
    def fake_run_investigation(
        claim_id: str,
        claim_data: dict,
        claim_summary: str,
        offline: bool | None = None,
    ) -> str:
        assert claim_id == "CLAIM-42"
        assert claim_data["frame_price"] == 450
        assert "monture" in claim_summary
        assert offline is True
        return "Rapport synthetique pour CLAIM-42"

    monkeypatch.setattr(main, "run_investigation", fake_run_investigation)
    client = TestClient(main.app)

    response = client.post(
        "/investigate",
        json={
            "claim_id": "CLAIM-42",
            "claim_data": {"frame_price": 450, "lens_price": 300},
            "claim_summary": "Dossier avec monture elevee.",
            "offline": True,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "claim_id": "CLAIM-42",
        "report": "Rapport synthetique pour CLAIM-42",
    }


def test_investigate_endpoint_runs_offline_without_external_services():
    client = TestClient(main.app)

    response = client.post(
        "/investigate",
        json={
            "claim_id": "CLAIM-OFFLINE",
            "claim_summary": "Monture élevée et réclamation un dimanche.",
            "offline": True,
            "claim_data": {
                "frame_price": 320,
                "lens_price": 280,
                "dpec_declared": 1.8,
                "rc_declared": 1.2,
                "claim_day_of_week": 6,
                "days_since_last_claim": 15,
                "provider_claim_count_30d": 6,
                "phone_number_valid": 1,
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["claim_id"] == "CLAIM-OFFLINE"
    assert "Mode démo offline" in payload["report"]
    assert ".md`" in payload["report"]
