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
    def fake_run_investigation(claim_id: str, claim_data: dict, claim_summary: str) -> str:
        assert claim_id == "CLAIM-42"
        assert claim_data["frame_price"] == 450
        assert "monture" in claim_summary
        return "Rapport synthetique pour CLAIM-42"

    monkeypatch.setattr(main, "run_investigation", fake_run_investigation)
    client = TestClient(main.app)

    response = client.post(
        "/investigate",
        json={
            "claim_id": "CLAIM-42",
            "claim_data": {"frame_price": 450, "lens_price": 300},
            "claim_summary": "Dossier avec monture elevee.",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "claim_id": "CLAIM-42",
        "report": "Rapport synthetique pour CLAIM-42",
    }
