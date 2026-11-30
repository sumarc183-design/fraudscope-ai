from src.agent.graph import should_use_offline_mode
from src.agent.offline import run_offline_investigation, score_claim_offline

DEMO_CLAIM = {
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


def test_offline_score_is_deterministic_and_explains_signals():
    score = score_claim_offline(DEMO_CLAIM)

    assert score["fraud_probability"] == 0.7
    assert score["risk_level"] == "élevé"
    assert any("dimanche" in factor for factor in score["factors"])
    assert any("5 réclamations" in factor for factor in score["factors"])


def test_offline_report_contains_method_sources_and_cautious_conclusion():
    report = run_offline_investigation(
        "CLAIM-DEMO",
        DEMO_CLAIM,
        "Monture élevée, réclamation un dimanche et prestataire très actif.",
    )

    assert "Mode démo offline" in report
    assert "heuristique déterministe" in report
    assert ".md`" in report
    assert "ne permet jamais de conclure à une fraude avérée" in report


def test_auto_mode_uses_offline_without_anthropic_key(monkeypatch):
    monkeypatch.setenv("FRAUDSCOPE_MODE", "auto")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    assert should_use_offline_mode() is True
    assert should_use_offline_mode(offline=False) is False
