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
    assert score["risk_level"] == "high"
    assert any("Sunday" in factor for factor in score["factors"])
    assert any("5 claims" in factor for factor in score["factors"])


def test_offline_report_contains_method_sources_and_cautious_conclusion():
    report = run_offline_investigation(
        "CLAIM-DEMO",
        DEMO_CLAIM,
        "High frame price, claim on a Sunday and a very active provider.",
    )

    assert "Offline demo mode" in report
    assert "deterministic demo heuristic" in report
    assert ".md`" in report
    assert "can never conclude that fraud is proven" in report


def test_offline_search_finds_french_rules_from_an_english_summary():
    # The regulatory corpus is in French: each signal adds French search terms,
    # so an English summary still retrieves the matching rules.
    report = run_offline_investigation("CLAIM-EN", DEMO_CLAIM, "Glasses claim, nothing else to report.")

    assert "03_reclamations_groupees.md" in report
    assert "04_jour_reclamation_coherence.md" in report


def test_auto_mode_uses_offline_without_anthropic_key(monkeypatch):
    monkeypatch.setenv("FRAUDSCOPE_MODE", "auto")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    assert should_use_offline_mode() is True
    assert should_use_offline_mode(offline=False) is False
