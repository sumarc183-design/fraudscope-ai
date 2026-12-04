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

    assert score["heuristic_indicator"] == 0.7
    assert "fraud_probability" not in score  # a heuristic, never presented as a probability
    assert score["risk_level"] == "high"
    assert any("Sunday" in factor for factor in score["factors"])
    assert any("5 claims" in factor for factor in score["factors"])


def test_offline_report_contains_method_sources_and_cautious_conclusion():
    report = run_offline_investigation(
        "CLAIM-DEMO",
        DEMO_CLAIM,
        "High frame price, claim on a Sunday and a very active provider.",
    )

    assert "Offline demo mode, synthetic data" in report
    assert "Heuristic demo indicator" in report and "not a probability" in report
    assert "demonstration documents written for this project" in report
    assert "deterministic demo heuristic" in report
    assert ".md`" in report
    assert "can never conclude that fraud is proven" in report


def test_offline_search_finds_french_rules_from_an_english_summary():
    # The regulatory corpus is in French: each signal has its own French
    # question, so an English summary still retrieves the matching rules.
    report = run_offline_investigation("CLAIM-EN", DEMO_CLAIM, "Glasses claim, nothing else to report.")

    assert "03_reclamations_groupees.md" in report
    assert "04_jour_reclamation_coherence.md" in report


def test_auto_mode_uses_offline_without_anthropic_key(monkeypatch):
    monkeypatch.setenv("FRAUDSCOPE_MODE", "auto")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    assert should_use_offline_mode() is True
    assert should_use_offline_mode(offline=False) is False


def test_each_signal_cites_an_optical_rule_or_reports_an_insufficient_source():
    report = run_offline_investigation("CLAIM-SRC", DEMO_CLAIM, "")

    # No dental or hospital guide in an optical investigation
    assert "05_seuils_prix_dentaire.md" not in report
    assert "06_hospitalisation_duree_sejour.md" not in report
    # The corpus has no rule on recent claims: reported, not filled with the least bad passage
    assert "Insufficient source" in report
    assert "01_seuils_prix.md" in report


def test_invalid_phone_is_a_signal():
    score = score_claim_offline({**DEMO_CLAIM, "phone_number_valid": 0})
    assert "Declared phone number is invalid" in score["factors"]
