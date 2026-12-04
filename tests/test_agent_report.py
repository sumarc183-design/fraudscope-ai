"""The agent report: facts computed by code, LLM summary checked against them."""

import pytest

from src.agent.report import (
    InvestigationFacts,
    RuleLookup,
    assemble_report,
    validate_summary,
)

SCORE = {
    "fraud_probability": 0.933, "risk_level": "high", "decision_threshold": 0.13,
    "threshold_source": "cost-calibrated threshold stored with this model version",
    "model_version": "7", "investigation_recommended": True,
    "top_factors": [
        {"feature": "frame_price", "label": "frame price", "direction": "increases the risk", "contribution": 1.2},
        {"feature": "flag_dimanche", "label": "claim on a Sunday", "direction": "increases the risk",
         "contribution": 0.8},
        {"feature": "provider_claim_count_30d", "label": "provider claims over 30 days",
         "direction": "increases the risk", "contribution": 0.6},
    ],
}


def _facts():
    rule = RuleLookup(signal="frame price", question="q", status="sources_found",
                      source="01_seuils_prix.md", excerpt="Règle 1", best_score=0.7, threshold=0.52)
    return InvestigationFacts(score=SCORE, rules=[rule], tools_called=["score_claim"])


def test_faithful_summary_passes():
    summary = ("The claim scores 93.3%, above the 13% threshold, driven by the frame price, "
               "a Sunday claim and a very active provider (01_seuils_prix.md). "
               "Fraud is not proven: a human review is recommended.")
    assert validate_summary(summary, _facts()) == []


def test_unsupported_signal_is_caught():
    # The case found by the audit: the LLM called a 0.6 dioptre DPEC/RC gap "unusual"
    # although the gap was not among the score drivers.
    summary = "Score 93.3%. The DPEC/RC gap is unusual and adds to the risk."
    problems = validate_summary(summary, _facts())
    assert any("'dpec'" in p for p in problems)


def test_wrong_percentage_unretrieved_source_and_proven_fraud_are_caught():
    summary = ("The claim scores 88%. According to 02_coherence_dpec_rc.md the rules apply. "
               "Fraud is confirmed.")
    problems = " | ".join(validate_summary(summary, _facts()))
    assert "88%" in problems
    assert "02_coherence_dpec_rc.md" in problems
    assert "fraud is proven" in problems


def test_withheld_summary_keeps_the_computed_facts():
    report = assemble_report("C-1", "summary", _facts(), "Score 88%.", ["the percentage 88% ..."])
    assert "93.3%" in report and "01_seuils_prix.md" in report
    assert "withheld" in report and "Score 88%." not in report
    assert "model version 7" in report


def _fake_agent(monkeypatch, messages=None, error=None):
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage, ToolMessage

    from src.agent import graph

    class FakeApp:
        def invoke(self, *_args, **_kwargs):
            if error:
                raise error
            built = []
            for kind, text in messages:
                if kind == "tool":
                    built.append(ToolMessage(content="{}", name=text, tool_call_id="1"))
                else:
                    built.append(AIMessage(content=text))
            return {"messages": built}

    monkeypatch.setattr(graph, "compute_facts", lambda _claim: _facts())
    monkeypatch.setattr(graph, "build_graph", lambda: FakeApp())
    monkeypatch.setattr(graph, "is_langfuse_configured", lambda: False)
    return graph


def test_agent_that_skips_score_claim_has_its_summary_withheld(monkeypatch):
    graph = _fake_agent(monkeypatch, messages=[("ai", "Score 93.3%, human review advised.")])
    report = graph.run_investigation("C-1", {}, "summary", offline=False)
    assert "never called score_claim" in report and "93.3%" in report


def test_llm_failure_still_returns_the_computed_facts(monkeypatch):
    graph = _fake_agent(monkeypatch, error=ConnectionError("LLM down"))
    report = graph.run_investigation("C-1", {}, "summary", offline=False)
    assert "LLM agent failed (ConnectionError)" in report and "01_seuils_prix.md" in report


def test_complete_agent_run_shows_the_checked_summary(monkeypatch):
    graph = _fake_agent(monkeypatch, messages=[
        ("tool", "score_claim"), ("tool", "search_regulation"),
        ("ai", "The claim scores 93.3%, above the 13% threshold, mainly because of the frame price."),
    ])
    report = graph.run_investigation("C-1", {}, "summary", offline=False)
    assert "mainly because of the frame price" in report
    assert "Tools called by the agent: score_claim, search_regulation." in report


def test_unavailable_model_is_a_service_error(monkeypatch):
    pytest.importorskip("mlflow")
    from src.agent import tools
    from src.agent.errors import ServiceUnavailableError

    class Broken:
        def get_model_version_by_alias(self, *_args):
            raise OSError("registry unreachable")

    monkeypatch.setattr(tools, "_champion", None)
    monkeypatch.setattr(tools.mlflow, "MlflowClient", lambda: Broken())
    with pytest.raises(ServiceUnavailableError):
        tools.compute_score({
            "age": 35, "frame_price": 320.0, "lens_price": 280.0, "dpec_declared": 1.8,
            "rc_declared": 1.2, "claim_day_of_week": 6, "days_since_last_claim": 15,
            "provider_claim_count_30d": 6, "phone_number_valid": 1,
        })


def test_tool_rejects_unknown_fields():
    pytest.importorskip("mlflow")
    from pydantic import ValidationError

    from src.agent.tools import validate_claim

    with pytest.raises(ValidationError):
        validate_claim({"frame_prise": 320})
