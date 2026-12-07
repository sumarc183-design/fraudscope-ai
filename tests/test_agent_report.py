"""The agent report: facts computed by code, LLM summary checked against them."""

import pytest

from src.agent.report import (
    InvestigationFacts,
    RuleLookup,
    SummaryReview,
    assemble_report,
    review_summary,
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


COMMENT = "The frame price and a claim dated on a Sunday are the main drivers."


def test_commentary_on_drivers_and_cited_rules_passes():
    summary = f"{COMMENT} The rule on frame prices comes from 01_seuils_prix.md."
    review = review_summary(summary, _facts())
    assert review.problems == [] and review.left_out == 0
    assert review.text == summary


@pytest.mark.parametrize("sentence", [
    "The claim scores 13%, above the 93.3% threshold.",  # the two figures swapped
    "The claim scores 93.3%, above the 13% threshold.",  # right, but written by the pipeline
    "The probability is thirteen percent.",
    "No investigation is recommended.",
    "No further review is needed.",
    "The claim can be paid.",
    "This looks like a legitimate claim.",
    "The overall risk is low.",
    "This is a low-risk claim.",
    "There is little risk here.",
    "The regulatory rule on frame prices applies.",  # a rule without its source
])
def test_figures_decisions_and_uncited_rules_are_left_out(sentence):
    review = review_summary(f"{COMMENT} {sentence}", _facts())
    assert review.problems == [] and review.left_out == 1
    assert review.text == COMMENT


def test_summary_with_nothing_left_is_withheld():
    review = review_summary("The claim scores 13%. No investigation is recommended.", _facts())
    assert review.text == "" and review.problems


def test_unsupported_signal_is_caught():
    # The LLM called a 0.6 dioptre DPEC/RC gap "unusual" although the gap was
    # not among the score drivers.
    review = review_summary("The DPEC/RC gap is unusual and adds to the risk.", _facts())
    assert any("'dpec'" in p for p in review.problems)


def test_unretrieved_source_and_proven_fraud_are_caught():
    summary = "According to 02_coherence_dpec_rc.md the rules apply. Fraud is confirmed."
    problems = " | ".join(review_summary(summary, _facts()).problems)
    assert "02_coherence_dpec_rc.md" in problems
    assert "fraud is proven" in problems


def test_withheld_summary_keeps_the_computed_facts():
    report = assemble_report("C-1", "summary", _facts(), SummaryReview("Bad text.", 0, ["a reason"]))
    assert "93.3%" in report and "01_seuils_prix.md" in report
    assert "withheld" in report and "a reason" in report and "Bad text." not in report
    assert "model version 7" in report


@pytest.mark.parametrize(("recommended", "expected"), [
    (True, "(93.3%) is at or above the decision threshold (13%): an investigation is **recommended**"),
    (False, "(93.3%) is below the decision threshold (13%): an investigation is **not recommended**"),
])
def test_decision_is_written_from_the_computed_field(recommended, expected):
    facts = InvestigationFacts(score={**SCORE, "investigation_recommended": recommended})
    assert expected in assemble_report("C-1", "summary", facts, SummaryReview(COMMENT, 0, []))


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
        ("ai", f"{COMMENT} The claim scores 13%. No investigation is recommended."),
    ])
    report = graph.run_investigation("C-1", {}, "summary", offline=False)
    assert COMMENT in report and "2 sentence(s) left out" in report
    assert "scores 13%" not in report and "No investigation is recommended" not in report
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


def test_running_server_follows_a_champion_change(monkeypatch):
    pytest.importorskip("mlflow")
    from types import SimpleNamespace

    from src.agent import tools

    registry = {"version": "1", "threshold": "0.13", "down": False}
    loaded = []

    class Client:
        def get_model_version_by_alias(self, *_args):
            if registry["down"]:
                raise OSError("registry unreachable")
            return SimpleNamespace(version=registry["version"],
                                   tags={"decision_threshold": registry["threshold"]})

    def load_model(uri):
        loaded.append(uri)
        return uri

    monkeypatch.setattr(tools, "_champion", None)
    monkeypatch.setattr(tools.mlflow, "MlflowClient", Client)
    monkeypatch.setattr(tools.mlflow, "sklearn", SimpleNamespace(load_model=load_model))

    tools._load_champion()
    assert tools._load_champion()[1:3] == (0.13, "1")
    assert len(loaded) == 1  # same version: not reloaded

    registry.update(version="2", threshold="0.2")
    model, threshold, version, _source = tools._load_champion()
    assert (model, threshold, version) == ("models:/fraudscope-scoring/2", 0.2, "2")

    registry["down"] = True
    assert tools._load_champion()[2] == "2"  # the last champion keeps serving
