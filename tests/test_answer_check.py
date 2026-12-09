"""Answer check of the regulatory search: verdicts, quotes and failures, with a fake LLM."""

import json
from types import SimpleNamespace

import pytest

from src.rag.answer_check import ANSWERED, NOT_ANSWERED, UNCHECKED, check_answer
from src.rag.retriever import SOURCES_FOUND, RetrievalOutcome, RetrievedChunk

CHUNKS = [
    RetrievedChunk("Le contrôle porte sur la facture détaillée.", "01_seuils_prix.md", 0.8),
    RetrievedChunk("Un écart supérieur à 1,5\ndioptrie doit déclencher une demande.",
                   "02_coherence_dpec_rc.md", 0.7),
]


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, prompt):
        if isinstance(self.answer, Exception):
            raise self.answer
        return SimpleNamespace(content=self.answer)


def verdict(answered, quote):
    return json.dumps({"answered": answered, "quote": quote}, ensure_ascii=False)


@pytest.mark.parametrize(("answer", "status"), [
    (verdict(True, "Un écart supérieur à 1,5 dioptrie doit déclencher une demande."), ANSWERED),
    (verdict(True, "Un écart supérieur à 2 dioptries doit déclencher une demande."), NOT_ANSWERED),
    (verdict(True, "écart"), NOT_ANSWERED),
    (verdict(True, ""), NOT_ANSWERED),
    (verdict(False, "Un écart supérieur à 1,5 dioptrie doit déclencher une demande."), NOT_ANSWERED),
    ("oui", UNCHECKED),
    ('{"answered": "true", "quote": "x"}', UNCHECKED),
    ('{"answered": tru}', UNCHECKED),
    (ConnectionError("down"), UNCHECKED),
])
def test_a_yes_needs_a_real_quote_and_a_failure_is_not_a_refusal(answer, status):
    assert check_answer("Quel écart ?", CHUNKS, FakeLLM(answer)).status == status


def test_the_quote_gives_its_guide_even_in_text_blocks():
    text = "Voici : " + verdict(True, "Un écart supérieur à 1,5 dioptrie")
    check = check_answer("Quel écart ?", CHUNKS, FakeLLM([{"type": "text", "text": text}]))
    assert (check.status, check.source) == (ANSWERED, "02_coherence_dpec_rc.md")


@pytest.mark.parametrize(("answer", "start", "passages"), [
    (verdict(True, "Le contrôle porte sur la facture détaillée."), "Sentence that answers", True),
    (verdict(False, ""), "INSUFFICIENT SOURCE", False),
    (ConnectionError("down"), "NOT CHECKED", True),
])
def test_agent_search_only_returns_passages_that_may_answer(monkeypatch, answer, start, passages):
    from src.agent import graph, tools
    from src.rag.retriever import HybridRetriever

    retriever = HybridRetriever.__new__(HybridRetriever)
    monkeypatch.setattr(retriever, "search", lambda query, domain: RetrievalOutcome(
        CHUNKS, SOURCES_FOUND, 0.8, 0.52), raising=False)
    monkeypatch.setattr(tools, "_get_retriever", lambda: retriever)
    monkeypatch.setattr(graph, "build_answer_checker", lambda: FakeLLM(answer))
    result = tools.search_regulation.invoke({"query": "Sur quoi porte le contrôle ?"})
    assert result.startswith(start)
    assert ("[Source: 01_seuils_prix.md]" in result) is passages


def test_summary_compares_the_topic_threshold_with_the_check():
    from src.eval.answer_check_eval import summary

    def row(answerable, on_topic, check, source=None):
        return {"answerable": answerable, "on_topic": on_topic, "check": check,
                "quote_source": source, "expected_sources": ["a.md"] if answerable else []}

    result = summary([row(True, True, ANSWERED, "a.md"), row(True, True, ANSWERED, "b.md"),
                      row(True, True, NOT_ANSWERED), row(False, True, NOT_ANSWERED),
                      row(False, True, UNCHECKED), row(False, False, None)])
    assert result == {
        "answerable_answered": {"topic_only": "3/3", "with_check": "2/3"},
        "unanswerable_refused": {"topic_only": "1/3", "with_check": "2/3"},
        "quote_from_expected_guide": "1/2", "unchecked": 1}
