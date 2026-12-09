"""
Tools exposed to the agent: ML scoring, RAG search, report generation.
Each tool comes with a clear schema for function calling.
"""

import logging

import mlflow
import pandas as pd
from langchain_core.tools import tool

from src.agent.errors import ServiceUnavailableError
from src.agent.report import InvestigationFacts, RuleLookup
from src.agent.rules import SIGNALS, signal_of_feature
from src.ml.explain import local_contributions
from src.rag.answer_check import NOT_ANSWERED, UNCHECKED, AnswerCheck, check_answer
from src.rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)

MODEL_NAME = "fraudscope-scoring"
DEFAULT_THRESHOLD = 0.5  # fallback when the registered model has no calibrated threshold

_champion = None
_retriever = None


def _load_champion():
    """Model and threshold resolved from ONE model version.

    The "champion" alias is resolved at every call, so a running server follows
    a champion change; the model itself is only reloaded when the version
    changes. It is loaded by version number and the threshold read from that
    version's tags, so a model is never paired with another version's
    threshold. If the registry stops answering, the last champion loaded keeps
    serving. Returns (model, threshold, version, threshold source).
    """
    global _champion
    current = _champion
    try:
        version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
        if current is not None and current[2] == str(version.version):
            model = current[0]
        else:
            model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version.version}")
    except Exception as exc:  # any registry or artefact failure
        if current is not None:
            logger.warning("MLflow registry unavailable (%s): still serving champion version %s",
                           type(exc).__name__, current[2])
            return current
        raise ServiceUnavailableError(
            f"MLflow champion model unavailable ({type(exc).__name__})"
        ) from exc
    tag = version.tags.get("decision_threshold")
    if tag is None:
        threshold = DEFAULT_THRESHOLD
        source = f"default threshold: version {version.version} has no calibrated threshold"
    else:
        threshold = float(tag)
        source = "cost-calibrated threshold stored with this model version"
    champion = (model, threshold, str(version.version), source)
    _champion = champion
    return champion


def _get_retriever():
    global _retriever
    if _retriever is None:
        try:
            _retriever = HybridRetriever()
        except Exception as exc:  # Qdrant or embedding model
            raise ServiceUnavailableError(
                f"Regulatory search unavailable ({type(exc).__name__})"
            ) from exc
    return _retriever


def validate_claim(claim_data: dict) -> dict:
    """Same schema as the API (unknown fields and out-of-range values are
    rejected), with type coercion since the LLM writes JSON numbers."""
    from src.api.schemas import ClaimData

    return ClaimData.model_validate(claim_data, strict=False).model_dump()


def compute_score(claim_data: dict) -> dict:
    claim = validate_claim(claim_data)
    model, threshold, version, threshold_source = _load_champion()
    df = pd.DataFrame([claim])
    proba = float(model.predict_proba(df)[0, 1])
    return {
        "fraud_probability": round(proba, 4),
        "risk_level": "high" if proba > 0.7 else "medium" if proba > 0.4 else "low",
        "decision_threshold": threshold,
        "threshold_source": threshold_source,
        "model_version": version,
        "investigation_recommended": proba >= threshold,
        "top_factors": local_contributions(model, df, top_k=3),
    }


def compute_facts(claim_data: dict) -> InvestigationFacts:
    """Score and one regulatory lookup per risk-increasing driver, restricted
    to the optical guides — computed by code, whatever the LLM does."""
    score = compute_score(claim_data)
    retriever = _get_retriever()
    rules, seen = [], set()
    for factor in score["top_factors"]:
        signal = signal_of_feature(factor["feature"])
        if factor["contribution"] <= 0 or signal is None or signal in seen:
            continue
        seen.add(signal)
        question = SIGNALS[signal][1]
        outcome = retriever.search(question, domain="optique")
        top = outcome.chunks[0] if outcome.chunks else None
        rules.append(RuleLookup(
            signal=factor["label"], question=question, status=outcome.status,
            source=top.source if top else None,
            excerpt=top.text[:520] if top else None,
            best_score=outcome.best_score, threshold=outcome.threshold,
        ))
    return InvestigationFacts(score=score, rules=rules)


@tool
def score_claim(claim_data: dict) -> dict:
    """
    Compute the fraud score of a claim from its features (frame/lens prices,
    age, declared DPEC/RC, etc.). Returns the fraud probability, the
    investigation recommendation based on the cost-calibrated threshold, the
    model version, and the 3 factors that weigh most on this score (model SHAP
    contributions, in log-odds).
    """
    return compute_score(claim_data)


@tool
def search_regulation(query: str) -> str:
    """
    Search the optical regulatory guides for passages that justify or put a
    fraud decision in context. The documents are in French: ask one precise
    question, in French. Answers INSUFFICIENT SOURCE when no passage is close
    enough, or when the closest ones do not answer the question.
    """
    from src.agent.graph import build_answer_checker  # graph imports this module

    retriever = _get_retriever()
    outcome = retriever.search(query, domain="optique")
    if not outcome.chunks:
        return (
            f"INSUFFICIENT SOURCE: no guide passage is close enough to this query "
            f"(best similarity {outcome.best_score:.2f}, threshold {outcome.threshold:.2f})."
        )
    try:
        check = check_answer(query, outcome.chunks, build_answer_checker())
    except Exception:  # noqa: BLE001 — LLM client that cannot be built: same as an LLM down
        check = AnswerCheck(UNCHECKED)
    if check.status == NOT_ANSWERED:
        return (
            "INSUFFICIENT SOURCE: the closest guide passages are on this topic but do not "
            "answer this question."
        )
    context = retriever.format_context(outcome.chunks)
    if check.status == UNCHECKED:
        return ("NOT CHECKED: these passages are on the topic, but nothing confirmed that they "
                f"answer the question.\n\n{context}")
    return f"Sentence that answers, from {check.source}: \"{check.quote}\"\n\n{context}"


@tool
def generate_investigation_report(claim_id: str, score: dict, regulation_context: str, claim_summary: str) -> str:
    """
    Assemble a structured investigation report from the fraud score, the
    regulatory context and a claim summary. This tool holds the format
    investigators expect — the calling LLM can then rephrase or enrich the
    final content.
    """
    factors = "".join(
        f"- {f['label']}: {f['direction']} ({f['contribution']:+.2f} log-odds)\n"
        for f in score.get("top_factors", [])
    )
    decision = ""
    if "investigation_recommended" in score:
        decision = (
            f"Investigation recommended: {'yes' if score['investigation_recommended'] else 'no'} "
            f"(cost-calibrated threshold: {score['decision_threshold']:.0%})\n\n"
        )
    return (
        f"# Investigation report — Claim {claim_id}\n\n"
        f"## Fraud score\n"
        f"Probability: {score['fraud_probability']:.1%} — Risk level: {score['risk_level']}\n\n"
        f"{decision}"
        + (f"## Main score drivers\n{factors}\n" if factors else "")
        + f"## Claim summary\n{claim_summary}\n\n"
        f"## Relevant regulatory context\n{regulation_context}\n"
    )


AGENT_TOOLS = [score_claim, search_regulation, generate_investigation_report]
