"""
Tools exposed to the agent: ML scoring, RAG search, report generation.
Each tool comes with a clear schema for function calling.
"""

import mlflow
import pandas as pd
from langchain_core.tools import tool

from src.ml.explain import local_contributions
from src.rag.retriever import HybridRetriever

MODEL_NAME = "fraudscope-scoring"
DEFAULT_THRESHOLD = 0.5  # fallback when the registered model has no calibrated threshold

_model = None
_threshold = None
_retriever = None


def _get_model():
    global _model
    if _model is None:
        # MLflow stages (/latest) are deprecated since MLflow 2.9+;
        # the model is loaded through the "champion" alias set by train_model.py
        _model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    return _model


def _get_threshold() -> float:
    """Cost-based threshold, stored by train_model.py in a tag of the champion version."""
    global _threshold
    if _threshold is None:
        version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
        _threshold = float(version.tags.get("decision_threshold", DEFAULT_THRESHOLD))
    return _threshold


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


@tool
def score_claim(claim_data: dict) -> dict:
    """
    Compute the fraud score of a claim from its features (frame/lens prices,
    age, declared DPEC/RC, etc.). Returns the fraud probability, the
    investigation recommendation based on the cost-calibrated threshold, and
    the 3 factors that weigh most on this score (model SHAP contributions, in
    log-odds).
    """
    model = _get_model()
    df = pd.DataFrame([claim_data])
    proba = float(model.predict_proba(df)[0, 1])
    threshold = _get_threshold()
    return {
        "fraud_probability": round(proba, 4),
        "risk_level": "high" if proba > 0.7 else "medium" if proba > 0.4 else "low",
        "decision_threshold": threshold,
        "investigation_recommended": proba >= threshold,
        "top_factors": local_contributions(model, df, top_k=3),
    }


@tool
def search_regulation(query: str) -> str:
    """
    Search the regulatory knowledge base (policy terms, business guides,
    reference texts) for passages that justify or put a fraud decision in
    context. The documents are in French: phrase the query in French.
    """
    retriever = _get_retriever()
    chunks = retriever.retrieve(query)
    return retriever.format_context(chunks)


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
