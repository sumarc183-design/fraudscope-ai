"""
Tools exposés à l'agent : scoring ML, recherche RAG, génération de rapport.
Chaque tool est décrit avec un schéma clair pour le function calling.
"""

import mlflow
import pandas as pd
from langchain_core.tools import tool

from src.ml.explain import local_contributions
from src.rag.retriever import HybridRetriever

MODEL_NAME = "fraudscope-scoring"
DEFAULT_THRESHOLD = 0.5  # repli si le modèle enregistré n'a pas de seuil calibré

_model = None
_threshold = None
_retriever = None


def _get_model():
    global _model
    if _model is None:
        # Les stages MLflow (/latest) sont dépréciés depuis MLflow 2.9+ ;
        # on charge le modèle via l'alias "champion" fixé par train_model.py
        _model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    return _model


def _get_threshold() -> float:
    """Seuil fondé sur les coûts, stocké par train_model.py dans le tag de la version champion."""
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
    Calcule le score de fraude d'un dossier de sinistre à partir de ses
    caractéristiques (prix monture/verres, âge, DPEC/RC déclarés, etc.).
    Retourne la probabilité de fraude, la recommandation d'enquête selon le
    seuil calibré sur les coûts, et les 3 facteurs qui pèsent le plus sur ce
    score (contributions SHAP du modèle, en log-odds).
    """
    model = _get_model()
    df = pd.DataFrame([claim_data])
    proba = float(model.predict_proba(df)[0, 1])
    threshold = _get_threshold()
    return {
        "fraud_probability": round(proba, 4),
        "risk_level": "élevé" if proba > 0.7 else "moyen" if proba > 0.4 else "faible",
        "decision_threshold": threshold,
        "investigation_recommended": proba >= threshold,
        "top_factors": local_contributions(model, df, top_k=3),
    }


@tool
def search_regulation(query: str) -> str:
    """
    Recherche dans la base documentaire réglementaire (conditions générales,
    guides métier, textes de référence) les passages pertinents pour justifier
    ou contextualiser une décision de fraude.
    """
    retriever = _get_retriever()
    chunks = retriever.retrieve(query)
    return retriever.format_context(chunks)


@tool
def generate_investigation_report(claim_id: str, score: dict, regulation_context: str, claim_summary: str) -> str:
    """
    Assemble un rapport d'investigation structuré à partir du score de
    fraude, du contexte réglementaire et d'un résumé du dossier. Ce tool
    encapsule le format attendu par les enquêteurs — le LLM appelant peut
    ensuite reformuler/enrichir le contenu final.
    """
    factors = "".join(
        f"- {f['label']} : {f['direction']} ({f['contribution']:+.2f} log-odds)\n"
        for f in score.get("top_factors", [])
    )
    decision = ""
    if "investigation_recommended" in score:
        decision = (
            f"Enquête recommandée : {'oui' if score['investigation_recommended'] else 'non'} "
            f"(seuil calibré sur les coûts : {score['decision_threshold']:.0%})\n\n"
        )
    return (
        f"# Rapport d'investigation — Dossier {claim_id}\n\n"
        f"## Score de fraude\n"
        f"Probabilité: {score['fraud_probability']:.1%} — Niveau de risque: {score['risk_level']}\n\n"
        f"{decision}"
        + (f"## Facteurs principaux du score\n{factors}\n" if factors else "")
        + f"## Résumé du dossier\n{claim_summary}\n\n"
        f"## Contexte réglementaire pertinent\n{regulation_context}\n"
    )


AGENT_TOOLS = [score_claim, search_regulation, generate_investigation_report]
