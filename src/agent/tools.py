"""
Tools exposés à l'agent : scoring ML, recherche RAG, génération de rapport.
Chaque tool est décrit avec un schéma clair pour le function calling.
"""

import mlflow
import pandas as pd
from langchain_core.tools import tool

from src.rag.retriever import HybridRetriever

_model = None
_retriever = None


def _get_model():
    global _model
    if _model is None:
        # Les stages MLflow (/latest) sont dépréciés depuis MLflow 2.9+ ;
        # on charge le modèle via l'alias "champion" fixé par train_model.py
        _model = mlflow.sklearn.load_model("models:/fraudscope-scoring@champion")
    return _model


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
    Retourne le score de probabilité de fraude et les facteurs les plus
    contributifs (importance des features locales).
    """
    model = _get_model()
    df = pd.DataFrame([claim_data])
    proba = model.predict_proba(df)[0, 1]
    return {
        "fraud_probability": round(float(proba), 4),
        "risk_level": "élevé" if proba > 0.7 else "moyen" if proba > 0.4 else "faible",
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
    return (
        f"# Rapport d'investigation — Dossier {claim_id}\n\n"
        f"## Score de fraude\n"
        f"Probabilité: {score['fraud_probability']:.1%} — Niveau de risque: {score['risk_level']}\n\n"
        f"## Résumé du dossier\n{claim_summary}\n\n"
        f"## Contexte réglementaire pertinent\n{regulation_context}\n"
    )


AGENT_TOOLS = [score_claim, search_regulation, generate_investigation_report]
