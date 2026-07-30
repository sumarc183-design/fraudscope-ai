"""Parcours de démonstration déterministe, sans LLM ni service externe."""

import re
from typing import Any

from src.rag.retriever import LexicalRetriever, RetrievedChunk, tokenize


def _number(claim_data: dict, key: str, default: float = 0.0) -> float:
    value = claim_data.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def score_claim_offline(claim_data: dict) -> dict[str, Any]:
    """Calcule un indicateur explicable destiné uniquement à la démo locale."""
    signals: list[tuple[str, float]] = []

    frame_price = _number(claim_data, "frame_price")
    lens_price = _number(claim_data, "lens_price")
    dpec_declared = _number(claim_data, "dpec_declared")
    rc_declared = _number(claim_data, "rc_declared")
    provider_count = _number(claim_data, "provider_claim_count_30d")
    days_since_last_claim = _number(claim_data, "days_since_last_claim", 3650)
    claim_day = int(_number(claim_data, "claim_day_of_week", -1))
    phone_valid = int(_number(claim_data, "phone_number_valid", 1))

    if frame_price >= 300:
        signals.append((f"Prix de monture élevé pour la démo ({frame_price:.0f} EUR)", 0.15))
    if lens_price >= 250:
        signals.append((f"Prix des verres élevé pour la démo ({lens_price:.0f} EUR)", 0.10))
    if abs(dpec_declared - rc_declared) > 1.5:
        signals.append(("Écart DPEC/RC supérieur à 1,5 dioptrie", 0.25))
    if claim_day == 6:
        signals.append(("Réclamation associée à un dimanche", 0.10))
    if provider_count > 5:
        signals.append((f"Prestataire au-dessus de 5 réclamations sur 30 jours ({provider_count:.0f})", 0.20))
    if days_since_last_claim < 30:
        signals.append((f"Réclamation précédente datant de moins de 30 jours ({days_since_last_claim:.0f})", 0.10))
    if phone_valid == 0:
        signals.append(("Numéro de téléphone déclaré invalide", 0.10))

    probability = min(0.95, 0.05 + sum(weight for _, weight in signals))
    risk_level = "élevé" if probability >= 0.70 else "moyen" if probability >= 0.40 else "faible"
    return {
        "fraud_probability": round(probability, 4),
        "risk_level": risk_level,
        "factors": [label for label, _ in signals],
        "method": "heuristique déterministe de démonstration",
    }


def _best_excerpt(chunk: RetrievedChunk, query: str, max_length: int = 520) -> str:
    query_tokens = set(tokenize(query))
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", chunk.text) if part.strip()]
    paragraph = max(
        paragraphs,
        key=lambda part: len(query_tokens.intersection(tokenize(part))),
        default=chunk.text,
    )
    if len(paragraph) <= max_length:
        return paragraph
    return paragraph[:max_length].rsplit(" ", 1)[0] + "..."


def run_offline_investigation(claim_id: str, claim_data: dict, claim_summary: str) -> str:
    score = score_claim_offline(claim_data)
    factors = score["factors"]
    query = " ".join([claim_summary, *factors])
    chunks = LexicalRetriever(top_k=3).retrieve(query)

    factor_lines = "\n".join(f"- {factor}" for factor in factors)
    if not factor_lines:
        factor_lines = "- Aucun signal heuristique notable dans les données fournies."

    source_sections = []
    for chunk in chunks:
        source_sections.append(
            f"### `{chunk.source}`\n\n{_best_excerpt(chunk, query)}"
        )
    sources = "\n\n".join(source_sections)
    if not sources:
        sources = "Aucune source réglementaire locale retrouvée."

    probability = score["fraud_probability"]
    conclusion = (
        "Les signaux relevés justifient une vérification humaine complémentaire."
        if probability >= 0.40
        else "Les signaux relevés ne suffisent pas à prioriser une investigation approfondie."
    )

    return (
        f"# Rapport d'investigation — Dossier {claim_id}\n\n"
        "> **Mode démo offline** — score heuristique et retrieval BM25 local, "
        "sans appel LLM.\n\n"
        "## Indicateur de risque\n\n"
        f"Probabilité indicative : **{probability:.1%}** — Niveau : "
        f"**{score['risk_level']}**\n\n"
        f"Méthode : {score['method']}. Ce résultat ne provient pas du modèle MLflow.\n\n"
        "## Signaux détectés\n\n"
        f"{factor_lines}\n\n"
        "## Résumé du dossier\n\n"
        f"{claim_summary}\n\n"
        "## Sources réglementaires retrouvées\n\n"
        f"{sources}\n\n"
        "## Conclusion\n\n"
        f"{conclusion} Ce rapport de démonstration ne permet jamais de conclure à une fraude avérée."
    )
