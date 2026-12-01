"""Deterministic demo path, with no LLM and no external service."""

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
    """Compute an explainable indicator meant only for the local demo.

    Each signal carries an English label (shown in the report) and French search
    terms: the regulatory corpus is in French, so the BM25 query must stay French.
    """
    signals: list[tuple[str, float, str]] = []

    frame_price = _number(claim_data, "frame_price")
    lens_price = _number(claim_data, "lens_price")
    dpec_declared = _number(claim_data, "dpec_declared")
    rc_declared = _number(claim_data, "rc_declared")
    provider_count = _number(claim_data, "provider_claim_count_30d")
    days_since_last_claim = _number(claim_data, "days_since_last_claim", 3650)
    claim_day = int(_number(claim_data, "claim_day_of_week", -1))
    phone_valid = int(_number(claim_data, "phone_number_valid", 1))

    if frame_price >= 300:
        signals.append((f"High frame price for the demo ({frame_price:.0f} EUR)", 0.15,
                        "prix monture élevé seuil"))
    if lens_price >= 250:
        signals.append((f"High lens price for the demo ({lens_price:.0f} EUR)", 0.10,
                        "prix verres élevé seuil"))
    if abs(dpec_declared - rc_declared) > 1.5:
        signals.append(("DPEC/RC gap above 1.5 dioptres", 0.25, "écart DPEC RC dioptrie justificatif"))
    if claim_day == 6:
        signals.append(("Claim dated on a Sunday", 0.10, "réclamation dimanche jour férié horaires"))
    if provider_count > 5:
        signals.append((f"Provider above 5 claims in 30 days ({provider_count:.0f})", 0.20,
                        "prestataire 5 réclamations 30 jours"))
    if days_since_last_claim < 30:
        signals.append((f"Previous claim less than 30 days ago ({days_since_last_claim:.0f})", 0.10,
                        "réclamation précédente récente"))
    if phone_valid == 0:
        signals.append(("Declared phone number is invalid", 0.10, "numéro de téléphone invalide"))

    probability = min(0.95, 0.05 + sum(weight for _, weight, _ in signals))
    risk_level = "high" if probability >= 0.70 else "medium" if probability >= 0.40 else "low"
    return {
        "fraud_probability": round(probability, 4),
        "risk_level": risk_level,
        "factors": [label for label, _, _ in signals],
        "search_terms": [terms for _, _, terms in signals],
        "method": "deterministic demo heuristic",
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
    # French search terms: the regulatory corpus is in French
    query = " ".join([claim_summary, *score["search_terms"]])
    chunks = LexicalRetriever(top_k=3).retrieve(query)

    factor_lines = "\n".join(f"- {factor}" for factor in factors)
    if not factor_lines:
        factor_lines = "- No notable heuristic signal in the data provided."

    source_sections = []
    for chunk in chunks:
        source_sections.append(
            f"### `{chunk.source}`\n\n{_best_excerpt(chunk, query)}"
        )
    sources = "\n\n".join(source_sections)
    if not sources:
        sources = "No local regulatory source found."

    probability = score["fraud_probability"]
    conclusion = (
        "The signals found justify an additional human review."
        if probability >= 0.40
        else "The signals found are not enough to prioritise an in-depth investigation."
    )

    return (
        f"# Investigation report — Claim {claim_id}\n\n"
        "> **Offline demo mode** — heuristic score and local BM25 retrieval, "
        "no LLM call. Regulatory excerpts are quoted in their original French.\n\n"
        "## Risk indicator\n\n"
        f"Indicative probability: **{probability:.1%}** — Level: "
        f"**{score['risk_level']}**\n\n"
        f"Method: {score['method']}. This result does not come from the MLflow model.\n\n"
        "## Detected signals\n\n"
        f"{factor_lines}\n\n"
        "## Claim summary\n\n"
        f"{claim_summary}\n\n"
        "## Regulatory sources found\n\n"
        f"{sources}\n\n"
        "## Conclusion\n\n"
        f"{conclusion} This demo report can never conclude that fraud is proven."
    )
