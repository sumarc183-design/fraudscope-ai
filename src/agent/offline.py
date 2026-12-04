"""Deterministic demo path, with no LLM and no external service.

The risk indicator here is a sum of hand-set weights: a demo heuristic, not a
probability, and not the output of the XGBoost model. Each detected signal is
linked to the regulatory rule found for it, or reported as having no
sufficiently close rule in the demo guides.
"""

import re
from typing import Any

from src.agent.rules import (
    QUESTION_DPEC,
    QUESTION_FRAME,
    QUESTION_LENS,
    QUESTION_PHONE,
    QUESTION_PROVIDER,
    QUESTION_RECENT,
    QUESTION_SUNDAY,
)
from src.rag.retriever import (
    SOURCES_FOUND,
    LexicalRetriever,
    RetrievalOutcome,
    RetrievedChunk,
    tokenize,
)

DEMO_GUIDES_NOTICE = (
    "The regulatory guides are demonstration documents written for this project, "
    "not official texts; their excerpts are quoted in their original French."
)


def _number(claim_data: dict, key: str, default: float = 0.0) -> float:
    value = claim_data.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def score_claim_offline(claim_data: dict) -> dict[str, Any]:
    """Compute an explainable heuristic indicator meant only for the local demo.

    Each signal carries an English label (shown in the report), a weight, and
    a French question used to look up the matching rule: the regulatory corpus
    is in French, and the "insufficient source" threshold was calibrated on
    questions.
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
                        QUESTION_FRAME))
    if lens_price >= 250:
        signals.append((f"High lens price for the demo ({lens_price:.0f} EUR)", 0.10,
                        QUESTION_LENS))
    if abs(dpec_declared - rc_declared) > 1.5:
        signals.append(("DPEC/RC gap above 1.5 dioptres", 0.25,
                        QUESTION_DPEC))
    if claim_day == 6:
        signals.append(("Claim dated on a Sunday", 0.10,
                        QUESTION_SUNDAY))
    if provider_count > 5:
        signals.append((f"Provider above 5 claims in 30 days ({provider_count:.0f})", 0.20,
                        QUESTION_PROVIDER))
    if days_since_last_claim < 30:
        signals.append((f"Previous claim less than 30 days ago ({days_since_last_claim:.0f})", 0.10,
                        QUESTION_RECENT))
    if phone_valid == 0:
        signals.append(("Declared phone number is invalid", 0.10,
                        QUESTION_PHONE))

    indicator = min(0.95, 0.05 + sum(weight for _, weight, _ in signals))
    risk_level = "high" if indicator >= 0.70 else "medium" if indicator >= 0.40 else "low"
    return {
        "heuristic_indicator": round(indicator, 4),
        "risk_level": risk_level,
        "factors": [label for label, _, _ in signals],
        "rule_questions": [question for _, _, question in signals],
        "method": "deterministic demo heuristic (sum of hand-set weights, capped at 95%)",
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


def rules_for_signals(score: dict[str, Any]) -> list[tuple[str, str, RetrievalOutcome]]:
    """For each signal: (label, French question, search outcome restricted to
    the optical guides)."""
    retriever = LexicalRetriever(top_k=1)
    return [
        (label, question, retriever.search(question, domain="optique"))
        for label, question in zip(score["factors"], score["rule_questions"])
    ]


def run_offline_investigation(claim_id: str, claim_data: dict, claim_summary: str) -> str:
    score = score_claim_offline(claim_data)

    rule_sections = []
    for label, question, outcome in rules_for_signals(score):
        if outcome.status == SOURCES_FOUND:
            chunk = outcome.chunks[0]
            rule_sections.append(
                f"### {label}\n\nSource: `{chunk.source}`\n\n{_best_excerpt(chunk, question)}"
            )
        else:
            rule_sections.append(
                f"### {label}\n\nInsufficient source: no demo guide is close enough to this "
                f"signal (best score {outcome.best_score:.1f}, threshold {outcome.threshold:.1f})."
            )
    rules = "\n\n".join(rule_sections) or "No signal detected, so no rule to look up."

    factor_lines = "\n".join(f"- {factor}" for factor in score["factors"])
    if not factor_lines:
        factor_lines = "- No notable heuristic signal in the data provided."

    indicator = score["heuristic_indicator"]
    conclusion = (
        "The signals found justify an additional human review."
        if indicator >= 0.40
        else "The signals found are not enough to prioritise an in-depth investigation."
    )

    return (
        f"# Investigation report — Claim {claim_id}\n\n"
        "> **Offline demo mode, synthetic data** — heuristic indicator and local BM25 "
        f"retrieval, no LLM call. {DEMO_GUIDES_NOTICE}\n\n"
        "## Heuristic demo indicator\n\n"
        f"Indicator: **{indicator:.0%}** — Level: **{score['risk_level']}**\n\n"
        f"Method: {score['method']}. This is **not a probability** and does not come from "
        "the XGBoost model; it cannot be compared with the model's calibrated scores.\n\n"
        "## Detected signals\n\n"
        f"{factor_lines}\n\n"
        "## Claim summary\n\n"
        f"{claim_summary}\n\n"
        "## Regulatory rule for each signal\n\n"
        f"{rules}\n\n"
        "## Conclusion\n\n"
        f"{conclusion} This demo report can never conclude that fraud is proven."
    )
