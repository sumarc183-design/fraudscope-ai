"""
Agent report: facts computed by code, summary written by the LLM and checked.

The score, the threshold, the score drivers and the regulatory sources are
computed deterministically and written into the report by this module; the
LLM only writes a summary. Before it is shown, the summary is checked against
those facts: a percentage that is neither the score nor the threshold, a
signal that is not among the score drivers, a source file that was not
retrieved, or a claim that fraud is proven gets the summary withheld, and the
report says why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agent.rules import signal_of_feature, signals_mentioned

DEMO_GUIDES_NOTICE = (
    "The regulatory guides are demonstration documents written for this project, "
    "not official texts; their excerpts are quoted in their original French."
)

_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s?%")
_SOURCE_FILE = re.compile(r"\b[\w-]+\.md\b")
_PROVEN = re.compile(
    r"(fraud (is|was|has been) (proven|confirmed|established)|proven fraud|confirmed fraud)",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(not|never|cannot|can't|no)\b", re.IGNORECASE)


@dataclass
class RuleLookup:
    signal: str
    question: str
    status: str  # "sources_found" or "insufficient_source"
    source: str | None = None
    excerpt: str | None = None
    best_score: float = 0.0
    threshold: float = 0.0


@dataclass
class InvestigationFacts:
    score: dict
    rules: list[RuleLookup] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)

    @property
    def sources(self) -> set[str]:
        return {r.source for r in self.rules if r.source}

    @property
    def driver_signals(self) -> set[str]:
        return {s for f in self.score.get("top_factors", [])
                if (s := signal_of_feature(f["feature"])) is not None}


def validate_summary(summary: str, facts: InvestigationFacts) -> list[str]:
    """Problems found in the LLM summary; an empty list means it can be shown."""
    if not summary or not summary.strip():
        return ["the agent returned no summary"]
    problems = []

    allowed = [facts.score["fraud_probability"] * 100, facts.score["decision_threshold"] * 100]
    for match in _PERCENT.finditer(summary):
        value = float(match.group(1).replace(",", "."))
        if all(abs(value - a) > 0.15 and abs(value - round(a)) > 0.5 for a in allowed):
            problems.append(f"the percentage {match.group(0)} is neither the score nor the threshold")

    unsupported = signals_mentioned(summary) - facts.driver_signals
    for signal in sorted(unsupported):
        problems.append(f"it mentions the '{signal}' signal, which is not among the score drivers")

    for source in sorted(set(_SOURCE_FILE.findall(summary)) - facts.sources):
        problems.append(f"it cites {source}, which was not retrieved")

    for sentence in re.split(r"(?<=[.!?])\s+", summary):
        if _PROVEN.search(sentence) and not _NEGATION.search(sentence):
            problems.append("it states that fraud is proven")
    return problems


def assemble_report(
    claim_id: str,
    claim_summary: str,
    facts: InvestigationFacts,
    llm_summary: str | None,
    problems: list[str],
) -> str:
    score = facts.score
    drivers = "".join(
        f"- {f['label']}: {f['direction']} ({f['contribution']:+.2f} log-odds)\n"
        for f in score.get("top_factors", [])
    ) or "- No driver returned by the model.\n"

    rule_sections = []
    for rule in facts.rules:
        if rule.source:
            rule_sections.append(f"### {rule.signal}\n\nSource: `{rule.source}`\n\n{rule.excerpt}")
        else:
            rule_sections.append(
                f"### {rule.signal}\n\nInsufficient source: no demo guide is close enough "
                f"(best score {rule.best_score:.2f}, threshold {rule.threshold:.2f})."
            )
    rules = "\n\n".join(rule_sections) or "No risk-increasing driver to look up."

    if problems:
        summary_section = (
            "The summary written by the LLM was withheld because it did not match the "
            "computed facts:\n\n" + "".join(f"- {p}\n" for p in problems)
        )
    else:
        summary_section = (llm_summary or "").strip() + (
            "\n\n*Written by the LLM and checked against the score, the drivers and the "
            "sources above.*"
        )

    tools = ", ".join(facts.tools_called) or "none"
    return (
        f"# Investigation report — Claim {claim_id}\n\n"
        "> **LLM agent mode, synthetic data.** The score, threshold, drivers and sources "
        f"below are computed by the pipeline, not written by the LLM. {DEMO_GUIDES_NOTICE}\n\n"
        "## Fraud score\n\n"
        f"Estimated probability (XGBoost, trained on synthetic data): "
        f"**{score['fraud_probability']:.1%}** — Risk level: **{score['risk_level']}**\n\n"
        f"Investigation recommended: **{'yes' if score['investigation_recommended'] else 'no'}** "
        f"(threshold {score['decision_threshold']:.0%}, {score['threshold_source']}; "
        f"model version {score['model_version']})\n\n"
        f"## Main score drivers\n\n{drivers}\n"
        f"## Claim summary\n\n{claim_summary}\n\n"
        f"## Regulatory rule for each risk-increasing driver\n\n{rules}\n\n"
        f"## Agent summary\n\n{summary_section}\n\n"
        f"Tools called by the agent: {tools}.\n\n"
        "## Conclusion\n\n"
        "This report states a level of risk for human review; it never concludes that "
        "fraud is proven."
    )
