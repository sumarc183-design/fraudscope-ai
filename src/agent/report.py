"""
Agent report: facts computed by code, commentary written by the LLM and checked.

The score, the threshold, the risk level, the recommendation, the score
drivers and the regulatory sources are computed deterministically and written
into the report by this module. The LLM only comments on the drivers and the
rules. `review_summary` enforces that split:

- a sentence that states a figure, a risk level or a decision is left out,
  right or wrong: comparing it with the facts would mean guessing which field
  it refers to and whether it is negated. So is a sentence about a rule that
  cites no guide;
- a signal that is not among the score drivers, a source file that was not
  retrieved, or a claim that fraud is proven withholds the whole commentary,
  and the report says why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agent.rules import signal_of_feature, signals_mentioned

DEMO_GUIDES_NOTICE = (
    "The regulatory guides are demonstration documents written for this project, "
    "not official texts; their excerpts are quoted in their original French."
)

_FIGURE = re.compile(r"\d|%|\bper ?cent\b", re.IGNORECASE)
# Topics that only the pipeline writes about: score, risk level, decision.
_RESERVED = re.compile(
    r"\b(scor(e|es|ed|ing)|threshold|probabilit\w*|likelihood|likely|unlikely)\b"
    r"|\b(no|low|lower|medium|moderate|high|higher|elevated|minimal|limited|significant|strong"
    r"|little|substantial|serious|severe|negligible)\W+(?:\w+\W+){0,2}risks?\b"
    r"|\brisks?\W+(?:\w+\W+){0,2}(level|low|medium|moderate|high|elevated|minimal|limited"
    r"|significant|negligible)\b"
    r"|\b(investigat\w*|recommend\w*|review\w*|approv\w*|accept\w*|reject\w*|reimburs\w*"
    r"|refus\w*|paid|pay|payment|dismiss\w*|clos(e|ed|ing)|clear(ed)?|warrant\w*|justif\w*"
    r"|legitimate|suspicious|fraud\w*|action|follow-?up|further|advis\w*|suggest\w*)\b",
    re.IGNORECASE,
)
_RULE = re.compile(r"\b(rules?|regulat\w*|guides?|guidelines?|polic(y|ies))\b", re.IGNORECASE)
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


@dataclass
class SummaryReview:
    text: str  # what can be shown
    left_out: int  # sentences on topics written by the pipeline, or without a source
    problems: list[str]  # non-empty: the whole commentary is withheld


def review_summary(summary: str | None, facts: InvestigationFacts) -> SummaryReview:
    """Keeps the sentences of the LLM that only comment on drivers and rules."""
    if not summary or not summary.strip():
        return SummaryReview("", 0, ["the agent returned no summary"])

    problems = []
    for signal in sorted(signals_mentioned(summary) - facts.driver_signals):
        problems.append(f"it mentions the '{signal}' signal, which is not among the score drivers")
    for source in sorted(set(_SOURCE_FILE.findall(summary)) - facts.sources):
        problems.append(f"it cites {source}, which was not retrieved")

    kept, left_out = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", summary.strip()):
        if not sentence.strip():
            continue
        if _PROVEN.search(sentence) and not _NEGATION.search(sentence):
            problems.append("it states that fraud is proven")
        text = _SOURCE_FILE.sub("", sentence)  # file names hold digits and words
        uncited_rule = _RULE.search(text) and not _SOURCE_FILE.search(sentence)
        if _FIGURE.search(text) or _RESERVED.search(text) or uncited_rule:
            left_out += 1
        else:
            kept.append(sentence.strip())
    if not kept and not problems:
        problems.append("it only restated figures, the risk level or the decision, "
                        "or rules without their source")
    return SummaryReview(" ".join(kept), left_out, problems)


def computed_conclusion(facts: InvestigationFacts) -> str:
    """Score, threshold, decision and sources in one paragraph, from the facts only."""
    score = facts.score
    recommended = score["investigation_recommended"]
    sources = ", ".join(f"`{s}`" for s in sorted(facts.sources)) or "none close enough"
    return (
        f"The estimated probability ({score['fraud_probability']:.1%}) is "
        f"{'at or above' if recommended else 'below'} the decision threshold "
        f"({score['decision_threshold']:.0%}): an investigation is "
        f"**{'recommended' if recommended else 'not recommended'}**. Guides retrieved: {sources}."
    )


def assemble_report(
    claim_id: str,
    claim_summary: str,
    facts: InvestigationFacts,
    review: SummaryReview,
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

    if review.problems:
        commentary = (
            "The commentary written by the LLM was withheld because it did not match the "
            "computed facts:\n\n" + "".join(f"- {p}\n" for p in review.problems)
        )
    else:
        commentary = review.text + (
            "\n\n*Commentary written by the LLM; its signals and sources were checked against "
            "the facts above, not its reasoning."
        )
        if review.left_out:
            commentary += (
                f" {review.left_out} sentence(s) left out: figures, risk level and decision are "
                "only written by the pipeline, and a rule must cite its guide."
            )
        commentary += "*"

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
        f"## Summary\n\n{computed_conclusion(facts)}\n\n"
        f"### Agent commentary\n\n{commentary}\n\n"
        f"Tools called by the agent: {tools}.\n\n"
        "## Conclusion\n\n"
        "This report states a level of risk for human review; it never concludes that "
        "fraud is proven."
    )
