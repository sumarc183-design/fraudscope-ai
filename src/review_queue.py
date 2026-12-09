"""
Review queue of the demo: a batch of synthetic claims ranked by the heuristic
demo indicator, with the investigator's decisions.

The batch comes from the training data generator (numeric columns only, its
own seed), so it is drawn like the training claims but is not one of them.
The generator's labels are only used to say how many of the claims it marked as
fraudulent fall within the review capacity.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import numpy as np

from data.generate_synthetic_data import generate_claims
from src.agent.offline import score_claim_offline

BATCH_SIZE = 200
BATCH_SEED = 2026
DECISIONS = ("Open an investigation", "Request documents", "No further action")
CLAIM_FIELDS = ("age", "frame_price", "lens_price", "dpec_declared", "rc_declared",
                "claim_day_of_week", "days_since_last_claim", "provider_claim_count_30d",
                "phone_number_valid")


@dataclass
class QueuedClaim:
    rank: int
    claim_id: str
    claim_data: dict
    indicator: float
    risk_level: str
    signals: list[str]
    labelled_fraud: bool


def build_queue(size: int = BATCH_SIZE, seed: int = BATCH_SEED) -> list[QueuedClaim]:
    """Highest indicator first; equal indicators keep the batch order."""
    df = generate_claims(size, rng=np.random.default_rng(seed), with_text=False)
    claims = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        data = {f: getattr(row, f).item() if hasattr(getattr(row, f), "item") else getattr(row, f)
                for f in CLAIM_FIELDS}
        data["frame_price"] = round(data["frame_price"], 2)
        data["lens_price"] = round(data["lens_price"], 2)
        data["dpec_declared"] = round(data["dpec_declared"], 2)
        data["rc_declared"] = round(data["rc_declared"], 2)
        score = score_claim_offline(data)
        claims.append(QueuedClaim(0, f"SYN-{i:04d}", data, score["heuristic_indicator"],
                                  score["risk_level"], score["factors"], bool(row.is_fraud)))
    claims.sort(key=lambda c: -c.indicator)
    for rank, claim in enumerate(claims, start=1):
        claim.rank = rank
    return claims


def labelled_within(queue: list[QueuedClaim], capacity: int) -> tuple[int, int]:
    """(claims labelled fraudulent within the first `capacity`, in the whole batch).

    Claims tied with the last one reviewed are counted pro rata, so the order of
    equal indicators does not change the figure; hence a float.
    """
    if capacity <= 0:
        return 0, sum(c.labelled_fraud for c in queue)
    cut = queue[min(capacity, len(queue)) - 1].indicator
    above = [c for c in queue if c.indicator > cut]
    tied = [c for c in queue if c.indicator == cut]
    share = (min(capacity, len(queue)) - len(above)) / len(tied)
    found = sum(c.labelled_fraud for c in above) + share * sum(c.labelled_fraud for c in tied)
    return found, sum(c.labelled_fraud for c in queue)


def next_undecided(queue: list[QueuedClaim], decisions: dict) -> QueuedClaim | None:
    return next((c for c in queue if c.claim_id not in decisions), None)


def decisions_csv(queue: list[QueuedClaim], decisions: dict) -> str:
    """Decisions in queue order, without the generator's label."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["rank", "claim_id", "heuristic_indicator", "decision", "note"])
    for claim in queue:
        if claim.claim_id in decisions:
            decision = decisions[claim.claim_id]
            writer.writerow([claim.rank, claim.claim_id, claim.indicator,
                             decision["decision"], decision["note"]])
    return out.getvalue()
