"""Review queue of the demo: order, ties, decisions and export."""

import itertools

from src.review_queue import (
    QueuedClaim,
    build_queue,
    decisions_csv,
    labelled_within,
    next_undecided,
)


def claim(rank, indicator, fraud):
    return QueuedClaim(rank, f"C{rank}", {}, indicator, "low", [], fraud)


def test_queue_is_reproducible_and_ranked_by_indicator():
    first, again = build_queue(30), build_queue(30)
    assert [c.claim_id for c in first] == [c.claim_id for c in again]
    assert [c.rank for c in first] == list(range(1, 31))
    assert all(a.indicator >= b.indicator for a, b in itertools.pairwise(first))
    assert len({c.claim_id for c in first}) == 30


def test_claims_tied_at_the_cut_are_counted_pro_rata():
    queue = [claim(1, 0.9, True), claim(2, 0.5, True), claim(3, 0.5, False),
             claim(4, 0.5, False), claim(5, 0.1, True)]
    assert labelled_within(queue, 2) == (1 + 1 / 3, 3)
    assert labelled_within(queue, 4) == (2, 3)
    assert labelled_within(queue, 0) == (0, 3)


def test_decisions_follow_the_queue_and_leave_out_the_label():
    queue = [claim(1, 0.9, True), claim(2, 0.5, False)]
    decisions = {"C2": {"decision": "Request documents", "note": "invoice, please"}}
    assert next_undecided(queue, decisions).claim_id == "C1"
    assert next_undecided(queue, decisions | {"C1": {}}) is None
    text = decisions_csv(queue, decisions)
    assert text == ("rank,claim_id,heuristic_indicator,decision,note\n"
                    "2,C2,0.5,Request documents,\"invoice, please\"\n")
