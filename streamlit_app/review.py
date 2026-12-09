"""
Demo page: the day's review queue. Claims are ranked by the heuristic demo
indicator; the investigator opens one, reads its signals and rules, and records
a decision. Opened from app.py.
"""

import pandas as pd
import streamlit as st

from src.agent.offline import run_offline_investigation
from src.review_queue import (
    BATCH_SIZE,
    DECISIONS,
    build_queue,
    decisions_csv,
    labelled_within,
    next_undecided,
)

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@st.cache_data
def queue():
    return build_queue()


claims = queue()
by_id = {c.claim_id: c for c in claims}
decisions = st.session_state.setdefault("decisions", {})

st.title("📋 Review queue")
st.caption(f"{BATCH_SIZE} synthetic optical claims, highest heuristic indicator first")

capacity = st.slider("Claims the team can review today", 5, 50, 20, step=5)
reviewed = sum(c.claim_id in decisions for c in claims[:capacity])
col1, col2 = st.columns(2)
col1.metric("Reviewed within today's capacity", f"{reviewed}/{capacity}")
col2.metric("Decisions recorded", len(decisions))

table = pd.DataFrame({
    "Rank": [c.rank for c in claims],
    "Claim": [c.claim_id for c in claims],
    "Indicator": [c.indicator for c in claims],
    "Signals": [", ".join(c.signals) or "none" for c in claims],
    "Decision": [decisions.get(c.claim_id, {}).get("decision", "") for c in claims],
})
st.dataframe(
    table.head(capacity), hide_index=True, width="stretch",
    column_config={"Indicator": st.column_config.ProgressColumn(
        "Indicator", min_value=0.0, max_value=1.0, format="percent")},
)
st.caption("The indicator is a sum of hand-set weights, not a probability and not the "
           "XGBoost model. Decisions are kept for this browser session only.")

st.subheader("Open a claim")
first = next_undecided(claims[:capacity], decisions) or claims[0]
ids = [c.claim_id for c in claims[:capacity]]
claim = by_id[st.selectbox(
    "Claim", ids, index=ids.index(first.claim_id) if first.claim_id in ids else 0,
    format_func=lambda i: f"#{by_id[i].rank} — {i}" + (" ✓" if i in decisions else ""),
)]

data = claim.claim_data
st.markdown(
    f"Age {data['age']} · frame {data['frame_price']:.0f} € · lenses {data['lens_price']:.0f} € · "
    f"DPEC {data['dpec_declared']:.2f} / RC {data['rc_declared']:.2f} · "
    f"{DAYS[data['claim_day_of_week']]} · last claim {data['days_since_last_claim']} days ago · "
    f"provider {data['provider_claim_count_30d']} claims in 30 days · "
    f"phone {'valid' if data['phone_number_valid'] else 'invalid'}"
)
with st.expander("Signals and rules", expanded=True):
    report = run_offline_investigation(claim.claim_id, data, "Claim from the review queue.")
    signals = report.split("## Detected signals", 1)[1]
    head, rest = signals.split("## Claim summary", 1)
    rules = rest.split("## Regulatory rule for each signal", 1)[1]
    st.markdown((head + "## Rule for each signal" + rules).replace("## ", "#### "))

with st.form(f"decision_{claim.claim_id}"):
    current = decisions.get(claim.claim_id, {})
    choice = st.radio("Decision", DECISIONS, horizontal=True,
                      index=DECISIONS.index(current["decision"]) if current else None)
    note = st.text_input("Note (optional)", value=current.get("note", ""), max_chars=300)
    if st.form_submit_button("Record the decision"):
        if choice is None:
            st.error("Choose a decision first.")
        else:
            decisions[claim.claim_id] = {"decision": choice, "note": note}
            st.rerun()

if decisions:
    st.download_button("Download the decisions (CSV)", decisions_csv(claims, decisions),
                       file_name="review_decisions.csv", mime="text/csv")

with st.expander("How good is this order?"):
    found, total = labelled_within(claims, capacity)
    st.markdown(
        f"The generator marked {total} of the {BATCH_SIZE} claims as fraudulent. "
        f"Reviewing the first {capacity} finds **{found:.1f}** of them; a random order would "
        f"find {total * capacity / BATCH_SIZE:.1f} on average. These labels are synthetic, "
        "and the indicator was written by hand for the demo: on real Medicare data, see the "
        "other page."
    )
