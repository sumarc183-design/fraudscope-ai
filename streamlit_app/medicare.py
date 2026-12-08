"""
Demo page: results of the Medicare benchmark, read from the published report.

Aggregated figures only: no practitioner, no model and no Medicare file is
needed to show this page.
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPORT = Path(__file__).resolve().parent.parent / "reports" / "medicare_benchmark.json"
MODEL_COLOR, BASELINE_COLOR = "#257de0", "#8a8984"
BASELINE_NAMES = {
    "baseline_amount_paid": "Amount paid by Medicare",
    "baseline_specialty_and_amount": "Specialty and amount band",
}

report = json.loads(REPORT.read_text(encoding="utf-8"))
development, test = report["development"], report["final_test"]
selected, best_baseline = development["selected"], development["best_baseline"]
names = {**BASELINE_NAMES, selected: "Model (XGBoost)"}
order = [names[selected], names[best_baseline],
         *[name for key, name in BASELINE_NAMES.items() if key != best_baseline]]
positives = test["positives"]

st.title("📊 Results on real Medicare data")
st.caption("Public US health insurance data, aggregated results: no individual practitioner is shown")
st.markdown(
    "From one year of activity, the model ranks practitioners by their risk of being "
    f"**excluded from Medicare for a fraud-related reason in the next {report['horizon_years']} "
    f"years**. It was trained on {test['trained_on'][0]}-{test['trained_on'][-1]}, then tested "
    f"once on the {test['year']} activity."
)

auc = test["results"][selected]["auc"]
gain = test["auc_gain_over_best_baseline"]
columns = st.columns(3)
columns[0].metric(f"Practitioners ranked ({test['year']})", f"{test['practitioners']:,}")
columns[1].metric("Later excluded for fraud", positives)
columns[2].metric("AUC of the model", f"{auc['value']:.3f}",
                  f"{gain['value']:+.3f} vs best simple rule")

st.subheader("Who is found first?")
capacity = st.radio(
    "Share of practitioners reviewed, highest risk first",
    options=[item["capacity"] for item in test["results"][selected]["capture"]],
    format_func=lambda value: f"{value:.0%}", index=2, horizontal=True,
)
captures = {
    key: next(item for item in result["capture"] if item["capacity"] == capacity)
    for key, result in test["results"].items()
}
found = pd.DataFrame([
    {"Method": names[key], "Share found": item["share_of_frauds_found"],
     "Found": round(item["share_of_frauds_found"] * positives),
     "Is model": key == selected}
    for key, item in captures.items()
])
base = alt.Chart(found).encode(
    y=alt.Y("Method:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
    x=alt.X("Share found:Q", title="Share of the later exclusions found",
            scale=alt.Scale(domain=[0, 0.6]), axis=alt.Axis(format="%", tickCount=4)),
    tooltip=["Method", alt.Tooltip("Share found:Q", format=".1%"), "Found"],
)
bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
    color=alt.condition("datum['Is model']", alt.value(MODEL_COLOR), alt.value(BASELINE_COLOR))
)
labels = base.mark_text(align="left", dx=6, fontSize=13, color=BASELINE_COLOR).encode(
    text=alt.Text("Share found:Q", format=".0%")
)
st.altair_chart((bars + labels).properties(height=170), width="stretch")

model_capture = captures[selected]
st.warning(
    f"**A ranking, not an accusation.** Reviewing {capacity:.0%} means "
    f"{model_capture['claims_investigated']:,} practitioners, of whom about "
    f"{round(model_capture['share_of_frauds_found'] * positives)} are later excluded for fraud: "
    "nearly everyone at the top of the list is not. The score can only order a human review."
)

st.subheader("Is the gain stable over time?")
st.markdown(
    "The model was chosen on three earlier years, each scored with the labels known at the "
    "time. AUC is the chance that a later excluded practitioner is ranked above another one "
    "(0.5 = random)."
)
rows = {names[key]: [*development["results"][key]["auc_by_year"], test["results"][key]["auc"]["value"]]
        for key in (selected, best_baseline)}
years = [*(str(year) for year in development["years"]), f"{test['year']} (final test)"]
st.table(pd.DataFrame(rows, index=years).T.map("{:.3f}".format))
st.caption(
    f"Final test, 95% intervals: AUC {auc['ci95_low']:.3f} to {auc['ci95_high']:.3f}; gain over "
    f"the best simple rule {gain['ci95_low']:+.3f} to {gain['ci95_high']:+.3f}."
)

st.subheader("Limits")
st.markdown(
    "- An exclusion is not the same thing as fraud: it comes years later, and most fraud never "
    "leads to one.\n"
    "- Most rows of the exclusion list have no practitioner number, so some cases are missed.\n"
    f"- The {test['year']} activity was published in 2025: some of the exclusions were already "
    "known by then.\n"
    "- The model scores US practitioners, not claims. **The claim investigation page does not "
    "use it** and still runs on synthetic data.\n"
    "- Names, addresses, states and patient race, sex and income are never read."
)
st.caption(
    "Sources: [CMS, Medicare Physician & Other Practitioners](https://data.cms.gov/"
    "provider-summary-by-type-of-service/medicare-physician-other-practitioners/"
    "medicare-physician-other-practitioners-by-provider) and [HHS-OIG, List of Excluded "
    "Individuals/Entities](https://oig.hhs.gov/exclusions/). Method and code: "
    "[GitHub repository](https://github.com/sumarc183-design/fraudscope-ai)."
)
