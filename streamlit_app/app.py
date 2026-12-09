"""
Streamlit demo, entry point: the claim investigation, the review queue and the Medicare results.
"""

import sys
from pathlib import Path

import streamlit as st

# Repository root on the import path, whatever the launch folder
# (Streamlit Community Cloud runs the script from the repository root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="FraudScope AI", page_icon="🔍", layout="centered")

st.navigation(
    [
        st.Page("investigation.py", title="Claim investigation", icon="🔍", default=True),
        st.Page("review.py", title="Review queue", icon="📋"),
        st.Page("medicare.py", title="Results on real Medicare data", icon="📊"),
    ],
    position="top",
).run()
