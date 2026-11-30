"""
Démo Streamlit : un enquêteur soumet un dossier de sinistre et obtient un
rapport d'investigation généré par l'agent FraudScope AI.
"""

import importlib.util
import sys
from pathlib import Path

import streamlit as st

# Racine du dépôt dans le chemin d'import, quel que soit le dossier de lancement
# (Streamlit Community Cloud lance le script depuis la racine du dépôt).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.mode import llm_configured, should_use_offline_mode
from src.agent.offline import run_offline_investigation
from src.reporting.pdf_export import generate_report_pdf

# La démo en ligne n'installe que les dépendances offline (streamlit_app/requirements.txt) :
# le mode Agent LLM n'est proposé que si LangGraph et LangChain sont installés.
AGENT_AVAILABLE = all(importlib.util.find_spec(m) for m in ("langgraph", "langchain_core", "mlflow"))

st.set_page_config(page_title="FraudScope AI", page_icon="🔍", layout="centered")

st.title("🔍 FraudScope AI")
st.caption("Assistant d'investigation de fraude assurance santé — démo sur données synthétiques")

if not AGENT_AVAILABLE:
    st.info(
        "Démo en ligne en mode offline : score heuristique de démonstration, recherche "
        "réglementaire BM25 et rapport déterministe, sans LLM ni service externe. "
        "Le mode agent (LangGraph, scoring XGBoost, Qdrant) se lance en local : voir le "
        "[dépôt GitHub](https://github.com/sumarc183-design/fraudscope-ai)."
    )

with st.form("claim_form"):
    modes = ["Démo offline", "Agent LLM"] if AGENT_AVAILABLE else ["Démo offline"]
    mode = st.selectbox(
        "Mode d'investigation",
        options=modes,
        index=0 if should_use_offline_mode() or not AGENT_AVAILABLE else 1,
    )
    claim_id = st.text_input("ID du dossier", value="CLAIM-0001")
    claim_summary = st.text_area(
        "Résumé du dossier (contexte libre pour l'agent)",
        value="Réclamation lunettes soumise un dimanche, monture haut de gamme, "
              "prestataire ayant déjà 6 réclamations ce mois-ci.",
    )

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Âge assuré", 5, 100, 35)
        frame_price = st.number_input("Prix monture (€)", 0, 2000, 320)
        lens_price = st.number_input("Prix verres (€)", 0, 2000, 280)
        dpec_declared = st.number_input("DPEC déclaré", 0.0, 10.0, 1.8)
    with col2:
        rc_declared = st.number_input("RC déclaré", 0.0, 10.0, 1.2)
        claim_day_of_week = st.selectbox(
            "Jour de la réclamation", options=list(range(7)),
            format_func=lambda d: ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"][d],
            index=6,
        )
        days_since_last_claim = st.number_input("Jours depuis dernière réclamation", 0, 3650, 15)
        provider_claim_count_30d = st.number_input("Réclamations prestataire (30j)", 0, 100, 6)

    submitted = st.form_submit_button("Lancer l'investigation")

if submitted:
    offline = mode == "Démo offline"
    if not offline and not llm_configured():
        st.error(
            "Le mode Agent LLM demande ANTHROPIC_API_KEY, ou LLM_PROVIDER=ollama "
            "avec Ollama lancé en local."
        )
        st.stop()

    claim_data = {
        "age": age, "frame_price": frame_price, "lens_price": lens_price,
        "dpec_declared": dpec_declared, "rc_declared": rc_declared,
        "claim_day_of_week": claim_day_of_week,
        "days_since_last_claim": days_since_last_claim,
        "provider_claim_count_30d": provider_claim_count_30d,
        "phone_number_valid": 1,
    }
    with st.spinner("Analyse du dossier en cours..."):
        if offline:
            report = run_offline_investigation(claim_id, claim_data, claim_summary)
        else:
            from src.agent.graph import run_investigation

            report = run_investigation(claim_id, claim_data, claim_summary, offline=False)
    st.markdown(report)

    pdf_bytes = generate_report_pdf(claim_id, report)
    st.download_button(
        label="📄 Télécharger le rapport en PDF",
        data=pdf_bytes,
        file_name=f"rapport_investigation_{claim_id}.pdf",
        mime="application/pdf",
    )
