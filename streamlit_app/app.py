"""
Démo Streamlit : un enquêteur soumet un dossier de sinistre et obtient un
rapport d'investigation généré par l'agent FraudScope AI.
"""

import os

import streamlit as st

from src.agent.graph import run_investigation, should_use_offline_mode
from src.reporting.pdf_export import generate_report_pdf

st.set_page_config(page_title="FraudScope AI", page_icon="🔍", layout="centered")

st.title("🔍 FraudScope AI")
st.caption("Assistant d'investigation de fraude assurance santé — démo")

with st.form("claim_form"):
    mode = st.selectbox(
        "Mode d'investigation",
        options=["Démo offline", "Agent LLM"],
        index=0 if should_use_offline_mode() else 1,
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
    if not offline and not os.getenv("ANTHROPIC_API_KEY"):
        st.error("La variable ANTHROPIC_API_KEY est requise pour le mode Agent LLM.")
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
        report = run_investigation(claim_id, claim_data, claim_summary, offline=offline)
    st.markdown(report)

    pdf_bytes = generate_report_pdf(claim_id, report)
    st.download_button(
        label="📄 Télécharger le rapport en PDF",
        data=pdf_bytes,
        file_name=f"rapport_investigation_{claim_id}.pdf",
        mime="application/pdf",
    )
