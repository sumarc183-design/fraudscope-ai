"""
Convertit un rapport d'investigation (texte/markdown généré par l'agent)
en PDF téléchargeable, pour que l'enquêteur puisse l'archiver ou le
joindre à un dossier.

Utilise fpdf2 plutôt que weasyprint/reportlab : dépendance légère (pas de
binaire système requis), suffisante pour un rapport texte structuré sans
mise en page complexe.
"""

import re
from datetime import datetime, timezone

from fpdf import FPDF
from fpdf.enums import XPos, YPos

# Les polices standard de fpdf2 (Helvetica, non-Unicode) n'acceptent que le
# latin-1. Les caractères français accentués (é, è, à...) sont couverts,
# mais pas certains caractères typographiques Unicode courants (tiret
# cadratin, puces, guillemets courbes) — on les remplace par leur
# équivalent ASCII/latin-1 avant tout rendu.
_UNICODE_REPLACEMENTS = {
    "\u2014": "-",   # — em dash
    "\u2013": "-",   # – en dash
    "\u2022": "-",   # • bullet
    "\u2018": "'",   # ' left single quote
    "\u2019": "'",   # ' right single quote
    "\u201c": '"',   # " left double quote
    "\u201d": '"',   # " right double quote
    "\u2026": "...",  # … ellipsis
    "€": "EUR",  # € absent du latin-1
    " ": " ",  # espace insecable -> espace normal
}


def _sanitize_for_pdf(text: str) -> str:
    for char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(char, replacement)
    # filet de sécurité pour tout autre caractère hors latin-1 non prévu
    return text.encode("latin-1", errors="ignore").decode("latin-1")


class InvestigationReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(
            0,
            10,
            _sanitize_for_pdf("FraudScope AI — Rapport d'investigation"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="C",
        )
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            6,
            _sanitize_for_pdf(
                f"Généré le {datetime.now(timezone.utc).astimezone().strftime('%d/%m/%Y à %H:%M')}"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="C",
        )
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, _sanitize_for_pdf(f"Page {self.page_no()} — Document généré automatiquement, à valider par un enquêteur"), align="C")


def _strip_markdown(text: str) -> list[tuple[str, str]]:
    """
    Découpe le rapport en lignes typées (titre / texte) pour une mise en
    forme minimale dans le PDF, sans dépendre d'un moteur markdown->PDF
    complet.
    """
    lines = []
    for raw_line in text.split("\n"):
        line = _sanitize_for_pdf(raw_line.strip())
        line = line.removeprefix("> ")
        if line.startswith("### "):
            clean = re.sub(r"`([^`]+)`", r"\1", line[4:])
            lines.append(("h3", clean))
        elif line.startswith("## "):
            lines.append(("h2", line[3:]))
        elif line.startswith("# "):
            lines.append(("h1", line[2:]))
        elif line.startswith(("- ", "* ")):
            lines.append(("bullet", line[2:]))
        elif line == "":
            lines.append(("blank", ""))
        else:
            # retire le gras/italique markdown résiduel (**texte**, *texte*)
            clean = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
            clean = re.sub(r"\*(.+?)\*", r"\1", clean)
            clean = re.sub(r"`([^`]+)`", r"\1", clean)
            lines.append(("text", clean))
    return lines


def generate_report_pdf(claim_id: str, report_text: str) -> bytes:
    pdf = InvestigationReportPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        8,
        _sanitize_for_pdf(f"Dossier : {claim_id}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)

    for kind, content in _strip_markdown(report_text):
        pdf.set_x(pdf.l_margin)  # évite la dérive de position X entre appels multi_cell consécutifs
        if kind == "h1":
            pdf.set_font("Helvetica", "B", 13)
            pdf.ln(2)
            pdf.multi_cell(0, 8, content)
        elif kind == "h2":
            pdf.set_font("Helvetica", "B", 11)
            pdf.ln(1)
            pdf.multi_cell(0, 7, content)
        elif kind == "h3":
            if pdf.get_y() + 55 > pdf.h - pdf.b_margin:
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(0, 6, content)
        elif kind == "bullet":
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, f"  -  {content}")
        elif kind == "blank":
            pdf.ln(2)
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, content)

    # fpdf2 renvoie un bytearray avec output() ; on le convertit explicitement
    # en bytes pour que st.download_button (Streamlit) l'accepte tel quel.
    return bytes(pdf.output())
