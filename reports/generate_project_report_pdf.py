from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from fpdf import FPDF


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "rapport_fraudscope_ai.md"
OUTPUT = ROOT / "rapport_fraudscope_ai.pdf"


def clean(text: str) -> str:
    replacements = {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


class ProjectReportPDF(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(18, 18, 18)
        self.alias_nb_pages()

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(31, 58, 79)
        self.cell(0, 7, "FraudScope AI - Rapport de projet", border=0, ln=1)
        self.set_draw_color(211, 220, 228)
        self.line(18, 26, 192, 26)
        self.ln(5)

    def footer(self) -> None:
        if self.page_no() == 1:
            return
        self.set_y(-13)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 132, 145)
        self.cell(0, 8, f"Page {self.page_no()}/{{nb}}", align="C")


def markdown_to_blocks(markdown: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    lines = markdown.splitlines()
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(("p", " ".join(paragraph).strip()))
            paragraph.clear()

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush_paragraph()
            blocks.append(("blank", ""))
            continue
        if line.strip() == "---":
            flush_paragraph()
            blocks.append(("hr", ""))
            continue
        if line.startswith("# "):
            flush_paragraph()
            blocks.append(("h1", line[2:].strip()))
            continue
        if line.startswith("## "):
            flush_paragraph()
            blocks.append(("h2", line[3:].strip()))
            continue
        if line.startswith("- "):
            flush_paragraph()
            blocks.append(("li", line[2:].strip()))
            continue
        if line.startswith("|"):
            flush_paragraph()
            blocks.append(("table", line))
            continue
        paragraph.append(line.strip())
    flush_paragraph()
    return blocks


def strip_inline_md(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return clean(text)


def cover(pdf: ProjectReportPDF) -> None:
    pdf.add_page()
    pdf.set_fill_color(31, 58, 79)
    pdf.rect(0, 0, 210, 64, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 26)
    pdf.set_xy(18, 22)
    pdf.cell(0, 12, "FraudScope AI", ln=1)
    pdf.set_font("Helvetica", "", 13)
    pdf.set_x(18)
    pdf.multi_cell(150, 7, clean("Assistant d'investigation de fraude en assurance sante augmente par IA"))

    pdf.set_text_color(31, 58, 79)
    pdf.set_xy(18, 86)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, "Rapport de projet", ln=1)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(55, 65, 81)
    pdf.multi_cell(
        172,
        7,
        clean(
            "Projet portfolio combinant Machine Learning, RAG, agent GenAI, FastAPI, "
            "Streamlit, MLflow, Langfuse et export PDF pour l'analyse de dossiers "
            "suspects en assurance sante optique."
        ),
    )

    pdf.set_y(148)
    pdf.set_fill_color(244, 247, 250)
    pdf.rect(18, 148, 174, 42, "F")
    pdf.set_xy(24, 156)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(31, 58, 79)
    pdf.cell(0, 7, "Informations", ln=1)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(55, 65, 81)
    pdf.set_x(24)
    pdf.cell(0, 7, "Date : 21 juillet 2026", ln=1)
    pdf.set_x(24)
    pdf.cell(0, 7, "Type : Data Science, Machine Learning, GenAI, MLOps/LLMOps", ln=1)
    pdf.set_x(24)
    pdf.cell(0, 7, f"Genere le : {datetime.now().strftime('%d/%m/%Y a %H:%M')}", ln=1)


def render_table(pdf: ProjectReportPDF, rows: list[str]) -> None:
    parsed = [
        [strip_inline_md(cell.strip()) for cell in row.strip().strip("|").split("|")]
        for row in rows
        if not re.match(r"^\|\s*-", row)
    ]
    if not parsed:
        return

    col_count = len(parsed[0])
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    widths = [usable / col_count] * col_count
    pdf.ln(2)
    for idx, row in enumerate(parsed):
        max_lines = 1
        cell_texts = []
        for cell in row:
            text = cell.replace(":---", "").replace("---:", "").replace("---", "")
            cell_texts.append(text)
            max_lines = max(max_lines, max(1, int(len(text) / 24) + 1))
        height = 6 * max_lines
        if pdf.get_y() + height > pdf.page_break_trigger:
            pdf.add_page()
        x = pdf.l_margin
        y = pdf.get_y()
        for c, text in enumerate(cell_texts):
            pdf.set_xy(x, y)
            if idx == 0:
                pdf.set_fill_color(31, 58, 79)
                pdf.set_text_color(255, 255, 255)
                pdf.set_font("Helvetica", "B", 8)
            else:
                pdf.set_fill_color(248, 250, 252 if idx % 2 else 255)
                pdf.set_text_color(45, 55, 72)
                pdf.set_font("Helvetica", "", 8)
            pdf.multi_cell(widths[c], 6, text, border=1, fill=True)
            x += widths[c]
        pdf.set_y(y + height)
    pdf.ln(3)


def render(pdf: ProjectReportPDF, markdown: str) -> None:
    blocks = markdown_to_blocks(markdown)
    pending_table: list[str] = []

    def flush_table() -> None:
        nonlocal pending_table
        if pending_table:
            render_table(pdf, pending_table)
            pending_table = []

    for kind, content in blocks:
        if kind != "table":
            flush_table()
        if kind == "h1":
            if pdf.page_no() == 1:
                pdf.add_page()
            elif pdf.get_y() > 220:
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 16)
            pdf.set_text_color(31, 58, 79)
            pdf.ln(2)
            pdf.multi_cell(0, 9, strip_inline_md(content))
            pdf.set_draw_color(230, 235, 240)
            pdf.line(18, pdf.get_y(), 192, pdf.get_y())
            pdf.ln(4)
        elif kind == "h2":
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(31, 58, 79)
            pdf.ln(1)
            pdf.multi_cell(0, 7, strip_inline_md(content))
        elif kind == "p":
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(45, 55, 72)
            pdf.multi_cell(0, 5.8, strip_inline_md(content))
            pdf.ln(1)
        elif kind == "li":
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(45, 55, 72)
            pdf.set_x(22)
            pdf.multi_cell(0, 5.8, "- " + strip_inline_md(content))
        elif kind == "table":
            pending_table.append(content)
        elif kind == "hr":
            pass
        elif kind == "blank":
            pdf.ln(1)
    flush_table()


def main() -> None:
    markdown = SOURCE.read_text(encoding="utf-8")
    # The cover already carries these title lines, so the body starts at the executive summary.
    body = markdown.split("# Resume executif", 1)
    pdf = ProjectReportPDF()
    cover(pdf)
    render(pdf, "# Resume executif" + body[1] if len(body) == 2 else markdown)
    pdf.output(str(OUTPUT))
    print(OUTPUT)


if __name__ == "__main__":
    main()
