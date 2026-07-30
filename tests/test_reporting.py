import pytest

pytest.importorskip("fpdf")

from src.reporting.pdf_export import _sanitize_for_pdf, generate_report_pdf


def test_sanitize_for_pdf_replaces_common_typographic_characters():
    text = "Montant élevé — contrôle • coût 120€"

    sanitized = _sanitize_for_pdf(text)

    assert "—" not in sanitized
    assert "•" not in sanitized
    assert "€" not in sanitized
    assert "EUR" in sanitized


def test_generate_report_pdf_returns_pdf_bytes():
    report = """# Synthese

## Score
- Risque élevé — contrôle recommandé
"""

    pdf_bytes = generate_report_pdf("CLAIM-42", report)

    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500
