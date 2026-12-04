"""Smoke test of the online demo: the form, then the report, then the PDF."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app" / "app.py")


def test_form_submission_produces_report_and_pdf(monkeypatch):
    monkeypatch.setenv("FRAUDSCOPE_MODE", "offline")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception

    at.button[0].click().run()  # the form's submit button, default values
    assert not at.exception

    report = "\n".join(m.value for m in at.markdown)
    assert "Heuristic demo indicator" in report and "not a probability" in report
    assert "Offline demo mode, synthetic data" in report
    assert len(at.get("download_button")) == 1
