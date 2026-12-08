"""Smoke tests of the online demo: the form, the report and the PDF, then the Medicare page."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app" / "app.py")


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


def test_medicare_page_shows_the_published_report():
    report = json.loads((ROOT / "reports" / "medicare_benchmark.json").read_text(encoding="utf-8"))
    test = report["final_test"]
    model = test["results"][report["development"]["selected"]]
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page("medicare.py").run()
    assert not at.exception

    assert [metric.value for metric in at.metric] == [
        f"{test['practitioners']:,}", str(test["positives"]), f"{model['auc']['value']:.3f}",
    ]
    assert "not an accusation" in at.warning[0].value

    at.radio[0].set_value(0.01).run()
    assert not at.exception
    assert f"{model['capture'][0]['claims_investigated']:,} practitioners" in at.warning[0].value
