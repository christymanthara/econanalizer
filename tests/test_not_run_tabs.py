"""Before a run, every results tab states that the analysis has not been run."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import app


def test_every_results_tab_reports_analysis_not_run(monkeypatch, tmp_path):
    monkeypatch.setenv("PORTFOLIO_DB", str(tmp_path / "portfolio_store.db"))
    monkeypatch.delenv("READONLY", raising=False)
    monkeypatch.delenv("READ_ONLY", raising=False)
    monkeypatch.delenv("PORTFOLIO_AUTORUN", raising=False)
    page = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=120)
    page.run()
    assert not page.exception
    matching = [element for element in page.info if "Analysis has not been run yet" in element.value]
    assert len(matching) == 6
