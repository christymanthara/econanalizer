"""The New portfolio button starts an unsaved draft book."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import app


def _boot(monkeypatch, tmp_path):
    monkeypatch.setenv("PORTFOLIO_DB", str(tmp_path / "portfolio_store.db"))
    monkeypatch.delenv("READONLY", raising=False)
    monkeypatch.delenv("READ_ONLY", raising=False)
    monkeypatch.delenv("PORTFOLIO_AUTORUN", raising=False)
    return AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=120)


def test_new_portfolio_starts_a_draft(monkeypatch, tmp_path):
    page = _boot(monkeypatch, tmp_path)
    page.run()
    assert not page.exception
    new_buttons = [button for button in page.button if button.label == "New portfolio"]
    assert len(new_buttons) == 1

    new_buttons[0].set_value(True).run()
    assert not page.exception
    save_name = [box for box in page.text_input if box.key == "save_name"]
    assert save_name and save_name[0].value == "Untitled portfolio"
    assert any("not saved yet" in caption.value for caption in page.caption)


def test_draft_is_hidden_in_readonly_mode(monkeypatch, tmp_path):
    page = _boot(monkeypatch, tmp_path)
    monkeypatch.setenv("READONLY", "true")
    page.run()
    assert not page.exception
    assert "New portfolio" not in [button.label for button in page.button]
    assert not (tmp_path / "absent.db").exists()
