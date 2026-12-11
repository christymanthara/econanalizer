"""READONLY parsing and the in-memory boot path."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import app
import storage


def _clear_flags(monkeypatch):
    monkeypatch.delenv("READONLY", raising=False)
    monkeypatch.delenv("READ_ONLY", raising=False)


def test_readonly_defaults_off_and_accepts_truthy_env(monkeypatch):
    _clear_flags(monkeypatch)
    assert app.readonly_enabled(secrets={}) is False
    for value in ("1", "true", "TRUE", "yes", "Yes"):
        monkeypatch.setenv("READONLY", value)
        assert app.readonly_enabled(secrets={"READONLY": "false"}) is True
    monkeypatch.setenv("READONLY", "false")
    assert app.readonly_enabled(secrets={"READONLY": "true"}) is False
    monkeypatch.setenv("READONLY", "0")
    assert app.readonly_enabled(secrets={}) is False
    monkeypatch.delenv("READONLY")
    monkeypatch.setenv("READ_ONLY", "yes")
    assert app.readonly_enabled(secrets={}) is True


def test_readonly_falls_back_to_secrets(monkeypatch):
    _clear_flags(monkeypatch)
    assert app.readonly_enabled(secrets={"READONLY": "true"}) is True
    assert app.readonly_enabled(secrets={"READ_ONLY": "1"}) is True
    assert app.readonly_enabled(secrets={"READONLY": "no"}) is False

    class MissingSecrets:
        def __contains__(self, key):
            raise RuntimeError("no secrets file")

    assert app.readonly_enabled(secrets=MissingSecrets()) is False


def test_readonly_boot_does_not_create_a_database(tmp_path):
    db = tmp_path / "portfolio_store.db"
    catalog, record = app.session_portfolios(db, readonly=True)
    assert not db.exists()
    assert [row["name"] for row in catalog] == ["christy", "finale"]
    assert record["name"] == "christy"
    assert record["capital"] == 10_000_000
    assert record["holdings"]
    finale = app.load_choice(db, "finale", readonly=True)
    assert finale["name"] == "finale"
    assert not db.exists()
    assert abs(sum(row["weight_pct"] for row in finale["holdings"]) - 100) < 1e-6


def test_readonly_can_list_an_existing_database_without_writing(tmp_path):
    db = tmp_path / "portfolio_store.db"
    storage.ensure_seeded(db)
    storage.save_portfolio(
        db,
        {
            **storage.load_portfolio_record(db, "christy"),
            "name": "Satellite book",
            "is_starter": 0,
            "capital": 2_000_000,
        },
    )
    before = db.read_bytes()
    catalog, record = app.session_portfolios(db, readonly=True)
    assert db.read_bytes() == before
    assert [row["name"] for row in catalog] == ["christy", "finale", "Satellite book"]
    assert record["name"] == "christy"
    assert record["capital"] == 10_000_000
    satellite = app.load_choice(db, "Satellite book", readonly=True)
    assert satellite["capital"] == 2_000_000
    assert db.read_bytes() == before


def test_readonly_ignores_a_legacy_database_without_writing(tmp_path):
    db = tmp_path / "portfolio_store.db"
    storage.init_db(db)
    legacy = storage.builtin_record("christy")
    legacy["name"] = storage.LEGACY_STARTER_NAME
    legacy["capital"] = 7_000_000
    storage.save_portfolio(db, legacy)
    before = db.read_bytes()
    catalog, record = app.session_portfolios(db, readonly=True)
    assert db.read_bytes() == before
    assert [row["name"] for row in catalog] == ["christy", "finale"]
    assert record["name"] == "christy"
    assert record["capital"] == 10_000_000
    assert storage.load_portfolio_record(db, storage.LEGACY_STARTER_NAME)["capital"] == 7_000_000


def test_writable_boot_seeds_the_database(tmp_path):
    db = tmp_path / "portfolio_store.db"
    catalog, record = app.session_portfolios(db, readonly=False)
    assert db.is_file()
    assert record["name"] == "christy"
    assert record["is_starter"] is True
    assert [row["name"] for row in catalog] == ["christy", "finale"]


def test_readonly_dashboard_hides_write_controls(monkeypatch, tmp_path):
    _clear_flags(monkeypatch)
    monkeypatch.setenv("READONLY", "true")
    monkeypatch.setenv("PORTFOLIO_DB", str(tmp_path / "absent.db"))
    page = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=60)
    page.run()
    assert not page.exception
    labels = [button.label for button in page.button]
    assert "Save" not in labels
    assert "Delete" not in labels
    assert "Reset starter" not in labels
    assert "Reset preset" not in labels
    assert "Add" in labels
    assert "Remove selected" in labels
    assert "Normalize weights to 100%" in labels
    assert "Run analysis" in labels
    assert "Export PNG, JSON, and CSV" in labels
    book = next(box for box in page.selectbox if list(box.options) == ["christy", "finale"])
    assert book.value == "christy"
    page = book.set_value("finale").run()
    assert not page.exception
    assert page.session_state["active_name"] == "finale"
    tickers = set(page.session_state["editor_df"]["ticker"].astype(str))
    assert {"ROP.SW", "OVER.MI", "8PSB.DE", "000660.KS"} <= tickers
    assert not (tmp_path / "absent.db").exists()
