"""SQLite portfolio store: seed, save, load, update, list, delete."""

from __future__ import annotations

import pytest

from portfolio_engine import STARTER_PATH
import storage


def test_seed_save_update_list_and_delete(tmp_path):
    db = tmp_path / "portfolio_store.db"
    seeded = storage.ensure_seeded(db, STARTER_PATH)
    assert seeded["name"] == storage.STARTER_NAME
    assert seeded["is_starter"] is True
    assert seeded["capital"] == 10_000_000
    assert abs(sum(row["weight_pct"] for row in seeded["holdings"]) - 100) < 1e-6
    again = storage.ensure_seeded(db, STARTER_PATH)
    assert again["id"] == seeded["id"]

    copy = dict(seeded)
    copy["name"] = "Satellite book"
    copy["description"] = "A second book"
    copy["capital"] = 2_000_000
    copy["is_starter"] = 0
    copy["views"] = [{"ticker": "V", "view": "absolute", "expected_return_pct": 8, "confidence_pct": 40}]
    saved = storage.save_portfolio(db, copy)
    assert saved["capital"] == 2_000_000
    assert saved["is_starter"] is False
    assert saved["views"][0]["ticker"] == "V"

    saved["capital"] = 3_500_000
    updated = storage.save_portfolio(db, saved)
    assert updated["capital"] == 3_500_000
    assert storage.load_portfolio_record(db, "Satellite book")["capital"] == 3_500_000

    names = [row["name"] for row in storage.list_portfolios(db)]
    assert names[:2] == ["christy", "finale"]
    assert "Satellite book" in names

    run_id = storage.save_run(db, "Satellite book", {"note": "snapshot"})
    assert run_id == 1
    assert len(storage.list_runs(db, "Satellite book")) == 1

    with pytest.raises(storage.ProtectedPortfolio):
        storage.delete_portfolio(db, "christy")
    with pytest.raises(storage.ProtectedPortfolio):
        storage.delete_portfolio(db, "finale")
    storage.delete_portfolio(db, "Satellite book")
    assert "Satellite book" not in [row["name"] for row in storage.list_portfolios(db)]
    with pytest.raises(KeyError):
        storage.load_portfolio_record(db, "Satellite book")

    finale = storage.load_portfolio_record(db, "finale")
    finale["capital"] = 4_000_000
    storage.save_portfolio(db, finale)
    reset = storage.reset_preset(db, "finale")
    assert reset["is_starter"] is True
    assert reset["name"] == "finale"
    assert reset["capital"] == 10_000_000
    christy = storage.reset_starter(db, STARTER_PATH)
    assert christy["is_starter"] is True
    assert christy["name"] == "christy"
    assert [row["name"] for row in storage.list_portfolios(db)] == ["christy", "finale"]


def test_legacy_starter_is_renamed_and_finale_is_added(tmp_path):
    db = tmp_path / "portfolio_store.db"
    storage.init_db(db)
    legacy = storage.builtin_record("christy")
    legacy["name"] = storage.LEGACY_STARTER_NAME
    legacy["capital"] = 9_500_000
    legacy["description"] = "Edited mandate"
    storage.save_portfolio(db, legacy)
    run_id = storage.save_run(db, storage.LEGACY_STARTER_NAME, {"note": "kept"})
    seeded = storage.ensure_seeded(db)
    assert seeded["name"] == "christy"
    assert seeded["capital"] == 9_500_000
    assert seeded["description"] == "Edited mandate"
    assert seeded["is_starter"] is True
    assert [row["name"] for row in storage.list_portfolios(db)] == ["christy", "finale"]
    assert storage.list_runs(db, "christy")[0]["id"] == run_id
    finale = storage.load_portfolio_record(db, "finale")
    assert finale["capital"] == 10_000_000
    assert abs(sum(row["weight_pct"] for row in finale["holdings"]) - 100) < 1e-6
    again = storage.ensure_seeded(db)
    assert again["id"] == seeded["id"]
    assert [row["name"] for row in storage.list_portfolios(db)] == ["christy", "finale"]


def test_legacy_row_is_dropped_when_christy_already_exists(tmp_path):
    db = tmp_path / "portfolio_store.db"
    storage.init_db(db)
    christy = storage.builtin_record("christy")
    christy["capital"] = 8_000_000
    storage.save_portfolio(db, christy)
    legacy = storage.builtin_record("christy")
    legacy["name"] = storage.LEGACY_STARTER_NAME
    storage.save_portfolio(db, legacy)
    storage.save_run(db, storage.LEGACY_STARTER_NAME, {"note": "move"})
    storage.ensure_seeded(db)
    names = [row["name"] for row in storage.list_portfolios(db)]
    assert names == ["christy", "finale"]
    assert storage.load_portfolio_record(db, "christy")["capital"] == 8_000_000
    assert len(storage.list_runs(db, "christy")) == 1
