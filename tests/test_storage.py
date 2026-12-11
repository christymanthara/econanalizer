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
    assert names[0] == storage.STARTER_NAME
    assert "Satellite book" in names

    run_id = storage.save_run(db, "Satellite book", {"note": "snapshot"})
    assert run_id == 1
    assert len(storage.list_runs(db, "Satellite book")) == 1

    with pytest.raises(storage.ProtectedPortfolio):
        storage.delete_portfolio(db, storage.STARTER_NAME)
    storage.delete_portfolio(db, "Satellite book")
    assert "Satellite book" not in [row["name"] for row in storage.list_portfolios(db)]
    with pytest.raises(KeyError):
        storage.load_portfolio_record(db, "Satellite book")

    reset = storage.reset_starter(db, STARTER_PATH)
    assert reset["is_starter"] is True
    assert reset["name"] == storage.STARTER_NAME
    assert len(storage.list_portfolios(db)) == 1
