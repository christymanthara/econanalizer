"""Ticker search helpers: option building, asset-class mapping, failure paths."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import app


def test_quote_search_options_build_labels_and_values():
    quotes = [
        {
            "symbol": "MSFT",
            "shortname": "Microsoft Corporation",
            "exchange": "NMS",
            "exchDisp": "NASDAQ",
            "quoteType": "EQUITY",
            "currency": None,
        },
        {"symbol": "", "shortname": "broken row without a symbol"},
        {"symbol": "GLD", "longname": "SPDR Gold Shares", "quoteType": "ETF"},
    ]
    options = app.quote_search_options(quotes)
    assert len(options) == 2
    label, value = options[0]
    assert label.startswith("MSFT — Microsoft Corporation")
    assert "NASDAQ" in label
    assert value == {"symbol": "MSFT", "name": "Microsoft Corporation", "quote_type": "EQUITY"}
    assert options[1][1]["name"] == "SPDR Gold Shares"


def test_asset_class_for_quote_type():
    assert app.asset_class_for_quote_type("EQUITY") == "Equity"
    assert app.asset_class_for_quote_type("etf") == "Equity"
    assert app.asset_class_for_quote_type(" CRYPTOCURRENCY ") == "Crypto"
    assert app.asset_class_for_quote_type("BOND") == "Fixed Income"
    assert app.asset_class_for_quote_type("FUTURE") == ""
    assert app.asset_class_for_quote_type(None) == ""


def test_blank_query_searches_nothing():
    assert app.yahoo_symbol_search("   ") == []


def test_search_failure_returns_empty(monkeypatch):
    import yfinance as yf

    class Boom:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("network down")

    monkeypatch.setattr(yf, "Search", Boom)
    assert app.yahoo_symbol_search("MSFT") == []


def test_picking_a_suggestion_fills_ticker_name_and_class(monkeypatch, tmp_path):
    """A searchbox pick must land in the Add form, including under READONLY.

    The form widgets only show those values when they use the same keys the
    pick handler writes (`new_ticker`, `new_name`, `new_class`). Read-only
    mode still offers Add and still must not create the database. After Add,
    the searchbox session entry is dropped so that suggestion is not applied again.
    """
    monkeypatch.delenv("READONLY", raising=False)
    monkeypatch.delenv("READ_ONLY", raising=False)
    monkeypatch.delenv("PORTFOLIO_OFFLINE", raising=False)
    monkeypatch.setenv("READONLY", "true")
    monkeypatch.setenv("PORTFOLIO_DB", str(tmp_path / "absent.db"))
    monkeypatch.setattr(app, "enrich_metadata", lambda rows: rows)

    import streamlit as st
    import streamlit_searchbox

    pick = {"symbol": "MSFT", "name": "Microsoft Corporation", "quote_type": "EQUITY"}

    def fake_searchbox(*_args, **kwargs):
        # Mirror streamlit-searchbox: remember the selection until the app
        # deletes the widget key, then return nothing.
        key = kwargs.get("key", app.TICKER_SEARCH_KEY)
        current = st.session_state.get(key)
        if isinstance(current, dict) and "result" in current:
            return current["result"]
        if not st.session_state.get("_search_submitted"):
            st.session_state._search_submitted = True
            st.session_state[key] = {"result": pick}
            return pick
        return None

    monkeypatch.setattr(streamlit_searchbox, "st_searchbox", fake_searchbox)
    page = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=60)
    page.run()
    assert not page.exception

    ticker = next(widget for widget in page.text_input if widget.label == "Ticker")
    name = next(widget for widget in page.text_input if widget.label == "Name")
    asset_class = next(widget for widget in page.selectbox if widget.label == "Asset class")
    assert ticker.value == "MSFT"
    assert name.value == "Microsoft Corporation"
    assert asset_class.value == "Equity"
    assert page.session_state["new_ticker"] == "MSFT"
    assert page.session_state["new_name"] == "Microsoft Corporation"

    labels = [button.label for button in page.button]
    assert "Add" in labels
    assert "Save" not in labels
    assert "Delete" not in labels
    assert "Reset preset" not in labels
    assert not (tmp_path / "absent.db").exists()

    page = next(button for button in page.button if button.label == "Add").click().run()
    assert not page.exception
    assert "MSFT" in set(page.session_state["editor_df"]["ticker"].astype(str))
    # The searchbox entry is gone, so a later rerun cannot write the same
    # suggestion back into the form. AppTest does not emulate the browser
    # clear of form widgets on that rerun.
    assert page.session_state.get(app.TICKER_SEARCH_KEY) is None
    assert page.session_state.get("applied_pick_symbol") is None
    assert not (tmp_path / "absent.db").exists()
