"""Ticker search helpers: option building, asset-class mapping, failure paths."""

from __future__ import annotations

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
