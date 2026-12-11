"""Every displayed metric carries a plain-language tooltip."""

from __future__ import annotations

from analyze import build_report
from portfolio_engine import STARTER_PATH, load_portfolio, synthetic_market

import app


def _comparison_columns() -> set[str]:
    spec = load_portfolio(STARTER_PATH)
    market = synthetic_market(spec)
    report = build_report(spec, market, mc_paths=200, mc_years=3, frontier_points=5, views=None, bl_prior="thesis")
    return set(app.comparison_frame(report).columns) - {"Book"}


def test_metric_help_covers_every_comparison_column():
    assert set(app.METRIC_HELP) == _comparison_columns()


def test_metric_help_text_is_not_empty():
    assert all(text.strip() for text in app.METRIC_HELP.values())
