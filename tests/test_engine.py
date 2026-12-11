"""Metrics, optimizers, fallbacks, and the offline CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from analyze import BOOK_ORDER, main
from optimizer import (
    GroupConstraint,
    _diversification_ratio,
    black_litterman_posterior,
    hierarchical_risk_parity,
    normalize_views,
    optimize_black_litterman,
    optimize_max_diversification,
    optimize_max_sharpe,
    optimize_min_cvar,
    optimize_min_volatility,
    optimize_risk_parity,
    project_weights,
    risk_contributions,
)
from portfolio_engine import (
    PRESET_FILES,
    STARTER_PATH,
    TRADING_DAYS,
    resolve_portfolio_path,
    annualized_mean,
    annualized_volatility,
    calmar_ratio,
    cagr_from_returns,
    diversification_ratio_from_vols,
    fetch_market,
    historical_cvar,
    historical_var,
    load_portfolio,
    max_drawdown,
    parametric_var,
    parametric_var_scaled,
    performance_stats,
    regression_vs_benchmark,
    sharpe_ratio,
    sortino_ratio,
    to_base,
)

ROOT = Path(__file__).resolve().parents[1]


def test_starter_book_sums_and_sleeves():
    spec = load_portfolio(STARTER_PATH)
    assert spec.name == "christy"
    assert spec.capital == 10_000_000
    assert spec.as_of == "2026-12-04"
    assert spec.benchmark.ticker == "SWDA.MI"
    assert spec.benchmark.fallbacks == ["IWDA.AS", "URTH"]
    assert abs(sum(holding.weight for holding in spec.holdings) - 1) < 1e-8
    sleeves = {}
    for holding in spec.holdings:
        sleeves[holding.asset_class] = sleeves.get(holding.asset_class, 0.0) + holding.weight
    assert sleeves["Equity"] == pytest.approx(0.52, abs=1e-8)
    assert sleeves["Commodity"] == pytest.approx(0.18, abs=1e-8)
    assert sleeves["Fixed Income"] == pytest.approx(0.22, abs=1e-8)
    assert sleeves["Crypto"] == pytest.approx(0.08, abs=1e-8)
    gold = spec.holding_map()["SGLD.MI"]
    assert gold.fallbacks == ["IGLN.L", "GLD"]
    christy = load_portfolio(PRESET_FILES["christy"])
    assert christy.name == "christy"
    assert [holding.ticker for holding in christy.holdings] == [holding.ticker for holding in spec.holdings]
    assert [holding.weight for holding in christy.holdings] == pytest.approx(
        [holding.weight for holding in spec.holdings]
    )


def test_finale_book_sums_and_sleeves():
    spec = load_portfolio(PRESET_FILES["finale"])
    assert spec.name == "finale"
    assert spec.capital == 10_000_000
    assert spec.as_of == "2026-12-04"
    assert spec.benchmark.ticker == "SWDA.MI"
    assert abs(sum(holding.weight for holding in spec.holdings) - 1) < 1e-8
    sleeves = {}
    for holding in spec.holdings:
        sleeves[holding.asset_class] = sleeves.get(holding.asset_class, 0.0) + holding.weight
    assert sleeves["Equity"] == pytest.approx(0.62)
    assert sleeves["Fixed Income"] == pytest.approx(0.13)
    assert sleeves["Commodity"] == pytest.approx(0.16)
    assert sleeves["Crypto"] == pytest.approx(0.09)
    mapped = spec.holding_map()
    assert mapped["ROP.SW"].name == "Roche"
    assert mapped["ROP.SW"].currency == "CHF"
    assert mapped["ROP.SW"].fallbacks == ["RHHBY"]
    assert mapped["ROP.SW"].weight == pytest.approx(0.0175)
    assert mapped["8PSB.DE"].fallbacks == ["SSLV.L", "SLV"]
    assert mapped["8PSB.DE"].weight == pytest.approx(0.03)
    assert mapped["OVER.MI"].fallbacks == ["BCFQ.DE"]
    assert mapped["OVER.MI"].weight == pytest.approx(0.03)
    assert mapped["000660.KS"].currency == "KRW"
    assert mapped["000660.KS"].weight == pytest.approx(0.0125)
    assert mapped["BTC-USD"].weight == pytest.approx(0.065)
    assert mapped["ETH-USD"].weight == pytest.approx(0.025)
    assert mapped["SGLD.MI"].weight == pytest.approx(0.09)
    assert mapped["TSM"].fallbacks == ["2330.TW"]
    assert mapped["INFY"].fallbacks == ["INFY.NS"]
    assert mapped["HDB"].fallbacks == ["HDFCBANK.NS"]
    assert mapped["AZN"].fallbacks == ["AZN.L"]
    assert "ROG.SW" not in mapped


def test_preset_paths_resolve():
    assert resolve_portfolio_path(None, None) == PRESET_FILES["christy"]
    assert resolve_portfolio_path("christy", None) == PRESET_FILES["christy"]
    assert resolve_portfolio_path("finale", None) == PRESET_FILES["finale"]
    assert resolve_portfolio_path(None, "presets/finale.json") == Path("presets/finale.json")
    with pytest.raises(ValueError):
        resolve_portfolio_path("finale", "presets/finale.json")


def test_sources_omit_the_retired_tool_name():
    root = Path(__file__).resolve().parents[1]
    skip = {".git", "__pycache__", ".pytest_cache", "output", ".venv", "venv"}
    banned = "wit" + "zard"
    hits = []
    for path in root.rglob("*"):
        if any(part in skip for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".json", ".toml", ".txt"}:
            continue
        if banned in path.read_text(encoding="utf-8", errors="ignore").lower():
            hits.append(path.relative_to(root).as_posix())
    assert hits == []


def test_annualized_moments_and_sharpe():
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(0.0004, 0.01, 500))
    assert annualized_mean(series) == pytest.approx(float(series.mean() * 252))
    assert annualized_volatility(series) == pytest.approx(float(series.std(ddof=1) * np.sqrt(252)))
    risk_free = 0.025
    expected = (float(series.mean() * 252) - risk_free) / float(series.std(ddof=1) * np.sqrt(252))
    assert sharpe_ratio(series, risk_free) == pytest.approx(expected)
    assert sharpe_ratio(series, 0.05) < sharpe_ratio(series, 0.0)


def test_sortino_uses_full_sample_downside():
    series = pd.Series([0.02, -0.01, 0.03, -0.04, 0.01])
    downside = np.sqrt(np.mean(np.minimum(series.to_numpy(), 0.0) ** 2)) * np.sqrt(252)
    expected = float(series.mean() * 252) / downside
    assert sortino_ratio(series, 0.0) == pytest.approx(expected)


def test_var_cvar_and_scaled_horizon():
    series = pd.Series(np.linspace(-0.05, 0.08, 200))
    quantile = float(np.quantile(series.to_numpy(), 0.05))
    assert historical_var(series) == pytest.approx(-quantile)
    tail = series.to_numpy()[series.to_numpy() <= quantile + 1e-15]
    assert historical_cvar(series) == pytest.approx(-tail.mean())
    assert historical_cvar(series) >= historical_var(series) - 1e-12
    mu, sigma = float(series.mean()), float(series.std(ddof=1))
    z = float(norm.ppf(0.05))
    assert parametric_var(series) == pytest.approx(-(mu + z * sigma))
    assert parametric_var_scaled(series, 5) == pytest.approx(-((mu * 5) + z * sigma * np.sqrt(5)))


def test_diversification_ratio_formula():
    weights = np.array([0.5, 0.5])
    vols = np.array([0.20, 0.30])
    assert diversification_ratio_from_vols(weights, vols, 0.18) == pytest.approx(0.25 / 0.18)


def test_beta_alpha_and_drawdown():
    bench = pd.Series(np.linspace(-0.02, 0.02, 200))
    port = 0.001 + 1.2 * bench
    stats = regression_vs_benchmark(port, bench, risk_free_rate=0.0)
    assert stats["beta"] == pytest.approx(1.2)
    assert stats["alpha"] == pytest.approx(0.001 * 252)
    assert stats["r_squared"] == pytest.approx(1.0, abs=1e-8)
    wealth = pd.Series([100.0, 120.0, 90.0, 95.0, 130.0])
    drawdown = max_drawdown(wealth)
    assert drawdown["max_drawdown"] == pytest.approx(-0.25)
    assert calmar_ratio(0.10, -0.25) == pytest.approx(0.4)
    growth = pd.Series(np.full(TRADING_DAYS, 0.001))
    assert cagr_from_returns(growth) == pytest.approx((1.001) ** TRADING_DAYS - 1)


def test_cagr_in_performance_stats_matches_definition():
    index = pd.bdate_range("2024-01-01", periods=60)
    series = pd.Series(np.full(60, 0.001), index=index)
    bench = series * 0
    stats = performance_stats(series, 0.025, bench)
    assert stats["cagr"] == pytest.approx(cagr_from_returns(series))
    assert stats["var_95_1w_parametric"] == pytest.approx(parametric_var_scaled(series, 5))


def test_fx_inverse_and_pence():
    dates = pd.bdate_range("2024-01-01", periods=5)
    usd = pd.Series([125.0] * 5, index=dates)
    eur = to_base(usd, "USD", "EUR", {"EURUSD=X": pd.Series(1.25, index=dates)})
    assert eur.iloc[0] == pytest.approx(100.0)
    direct = to_base(usd, "USD", "EUR", {"USDEUR=X": pd.Series(0.8, index=dates), "EURUSD=X": pd.Series(1.25, index=dates)})
    assert direct.iloc[0] == pytest.approx(100.0)
    pence = pd.Series([10_000.0] * 5, index=dates)
    converted = to_base(pence, "GBp", "EUR", {"GBPEUR=X": pd.Series(1.2, index=dates)})
    assert converted.iloc[0] == pytest.approx(120.0)


def test_ticker_and_benchmark_fallback():
    dates = pd.bdate_range("2024-01-01", periods=40)
    spec = load_portfolio(STARTER_PATH)
    spec.holdings = [holding for holding in spec.holdings if holding.ticker in {"SGLD.MI", "SU.PA"}]
    spec.holdings[0].weight = 0.5
    spec.holdings[1].weight = 0.5

    def downloader(tickers, start, end):
        frames = {}
        if "GLD" in tickers:
            frames["GLD"] = pd.Series(np.linspace(100, 140, len(dates)), index=dates)
        if "SU.PA" in tickers:
            frames["SU.PA"] = pd.Series(np.linspace(50, 70, len(dates)), index=dates)
        if "URTH" in tickers:
            frames["URTH"] = pd.Series(np.linspace(80, 100, len(dates)), index=dates)
        if "EURUSD=X" in tickers:
            frames["EURUSD=X"] = pd.Series(1.25, index=dates)
        return frames

    market = fetch_market(spec, downloader=downloader, info_fn=lambda ticker: {}, min_points=20)
    assert market.resolved_tickers["SGLD.MI"] == "GLD"
    assert market.resolved_benchmark == "URTH"
    assert market.prices["SGLD.MI"].iloc[0] == pytest.approx(80.0)
    assert market.prices["SU.PA"].iloc[0] == pytest.approx(50.0)
    assert market.benchmark.iloc[0] == pytest.approx(64.0)


def _two_asset_frame():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2020-01-01", periods=900)
    low = rng.normal(0.04 / 252, 0.10 / np.sqrt(252), len(index))
    high = rng.normal(0.04 / 252, 0.20 / np.sqrt(252), len(index))
    return pd.DataFrame({"LOW": low, "HIGH": high}, index=index)


def test_max_sharpe_matches_grid_and_min_vol_prefers_calm_asset():
    returns = _two_asset_frame()
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    weights, ok, _message = optimize_max_sharpe(returns, 0.025, bounds, [])
    assert ok
    best_weight, best_sharpe = 0.0, -1e9
    for share in np.linspace(0, 1, 51):
        trial = np.array([share, 1 - share])
        score = sharpe_ratio(pd.Series(returns.to_numpy() @ trial, index=returns.index), 0.025)
        if score > best_sharpe:
            best_sharpe = score
            best_weight = share
    assert weights[0] == pytest.approx(best_weight, abs=0.04)
    calm, _ok, _message = optimize_min_volatility(returns, bounds, [])
    assert calm[0] > calm[1]


def test_min_cvar_avoids_the_crash_asset_and_respects_a_class_cap():
    scenarios = pd.DataFrame({"SAFE": [0.01, 0.01, 0.01], "CRASH": [0.05, 0.05, -0.20]})
    weights, ok, _message = optimize_min_cvar(scenarios, [(0, 1), (0, 1)], [], alpha=2 / 3)
    assert ok
    assert weights[0] == pytest.approx(1.0, abs=1e-6)
    assert weights[1] == pytest.approx(0.0, abs=1e-6)

    rng = np.random.default_rng(2)
    index = pd.bdate_range("2021-01-01", periods=500)
    frame = pd.DataFrame(
        {
            "E1": rng.normal(0.18 / 252, 0.10 / np.sqrt(252), len(index)),
            "E2": rng.normal(0.02 / 252, 0.30 / np.sqrt(252), len(index)),
            "BOND": rng.normal(0.03 / 252, 0.02 / np.sqrt(252), len(index)),
        },
        index=index,
    )
    groups = [GroupConstraint("Equity", (0, 1), 0.0, 0.25)]
    capped, ok, _message = optimize_max_sharpe(frame, 0.025, [(0, 1), (0, 1), (0, 1)], groups, seed=2)
    assert ok
    assert capped[0] + capped[1] == pytest.approx(0.25, abs=0.02)
    assert abs(capped.sum() - 1) < 1e-6


def test_risk_parity_balances_variance_contributions():
    returns = _two_asset_frame()
    weights, ok, _message = optimize_risk_parity(returns, [(0, 1), (0, 1)], [], seed=1)
    assert ok
    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] == pytest.approx(2 / 3, abs=0.08)
    shares = risk_contributions(returns, pd.Series(weights, index=returns.columns))
    assert shares["risk_share"].iloc[0] == pytest.approx(shares["risk_share"].iloc[1], abs=0.06)


def test_hrp_is_long_only_and_downweights_the_volatile_asset():
    returns = _two_asset_frame()
    first = hierarchical_risk_parity(returns)
    second = hierarchical_risk_parity(returns)
    assert first.sum() == pytest.approx(1.0)
    assert (first >= -1e-10).all()
    assert first["LOW"] > first["HIGH"]
    pd.testing.assert_series_equal(first, second)


def test_max_diversification_beats_equal_weight():
    returns = _two_asset_frame()
    weights, ok, _message = optimize_max_diversification(returns, [(0, 1), (0, 1)], [], seed=1)
    assert ok
    cov = returns.cov().to_numpy(dtype=float)
    sigma = returns.std(ddof=1).to_numpy(dtype=float)
    equal = np.array([0.5, 0.5])
    assert _diversification_ratio(weights, cov, sigma) >= _diversification_ratio(equal, cov, sigma) - 1e-4


def test_black_litterman_prior_and_absolute_view():
    returns = _two_asset_frame()
    equilibrium = np.array([0.5, 0.5])
    prior, note = black_litterman_posterior(returns, equilibrium, [], 0.025)
    assert "prior only" in note
    views = [{"ticker": "LOW", "view": "absolute", "expected_return": 0.50, "confidence": 0.99}]
    posterior, view_note = black_litterman_posterior(returns, equilibrium, views, 0.025)
    assert posterior[0] > prior[0] + 0.05
    assert "1 view" in view_note
    plain, plain_ok, _message = optimize_black_litterman(returns, 0.025, [(0, 1), (0, 1)], [], equilibrium, [])
    tilted, tilted_ok, _message = optimize_black_litterman(returns, 0.025, [(0, 1), (0, 1)], [], equilibrium, views)
    assert plain_ok and tilted_ok
    assert tilted[0] > plain[0]


def test_relative_view_matrix_and_projection():
    pick, query, confidence, notes = normalize_views(
        [{"ticker": "LOW", "view": "relative", "relative_ticker": "HIGH", "expected_return": 0.05, "confidence": 0.5}],
        ["LOW", "HIGH"],
    )
    assert notes == []
    assert pick.tolist() == [[1.0, -1.0]]
    assert query[0] == pytest.approx(0.05)
    assert confidence[0] == pytest.approx(0.5)
    projected = project_weights(np.array([0.8, 0.2, 0.0]), [(0, 1), (0, 1), (0, 1)], [GroupConstraint("E", (0, 1), 0.0, 0.3)])
    assert projected is not None
    assert projected.sum() == pytest.approx(1.0)
    assert projected[0] + projected[1] == pytest.approx(0.3, abs=1e-5)


def test_modules_import_and_offline_cli(tmp_path):
    import app
    import charts
    import storage

    assert callable(app.main)
    assert "risk_contribution" in charts.CHART_NAMES
    assert hasattr(storage, "ensure_seeded")
    output = tmp_path / "out"
    code = main(
        [
            "--offline",
            "--output",
            str(output),
            "--paths",
            "80",
            "--years",
            "3",
            "--frontier-points",
            "6",
            "--book",
            "risk_parity",
        ]
    )
    assert code == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for key, _label in BOOK_ORDER:
        assert key in summary["portfolios"]
        assert summary["portfolios"][key]["stats"]["volatility"] is not None
    assert summary["name"] == "christy"
    assert summary["frontier_points"] >= 3
    for name in charts.CHART_NAMES:
        blob = (output / f"{name}.png").read_bytes()
        assert blob[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(blob) > 2000
    finale_out = tmp_path / "finale"
    finale_code = main(
        [
            "--preset",
            "finale",
            "--offline",
            "--output",
            str(finale_out),
            "--paths",
            "40",
            "--years",
            "3",
            "--frontier-points",
            "4",
            "--book",
            "thesis",
        ]
    )
    assert finale_code == 0
    finale = json.loads((finale_out / "summary.json").read_text(encoding="utf-8"))
    assert finale["name"] == "finale"
    tickers = {row["ticker"] for row in finale["holdings"]}
    assert {"ROP.SW", "8PSB.DE", "OVER.MI", "000660.KS", "BTC-USD"} <= tickers
    file_code = main(
        [
            "--portfolio",
            str(PRESET_FILES["finale"]),
            "--offline",
            "--output",
            str(tmp_path / "finale-file"),
            "--paths",
            "20",
            "--years",
            "3",
            "--frontier-points",
            "3",
        ]
    )
    assert file_code == 0
    with pytest.raises(SystemExit):
        main(["--preset", "christy", "--portfolio", str(PRESET_FILES["christy"]), "--offline"])
