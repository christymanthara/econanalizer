"""Build the mandate report and run it from the command line.

    python analyze.py
    python analyze.py --preset christy
    python analyze.py --preset finale
    python analyze.py --portfolio presets/finale.json --as-of 2026-12-04
    python analyze.py --offline
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from charts import export_plotly_pngs, export_pngs
from optimizer import (
    efficient_frontier,
    groups_and_bounds,
    optimize_black_litterman,
    optimize_hrp,
    optimize_max_diversification,
    optimize_max_sharpe,
    optimize_min_cvar,
    optimize_min_volatility,
    optimize_risk_parity,
)
from portfolio_engine import (
    BUILTIN_PRESETS,
    CONVENTIONS,
    TRADING_DAYS,
    BookResult,
    MarketData,
    PortfolioSpec,
    asset_cagr_table,
    constraint_notes,
    fetch_market,
    group_breakdown,
    load_portfolio,
    monte_carlo_paths,
    performance_stats,
    resolve_portfolio_path,
    returns_from_market,
    rolling_historical_var,
    synthetic_market,
    thesis_weights,
    wealth_path,
)

BOOK_ORDER = [
    ("thesis", "Thesis / custom"),
    ("equal_weight", "Equal weight"),
    ("max_sharpe", "Max Sharpe"),
    ("min_cvar", "Min CVaR"),
    ("min_volatility", "Min volatility"),
    ("risk_parity", "Risk parity"),
    ("hrp", "Hierarchical risk parity"),
    ("max_diversification", "Max diversification"),
    ("black_litterman", "Black-Litterman"),
    ("benchmark", "Benchmark"),
]
STAT_FIELDS = [
    "cagr",
    "annualized_mean",
    "expected_return",
    "volatility",
    "sharpe",
    "sortino",
    "var_95_1d_historical",
    "var_95_1d_parametric",
    "cvar_95_1d",
    "var_95_1w_historical",
    "var_95_1w_parametric",
    "cvar_95_1w",
    "diversification_ratio",
    "beta",
    "alpha",
    "r_squared",
    "tracking_error",
    "max_drawdown",
    "max_drawdown_weekly",
    "calmar",
]


@dataclass
class Report:
    spec: PortfolioSpec
    market: MarketData
    asset_returns: pd.DataFrame
    benchmark_returns: pd.Series
    books: dict[str, BookResult]
    asset_table: pd.DataFrame
    correlation: pd.DataFrame
    frontier: pd.DataFrame
    monte_carlo: dict[str, pd.DataFrame]
    mc_meta: dict[str, dict]
    var_window: int
    warnings: list[str]
    views: list
    bl_prior: str


def _book(
    key: str,
    label: str,
    weights: pd.Series,
    asset_returns: pd.DataFrame,
    bench_returns: pd.Series,
    spec: PortfolioSpec,
    asset_table: pd.DataFrame,
    success: bool,
    message: str,
    var_window: int,
) -> BookResult:
    hmap = spec.holding_map()
    if key == "benchmark":
        port = bench_returns.astype(float)
        stats = performance_stats(port, spec.risk_free_rate, bench_returns)
        stats["diversification_ratio"] = 1.0
        stats["beta"] = 1.0
        stats["alpha"] = 0.0
        stats["r_squared"] = 1.0
        stats["tracking_error"] = 0.0
        cagr = stats["cagr"]
        class_rows = [{"name": spec.benchmark.asset_class or "Equity", "weight": 1.0, "cagr": cagr, "contribution": cagr}]
        country_rows = [{"name": spec.benchmark.country or "World", "weight": 1.0, "cagr": cagr, "contribution": cagr}]
        allocation = [{"label": spec.benchmark.ticker, "weight": 1.0}]
        class_coverage = 1.0
        country_coverage = 1.0
        stored_weights = pd.Series(dtype=float)
    else:
        aligned = weights.reindex(asset_returns.columns).fillna(0.0).astype(float)
        aligned = aligned / float(aligned.sum())
        port = pd.Series(asset_returns.to_numpy(dtype=float) @ aligned.to_numpy(), index=asset_returns.index, name=key)
        stats = performance_stats(
            port,
            spec.risk_free_rate,
            bench_returns,
            asset_returns,
            aligned.to_numpy(),
        )
        cagr_map = asset_table.set_index("ticker")["cagr"]
        class_labels = [hmap[ticker].asset_class for ticker in aligned.index]
        country_labels = [hmap[ticker].country for ticker in aligned.index]
        class_rows, class_coverage = group_breakdown(class_labels, aligned, asset_returns, cagr_map)
        country_rows, country_coverage = group_breakdown(country_labels, aligned, asset_returns, cagr_map)
        allocation = [{"label": ticker, "weight": float(aligned[ticker])} for ticker in aligned.index if aligned[ticker] > 1e-4]
        stored_weights = aligned
        weights = aligned
    wealth = wealth_path(port, spec.capital)
    rolling = rolling_historical_var(port, window=var_window)
    return BookResult(
        key=key,
        label=label,
        weights=stored_weights if key == "benchmark" else weights,
        returns=port,
        wealth=wealth,
        rolling_var=rolling,
        stats=stats,
        success=success,
        message=message,
        class_rows=class_rows,
        class_coverage=class_coverage,
        country_rows=country_rows,
        country_coverage=country_coverage,
        allocation_rows=allocation,
    )


def build_report(
    spec: PortfolioSpec,
    market: MarketData,
    mc_paths: int = 1000,
    mc_years: float = 4,
    frontier_points: int = 21,
    seed: int = 42,
    views=None,
    bl_prior: str = "thesis",
) -> Report:
    asset_returns, bench_returns = returns_from_market(market)
    if len(asset_returns) < 30:
        raise RuntimeError(f"Only {len(asset_returns)} return observations after alignment. Need at least 30.")
    asset_table = asset_cagr_table(spec, asset_returns, market)
    columns = list(asset_returns.columns)
    thesis = thesis_weights(spec, columns)
    bounds, groups = groups_and_bounds(spec, columns)
    var_window = TRADING_DAYS if len(asset_returns) >= TRADING_DAYS else max(20, len(asset_returns) // 2)
    books = {
        "thesis": _book(
            "thesis",
            "Thesis / custom",
            thesis,
            asset_returns,
            bench_returns,
            spec,
            asset_table,
            True,
            "Custom weights from the portfolio file.",
            var_window,
        ),
        "equal_weight": _book(
            "equal_weight",
            "Equal weight",
            pd.Series(1.0 / len(columns), index=columns),
            asset_returns,
            bench_returns,
            spec,
            asset_table,
            True,
            "Equal weight comparison. Asset bounds and class caps are not applied.",
            var_window,
        ),
    }
    solvers = [
        (
            "max_sharpe",
            "Max Sharpe",
            lambda: optimize_max_sharpe(asset_returns, spec.risk_free_rate, bounds, groups, thesis.to_numpy(), seed),
        ),
        (
            "min_cvar",
            "Min CVaR",
            lambda: optimize_min_cvar(asset_returns, bounds, groups, 0.95, thesis.to_numpy()),
        ),
        (
            "min_volatility",
            "Min volatility",
            lambda: optimize_min_volatility(asset_returns, bounds, groups, thesis.to_numpy(), seed),
        ),
        (
            "risk_parity",
            "Risk parity",
            lambda: optimize_risk_parity(asset_returns, bounds, groups, thesis.to_numpy(), seed),
        ),
        (
            "hrp",
            "Hierarchical risk parity",
            lambda: optimize_hrp(asset_returns, bounds, groups),
        ),
        (
            "max_diversification",
            "Max diversification",
            lambda: optimize_max_diversification(asset_returns, bounds, groups, thesis.to_numpy(), seed),
        ),
        (
            "black_litterman",
            "Black-Litterman",
            lambda: optimize_black_litterman(
                asset_returns,
                spec.risk_free_rate,
                bounds,
                groups,
                thesis.to_numpy() if bl_prior != "equal" else np.full(len(columns), 1.0 / len(columns)),
                views or [],
                seed,
            ),
        ),
    ]
    for key, label, solver in solvers:
        try:
            solved, success, message = solver()
        except Exception as exc:
            solved, success, message = None, False, str(exc)
        if solved is None:
            solved = thesis.to_numpy()
            success = False
        books[key] = _book(
            key,
            label,
            pd.Series(np.asarray(solved, dtype=float), index=columns),
            asset_returns,
            bench_returns,
            spec,
            asset_table,
            success,
            message,
            var_window,
        )
    books["benchmark"] = _book(
        "benchmark",
        "Benchmark",
        pd.Series(dtype=float),
        asset_returns,
        bench_returns,
        spec,
        asset_table,
        True,
        f"Benchmark {market.resolved_benchmark}.",
        var_window,
    )
    frontier = efficient_frontier(asset_returns, spec.risk_free_rate, bounds, groups, n_points=frontier_points, seed=seed)
    monte = {}
    meta = {}
    for offset, key in enumerate(books):
        frame, info = monte_carlo_paths(
            books[key].returns,
            spec.capital,
            n_paths=mc_paths,
            years=mc_years,
            seed=seed + offset,
        )
        monte[key] = frame
        meta[key] = info
    warnings = list(spec.notes) + list(market.warnings)
    for note in constraint_notes(spec, books["thesis"].weights):
        warnings.append("Thesis book sits outside a mandate constraint. " + note)
    for book in books.values():
        if not book.success:
            warnings.append(f"{book.label}: {book.message}")
    return Report(
        spec=spec,
        market=market,
        asset_returns=asset_returns,
        benchmark_returns=bench_returns,
        books=books,
        asset_table=asset_table,
        correlation=asset_returns.corr(),
        frontier=frontier,
        monte_carlo=monte,
        mc_meta=meta,
        var_window=var_window,
        warnings=warnings,
        views=list(views or []),
        bl_prior=bl_prior,
    )


def refresh_black_litterman(report: Report, views, prior: str | None = None, seed: int = 42) -> Report:
    """Recompute only the Black-Litterman book on prices that are already loaded."""
    spec = report.spec
    asset_returns = report.asset_returns
    columns = list(asset_returns.columns)
    thesis = thesis_weights(spec, columns)
    bounds, groups = groups_and_bounds(spec, columns)
    chosen = prior or report.bl_prior
    equilibrium = thesis.to_numpy() if chosen != "equal" else np.full(len(columns), 1.0 / len(columns))
    try:
        solved, success, message = optimize_black_litterman(
            asset_returns,
            spec.risk_free_rate,
            bounds,
            groups,
            equilibrium,
            views or [],
            seed,
        )
    except Exception as exc:
        solved, success, message = None, False, str(exc)
    if solved is None:
        solved = thesis.to_numpy()
        success = False
    report.books["black_litterman"] = _book(
        "black_litterman",
        "Black-Litterman",
        pd.Series(np.asarray(solved, dtype=float), index=columns),
        asset_returns,
        report.benchmark_returns,
        spec,
        report.asset_table,
        success,
        message,
        report.var_window,
    )
    meta = report.mc_meta.get("black_litterman", {})
    frame, info = monte_carlo_paths(
        report.books["black_litterman"].returns,
        spec.capital,
        n_paths=int(meta.get("n_paths", 1000)),
        years=float(meta.get("years", 4)),
        seed=seed,
    )
    report.monte_carlo["black_litterman"] = frame
    report.mc_meta["black_litterman"] = info
    report.views = list(views or [])
    report.bl_prior = chosen
    report.warnings = [note for note in report.warnings if not note.startswith("Black-Litterman")]
    if not success:
        report.warnings.append(f"Black-Litterman: {message}")
    return report


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, pd.Series):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def summary_payload(report: Report) -> dict:
    portfolios = {}
    for key, _label in BOOK_ORDER:
        book = report.books[key]
        portfolios[key] = {
            "label": book.label,
            "success": book.success,
            "message": book.message,
            "weights": {ticker: float(weight) for ticker, weight in book.weights.items()},
            "stats": {field: book.stats.get(field) for field in STAT_FIELDS},
            "max_drawdown_peak": book.stats.get("max_drawdown_peak"),
            "max_drawdown_trough": book.stats.get("max_drawdown_trough"),
            "asset_class": book.class_rows,
            "asset_class_coverage": book.class_coverage,
            "country": book.country_rows,
            "country_coverage": book.country_coverage,
            "monte_carlo": report.mc_meta[key],
        }
    return {
        "name": report.spec.name,
        "base_currency": report.spec.base_currency,
        "capital": report.spec.capital,
        "risk_free_rate": report.spec.risk_free_rate,
        "as_of_requested": report.spec.as_of,
        "as_of_effective": report.market.as_of,
        "price_source": report.market.source,
        "resolved_benchmark": report.market.resolved_benchmark,
        "resolved_tickers": report.market.resolved_tickers,
        "resolved_currencies": report.market.resolved_currencies,
        "observations": int(len(report.asset_returns)),
        "window_start": report.asset_returns.index.min(),
        "window_end": report.asset_returns.index.max(),
        "var_window": report.var_window,
        "frontier_points": int(len(report.frontier)),
        "conventions": CONVENTIONS,
        "warnings": report.warnings,
        "black_litterman_views": report.views,
        "black_litterman_prior": report.bl_prior,
        "holdings": report.asset_table.to_dict(orient="records"),
        "portfolios": portfolios,
    }


def write_tables(report: Report, outdir: Path) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = json_ready(summary_payload(report))
    summary_path = outdir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    metric_rows = []
    weight_frame = pd.DataFrame(index=report.asset_returns.columns)
    for key, _label in BOOK_ORDER:
        book = report.books[key]
        row = {"portfolio": key, "label": book.label, "success": book.success}
        for field in STAT_FIELDS:
            row[field] = book.stats.get(field)
        metric_rows.append(row)
        if key != "benchmark":
            weight_frame[key] = book.weights.reindex(weight_frame.index)
    metrics_path = outdir / "metrics.csv"
    weights_path = outdir / "weights.csv"
    holdings_path = outdir / "holdings.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    weight_frame.to_csv(weights_path)
    report.asset_table.to_csv(holdings_path, index=False)
    return [summary_path, metrics_path, weights_path, holdings_path]


def _pct(value, digits=2) -> str:
    if value is None or not isinstance(value, (int, float, np.floating)) or not np.isfinite(value):
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def _num(value, digits=2) -> str:
    if value is None or not isinstance(value, (int, float, np.floating)) or not np.isfinite(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def format_report(report: Report, book_key: str) -> str:
    start = pd.Timestamp(report.asset_returns.index.min()).strftime("%Y-%m-%d")
    end = pd.Timestamp(report.asset_returns.index.max()).strftime("%Y-%m-%d")
    lines = [
        f"{report.spec.name}  |  {report.spec.base_currency} {report.spec.capital:,.0f}  |  {report.market.source}",
        f"Window {start} → {end}  |  {len(report.asset_returns)} days  |  risk-free {_pct(report.spec.risk_free_rate)}",
        f"Benchmark requested {report.spec.benchmark.ticker}, using {report.market.resolved_benchmark}.",
        "In-sample constant-mix results. VaR and CVaR are positive when they represent a loss.",
        "",
    ]
    if report.warnings:
        lines.append("Notes:")
        lines.extend(f"  - {note}" for note in report.warnings)
        lines.append("")
    header = f"{'Book':<26} {'CAGR':>8} {'E[r]':>8} {'Vol':>8} {'Sharpe':>7} {'Sortino':>8} {'VaR1d':>8} {'CVaR':>8} {'MaxDD':>8} {'Calmar':>7} {'Beta':>6}"
    lines.append(header)
    lines.append("-" * len(header))
    for key, _label in BOOK_ORDER:
        stats = report.books[key].stats
        lines.append(
            f"{report.books[key].label:<26} "
            f"{_pct(stats['cagr']):>8} {_pct(stats['annualized_mean']):>8} {_pct(stats['volatility']):>8} "
            f"{_num(stats['sharpe']):>7} {_num(stats['sortino']):>8} {_pct(stats['var_95_1d_historical']):>8} "
            f"{_pct(stats['cvar_95_1d']):>8} {_pct(stats['max_drawdown']):>8} {_num(stats['calmar']):>7} {_num(stats['beta']):>6}"
        )
    lines.append("")
    header2 = f"{'Book':<26} {'VaR1d P':>8} {'VaR1w H':>8} {'VaR1w P':>8} {'Div':>6} {'Alpha':>8} {'R2':>6} {'TE':>8}"
    lines.append(header2)
    lines.append("-" * len(header2))
    for key, _label in BOOK_ORDER:
        stats = report.books[key].stats
        lines.append(
            f"{report.books[key].label:<26} "
            f"{_pct(stats['var_95_1d_parametric']):>8} {_pct(stats['var_95_1w_historical']):>8} "
            f"{_pct(stats['var_95_1w_parametric']):>8} {_num(stats['diversification_ratio']):>6} "
            f"{_pct(stats['alpha']):>8} {_num(stats['r_squared']):>6} {_pct(stats['tracking_error']):>8}"
        )
    book = report.books[book_key]
    meta = report.mc_meta[book_key]
    lines.extend(
        [
            "",
            f"Monte Carlo for {book.label}: {meta['n_paths']:,} paths, {meta['years']:g} years, block {meta['block']}.",
            f"  Terminal wealth  5th {_pct(meta['terminal_p05'] / report.spec.capital, 1)} of capital"
            f"   median {_pct(meta['terminal_p50'] / report.spec.capital, 1)}"
            f"   95th {_pct(meta['terminal_p95'] / report.spec.capital, 1)}",
            "",
            f"Weights · {book.label}",
        ]
    )
    if book_key == "benchmark":
        lines.append(f"  {report.market.resolved_benchmark:<12} 100.00%")
    else:
        ordered = book.weights.sort_values(ascending=False)
        for ticker, weight in ordered.items():
            name = report.spec.holding_map()[ticker].name
            lines.append(f"  {ticker:<12} {weight:7.2%}  {name}")
    return "\n".join(lines)


def export_report(report: Report, outdir: Path, book_key: str) -> list[Path]:
    pngs = export_pngs(report, outdir, book_key)
    tables = write_tables(report, outdir)
    extra = export_plotly_pngs(report, outdir, book_key)
    return pngs + tables + extra


def _load_views(portfolio_path: str, views_path: str | None) -> list:
    if views_path:
        payload = json.loads(Path(views_path).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("views") or payload.get("black_litterman_views") or []
        return list(payload)
    path = Path(portfolio_path)
    if path.suffix.lower() != ".json":
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, dict):
        return list(payload.get("black_litterman_views") or [])
    return []


def _apply_overrides(spec: PortfolioSpec, args) -> PortfolioSpec:
    if args.capital is not None:
        spec.capital = float(args.capital)
    if args.rf is not None:
        spec.risk_free_rate = float(args.rf)
    if args.lookback is not None:
        spec.lookback_years = int(args.lookback)
    if args.latest:
        spec.as_of = None
    elif args.as_of:
        spec.as_of = args.as_of
    if args.benchmark:
        spec.benchmark.ticker = args.benchmark
        if not spec.benchmark.fallbacks:
            spec.benchmark.fallbacks = ["IWDA.AS", "URTH"]
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze and optimize a mandate portfolio.")
    parser.add_argument(
        "--preset",
        default=None,
        choices=list(BUILTIN_PRESETS),
        help="Built-in book. christy is the €10M mandate. finale is the team book. Default: christy.",
    )
    parser.add_argument(
        "--portfolio",
        default=None,
        help="JSON or CSV portfolio file, for example presets/finale.json. Do not combine with --preset.",
    )
    parser.add_argument("--output", default="output", help="Directory for PNG, JSON, and CSV export.")
    parser.add_argument("--as-of", default=None, help="Last price date, YYYY-MM-DD. Defaults to the file.")
    parser.add_argument("--latest", action="store_true", help="Use the newest available bar instead of the file as-of date.")
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument("--rf", type=float, default=None, help="Annual risk-free rate, e.g. 0.025.")
    parser.add_argument("--lookback", type=int, default=None, help="History length in years.")
    parser.add_argument("--benchmark", default=None, help="Benchmark ticker. Fallbacks remain IWDA.AS and URTH when empty.")
    parser.add_argument("--book", default="thesis", choices=[key for key, _ in BOOK_ORDER])
    parser.add_argument("--paths", type=int, default=1000, help="Monte Carlo paths. Use at least 1000 for the report.")
    parser.add_argument("--years", type=float, default=4, help="Monte Carlo horizon in years (3 to 5).")
    parser.add_argument("--frontier-points", type=int, default=21)
    parser.add_argument("--offline", action="store_true", help="Seeded synthetic market, no Yahoo Finance call.")
    parser.add_argument("--min-points", type=int, default=TRADING_DAYS)
    parser.add_argument("--views", default=None, help="JSON file of Black-Litterman views.")
    parser.add_argument("--bl-prior", default="thesis", choices=["thesis", "equal"])
    args = parser.parse_args(argv)
    try:
        portfolio_path = resolve_portfolio_path(args.preset, args.portfolio)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        spec = _apply_overrides(load_portfolio(portfolio_path), args)
        views = _load_views(str(portfolio_path), args.views)
        if args.offline:
            market = synthetic_market(spec)
        else:
            market = fetch_market(spec, min_points=args.min_points)
        report = build_report(
            spec,
            market,
            mc_paths=args.paths,
            mc_years=args.years,
            frontier_points=args.frontier_points,
            views=views,
            bl_prior=args.bl_prior,
        )
        print(format_report(report, args.book))
        paths = export_report(report, Path(args.output), args.book)
        print("")
        print(f"Wrote {len(paths)} files to {Path(args.output).resolve()}")
        return 0
    except Exception as exc:
        print(f"Analysis failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
