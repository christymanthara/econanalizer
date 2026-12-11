"""Prices, currency conversion, and portfolio statistics.

Conventions (252 trading days, simple returns):

- Expected return / rendimento atteso is the annualized arithmetic mean.
- CAGR is the compounded annual growth of the same simple returns.
- Sharpe and Sortino subtract the annual risk-free rate (default 2.5%) from
  that arithmetic mean. Volatility is the sample standard deviation (ddof=1)
  times sqrt(252). Downside deviation is the square root of the mean squared
  shortfall below the daily risk-free rate, times sqrt(252).
- VaR and CVaR are losses, so a positive number is a loss. The 1-day figures
  use the daily simple returns. The 1-week historical figures compound each
  Friday-to-Friday week. The 1-week parametric figure scales the daily mean by
  5 and the daily volatility by sqrt(5).
- Paths are constant-mix: the portfolio return each day is the weighted sum of
  asset simple returns (daily rebalance). Optimized results are in-sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252
DEFAULT_RF = 0.025
DEFAULT_AS_OF = "2026-12-04"
VAR_ALPHA = 0.95
PACKAGE_ROOT = Path(__file__).resolve().parent
PRESETS_DIR = PACKAGE_ROOT / "presets"
# christy is the renamed €10M mandate. starter_portfolio.json is the same book,
# kept so older `--portfolio starter_portfolio.json` paths still open.
PRESET_FILES = {
    "christy": PRESETS_DIR / "christy.json",
    "finale": PRESETS_DIR / "finale.json",
}
BUILTIN_PRESETS = ("christy", "finale")
STARTER_PATH = PACKAGE_ROOT / "starter_portfolio.json"

CONVENTIONS = {
    "trading_days": TRADING_DAYS,
    "return_type": "simple",
    "rebalance": "constant-mix, daily",
    "expected_return": "annualized arithmetic mean (rendimento atteso)",
    "cagr": "compound annual growth rate over the sample",
    "volatility": "sample std (ddof=1) * sqrt(252)",
    "sharpe": "(annualized mean - risk-free rate) / annualized volatility",
    "sortino": "(annualized mean - risk-free rate) / annualized downside deviation",
    "downside_deviation": "sqrt(mean(min(r - rf/252, 0)^2)) * sqrt(252)",
    "var_cvar_sign": "positive number means a loss",
    "var_95_1d": "historical quantile and normal parametric VaR on daily returns",
    "var_95_1w_historical": "historical VaR of Friday-to-Friday compounded returns",
    "var_95_1w_parametric": "-(5*daily mean + N^{-1}(0.05)*daily std*sqrt(5))",
    "cvar_95": "average loss on returns at or below the historical VaR quantile",
    "diversification_ratio": "sum(w_i * sigma_i) / sigma_p",
    "beta_alpha": "OLS of daily excess returns; alpha annualized * 252",
    "tracking_error": "sample std of active daily returns * sqrt(252)",
    "max_drawdown": "minimum of wealth / running peak - 1, on the daily wealth path",
    "calmar": "CAGR / abs(max drawdown)",
    "sample": "in-sample on the estimation window",
    "base_currency_note": "Local prices are scaled for pence quotes and multiplied by FX into the base currency before returns are computed.",
}

# Listing currency for the mandate tickers and their Yahoo fallbacks.
# Fallbacks can change the trading currency; exposure metadata stays on the holding.
KNOWN_LISTING_CURRENCY = {
    "SU.PA": "EUR",
    "ETN": "USD",
    "ENR.DE": "EUR",
    "IBE.MC": "EUR",
    "RHM.DE": "EUR",
    "SAF.PA": "EUR",
    "ASML.AS": "EUR",
    "TSM": "USD",
    "AVGO": "USD",
    "LLY": "USD",
    "AZN": "USD",
    "V": "USD",
    "SGLD.MI": "EUR",
    "IGLN.L": "USD",
    "GLD": "USD",
    "COPA.MI": "EUR",
    "CPER": "USD",
    "IBGS.MI": "EUR",
    "SHY": "USD",
    "IEAC.MI": "EUR",
    "LQD": "USD",
    "IBCI.MI": "EUR",
    "TIP": "USD",
    "BTC-USD": "USD",
    "ETH-USD": "USD",
    "SWDA.MI": "EUR",
    "IWDA.AS": "EUR",
    "URTH": "USD",
    "NVDA": "USD",
    "QCOM": "USD",
    "GEV": "USD",
    "CEG": "USD",
    "MSFT": "USD",
    "GOOGL": "USD",
    "INFY": "USD",
    "INFY.NS": "INR",
    "RTX": "USD",
    "XOM": "USD",
    "JPM": "USD",
    "HDB": "USD",
    "HDFCBANK.NS": "INR",
    "MELI": "USD",
    "PG": "USD",
    "000660.KS": "KRW",
    "LDO.MI": "EUR",
    "TTE.PA": "EUR",
    "TTE": "USD",
    "ALV.DE": "EUR",
    "ROP.SW": "CHF",
    "RHHBY": "USD",
    "2330.TW": "TWD",
    "AZN.L": "GBp",
    "8PSB.DE": "EUR",
    "SSLV.L": "USD",
    "SLV": "USD",
    "OVER.MI": "EUR",
    "BCFQ.DE": "EUR",
    "IBGS.AS": "EUR",
    "IEAC.AS": "EUR",
    "IBCI.AS": "EUR",
    "COPA.L": "USD",
}

CLASS_PRIORS = {
    "Equity": (0.10, 0.20),
    "Commodity": (0.045, 0.16),
    "Fixed Income": (0.028, 0.035),
    "Crypto": (0.16, 0.50),
}

_AUTO = object()


@dataclass
class Instrument:
    ticker: str
    name: str
    weight: float
    asset_class: str
    country: str
    region: str
    currency: str
    fallbacks: list[str] = field(default_factory=list)
    min_weight: float = 0.0
    max_weight: float = 1.0


@dataclass
class PortfolioSpec:
    name: str
    base_currency: str
    capital: float
    as_of: str | None
    lookback_years: int
    risk_free_rate: float
    benchmark: Instrument
    asset_class_caps: dict[str, tuple[float, float]]
    holdings: list[Instrument]
    notes: list[str] = field(default_factory=list)

    def holding_map(self) -> dict[str, Instrument]:
        return {h.ticker: h for h in self.holdings}


@dataclass
class MarketData:
    prices: pd.DataFrame
    benchmark: pd.Series
    resolved_tickers: dict[str, str]
    resolved_benchmark: str
    resolved_currencies: dict[str, str]
    warnings: list[str]
    as_of: pd.Timestamp
    source: str


@dataclass
class BookResult:
    key: str
    label: str
    weights: pd.Series
    returns: pd.Series
    wealth: pd.Series
    rolling_var: pd.Series
    stats: dict
    success: bool
    message: str
    class_rows: list[dict]
    class_coverage: float
    country_rows: list[dict]
    country_coverage: float
    allocation_rows: list[dict]


def _clean_text(value, default="") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return default
    return text


def _as_float(value, default=None) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    if isinstance(value, str) and not value.strip():
        return default
    return float(value)


def _fallback_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        parts = value.replace(";", ",").replace("/", ",")
        return [part.strip() for part in parts.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _instrument_from_mapping(raw: dict, *, default_weight: float = 0.0) -> Instrument:
    if raw.get("weight_bps") is not None and not (
        isinstance(raw.get("weight_bps"), float) and np.isnan(raw.get("weight_bps"))
    ):
        weight = float(raw["weight_bps"]) / 10000.0
    elif raw.get("weight") is not None and _clean_text(raw.get("weight"), "") != "":
        weight = float(raw["weight"])
    elif raw.get("weight_pct") is not None and _clean_text(raw.get("weight_pct"), "") != "":
        weight = float(raw["weight_pct"]) / 100.0
    else:
        weight = default_weight
    min_weight = _as_float(raw.get("min_weight"), 0.0)
    max_weight = _as_float(raw.get("max_weight"), 1.0)
    if raw.get("min_pct") is not None and _clean_text(raw.get("min_pct"), "") != "":
        min_weight = float(raw["min_pct"]) / 100.0
    if raw.get("max_pct") is not None and _clean_text(raw.get("max_pct"), "") != "":
        max_weight = float(raw["max_pct"]) / 100.0
    return Instrument(
        ticker=_clean_text(raw.get("ticker")),
        name=_clean_text(raw.get("name"), _clean_text(raw.get("ticker"))),
        weight=weight,
        asset_class=_clean_text(raw.get("asset_class"), "Unclassified"),
        country=_clean_text(raw.get("country"), "Unclassified"),
        region=_clean_text(raw.get("region"), "Unclassified"),
        currency=_clean_text(raw.get("currency")),
        fallbacks=_fallback_list(raw.get("fallbacks")),
        min_weight=0.0 if min_weight is None else min_weight,
        max_weight=1.0 if max_weight is None else max_weight,
    )


def default_benchmark() -> Instrument:
    return Instrument(
        ticker="SWDA.MI",
        name="iShares Core MSCI World UCITS ETF Acc",
        weight=1.0,
        asset_class="Equity",
        country="World",
        region="Global",
        currency="EUR",
        fallbacks=["IWDA.AS", "URTH"],
    )


def _normalize_holdings(holdings: list[Instrument], warnings: list[str]) -> list[Instrument]:
    if not holdings:
        raise ValueError("The portfolio has no holdings.")
    seen = set()
    for holding in holdings:
        if not holding.ticker:
            raise ValueError("Every holding needs a ticker.")
        if holding.ticker in seen:
            raise ValueError(f"Duplicate ticker {holding.ticker}.")
        seen.add(holding.ticker)
        if holding.min_weight < -1e-12:
            raise ValueError(f"{holding.ticker} has a negative minimum weight. The book is long-only.")
        if holding.max_weight < holding.min_weight:
            raise ValueError(f"{holding.ticker}: maximum weight is below the minimum.")
    total = float(sum(h.weight for h in holdings))
    if total <= 0:
        raise ValueError("Portfolio weights sum to zero.")
    if abs(total - 1.0) > 0.02:
        warnings.append(
            f"Holding weights summed to {total:.2%} and were rescaled to 100%."
        )
    elif abs(total - 1.0) > 1e-8:
        warnings.append("Holding weights were rescaled by a rounding amount so they sum to 100%.")
    scale = 1.0 / total
    for holding in holdings:
        holding.weight *= scale
    return holdings


def _caps_from_mapping(raw) -> dict[str, tuple[float, float]]:
    caps = {}
    for name, value in (raw or {}).items():
        if isinstance(value, dict):
            lo = float(value.get("min", 0.0))
            hi = float(value.get("max", 1.0))
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            lo, hi = float(value[0]), float(value[1])
        else:
            lo, hi = 0.0, float(value)
        caps[str(name)] = (lo, hi)
    return caps


def portfolio_from_dict(data: dict, warnings: list[str] | None = None) -> PortfolioSpec:
    notes = warnings if warnings is not None else []
    if isinstance(data, list):
        data = {"holdings": data}
    holdings = [_instrument_from_mapping(row) for row in data.get("holdings", [])]
    holdings = _normalize_holdings(holdings, notes)
    benchmark_raw = data.get("benchmark")
    if isinstance(benchmark_raw, str):
        benchmark = default_benchmark()
        benchmark.ticker = benchmark_raw
    elif isinstance(benchmark_raw, dict):
        benchmark = _instrument_from_mapping(benchmark_raw, default_weight=1.0)
        if not benchmark.name:
            benchmark.name = benchmark.ticker
        if not benchmark.currency:
            benchmark.currency = KNOWN_LISTING_CURRENCY.get(benchmark.ticker, "EUR")
        benchmark.weight = 1.0
    else:
        benchmark = default_benchmark()
    as_of = data.get("as_of", DEFAULT_AS_OF)
    if as_of is not None:
        as_of = _clean_text(as_of)
        if as_of.lower() in {"", "latest", "none"}:
            as_of = None
    return PortfolioSpec(
        name=_clean_text(data.get("name"), "Portfolio"),
        base_currency=_clean_text(data.get("base_currency"), "EUR").upper(),
        capital=float(data.get("capital", 10_000_000)),
        as_of=as_of,
        lookback_years=int(data.get("lookback_years", 5)),
        risk_free_rate=float(data.get("risk_free_rate", DEFAULT_RF)),
        benchmark=benchmark,
        asset_class_caps=_caps_from_mapping(data.get("asset_class_caps")),
        holdings=holdings,
        notes=notes,
    )


def portfolio_from_frame(frame: pd.DataFrame, defaults: dict | None = None) -> PortfolioSpec:
    options = dict(defaults or {})
    rows = frame.to_dict(orient="records")
    holdings = []
    benchmark = None
    for row in rows:
        role = _clean_text(row.get("role")).lower()
        instrument = _instrument_from_mapping(row)
        if role == "benchmark":
            benchmark = instrument
            benchmark.weight = 1.0
        elif instrument.ticker:
            holdings.append(instrument)
    notes: list[str] = []
    holdings = _normalize_holdings(holdings, notes)
    if benchmark is None:
        benchmark = default_benchmark()
    if not benchmark.currency:
        benchmark.currency = KNOWN_LISTING_CURRENCY.get(benchmark.ticker, spec_currency_default(options))
    as_of = options.get("as_of", DEFAULT_AS_OF)
    if as_of is not None and _clean_text(as_of).lower() in {"", "latest", "none"}:
        as_of = None
    return PortfolioSpec(
        name=_clean_text(options.get("name"), "Portfolio"),
        base_currency=_clean_text(options.get("base_currency"), "EUR").upper(),
        capital=float(options.get("capital", 10_000_000)),
        as_of=as_of,
        lookback_years=int(options.get("lookback_years", 5)),
        risk_free_rate=float(options.get("risk_free_rate", DEFAULT_RF)),
        benchmark=benchmark,
        asset_class_caps=_caps_from_mapping(options.get("asset_class_caps")),
        holdings=holdings,
        notes=notes,
    )


def spec_currency_default(options: dict) -> str:
    return _clean_text(options.get("base_currency"), "EUR").upper() or "EUR"


def resolve_portfolio_path(preset: str | None = None, portfolio: str | None = None) -> Path:
    """Pick a built-in preset file or an explicit portfolio path.

    The default preset is christy. Passing both a preset and a file is an error.
    """
    if preset and portfolio:
        raise ValueError("Pass either a preset or a portfolio file, not both.")
    if portfolio:
        return Path(portfolio)
    key = (preset or "christy").strip().lower()
    try:
        return PRESET_FILES[key]
    except KeyError as exc:
        choices = ", ".join(BUILTIN_PRESETS)
        raise ValueError(f"Unknown preset {preset!r}. Choose from {choices}.") from exc


def load_portfolio(path: str | Path) -> PortfolioSpec:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        return portfolio_from_frame(frame)
    data = json.loads(path.read_text(encoding="utf-8"))
    return portfolio_from_dict(data)


def load_portfolio_text(name: str, text: str, defaults: dict | None = None) -> PortfolioSpec:
    if name.lower().endswith(".csv"):
        frame = pd.read_csv(pd.io.common.StringIO(text))
        return portfolio_from_frame(frame, defaults=defaults)
    return portfolio_from_dict(json.loads(text))


def normalize_currency(currency: str | None) -> tuple[str, float]:
    """Return (currency code used for FX, multiplier applied to the raw price).

    London listings quoted in pence arrive as GBp or GBX. Those are divided by
    100 before a GBP rate is applied.
    """
    if currency is None:
        return "", 1.0
    raw = str(currency).strip()
    if not raw:
        return "", 1.0
    if raw in {"GBp", "GBx"} or raw.upper() == "GBX":
        return "GBP", 0.01
    return raw.upper(), 1.0


def listing_currency(ticker: str, hinted: str | None = None, info: dict | None = None) -> str | None:
    if info and info.get("currency"):
        return str(info["currency"])
    if hinted:
        return hinted
    return KNOWN_LISTING_CURRENCY.get(ticker)


def _as_series(returns) -> pd.Series:
    series = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        raise ValueError("Return series is empty.")
    return series


def annualized_mean(returns, periods: int = TRADING_DAYS) -> float:
    series = _as_series(returns)
    return float(series.mean() * periods)


def annualized_volatility(returns, periods: int = TRADING_DAYS) -> float:
    series = _as_series(returns)
    if len(series) < 2:
        return float("nan")
    return float(series.std(ddof=1) * np.sqrt(periods))


def cagr_from_returns(returns, periods: int = TRADING_DAYS) -> float:
    series = _as_series(returns)
    if np.any(series.values <= -1.0):
        return float("nan")
    wealth = float(np.prod(1.0 + series.values))
    years = len(series) / periods
    if wealth <= 0 or years <= 0:
        return float("nan")
    return float(wealth ** (1.0 / years) - 1.0)


def sharpe_ratio(returns, risk_free_rate: float = DEFAULT_RF, periods: int = TRADING_DAYS) -> float:
    mean = annualized_mean(returns, periods)
    vol = annualized_volatility(returns, periods)
    if not np.isfinite(vol) or vol <= 0:
        return float("nan")
    return float((mean - risk_free_rate) / vol)


def sortino_ratio(returns, risk_free_rate: float = DEFAULT_RF, periods: int = TRADING_DAYS) -> float:
    series = _as_series(returns)
    mar = risk_free_rate / periods
    downside = np.minimum(series.values - mar, 0.0)
    deviation = float(np.sqrt(np.mean(downside**2)) * np.sqrt(periods))
    if deviation <= 0 or not np.isfinite(deviation):
        return float("nan")
    mean = float(series.mean() * periods)
    return float((mean - risk_free_rate) / deviation)


def historical_var(returns, alpha: float = VAR_ALPHA) -> float:
    """Positive means a loss. The horizon is the spacing of `returns`."""
    series = _as_series(returns)
    quantile = float(np.quantile(series.values, 1.0 - alpha))
    return float(-quantile)


def parametric_var(returns, alpha: float = VAR_ALPHA) -> float:
    """Normal VaR on the same horizon as `returns`. Positive means a loss."""
    series = _as_series(returns)
    if len(series) < 2:
        return float("nan")
    mu = float(series.mean())
    sigma = float(series.std(ddof=1))
    z = float(norm.ppf(1.0 - alpha))
    return float(-(mu + z * sigma))


def parametric_var_scaled(returns, horizon_days: int, alpha: float = VAR_ALPHA) -> float:
    """Normal VaR scaled from a one-period series to `horizon_days` periods."""
    series = _as_series(returns)
    if len(series) < 2:
        return float("nan")
    mu = float(series.mean()) * horizon_days
    sigma = float(series.std(ddof=1)) * np.sqrt(horizon_days)
    z = float(norm.ppf(1.0 - alpha))
    return float(-(mu + z * sigma))


def historical_cvar(returns, alpha: float = VAR_ALPHA) -> float:
    """Average loss at or beyond the historical VaR quantile. Positive means a loss."""
    series = _as_series(returns)
    quantile = float(np.quantile(series.values, 1.0 - alpha))
    tail = series.values[series.values <= quantile + 1e-15]
    if tail.size == 0:
        return float(-quantile)
    return float(-np.mean(tail))


def weekly_compound_returns(daily) -> pd.Series:
    """Friday-to-Friday compounded simple returns, or non-overlapping 5-day blocks."""
    series = _as_series(daily)
    if isinstance(series.index, pd.DatetimeIndex):
        ordered = series.sort_index()
        wealth = (1.0 + ordered).cumprod()
        weekly_wealth = wealth.resample("W-FRI").last().dropna()
        weekly = weekly_wealth.pct_change().dropna()
        if len(weekly) >= 8:
            return weekly
    values = series.values
    blocks = len(values) // 5
    if blocks == 0:
        return pd.Series(dtype=float)
    grouped = values[: blocks * 5].reshape(blocks, 5)
    compounded = np.prod(1.0 + grouped, axis=1) - 1.0
    if isinstance(series.index, pd.DatetimeIndex):
        index = series.sort_index().index[4 : blocks * 5 : 5]
    else:
        index = pd.RangeIndex(blocks)
    return pd.Series(compounded, index=index)


def diversification_ratio_from_vols(weights, asset_vols, portfolio_vol) -> float:
    weights = np.asarray(weights, dtype=float)
    vols = np.asarray(asset_vols, dtype=float)
    if portfolio_vol is None or not np.isfinite(portfolio_vol) or portfolio_vol <= 0:
        return float("nan")
    return float(np.dot(weights, vols) / portfolio_vol)


def diversification_ratio(asset_returns: pd.DataFrame, weights) -> float:
    weights = np.asarray(weights, dtype=float)
    frame = pd.DataFrame(asset_returns).replace([np.inf, -np.inf], np.nan).dropna()
    if frame.shape[1] != len(weights):
        raise ValueError("Weight length does not match the number of assets.")
    if len(frame) < 2:
        return float("nan")
    vols = frame.std(ddof=1).to_numpy(dtype=float) * np.sqrt(TRADING_DAYS)
    portfolio = frame.to_numpy(dtype=float) @ weights
    portfolio_vol = float(np.std(portfolio, ddof=1) * np.sqrt(TRADING_DAYS))
    return diversification_ratio_from_vols(weights, vols, portfolio_vol)


def _aligned_frame(port_returns, bench_returns) -> pd.DataFrame:
    port = port_returns if isinstance(port_returns, pd.Series) else pd.Series(np.asarray(port_returns, dtype=float))
    bench = bench_returns if isinstance(bench_returns, pd.Series) else pd.Series(np.asarray(bench_returns, dtype=float))
    port = port.astype(float)
    bench = bench.astype(float)
    if len(port) == len(bench) and port.index.equals(bench.index):
        frame = pd.DataFrame({"p": port.to_numpy(), "b": bench.to_numpy()})
    elif len(port) == len(bench) and not isinstance(port.index, pd.DatetimeIndex):
        frame = pd.DataFrame({"p": np.asarray(port, dtype=float), "b": np.asarray(bench, dtype=float)})
    else:
        frame = pd.concat([port.rename("p"), bench.rename("b")], axis=1)
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def regression_vs_benchmark(port_returns, bench_returns, risk_free_rate: float = DEFAULT_RF, periods: int = TRADING_DAYS) -> dict:
    frame = _aligned_frame(port_returns, bench_returns)
    empty = {
        "beta": float("nan"),
        "alpha": float("nan"),
        "r_squared": float("nan"),
        "tracking_error": float("nan"),
    }
    if len(frame) < 3:
        return empty
    daily_rf = risk_free_rate / periods
    y = frame["p"].to_numpy(dtype=float) - daily_rf
    x = frame["b"].to_numpy(dtype=float) - daily_rf
    design = np.column_stack([np.ones(len(x)), x])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coef
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    active = frame["p"].to_numpy(dtype=float) - frame["b"].to_numpy(dtype=float)
    tracking = float(np.std(active, ddof=1) * np.sqrt(periods))
    return {
        "beta": float(coef[1]),
        "alpha": float(coef[0] * periods),
        "r_squared": r_squared,
        "tracking_error": tracking,
    }


def tracking_error(port_returns, bench_returns, periods: int = TRADING_DAYS) -> float:
    return regression_vs_benchmark(port_returns, bench_returns, periods=periods)["tracking_error"]


def wealth_path(returns, capital: float = 1.0) -> pd.Series:
    series = _as_series(returns)
    compounded = float(capital) * (1.0 + series).cumprod()
    if isinstance(series.index, pd.DatetimeIndex):
        start = series.index[0] - pd.tseries.offsets.BDay(1)
        prepend = pd.Series({start: float(capital)})
        return pd.concat([prepend, compounded]).sort_index()
    if pd.api.types.is_integer_dtype(series.index) or isinstance(series.index, pd.RangeIndex):
        start = int(series.index[0]) - 1
        prepend = pd.Series({start: float(capital)})
        return pd.concat([prepend, compounded]).sort_index()
    return compounded


def max_drawdown(wealth) -> dict:
    series = pd.Series(wealth, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        raise ValueError("Wealth series is empty.")
    drawdown = series / series.cummax() - 1.0
    trough = drawdown.idxmin()
    peak = series.loc[:trough].idxmax()
    return {
        "max_drawdown": float(drawdown.min()),
        "peak_date": peak,
        "trough_date": trough,
        "drawdown": drawdown,
    }


def calmar_ratio(cagr: float, max_dd: float) -> float:
    if max_dd is None or not np.isfinite(max_dd) or max_dd >= 0 or not np.isfinite(cagr):
        return float("nan")
    return float(cagr / abs(max_dd))


def rolling_historical_var(returns, window: int = TRADING_DAYS, alpha: float = VAR_ALPHA) -> pd.Series:
    series = pd.Series(returns, dtype=float)
    quantile = series.rolling(window, min_periods=window).quantile(1.0 - alpha)
    return -quantile


def performance_stats(
    returns,
    risk_free_rate: float = DEFAULT_RF,
    benchmark_returns=None,
    asset_returns: pd.DataFrame | None = None,
    weights=None,
    periods: int = TRADING_DAYS,
) -> dict:
    series = _as_series(returns)
    cagr = cagr_from_returns(series, periods)
    mean = annualized_mean(series, periods)
    wealth = wealth_path(series, 1.0)
    drawdown = max_drawdown(wealth)
    weekly_dd = float("nan")
    if isinstance(wealth.index, pd.DatetimeIndex):
        weekly_wealth = wealth.resample("W-FRI").last().dropna()
        if len(weekly_wealth) >= 2:
            weekly_dd = max_drawdown(weekly_wealth)["max_drawdown"]
    weekly = weekly_compound_returns(series)
    if len(weekly) >= 8:
        var_week = historical_var(weekly)
        cvar_week = historical_cvar(weekly)
    else:
        var_week = float("nan")
        cvar_week = float("nan")
    div_ratio = float("nan")
    if asset_returns is not None and weights is not None:
        div_ratio = diversification_ratio(asset_returns.loc[series.index.intersection(asset_returns.index)], weights)
    regression = {
        "beta": float("nan"),
        "alpha": float("nan"),
        "r_squared": float("nan"),
        "tracking_error": float("nan"),
    }
    if benchmark_returns is not None:
        regression = regression_vs_benchmark(series, benchmark_returns, risk_free_rate, periods)
    return {
        "cagr": cagr,
        "annualized_mean": mean,
        "expected_return": mean,
        "volatility": annualized_volatility(series, periods),
        "sharpe": sharpe_ratio(series, risk_free_rate, periods),
        "sortino": sortino_ratio(series, risk_free_rate, periods),
        "var_95_1d_historical": historical_var(series),
        "var_95_1d_parametric": parametric_var(series),
        "cvar_95_1d": historical_cvar(series),
        "var_95_1w_historical": var_week,
        "var_95_1w_parametric": parametric_var_scaled(series, 5),
        "cvar_95_1w": cvar_week,
        "diversification_ratio": div_ratio,
        "beta": regression["beta"],
        "alpha": regression["alpha"],
        "r_squared": regression["r_squared"],
        "tracking_error": regression["tracking_error"],
        "max_drawdown": drawdown["max_drawdown"],
        "max_drawdown_weekly": weekly_dd,
        "max_drawdown_peak": drawdown["peak_date"],
        "max_drawdown_trough": drawdown["trough_date"],
        "calmar": calmar_ratio(cagr, drawdown["max_drawdown"]),
    }


def group_breakdown(labels: list[str], weights: pd.Series, asset_returns: pd.DataFrame, asset_cagr: pd.Series) -> tuple[list[dict], float]:
    rows = []
    order = []
    for label in labels:
        if label not in order:
            order.append(label)
    classified = 0.0
    for label in order:
        members = [ticker for ticker, name in zip(weights.index, labels) if name == label]
        if not members:
            continue
        member_w = weights.reindex(members).fillna(0.0).astype(float)
        weight = float(member_w.sum())
        contribution = 0.0
        for ticker, w in member_w.items():
            cagr = asset_cagr.get(ticker, np.nan)
            if np.isfinite(cagr):
                contribution += float(w) * float(cagr)
        sleeve_cagr = float("nan")
        if weight > 1e-12:
            sleeve = pd.Series(
                asset_returns[members].to_numpy(dtype=float) @ (member_w.to_numpy() / weight),
                index=asset_returns.index,
            )
            sleeve_cagr = cagr_from_returns(sleeve)
        rows.append(
            {
                "name": label or "Unclassified",
                "weight": weight,
                "cagr": sleeve_cagr,
                "contribution": contribution,
            }
        )
        if label and label != "Unclassified":
            classified += weight
    total = float(weights.sum())
    coverage = classified / total if total > 0 else float("nan")
    return rows, coverage


def asset_cagr_table(spec: PortfolioSpec, asset_returns: pd.DataFrame, market: MarketData) -> pd.DataFrame:
    rows = []
    hmap = spec.holding_map()
    for ticker in asset_returns.columns:
        holding = hmap[ticker]
        series = asset_returns[ticker]
        wealth = wealth_path(series, 1.0)
        rows.append(
            {
                "ticker": ticker,
                "name": holding.name,
                "asset_class": holding.asset_class,
                "country": holding.country,
                "region": holding.region,
                "currency": market.resolved_currencies.get(ticker, holding.currency),
                "resolved_ticker": market.resolved_tickers.get(ticker, ticker),
                "cagr": cagr_from_returns(series),
                "annualized_mean": annualized_mean(series),
                "volatility": annualized_volatility(series),
                "sharpe": sharpe_ratio(series, spec.risk_free_rate),
                "max_drawdown": max_drawdown(wealth)["max_drawdown"],
            }
        )
    return pd.DataFrame(rows)


def monte_carlo_paths(
    port_returns,
    capital: float,
    n_paths: int = 1000,
    years: float = 4,
    seed: int = 42,
    block: int = 21,
) -> tuple[pd.DataFrame, dict]:
    """Fan chart of a block bootstrap of the historical constant-mix returns."""
    series = _as_series(port_returns)
    history = series.to_numpy(dtype=float)
    n_steps = int(round(years * TRADING_DAYS))
    n_paths = int(n_paths)
    if n_paths < 1 or n_steps < 1:
        raise ValueError("Monte Carlo needs at least one path and one step.")
    rng = np.random.default_rng(seed)
    block = max(1, min(int(block), len(history)))
    max_start = len(history) - block
    if max_start <= 0:
        draws = rng.choice(history, size=(n_paths, n_steps), replace=True)
        used_block = len(history)
    else:
        n_blocks = int(np.ceil(n_steps / block))
        starts = rng.integers(0, max_start + 1, size=(n_paths, n_blocks))
        offsets = np.arange(block)
        index = starts[:, :, None] + offsets[None, None, :]
        draws = history[index].reshape(n_paths, n_blocks * block)[:, :n_steps]
        used_block = block
    draws = np.clip(draws, -0.95, None)
    wealth = float(capital) * np.cumprod(1.0 + draws, axis=1)
    wealth = np.column_stack([np.full(n_paths, float(capital)), wealth])
    frame = pd.DataFrame(
        {
            "p05": np.percentile(wealth, 5, axis=0),
            "p25": np.percentile(wealth, 25, axis=0),
            "p50": np.percentile(wealth, 50, axis=0),
            "p75": np.percentile(wealth, 75, axis=0),
            "p95": np.percentile(wealth, 95, axis=0),
        }
    )
    sample_n = min(40, n_paths)
    sample_rows = np.linspace(0, n_paths - 1, sample_n, dtype=int)
    for i, row in enumerate(sample_rows):
        frame[f"s{i:02d}"] = wealth[row]
    if isinstance(series.index, pd.DatetimeIndex):
        frame.index = pd.bdate_range(series.index.max(), periods=n_steps + 1)
    else:
        frame.index = pd.RangeIndex(n_steps + 1)
    terminal = wealth[:, -1]
    meta = {
        "n_paths": n_paths,
        "years": years,
        "block": used_block,
        "method": "Block bootstrap of historical daily constant-mix portfolio returns",
        "terminal_p05": float(np.percentile(terminal, 5)),
        "terminal_p25": float(np.percentile(terminal, 25)),
        "terminal_p50": float(np.percentile(terminal, 50)),
        "terminal_p75": float(np.percentile(terminal, 75)),
        "terminal_p95": float(np.percentile(terminal, 95)),
        "capital": float(capital),
    }
    return frame, meta


def _naive_index(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series[series > 0]
    if isinstance(series.index, pd.DatetimeIndex):
        if series.index.tz is not None:
            series.index = series.index.tz_convert("UTC").tz_localize(None)
        series.index = series.index.normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def _extract_closes(frame: pd.DataFrame, tickers: list[str]) -> dict[str, pd.Series]:
    found: dict[str, pd.Series] = {}
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return found
    columns = frame.columns
    if not isinstance(columns, pd.MultiIndex):
        label = "Close" if "Close" in columns else ("Adj Close" if "Adj Close" in columns else None)
        if label is not None and len(tickers) == 1:
            found[tickers[0]] = _naive_index(frame[label])
        return found
    for ticker in tickers:
        series = None
        for key in ((ticker, "Close"), ("Close", ticker), (ticker, "Adj Close"), ("Adj Close", ticker)):
            if key in columns:
                series = frame[key]
                break
        if series is None:
            continue
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        found[ticker] = _naive_index(series)
    if not found and len(tickers) == 1:
        for label in ("Close", "Adj Close"):
            matches = [col for col in columns if label in col]
            if matches:
                series = frame[matches[0]]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                found[tickers[0]] = _naive_index(series)
                break
    return found


_DOWNLOAD_CACHE: dict[tuple, dict[str, pd.Series]] = {}


def yfinance_download(tickers: list[str], start, end) -> dict[str, pd.Series]:
    import yfinance as yf

    ordered = [ticker for ticker in dict.fromkeys(tickers) if ticker]
    if not ordered:
        return {}
    start_s = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_s = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    key = (tuple(ordered), start_s, end_s)
    if key in _DOWNLOAD_CACHE:
        return _DOWNLOAD_CACHE[key]
    out: dict[str, pd.Series] = {}
    try:
        downloaded = yf.download(
            ordered if len(ordered) > 1 else ordered[0],
            start=start_s,
            end=end_s,
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="column",
        )
        out.update(_extract_closes(downloaded, ordered))
    except Exception:
        out = {}
    missing = [ticker for ticker in ordered if ticker not in out or out[ticker].dropna().empty]
    for ticker in missing:
        try:
            single = yf.download(
                ticker,
                start=start_s,
                end=end_s,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        except Exception:
            continue
        out.update(_extract_closes(single, [ticker]))
    _DOWNLOAD_CACHE[key] = out
    return out


def yahoo_info(ticker: str) -> dict:
    import yfinance as yf

    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    return {
        "name": info.get("longName") or info.get("shortName") or "",
        "currency": info.get("currency") or "",
        "country": info.get("country") or "",
    }


def enrich_metadata(rows: list[dict], info_fn=None) -> list[dict]:
    """Fill blank name, currency, and country from Yahoo `.info`. Existing values stay."""
    info_fn = info_fn or yahoo_info
    enriched = []
    for row in rows:
        item = dict(row)
        ticker = _clean_text(item.get("ticker"))
        needs = ticker and (
            not _clean_text(item.get("currency"))
            or not _clean_text(item.get("country"))
            or not _clean_text(item.get("name"))
            or _clean_text(item.get("name")) == ticker
        )
        if needs:
            try:
                info = info_fn(ticker) or {}
            except Exception:
                info = {}
            if (not _clean_text(item.get("name")) or _clean_text(item.get("name")) == ticker) and info.get("name"):
                item["name"] = info["name"]
            if not _clean_text(item.get("currency")) and info.get("currency"):
                item["currency"] = normalize_currency(info["currency"])[0]
            if not _clean_text(item.get("country")) and info.get("country"):
                item["country"] = info["country"]
        enriched.append(item)
    return enriched


def fx_base_per_unit(frames: dict[str, pd.Series], currency: str, base: str) -> pd.Series | None:
    """Price of 1 unit of `currency` in `base`. None when the two codes match."""
    code, _ = normalize_currency(currency)
    base_code, _ = normalize_currency(base)
    if not code or code == base_code:
        return None
    direct = f"{code}{base_code}=X"
    inverse = f"{base_code}{code}=X"
    if direct in frames and frames[direct].dropna().shape[0] > 3:
        return frames[direct].astype(float)
    if inverse in frames and frames[inverse].dropna().shape[0] > 3:
        inverted = frames[inverse].astype(float).replace(0, np.nan)
        return 1.0 / inverted
    return None


def to_base(prices, currency: str, base: str, fx_frames: dict[str, pd.Series]) -> pd.Series:
    code, scale = normalize_currency(currency)
    base_code, _ = normalize_currency(base)
    local = _naive_index(pd.Series(prices)) * scale
    if not code:
        raise LookupError("Missing listing currency.")
    if code == base_code:
        return local
    fx = fx_base_per_unit(fx_frames, code, base_code)
    if fx is None:
        raise LookupError(f"No FX rate from {code} to {base_code}.")
    aligned = fx.reindex(local.index).ffill(limit=5).bfill(limit=2)
    return (local * aligned).dropna()


def _usable(series: pd.Series | None, min_points: int) -> bool:
    return series is not None and int(series.dropna().shape[0]) >= min_points


def _candidate_chain(instrument: Instrument) -> list[tuple[str, str | None]]:
    chain = [(instrument.ticker, instrument.currency or None)]
    for fallback in instrument.fallbacks:
        chain.append((fallback, None))
    return chain


def fetch_market(spec: PortfolioSpec, downloader=None, info_fn=_AUTO, min_points: int = TRADING_DAYS) -> MarketData:
    """Download adjusted closes, walk each fallback chain, and convert into the base currency."""
    if downloader is None:
        downloader = yfinance_download
        if info_fn is _AUTO:
            info_fn = yahoo_info
    elif info_fn is _AUTO:
        info_fn = lambda ticker: {}

    warnings: list[str] = []
    end = pd.Timestamp(spec.as_of) if spec.as_of else pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=int(spec.lookback_years))
    chains = {holding.ticker: _candidate_chain(holding) for holding in spec.holdings}
    benchmark_chain = _candidate_chain(spec.benchmark)
    requested = []
    currencies = {normalize_currency(spec.base_currency)[0]}
    for chain in list(chains.values()) + [benchmark_chain]:
        for ticker, hinted in chain:
            requested.append(ticker)
            code = listing_currency(ticker, hinted)
            if code:
                currencies.add(normalize_currency(code)[0])
    base = normalize_currency(spec.base_currency)[0]
    fx_tickers = []
    for code in sorted(currencies):
        if code and code != base:
            fx_tickers.append(f"{code}{base}=X")
            fx_tickers.append(f"{base}{code}=X")
    frames = downloader(requested + fx_tickers, start, end)
    fx_frames = {ticker: _naive_index(frames[ticker]) for ticker in fx_tickers if ticker in frames}

    def resolve(chain: list[tuple[str, str | None]], role: str) -> tuple[str, str, pd.Series]:
        for ticker, hinted in chain:
            series = frames.get(ticker)
            if not _usable(series, min_points):
                continue
            info = {}
            resolved_hint = hinted
            if info_fn and not hinted:
                try:
                    info = info_fn(ticker) or {}
                except Exception as exc:
                    warnings.append(f"Metadata lookup failed for {ticker}: {exc}")
            currency = listing_currency(ticker, resolved_hint, info)
            if not currency:
                warnings.append(f"Assuming {base} for {ticker} because no listing currency was found.")
                currency = base
            try:
                converted = to_base(series, currency, spec.base_currency, fx_frames)
            except LookupError as exc:
                warnings.append(f"{ticker}: {exc}")
                continue
            converted = converted.loc[:end].dropna()
            if not _usable(converted, min_points):
                continue
            if ticker != chain[0][0]:
                warnings.append(
                    f"{role}: {chain[0][0]} had no usable history, so {ticker} is the price proxy. "
                    f"Trading currency is {normalize_currency(currency)[0]}. Exposure metadata is unchanged."
                )
            return ticker, normalize_currency(currency)[0], converted
        tried = ", ".join(ticker for ticker, _ in chain)
        raise RuntimeError(f"No usable price history for {role}. Tried: {tried}.")

    prices = {}
    resolved = {}
    resolved_ccy = {}
    for holding in spec.holdings:
        ticker, currency, series = resolve(chains[holding.ticker], holding.ticker)
        prices[holding.ticker] = series
        resolved[holding.ticker] = ticker
        resolved_ccy[holding.ticker] = currency
    bench_ticker, bench_ccy, bench_series = resolve(benchmark_chain, f"benchmark {spec.benchmark.ticker}")
    price_frame = pd.DataFrame(prices).sort_index().ffill(limit=5)
    bench_series = bench_series.reindex(price_frame.index).ffill(limit=5)
    aligned = price_frame.join(bench_series.rename("__benchmark")).dropna(how="any")
    aligned = aligned.loc[:end]
    if aligned.empty:
        raise RuntimeError("No overlapping price history after currency conversion.")
    if len(aligned) < min_points:
        warnings.append(f"Aligned history has {len(aligned)} rows, below the requested {min_points}.")
    if spec.as_of and aligned.index.max() < pd.Timestamp(spec.as_of) - pd.Timedelta(days=7):
        warnings.append(
            f"Latest common bar is {aligned.index.max():%Y-%m-%d}, before the requested as-of date {spec.as_of}."
        )
    resolved_ccy[spec.benchmark.ticker] = bench_ccy
    return MarketData(
        prices=aligned.drop(columns="__benchmark"),
        benchmark=aligned["__benchmark"].rename(spec.benchmark.ticker),
        resolved_tickers=resolved,
        resolved_benchmark=bench_ticker,
        resolved_currencies=resolved_ccy,
        warnings=warnings,
        as_of=pd.Timestamp(aligned.index.max()),
        source="yahoo",
    )


def synthetic_market(spec: PortfolioSpec, n_days: int = TRADING_DAYS * 5, seed: int = 42) -> MarketData:
    """Seeded factor model so the full report can run with no network access."""
    rng = np.random.default_rng(seed)
    anchor = pd.Timestamp(spec.as_of or DEFAULT_AS_OF)
    dates = pd.bdate_range(end=anchor, periods=int(n_days))
    market = rng.normal(0.0003, 0.008, len(dates))
    columns = {}
    for i, holding in enumerate(spec.holdings):
        mu_ann, sig_ann = CLASS_PRIORS.get(holding.asset_class, (0.06, 0.18))
        mu_ann *= 0.82 + 0.36 * ((i * 17) % 10) / 9
        sig_ann *= 0.78 + 0.44 * ((i * 13) % 10) / 9
        mu_d = mu_ann / TRADING_DAYS
        sig_d = sig_ann / np.sqrt(TRADING_DAYS)
        if holding.asset_class == "Equity":
            beta, idio_scale = 0.95, 0.65
        elif holding.asset_class == "Fixed Income":
            beta, idio_scale = -0.12, 0.85
        elif holding.asset_class == "Commodity":
            beta, idio_scale = 0.30, 0.90
        else:
            beta, idio_scale = 0.45, 0.95
        shock = rng.normal(0.0, sig_d * idio_scale, len(dates))
        returns = mu_d + beta * market + shock
        if holding.asset_class == "Crypto":
            jumps = rng.random(len(dates)) < 0.012
            returns = returns + jumps * rng.normal(-0.07, 0.04, len(dates))
        columns[holding.ticker] = returns
    asset_returns = pd.DataFrame(columns, index=dates)
    prices = 100.0 * (1.0 + asset_returns).cumprod()
    equity = [h.ticker for h in spec.holdings if h.asset_class == "Equity"]
    if equity:
        benchmark_r = 0.75 * asset_returns[equity].mean(axis=1) + 0.25 * pd.Series(market, index=dates)
    else:
        benchmark_r = pd.Series(market, index=dates)
    benchmark = 100.0 * (1.0 + benchmark_r).cumprod()
    benchmark.name = spec.benchmark.ticker
    return MarketData(
        prices=prices,
        benchmark=benchmark,
        resolved_tickers={h.ticker: h.ticker for h in spec.holdings},
        resolved_benchmark=spec.benchmark.ticker,
        resolved_currencies={h.ticker: spec.base_currency for h in spec.holdings},
        warnings=["Offline synthetic market: seeded factor model, not Yahoo Finance prices."],
        as_of=pd.Timestamp(dates[-1]),
        source="synthetic",
    )


def returns_from_market(market: MarketData) -> tuple[pd.DataFrame, pd.Series]:
    prices = market.prices.sort_index()
    benchmark = market.benchmark.sort_index()
    aligned = prices.join(benchmark.rename("__benchmark"), how="inner").replace([np.inf, -np.inf], np.nan).dropna(how="any")
    asset_returns = aligned.drop(columns="__benchmark").pct_change().iloc[1:]
    bench_returns = aligned["__benchmark"].pct_change().iloc[1:]
    bench_returns.name = market.benchmark.name or "benchmark"
    return asset_returns, bench_returns


def thesis_weights(spec: PortfolioSpec, columns) -> pd.Series:
    weights = pd.Series({holding.ticker: holding.weight for holding in spec.holdings}, dtype=float)
    weights = weights.reindex(list(columns)).fillna(0.0)
    if float(weights.sum()) <= 0:
        raise ValueError("Portfolio weights sum to zero.")
    return weights / float(weights.sum())


def constraint_notes(spec: PortfolioSpec, weights: pd.Series) -> list[str]:
    notes = []
    hmap = spec.holding_map()
    for ticker, weight in weights.items():
        holding = hmap.get(ticker)
        if holding is None:
            continue
        if weight < holding.min_weight - 1e-6 or weight > holding.max_weight + 1e-6:
            notes.append(
                f"{ticker} is {weight:.2%}, outside its {holding.min_weight:.2%}–{holding.max_weight:.2%} bound."
            )
    totals: dict[str, float] = {}
    for ticker, weight in weights.items():
        holding = hmap.get(ticker)
        if holding is None:
            continue
        totals[holding.asset_class] = totals.get(holding.asset_class, 0.0) + float(weight)
    for name, (lo, hi) in spec.asset_class_caps.items():
        total = totals.get(name, 0.0)
        if total < lo - 1e-6 or total > hi + 1e-6:
            notes.append(f"{name} is {total:.2%}, outside its {lo:.2%}–{hi:.2%} class cap.")
    return notes
