"""Local mandate dashboard.

    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from analyze import BOOK_ORDER, STAT_FIELDS, build_report, export_report, format_report, refresh_black_litterman
from portfolio_engine import (
    STARTER_PATH,
    PortfolioSpec,
    enrich_metadata,
    fetch_market,
    load_portfolio_text,
    synthetic_market,
)
import storage

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("PORTFOLIO_DB", ROOT / "portfolio_store.db"))
ALGO_LABELS = [label for _key, label in BOOK_ORDER]
LABEL_TO_KEY = {label: key for key, label in BOOK_ORDER}

# Plain-language explanations shown by the "?" icons on the metric cards and Comparison columns.
METRIC_HELP = {
    "Expected return": (
        "The average yearly return the book produced over the lookback window — the metric card "
        "label shows how many years. Annualized from daily returns, before compounding; the "
        "optimizers maximize this number. It is history, not a forecast."
    ),
    "Volatility": (
        "How widely daily returns swing, scaled up to a year. "
        "Higher means bumpier rides; lower means steadier growth."
    ),
    "Sharpe": (
        "Reward per unit of total risk: (expected return − risk-free rate) ÷ volatility. "
        "Higher means you were paid better for the risk you took."
    ),
    "Sortino": (
        "Like Sharpe, but only downward swings count as risk — upside volatility is not punished. Higher is better."
    ),
    "VaR 95%": (
        "One-day historical VaR: on the worst 1 day in 20, the book lost at least this much. "
        "Positive numbers are losses."
    ),
    "CVaR 95%": (
        "The average loss across the worst 5% of days — the damage to expect once a VaR day actually happens."
    ),
    "Diversification": (
        "Sum of each holding's own risk ÷ the portfolio's risk. "
        "1 means a single asset; higher means the holdings tend not to fall together."
    ),
    "Beta": (
        "How strongly the book moves with the benchmark. "
        "1.2 means it typically moves 1.2% for every 1% the benchmark moves."
    ),
    "Max drawdown": (
        "The deepest peak-to-trough fall of the wealth path in the lookback. "
        "−5% means it was at some point down 5% from a high."
    ),
    "CAGR": "Compound annual growth rate — the smooth yearly return once compounding is included.",
}

# Blank-book defaults and the empty grid shape for a brand-new portfolio.
DEFAULT_BENCHMARK = "SWDA.MI"
DEFAULT_BENCHMARK_FALLBACKS = ("IWDA.AS", "URTH")
HOLDINGS_COLUMNS = ("ticker", "name", "weight_pct", "asset_class", "country", "region", "currency", "min_pct", "max_pct", "fallbacks")
NUMERIC_HOLDINGS = ("weight_pct", "min_pct", "max_pct")


def empty_holdings_frame() -> pd.DataFrame:
    """An editable but empty holdings grid for a brand-new book."""
    return pd.DataFrame(
        {column: pd.Series(dtype=float if column in NUMERIC_HOLDINGS else str) for column in HOLDINGS_COLUMNS}
    )


def blank_portfolio_record() -> dict:
    """A fresh untitled book: no holdings yet, default mandate settings."""
    return {
        "name": "Untitled portfolio",
        "description": "",
        "capital": 10_000_000.0,
        "benchmark": DEFAULT_BENCHMARK,
        "benchmark_name": DEFAULT_BENCHMARK,
        "benchmark_fallbacks": list(DEFAULT_BENCHMARK_FALLBACKS),
        "risk_free_rate": 0.025,
        "start_date": None,
        "end_date": None,
        "lookback_years": 5,
        "base_currency": "EUR",
        "holdings": [],
        "caps": {},
        "active_algorithm": "Thesis / custom",
        "views": [],
        "draft": True,
    }

CSS = """
<style>
  .stApp, [data-testid="stHeader"], [data-testid="stSidebar"] { background: #FFFFFF; color: #444444; }
  [data-testid="stSidebar"] { border-right: 1px solid #EAECEF; }
  [data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #EAECEF;
    border-radius: 10px;
    padding: 8px 12px;
  }
  [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] { color: #666666; }
  [data-testid="stMetricValue"] { color: #444444; }
  h1, h2, h3, h4 { color: #444444; font-weight: 500; letter-spacing: -0.01em; }
  [data-testid="stCaptionContainer"] { color: #666666; }
  div[data-baseweb="tab-highlight"] { background-color: #045CC4 !important; }
</style>
"""


_TRUTHY = {"1", "true", "yes"}
_FLAG_NAMES = ("READONLY", "READ_ONLY")


def _explicit_flag(mapping, names=_FLAG_NAMES) -> bool | None:
    """Return True/False when a flag is set, or None when every name is absent or blank."""
    try:
        keys = mapping
    except Exception:
        return None
    for name in names:
        try:
            present = name in keys
        except Exception:
            return None
        if not present:
            continue
        try:
            raw = mapping[name]
        except Exception:
            return None
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        return text.lower() in _TRUTHY
    return None


def _read_streamlit_secrets():
    """Streamlit secrets, or None when the runtime has no secrets file."""
    try:
        import streamlit as st

        return st.secrets
    except Exception:
        return None


def readonly_enabled(secrets=None) -> bool:
    """True when READONLY or READ_ONLY is 1, true, or yes.

    Environment variables win. When they are unset, Streamlit secrets are
    checked so Community Cloud can set ``READONLY = "true"`` without a
    writable database. Local runs default to False.
    """
    flagged = _explicit_flag(os.environ)
    if flagged is not None:
        return flagged
    source = _read_streamlit_secrets() if secrets is None else secrets
    if source is None:
        return False
    try:
        flagged = _explicit_flag(source)
    except Exception:
        return False
    return bool(flagged)


def session_portfolios(db_path, readonly: bool) -> tuple[list[dict], dict]:
    """Catalog plus the book to open. Read-only mode never creates or updates the database.

    Both modes open christy. Read-only mode builds christy and finale from the
    preset files in memory. Writable mode seeds both presets into SQLite.
    """
    if readonly:
        return storage.readonly_catalog(db_path), storage.builtin_record(storage.CHRISTY_NAME)
    storage.ensure_seeded(db_path, STARTER_PATH)
    catalog = storage.list_portfolios(db_path)
    record = storage.load_portfolio_record(db_path, storage.CHRISTY_NAME)
    return catalog, record


def load_choice(db_path, name: str, readonly: bool) -> dict:
    """Load a sidebar selection. Built-in presets stay in memory when read-only."""
    if readonly and name in storage.BUILTIN_PRESETS:
        return storage.builtin_record(name)
    if readonly:
        return storage.load_portfolio_readonly(db_path, name)
    return storage.load_portfolio_record(db_path, name)


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


# Session key for the Portfolio ticker searchbox. Cleared after a successful
# add so the last suggestion does not refill the form.
TICKER_SEARCH_KEY = "ticker_search"

CLASS_BY_QUOTE_TYPE = {
    "EQUITY": "Equity",
    "ETF": "Equity",
    "MUTUALFUND": "Equity",
    "INDEX": "Equity",
    "CRYPTOCURRENCY": "Crypto",
    "COMMODITY": "Commodity",
    "BOND": "Fixed Income",
}


def asset_class_for_quote_type(quote_type) -> str:
    """Best-effort mandate asset class for a Yahoo quote type; blank when unknown."""
    return CLASS_BY_QUOTE_TYPE.get(str(quote_type or "").strip().upper(), "")


def quote_search_options(quotes) -> list[tuple[str, dict]]:
    """(label, value) pairs for the ticker searchbox. The value carries prefill fields."""
    options = []
    for quote in quotes or []:
        symbol = str(quote.get("symbol") or "").strip()
        if not symbol:
            continue
        name = str(quote.get("shortname") or quote.get("longname") or "").strip() or symbol
        tail = " · ".join(
            str(part)
            for part in (quote.get("exchDisp") or quote.get("exchange"), quote.get("currency"))
            if part
        )
        label = f"{symbol} — {name}" + (f" ({tail})" if tail else "")
        options.append((label, {"symbol": symbol, "name": name, "quote_type": quote.get("quoteType")}))
    return options


def yahoo_symbol_search(query: str, limit: int = 8) -> list[dict]:
    """Yahoo Finance symbol search. Returns [] on failure so a dead network never breaks the box."""
    text = str(query or "").strip()
    if not text:
        return []
    try:
        import yfinance as yf

        if not hasattr(yf, "Search"):
            return []
        return list(yf.Search(text, max_results=limit, news_count=0).quotes or [])
    except Exception:
        return []


def holdings_frame(spec: PortfolioSpec) -> pd.DataFrame:
    rows = []
    for holding in spec.holdings:
        rows.append(
            {
                "ticker": holding.ticker,
                "name": holding.name,
                "weight_pct": round(holding.weight * 100, 4),
                "asset_class": holding.asset_class,
                "country": holding.country,
                "region": holding.region,
                "currency": holding.currency,
                "min_pct": round(holding.min_weight * 100, 2),
                "max_pct": round(holding.max_weight * 100, 2),
                "fallbacks": ", ".join(holding.fallbacks),
            }
        )
    return pd.DataFrame(rows)


def empty_views() -> pd.DataFrame:
    return pd.DataFrame(columns=["ticker", "view", "relative_ticker", "expected_return_pct", "confidence_pct"])


def views_frame(views) -> pd.DataFrame:
    frame = empty_views()
    rows = []
    for view in views or []:
        expected = view.get("expected_return_pct")
        if expected is None and view.get("expected_return") is not None:
            expected = float(view["expected_return"]) * 100.0
        confidence = view.get("confidence_pct")
        if confidence is None and view.get("confidence") is not None:
            confidence = float(view["confidence"]) * (100.0 if float(view["confidence"]) <= 1.5 else 1.0)
        rows.append(
            {
                "ticker": view.get("ticker", ""),
                "view": view.get("view") or view.get("kind") or "absolute",
                "relative_ticker": view.get("relative_ticker") or "",
                "expected_return_pct": expected if expected is not None else 0.0,
                "confidence_pct": confidence if confidence is not None else 50.0,
            }
        )
    if not rows:
        return frame
    return pd.DataFrame(rows)


def parse_views(frame: pd.DataFrame) -> list[dict]:
    parsed = []
    if frame is None or frame.empty:
        return parsed
    for row in frame.to_dict(orient="records"):
        ticker = str(row.get("ticker") or "").strip()
        if not ticker or ticker.lower() == "nan":
            continue
        relative = str(row.get("relative_ticker") or "").strip()
        if relative.lower() == "nan":
            relative = ""
        parsed.append(
            {
                "ticker": ticker,
                "view": str(row.get("view") or "absolute"),
                "relative_ticker": relative,
                "expected_return_pct": float(row.get("expected_return_pct") or 0),
                "confidence_pct": float(row.get("confidence_pct") or 0),
            }
        )
    return parsed


def spec_from_controls(frame: pd.DataFrame, controls: dict) -> PortfolioSpec:
    holdings = []
    for row in frame.to_dict(orient="records"):
        ticker = str(row.get("ticker") or "").strip()
        if not ticker or ticker.lower() == "nan":
            continue
        holdings.append(
            {
                "ticker": ticker,
                "name": row.get("name") or ticker,
                "weight_pct": float(row.get("weight_pct") or 0),
                "asset_class": row.get("asset_class") or "Unclassified",
                "country": row.get("country") or "",
                "region": row.get("region") or "",
                "currency": "" if row.get("currency") is None else str(row.get("currency")),
                "min_pct": float(row.get("min_pct") or 0),
                "max_pct": float(100 if row.get("max_pct") in (None, "") else row.get("max_pct")),
                "fallbacks": "" if row.get("fallbacks") is None else str(row.get("fallbacks")),
            }
        )
    payload = {
        "name": controls["name"],
        "base_currency": controls["base_currency"],
        "capital": controls["capital"],
        "as_of": None if controls["latest"] else controls["as_of"],
        "lookback_years": controls["lookback_years"],
        "risk_free_rate": controls["risk_free_rate"],
        "asset_class_caps": controls["caps"],
        "benchmark": {
            "ticker": controls["benchmark"],
            "name": controls["benchmark_name"],
            "asset_class": "Equity",
            "country": "World",
            "region": "Global",
            "currency": controls.get("benchmark_currency") or "",
            "fallbacks": controls["benchmark_fallbacks"],
        },
        "holdings": holdings,
    }
    return load_portfolio_text("book.json", json.dumps(payload))


def _pct(value) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.2%}"


def _num(value) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.2f}"


def comparison_frame(report) -> pd.DataFrame:
    rows = []
    for key, _label in BOOK_ORDER:
        stats = report.books[key].stats
        rows.append(
            {
                "Book": report.books[key].label,
                "Expected return": _pct(stats["annualized_mean"]),
                "Volatility": _pct(stats["volatility"]),
                "Sharpe": _num(stats["sharpe"]),
                "Sortino": _num(stats["sortino"]),
                "VaR 95%": _pct(stats["var_95_1d_historical"]),
                "CVaR 95%": _pct(stats["cvar_95_1d"]),
                "Diversification": _num(stats["diversification_ratio"]),
                "Beta": _num(stats["beta"]),
                "Max drawdown": _pct(stats["max_drawdown"]),
                "CAGR": _pct(stats["cagr"]),
            }
        )
    return pd.DataFrame(rows)


def _zip_directory(directory: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    return buffer.getvalue()


def _apply_record(record: dict) -> None:
    import streamlit as st

    st.session_state.editor_df = pd.DataFrame(record["holdings"]) if record["holdings"] else empty_holdings_frame()
    st.session_state.editor_nonce = st.session_state.get("editor_nonce", 0) + 1
    st.session_state.views_df = views_frame(record.get("views"))
    st.session_state.views_nonce = st.session_state.get("views_nonce", 0) + 1
    st.session_state.caps = record.get("caps") or {}
    st.session_state.active_name = record["name"]
    st.session_state.draft = bool(record.get("draft"))
    st.session_state.save_name = record["name"]
    st.session_state.description = record.get("description") or ""
    st.session_state.capital = float(record["capital"])
    st.session_state.rf_pct = float(record["risk_free_rate"]) * 100.0
    st.session_state.lookback = int(record.get("lookback_years") or 5)
    st.session_state.as_of_date = pd.Timestamp(record.get("end_date") or "2026-12-04").date()
    st.session_state.use_latest = not bool(record.get("end_date"))
    st.session_state.benchmark = record["benchmark"]
    st.session_state.benchmark_fallbacks = ", ".join(record.get("benchmark_fallbacks") or [])
    st.session_state.algorithm_label = record.get("active_algorithm") or "Thesis / custom"
    if st.session_state.algorithm_label not in ALGO_LABELS:
        st.session_state.algorithm_label = "Thesis / custom"
    st.session_state.bl_prior = "thesis"
    st.session_state.benchmark_meta = {
        "name": record.get("benchmark_name") or record["benchmark"],
        "currency": "",
        "base_currency": record.get("base_currency") or "EUR",
    }
    for name, bounds in st.session_state.caps.items():
        st.session_state[f"cap_min_{name}"] = float(bounds.get("min", 0.0))
        st.session_state[f"cap_max_{name}"] = float(bounds.get("max", 1.0))
    st.session_state.pop("report", None)


def _record_from_ui(frame, controls, views) -> dict:
    return {
        "name": controls["name"],
        "description": controls["description"],
        "capital": controls["capital"],
        "benchmark": controls["benchmark"],
        "benchmark_name": controls["benchmark_name"],
        "benchmark_fallbacks": [part.strip() for part in controls["benchmark_fallbacks"].split(",") if part.strip()],
        "risk_free_rate": controls["risk_free_rate"],
        "start_date": None,
        "end_date": None if controls["latest"] else controls["as_of"],
        "lookback_years": controls["lookback_years"],
        "base_currency": controls["base_currency"],
        "holdings": frame.to_dict(orient="records"),
        "caps": controls["caps"],
        "active_algorithm": controls["algorithm"],
        "views": views,
    }


def main() -> None:
    import streamlit as st
    from streamlit_searchbox import st_searchbox

    st.set_page_config(page_title="Mandate Portfolio Analyzer", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    readonly = readonly_enabled()
    if "booted" not in st.session_state:
        _catalog, record = session_portfolios(DB_PATH, readonly)
        st.session_state.pending_record = record
        st.session_state.booted = True
    if st.session_state.get("pending_record"):
        _apply_record(st.session_state.pop("pending_record"))

    if readonly:
        names = [row["name"] for row in storage.readonly_catalog(DB_PATH)]
    else:
        names = [row["name"] for row in storage.list_portfolios(DB_PATH)]
    if st.session_state.active_name not in names and names:
        st.session_state.active_name = storage.CHRISTY_NAME if storage.CHRISTY_NAME in names else names[0]
    st.sidebar.header("Portfolio")
    if readonly:
        st.sidebar.markdown(
            '<span style="display:inline-block;padding:2px 8px;border:1px solid #EAECEF;border-radius:999px;color:#666666;font-size:0.8rem;">Read-only</span>',
            unsafe_allow_html=True,
        )
        st.sidebar.caption("Edits stay in this session. Save, delete, and reset are off.")
    draft = bool(st.session_state.get("draft"))
    if not draft and names and st.session_state.active_name not in names:
        st.session_state.active_name = names[0]
    if len(names) > 1 and not draft:
        choice = st.sidebar.selectbox("Book", names, index=names.index(st.session_state.active_name))
        if choice != st.session_state.active_name:
            try:
                st.session_state.pending_record = load_choice(DB_PATH, choice, readonly)
            except KeyError:
                st.session_state.pending_record = storage.builtin_record(storage.CHRISTY_NAME)
                choice = storage.CHRISTY_NAME
            st.session_state.active_name = choice
            st.rerun()
    elif draft:
        st.sidebar.caption(f"Editing **{st.session_state.active_name}** — not saved yet. Save it, or use Reset preset to go back.")
    else:
        st.sidebar.caption(names[0] if names else "")

    save_clicked = False
    delete_clicked = False
    reset_clicked = False
    if not readonly:
        st.sidebar.text_input("Name", key="save_name", help="Saving under a new name creates a copy of the current book.")
        st.sidebar.text_input("Description", key="description")
        if st.sidebar.button("New portfolio", use_container_width=True):
            st.session_state.pending_record = blank_portfolio_record()
            st.rerun()
        book_cols = st.sidebar.columns(2)
        save_clicked = book_cols[0].button("Save", type="primary", use_container_width=True)
        delete_clicked = book_cols[1].button("Delete", use_container_width=True)
        reset_clicked = st.sidebar.button("Reset preset", use_container_width=True)

    st.sidebar.header("Mandate")
    capital = st.sidebar.number_input("Capital", min_value=1.0, step=100000.0, format="%.0f", key="capital")
    lookback = st.sidebar.slider("Lookback (years)", 1, 10, key="lookback")
    as_of = st.sidebar.date_input("As-of date", key="as_of_date")
    latest = st.sidebar.checkbox("Use latest available bar", key="use_latest")
    rf_pct = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, max_value=20.0, step=0.1, key="rf_pct")
    benchmark = st.sidebar.text_input("Benchmark", key="benchmark")
    algorithm = st.sidebar.selectbox("Algorithm", ALGO_LABELS, key="algorithm_label")

    with st.sidebar.expander("Model & data settings"):
        benchmark_fallbacks = st.text_input("Benchmark fallbacks", key="benchmark_fallbacks")
        bl_prior = st.selectbox(
            "Black-Litterman prior",
            ["thesis", "equal"],
            format_func=lambda value: "Thesis weights" if value == "thesis" else "Equal weight",
            key="bl_prior",
        )
        offline_default = os.environ.get("PORTFOLIO_OFFLINE") == "1"
        if "offline" not in st.session_state:
            st.session_state.offline = offline_default
        offline = st.checkbox("Offline synthetic market", key="offline")
        mc_default = int(os.environ.get("PORTFOLIO_MC_PATHS", "1000"))
        year_default = float(os.environ.get("PORTFOLIO_MC_YEARS", "4"))
        if "mc_paths" not in st.session_state:
            st.session_state.mc_paths = max(200, mc_default)
        if "mc_years" not in st.session_state:
            st.session_state.mc_years = min(5.0, max(3.0, year_default))
        paths = st.number_input("Monte Carlo paths", min_value=200, max_value=5000, step=100, key="mc_paths")
        years = st.slider("Monte Carlo years", 3.0, 5.0, step=1.0, key="mc_years")

    st.sidebar.caption("The mandate report uses at least 1,000 paths. View edits refresh Black-Litterman on the cached prices.")
    run_clicked = st.sidebar.button("Run analysis", type="primary", use_container_width=True)
    export_clicked = st.sidebar.button("Export PNG, JSON, and CSV", use_container_width=True)

    st.title("Mandate Portfolio Analyzer")
    st.caption("Long-only book in the base currency. Prices from Yahoo Finance. Optimized results are in-sample.")
    if readonly:
        st.caption("Read-only deployment. christy and finale are loaded in memory, and nothing is written to the portfolio database.")

    portfolio_tab, comparison_tab, allocation_tab, performance_tab, risk_tab, views_tab, exposure_tab = st.tabs(
        ["Portfolio", "Comparison", "Allocation", "Performance", "Risk", "Views", "Exposure"]
    )

    with portfolio_tab:
        st.subheader("Add a holding")
        pick = None
        if not offline:
            @st.cache_data(ttl=3600, show_spinner=False)
            def cached_symbol_search(query: str) -> list[dict]:
                return yahoo_symbol_search(query)

            pick = st_searchbox(
                lambda query: quote_search_options(cached_symbol_search(query)),
                label="Search a stock",
                placeholder="Type a company or ticker — suggestions appear as you type",
                key=TICKER_SEARCH_KEY,
                clear_on_submit=True,
            )
            st.caption("Live suggestions from Yahoo Finance. Pick one to fill the form, or enter a ticker manually.")
            if isinstance(pick, dict) and str(pick.get("symbol") or "").strip():
                symbol = str(pick["symbol"]).strip()
                if symbol != st.session_state.get("applied_pick_symbol"):
                    st.session_state.applied_pick_symbol = symbol
                    st.session_state["new_ticker"] = symbol
                    st.session_state["new_name"] = str(pick.get("name") or "")
                    asset_class = asset_class_for_quote_type(pick.get("quote_type"))
                    if asset_class:
                        st.session_state["new_class"] = asset_class
        with st.form("add_holding", clear_on_submit=True):
            form_cols = st.columns([1.2, 1.4, 1.2, 1.2, 0.8])
            # Keys match the session-state writes above. Without them, Streamlit
            # ignores the picked symbol and name and the form stays blank.
            new_ticker = form_cols[0].text_input("Ticker", placeholder="NVDA", key="new_ticker")
            new_name = form_cols[1].text_input("Name", placeholder="Optional", key="new_name")
            new_class = form_cols[2].selectbox(
                "Asset class", ["", "Equity", "Fixed Income", "Commodity", "Crypto"], key="new_class"
            )
            new_country = form_cols[3].text_input("Country", placeholder="Optional")
            new_weight = form_cols[4].number_input("Weight %", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            add_clicked = st.form_submit_button("Add")
        if add_clicked:
            ticker = new_ticker.strip()
            current = st.session_state.editor_df.copy()
            existing = {str(value).strip().upper() for value in current.get("ticker", [])}
            if not ticker:
                st.error("Enter a ticker.")
            elif ticker.upper() in existing:
                st.error(f"{ticker} is already in the book.")
            else:
                row = {
                    "ticker": ticker,
                    "name": new_name.strip(),
                    "weight_pct": float(new_weight),
                    "asset_class": new_class,
                    "country": new_country.strip(),
                    "region": "",
                    "currency": "",
                    "min_pct": 0.0,
                    "max_pct": 100.0,
                    "fallbacks": "",
                }
                if not offline and not (row["name"] and row["asset_class"] and row["country"] and row["currency"]):
                    try:
                        filled = enrich_metadata([row])[0]
                        row.update({key: filled.get(key) or row.get(key) for key in ("name", "currency", "country")})
                    except Exception as exc:
                        st.warning(f"Yahoo metadata was not available: {exc}")
                row["name"] = row["name"] or ticker
                row["asset_class"] = row["asset_class"] or "Unclassified"
                row["country"] = row["country"] or "Unclassified"
                st.session_state.editor_df = pd.concat([current, pd.DataFrame([row])], ignore_index=True)
                st.session_state.editor_nonce += 1
                # streamlit-searchbox keeps returning the last pick until its
                # session entry is removed. Drop it with the form clear so the
                # next run does not write that pick back into Ticker and Name.
                st.session_state.pop(TICKER_SEARCH_KEY, None)
                st.session_state.pop("applied_pick_symbol", None)
                st.rerun()

        edited = st.data_editor(
            st.session_state.editor_df,
            num_rows="dynamic",
            width="stretch",
            key=f"holdings_{st.session_state.editor_nonce}",
            column_config={
                "weight_pct": st.column_config.NumberColumn("Weight %", min_value=0.0, max_value=100.0, step=0.1, format="%.2f"),
                "min_pct": st.column_config.NumberColumn("Min %", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"),
                "max_pct": st.column_config.NumberColumn("Max %", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"),
            },
        )
        weight_sum = float(pd.to_numeric(edited.get("weight_pct", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
        st.caption(f"Weights sum to {weight_sum:.2f}%. Run analysis rescales them to 100% if you have not normalized.")
        tickers = [str(value) for value in edited.get("ticker", []) if str(value).strip() and str(value).lower() != "nan"]
        remove_pick = st.multiselect("Remove holdings", tickers)
        action_cols = st.columns(2)
        if action_cols[0].button("Remove selected") and remove_pick:
            kept = edited.loc[~edited["ticker"].astype(str).isin(remove_pick)].copy()
            st.session_state.editor_df = kept
            st.session_state.editor_nonce += 1
            st.rerun()
        if action_cols[1].button("Normalize weights to 100%"):
            scaled = edited.copy()
            weights = pd.to_numeric(scaled["weight_pct"], errors="coerce").fillna(0.0)
            if float(weights.sum()) <= 0:
                st.error("Add a positive weight before normalizing.")
            else:
                scaled["weight_pct"] = weights / float(weights.sum()) * 100.0
                st.session_state.editor_df = scaled
                st.session_state.editor_nonce += 1
                st.rerun()

        classes = list(dict.fromkeys(list(st.session_state.caps) + [str(value) for value in edited.get("asset_class", []) if str(value).strip()]))
        caps = {}
        st.markdown("**Asset-class caps**")
        for name in classes:
            if not str(name).strip() or str(name).lower() == "nan":
                continue
            stored = st.session_state.caps.get(name, {"min": 0.0, "max": 1.0})
            if f"cap_min_{name}" not in st.session_state:
                st.session_state[f"cap_min_{name}"] = float(stored.get("min", 0.0))
            if f"cap_max_{name}" not in st.session_state:
                st.session_state[f"cap_max_{name}"] = float(stored.get("max", 1.0))
            left, right = st.columns(2)
            lo = left.number_input(f"{name} min", 0.0, 1.0, step=0.01, key=f"cap_min_{name}")
            hi = right.number_input(f"{name} max", 0.0, 1.0, step=0.01, key=f"cap_max_{name}")
            caps[str(name)] = {"min": float(lo), "max": float(hi)}

    with views_tab:
        st.subheader("Black-Litterman views")
        st.caption("Absolute: the ticker's expected annual return. Relative: how many percentage points the ticker outperforms the second ticker. Confidence is 0–100. Edits refresh the posterior on the last downloaded prices.")
        views_edited = st.data_editor(
            st.session_state.views_df if not st.session_state.views_df.empty else empty_views(),
            num_rows="dynamic",
            width="stretch",
            key=f"views_{st.session_state.views_nonce}",
            column_config={
                "view": st.column_config.SelectboxColumn("View", options=["absolute", "relative"]),
                "expected_return_pct": st.column_config.NumberColumn("Expected return %", step=0.5, format="%.2f"),
                "confidence_pct": st.column_config.NumberColumn("Confidence %", min_value=0.0, max_value=100.0, step=5.0, format="%.0f"),
                "relative_ticker": st.column_config.TextColumn("Relative ticker"),
            },
        )

    meta = st.session_state.get("benchmark_meta") or {"name": benchmark, "currency": "", "base_currency": "EUR"}
    controls = {
        "name": st.session_state.save_name.strip() or st.session_state.active_name,
        "description": st.session_state.description,
        "base_currency": meta.get("base_currency") or "EUR",
        "capital": float(capital),
        "latest": bool(latest),
        "as_of": pd.Timestamp(as_of).strftime("%Y-%m-%d"),
        "lookback_years": int(lookback),
        "risk_free_rate": float(rf_pct) / 100.0,
        "benchmark": benchmark.strip(),
        "benchmark_name": meta.get("name") or benchmark,
        "benchmark_currency": meta.get("currency") or "",
        "benchmark_fallbacks": benchmark_fallbacks,
        "caps": caps,
        "algorithm": algorithm,
    }
    views = parse_views(views_edited)

    if delete_clicked:
        try:
            storage.delete_portfolio(DB_PATH, st.session_state.active_name)
        except storage.ProtectedPortfolio as exc:
            st.sidebar.error(str(exc))
        else:
            st.session_state.pending_record = storage.load_portfolio_record(DB_PATH, storage.CHRISTY_NAME)
            st.session_state.active_name = storage.CHRISTY_NAME
            st.rerun()
    if reset_clicked:
        active = st.session_state.active_name
        if active not in storage.BUILTIN_PRESETS:
            st.sidebar.error("Select christy or finale to reset that built-in preset.")
        else:
            storage.reset_preset(DB_PATH, active)
            st.session_state.pending_record = storage.load_portfolio_record(DB_PATH, active)
            st.session_state.active_name = active
            st.rerun()
    if save_clicked:
        try:
            stored = storage.save_portfolio(DB_PATH, _record_from_ui(edited, controls, views))
            st.session_state.active_name = stored["name"]
            st.session_state.draft = False
            st.sidebar.success(f"Saved {stored['name']}")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc))

    def run_analysis():
        spec = spec_from_controls(edited, controls)
        if offline:
            market = synthetic_market(spec)
        else:
            market = fetch_market(spec)
        frontier_points = int(os.environ.get("PORTFOLIO_FRONTIER", "21"))
        report = build_report(
            spec,
            market,
            mc_paths=int(paths),
            mc_years=float(years),
            frontier_points=frontier_points,
            views=views,
            bl_prior=bl_prior,
        )
        if not readonly:
            try:
                storage.save_run(DB_PATH, st.session_state.active_name, {"as_of": str(market.as_of), "source": market.source})
            except KeyError:
                pass
        st.session_state.report = report
        st.session_state.editor_df = holdings_frame(spec)
        st.session_state.caps = {name: {"min": lo, "max": hi} for name, (lo, hi) in spec.asset_class_caps.items()}

    autorun = os.environ.get("PORTFOLIO_AUTORUN") == "1"
    if run_clicked or (autorun and "report" not in st.session_state):
        try:
            with st.spinner("Running every allocation and the charts..."):
                run_analysis()
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    report = st.session_state.get("report")
    if report is not None and (views != report.views or bl_prior != report.bl_prior):
        try:
            st.session_state.report = refresh_black_litterman(report, views, bl_prior)
            report = st.session_state.report
        except Exception as exc:
            st.warning(f"Black-Litterman did not refresh: {exc}")

    book_key = LABEL_TO_KEY.get(algorithm, "thesis")
    if report is None:
        note = "christy and finale are loaded in memory." if readonly else "christy and finale are already loaded from the local database."
        for tab in (comparison_tab, allocation_tab, performance_tab, risk_tab, views_tab, exposure_tab):
            with tab:
                st.info(f"**Analysis has not been run yet** — click **Run analysis** in the left sidebar. {note}")
        return

    if report.warnings:
        with st.expander("Data notes", expanded=False):
            for note in report.warnings:
                st.write(note)

    from charts import plotly_figures

    figures = plotly_figures(report, book_key)
    book = report.books[book_key]
    stats = book.stats
    lookback_years = int(report.spec.lookback_years)
    metrics = [
        (
            f"Expected return ({lookback_years}y)",
            _pct(stats["annualized_mean"]),
            f"The annualized mean of daily returns over the {lookback_years}-year lookback ending "
            f"{report.market.as_of.date()}. The optimizers maximize this number — it is history, not a forecast.",
        ),
        ("Volatility", _pct(stats["volatility"]), METRIC_HELP["Volatility"]),
        ("Sharpe", _num(stats["sharpe"]), METRIC_HELP["Sharpe"]),
        ("Sortino", _num(stats["sortino"]), METRIC_HELP["Sortino"]),
        ("VaR 95% 1-day", _pct(stats["var_95_1d_historical"]), METRIC_HELP["VaR 95%"]),
        ("CVaR 95% 1-day", _pct(stats["cvar_95_1d"]), METRIC_HELP["CVaR 95%"]),
        ("Diversification", _num(stats["diversification_ratio"]), METRIC_HELP["Diversification"]),
        ("Max drawdown", _pct(stats["max_drawdown"]), METRIC_HELP["Max drawdown"]),
    ]
    for row in range(0, len(metrics), 4):
        columns = st.columns(4)
        for column, (label, value, text) in zip(columns, metrics[row : row + 4]):
            column.metric(label, value, help=text)

    with comparison_tab:
        st.dataframe(
            comparison_frame(report),
            width="stretch",
            hide_index=True,
            column_config={
                name: st.column_config.Column(name, help=text) for name, text in METRIC_HELP.items()
            },
        )
        st.plotly_chart(figures["algorithm_comparison"], width="stretch")
        st.plotly_chart(figures["efficient_frontier"], width="stretch")
    with allocation_tab:
        st.plotly_chart(figures["allocation"], width="stretch")
        st.plotly_chart(figures["risk_contribution"], width="stretch")
    with performance_tab:
        st.plotly_chart(figures["drawdown"], width="stretch")
        st.plotly_chart(figures["backtest_var"], width="stretch")
        st.plotly_chart(figures["relative_performance"], width="stretch")
        st.plotly_chart(figures["holdings_table"], width="stretch")
    with risk_tab:
        st.plotly_chart(figures["monte_carlo"], width="stretch")
        meta_mc = report.mc_meta[book_key]
        st.caption(
            f"Terminal wealth on €{report.spec.capital:,.0f}: "
            f"5th €{meta_mc['terminal_p05']:,.0f} · median €{meta_mc['terminal_p50']:,.0f} · 95th €{meta_mc['terminal_p95']:,.0f}."
        )
        st.plotly_chart(figures["correlation"], width="stretch")
    with views_tab:
        bl = report.books["black_litterman"]
        st.write(bl.message)
        if not bl.weights.empty:
            shown = bl.weights.sort_values(ascending=False).map(lambda value: f"{value:.2%}").rename("Posterior weight")
            st.dataframe(shown, width="stretch")
    with exposure_tab:
        st.plotly_chart(figures["asset_class"], width="stretch")
        st.plotly_chart(figures["country_exposure"], width="stretch")

    with st.expander("Full metric printout"):
        st.code(format_report(report, book_key))
        st.json({field: book.stats.get(field) for field in STAT_FIELDS})

    if export_clicked:
        try:
            if readonly:
                with tempfile.TemporaryDirectory(prefix="econanalizer-") as tmp:
                    outdir = Path(tmp)
                    export_report(report, outdir, book_key)
                    payload = _zip_directory(outdir)
                st.sidebar.success("Report pack is ready to download.")
            else:
                outdir = Path("output")
                export_report(report, outdir, book_key)
                payload = _zip_directory(outdir)
                st.sidebar.success(f"Wrote the report pack to {outdir.resolve()}")
            st.sidebar.download_button(
                "Download report zip",
                data=payload,
                file_name="mandate_report.zip",
                mime="application/zip",
            )
        except Exception as exc:
            st.sidebar.error(str(exc))


if __name__ == "__main__" or _running_in_streamlit():
    main()
