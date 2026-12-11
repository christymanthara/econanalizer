# Contributing to econanalizer

Thanks for wanting to improve the project. This guide covers setup, the development workflow, and the conventions the codebase follows.

## Getting started

You need Python 3.10+ and git. [uv](https://docs.astral.sh/uv/) is the fastest way to set up, but plain pip works too.

```bash
git clone git@github.com:christymanthara/econanalizer.git
cd econanalizer

# uv
uv venv
uv pip install -r requirements.txt
uv run streamlit run app.py        # the dashboard
uv run python analyze.py --offline # the CLI report, no network needed

# pip equivalent
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate elsewhere)
pip install -r requirements.txt
streamlit run app.py
```

First launch seeds the built-in books into a local `portfolio_store.db` (gitignored). Nothing is uploaded anywhere; prices come from Yahoo Finance and are converted into the base currency before any math.

## Development workflow

1. Branch from `main` with a short descriptive name: `git checkout -b feature/ticker-search`.
2. Keep commits small and focused. Subject lines are short and imperative ("Add dashboard screenshots to the README", "Fix Exposure tab spacing"); use the body for the why.
3. Push the branch and open a pull request against `main`. Describe what changed and why; screenshots help for UI work.
4. Update `README.md` when behavior or features change.

## Tests

```bash
pytest
```

The whole suite runs offline: `portfolio_engine.synthetic_market` replaces Yahoo, and deterministic series cover Sharpe, Sortino, VaR, CVaR, the diversification ratio, beta, drawdown, and the optimizers. Never add a test that needs the network.

| File | Covers |
| --- | --- |
| `tests/test_engine.py` | Metrics, optimizers, CLI export, and data plumbing |
| `tests/test_storage.py` | SQLite create, load, update, list, delete, presets |
| `tests/test_readonly.py` | `READONLY` parsing and the read-only dashboard |
| `tests/test_search.py` | Ticker-search helpers |
| `tests/test_metric_help.py` | Tooltip coverage for every displayed metric |
| `tests/test_not_run_tabs.py` | The not-run notice on each results tab |
| `tests/test_new_portfolio.py` | The New portfolio draft flow |

Dashboard behavior is tested with `streamlit.testing.v1.AppTest` (see `tests/test_not_run_tabs.py` for the pattern). If you change the UI, add or extend an AppTest that locks in the new behavior.

## Project layout

| Path | What it does |
| --- | --- |
| `app.py` | The Streamlit dashboard: sidebar, tabs, run flow, export |
| `analyze.py` | Report builder: metrics, `STAT_FIELDS`, `build_report`, `format_report`, `export_report` |
| `portfolio_engine.py` | Portfolio specs, Yahoo fetching and fallbacks, currency conversion, synthetic market |
| `optimizer.py` | The allocation algorithms (max Sharpe, min CVaR, risk parity, HRP, Black-Litterman, …) |
| `charts.py` | Plotly dashboard figures and matching Matplotlib PNGs for the export pack |
| `storage.py` | SQLite persistence, presets, read-only access |
| `presets/` | The built-in books (`christy.json`, `finale.json`) |
| `tests/` | The pytest suite |

## Conventions

- Type hints on public functions; docstrings explain the why, not the what.
- `streamlit` is imported inside `main()` and other functions so tests and `analyze.py` can import `app.py` without a Streamlit runtime.
- Read-only mode (`READONLY=true`) must never write to the database — deployments rely on it. If you touch persistence, run `pytest tests/test_readonly.py`.
- Prices are converted into the base currency **before** any return, risk, or optimization math. Keep it that way.
- Every user-facing metric gets a `?` tooltip: add it to `METRIC_HELP` in `app.py`; `tests/test_metric_help.py` enforces coverage.
- Charts follow `_apply_plotly` in `charts.py` so titles, subtitles, legends, and margins stay consistent.

## Reporting issues

Open a GitHub issue with: what you did, what you expected, what happened, and the full traceback if there is one. Say whether the problem reproduces with the **Offline synthetic market** checkbox ticked — that tells us whether it is a data problem or a code problem.
