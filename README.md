# econanalizer

Long-only multi-asset portfolio analyzer and optimizer. Prices come from Yahoo Finance (`yfinance`) and are converted into the base currency (EUR by default) before any return or risk number is computed.

## Screenshots

The Streamlit dashboard — every book is computed on each run and shown side by side with the benchmark. Captured with the offline synthetic market, so these render without any network access.

| Portfolio | Comparison |
| --- | --- |
| ![Portfolio tab: holdings editor, type-ahead stock search, and asset-class caps](docs/screenshots/portfolio.png) | ![Comparison tab: all nine books against the benchmark plus the algorithm comparison chart](docs/screenshots/comparison.png) |
| ![Allocation tab: thin-ring donuts by holding and sleeve, and risk contribution](docs/screenshots/allocation.png) | ![Performance tab: weekly drawdown and the backtest versus the benchmark with rolling VaR](docs/screenshots/performance.png) |
| ![Risk tab: Monte Carlo fan of terminal wealth and the correlation matrix](docs/screenshots/risk.png) | ![Views tab: editable Black-Litterman views with the posterior weights](docs/screenshots/views.png) |
| ![Exposure tab: asset-class breakdown and country exposure](docs/screenshots/exposure.png) | |

Two built-in books ship with the app. Both are €10,000,000 mandates in EUR, with a data cutoff of `2026-12-04` (or the latest bar, if you ask for it). The benchmark is `SWDA.MI` (iShares Core MSCI World UCITS ETF Acc), with automatic fallback to `IWDA.AS` and then `URTH`. European listings that fail on Yahoo fall through their own ticker chain (for example gold `SGLD.MI` → `IGLN.L` → `GLD`).

| Preset | File | What it is |
| --- | --- | --- |
| `christy` | `presets/christy.json` | The original mandate. `starter_portfolio.json` is the same book, so older paths keep working. |
| `finale` | `presets/finale.json` | The team book: 39 holdings, 62% equity, 13% fixed income, 16% commodities, 9% crypto. |

Requires Python 3.10+.

## Setup

### uv

```bash
uv venv
uv pip install -r requirements.txt
uv run streamlit run app.py
uv run python analyze.py
```

### pip

```bash
pip install -r requirements.txt
streamlit run app.py
python analyze.py
```

`streamlit run app.py` opens the local dashboard. `python analyze.py` reads the `christy` preset, prints every book, and writes high-resolution PNGs plus `summary.json`, `metrics.csv`, `weights.csv`, and `holdings.csv` to `output/`.

```bash
python analyze.py --preset christy
python analyze.py --preset finale
python analyze.py --portfolio presets/finale.json --as-of 2026-12-04
python analyze.py --views views.json --book black_litterman
python analyze.py --offline
```

## Streamlit

The sidebar loads a saved book, picks the active algorithm, and runs the analysis. The main tabs are Portfolio, Comparison, Allocation, Performance, Risk, Views, and Exposure.

- **Add and remove holdings.** The Portfolio tab has a type-ahead **Search a stock** box: typing queries Yahoo Finance symbol search and shows live suggestions (ticker, name, exchange, currency) before you press anything. Picking a suggestion fills ticker, name, and asset class in the Add form, which still accepts manual entry. The form auto-fills anything left blank from Yahoo Finance `.info` when you are online. The holdings grid is editable, including per-asset min and max weights. Remove holdings from the multiselect, or delete rows in the grid. **Normalize weights to 100%** rescales the column before a run.
- **Weight caps.** Each holding has a minimum and maximum weight. Asset-class caps (Equity, Fixed Income, Commodity, Crypto, and any class you add) constrain the optimized books. Thesis and equal-weight books are reported as entered and are not forced inside those caps.
- **Black-Litterman views.** The Views tab is an editable table: ticker, absolute or relative view, optional second ticker, expected annual return (or spread) in percent, and confidence from 0 to 100. After the first download, editing a view refreshes the posterior weights on the prices already in memory.
- **SQLite.** Books are stored in `portfolio_store.db` next to the app (gitignored) through Python's `sqlite3`. The sidebar **Book** selector loads any saved portfolio. The first launch seeds **christy** and **finale**. An existing database that still has **Starter €10M Mandate** is migrated: that row is renamed to `christy` (edits kept) and `finale` is added. Neither built-in preset can be deleted. **Reset preset** restores the selected built-in from its JSON file.
- **Export.** **Export PNG, JSON, and CSV** writes the chart pack and summary tables to `output/` and offers a zip download. Matplotlib writes the PNGs at 200 dpi. Plotly PNGs are added under `output/plotly/` when Kaleido can render.

## Allocation algorithms

All nine books are computed on every run and shown side by side with the benchmark. Optimized books are long-only, fully invested (`sum(w) = 1`), and respect per-asset bounds and asset-class caps. Results are in-sample on a constant-mix path (daily rebalance).

| Book | What it does |
| --- | --- |
| Thesis / custom | The weights you typed. |
| Equal weight | `1 / N` on the current holdings. Caps are not applied. |
| Max Sharpe | Maximizes `(annualized mean − risk-free rate) / annualized volatility`. |
| Min CVaR | Rockafellar–Uryasev linear program for historical 95% CVaR. |
| Min volatility | Minimizes annualized variance. |
| Risk parity (ERC) | Equalizes each holding's risk contribution `w_i * (Σw)_i / (w'Σw)` as far as the bounds allow. |
| Hierarchical risk parity (HRP) | López de Prado: correlation distance, single-linkage clustering, quasi-diagonalization, inverse-variance recursive bisection, then a projection onto the mandate bounds. |
| Max diversification | Maximizes the diversification ratio `sum(w_i σ_i) / σ_p`. |
| Black-Litterman | Equilibrium prior `π = r_f + δ Σ w` from the thesis or equal-weight book, blended with your views, then max Sharpe on the posterior means. Confidence of 50% matches the He–Litterman view variance. `τ = 0.05`. |

## Metrics

Figures use simple returns and a 252-day year. The risk-free rate defaults to 2.5% annual. VaR and CVaR are losses: a positive number is a loss. The same block is reported for your book, every optimized book, and the benchmark. Each metric card in the dashboard has a **?** tooltip with a plain-language explanation; this table is the precise definition.

| Metric | Where it appears | Definition |
| --- | --- | --- |
| Expected return | Metric card, Comparison | Annualized arithmetic mean of daily returns over the lookback window (the card label shows the window in years). This is the return used by the mean-variance optimizers. |
| CAGR | Comparison, holdings tables | Compound annual growth of the same simple returns. |
| Volatility | Metric card, Comparison | Sample standard deviation (`ddof=1`) times `sqrt(252)`. |
| Sharpe | Metric card, Comparison | `(expected return − risk-free rate) / volatility`. |
| Sortino | Metric card, Comparison | `(expected return − risk-free rate) / downside deviation`, where downside deviation is `sqrt(mean(min(r − r_f/252, 0)^2)) * sqrt(252)`. |
| VaR 95% 1-day (historical) | Metric card, Comparison | The loss at the 5% quantile of daily returns. |
| VaR 95% 1-day (parametric) | Full metric printout | Normal VaR on the daily horizon, same mean and volatility. |
| CVaR 95% 1-day | Metric card, Comparison | Average loss on daily returns at or beyond the historical VaR quantile. |
| VaR 95% 1-week (historical) | Full metric printout | The 5% quantile of Friday-to-Friday compounded returns. |
| VaR 95% 1-week (parametric) | Full metric printout | Scales the daily mean by 5 and the daily volatility by `sqrt(5)`. |
| CVaR 95% 1-week | Full metric printout | Average loss on Friday-to-Friday returns at or beyond the weekly VaR quantile. |
| Diversification | Metric card, Comparison | Diversification ratio `sum(w_i σ_i) / σ_p`. A single asset, including the benchmark, is 1. |
| Beta | Comparison | OLS slope of daily excess portfolio returns on daily excess benchmark returns. |
| Alpha | Full metric printout | Annualized intercept of the beta regression (`daily alpha × 252`). |
| R² | Full metric printout | Goodness of fit of the beta regression. |
| Tracking error | Full metric printout | Annualized standard deviation of daily excess returns versus the benchmark. |
| Max drawdown | Metric card, Comparison | Lowest point of `wealth / running peak − 1` on the daily wealth path. |
| Max drawdown (weekly) | Full metric printout | The same on the Friday sample of the wealth path — the sample the drawdown chart uses. |
| Calmar | Full metric printout | `CAGR / abs(max drawdown)`. |

"Metric card" means the eight cards under the dashboard title; "Comparison" means columns of the Comparison table; "Full metric printout" is the expander at the bottom of the dashboard, which reports every field above as JSON.

## Charts

Interactive Plotly figures in the dashboard, and matching Matplotlib PNGs in `output/`.

- **Drawdown.** Weekly wealth drawdown with the worst Friday-to-Friday decline marked.
- **Backtest and rolling VaR.** Portfolio value and the benchmark on the left axis (both start at the mandate capital). Rolling 1-day historical VaR 95% on the right axis (252-day window when history allows).
- **Correlation matrix.** Annotated Pearson correlations of daily simple returns.
- **Efficient frontier.** Annualized volatility against expected return, with the frontier, each algorithm, and the individual holdings.
- **Asset class.** Coverage, weight donut and bars, and the constant-mix CAGR of each sleeve.
- **Country exposure.** Coverage, weight by country or region, and return contribution `sum(weight × holding CAGR)`.
- **Relative performance.** Horizontal bars of each holding's CAGR.
- **Best and worst holdings.** Top and bottom names by CAGR, with weight, volatility, and Sharpe.
- **Allocation.** Thin-ring donuts by holding and by sleeve.
- **Monte Carlo.** Block bootstrap of the historical daily constant-mix returns. Default is 1,000 paths over 4 years (the horizon slider is 3 to 5). The fan shows the 5th, 25th, 50th, 75th, and 95th percentiles of wealth, starting from the mandate capital.
- **Risk contribution.** Each holding's share of portfolio variance next to its capital weight.
- **Algorithm comparison.** In-sample Sharpe of every constructed book.

## Deploy

Deployments run with `READONLY` set, so the app does not create or write `portfolio_store.db`. The **Book** selector lists **christy** and **finale** and loads each one from its JSON file in memory. Adding holdings, editing weights and caps, switching algorithms, editing Black-Litterman views, and downloading the PNG/JSON/CSV zip still work for that session. Local runs leave `READONLY` unset and keep save, delete, and reset.

### Streamlit Community Cloud

In the app settings, open **Secrets** and add:

```toml
READONLY = "true"
```

`READ_ONLY` is accepted as well. Values `1`, `true`, and `yes` turn the mode on. An environment variable with the same name takes precedence over secrets.

### Docker

```bash
docker build -t econanalizer .
docker run -p 8501:8501 econanalizer
```

The image sets `READONLY=true`, listens on port 8501, and checks `http://127.0.0.1:8501/_stcore/health`.

## Testing and offline mode

```bash
pytest
python analyze.py --offline
```

`--offline` (and the dashboard checkbox of the same name) builds a seeded factor model instead of calling Yahoo, then runs the same metrics, optimizers, and chart export. The unit tests use that path, plus deterministic series for Sharpe, Sortino, VaR, CVaR, the diversification ratio, beta, drawdown, and the optimizers. SQLite create, load, update, list, delete, preset seeding, and the legacy mandate rename are covered in `tests/test_storage.py`. Read-only mode, including the christy/finale selector, is covered in `tests/test_readonly.py`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the branch-and-PR workflow, the test layout, and the conventions the codebase follows.
