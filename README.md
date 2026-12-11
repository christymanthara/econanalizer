# econanalizer

Long-only multi-asset portfolio analyzer and optimizer. Prices come from Yahoo Finance (`yfinance`) and are converted into the base currency (EUR by default) before any return or risk number is computed.

The starter book is a €10,000,000 mandate in `starter_portfolio.json`, with a data cutoff of `2026-12-04` (or the latest bar, if you ask for it). The benchmark is `SWDA.MI` (iShares Core MSCI World UCITS ETF Acc), with automatic fallback to `IWDA.AS` and then `URTH`. European listings that fail on Yahoo fall through their own ticker chain (for example gold `SGLD.MI` → `IGLN.L` → `GLD`).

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

`streamlit run app.py` opens the local dashboard. `python analyze.py` reads `starter_portfolio.json`, prints every book, and writes high-resolution PNGs plus `summary.json`, `metrics.csv`, `weights.csv`, and `holdings.csv` to `output/`.

```bash
python analyze.py --portfolio book.csv --as-of 2026-12-04
python analyze.py --views views.json --book black_litterman
python analyze.py --offline
```

## Streamlit

The sidebar loads a saved book, picks the active algorithm, and runs the analysis. The main tabs are Portfolio, Comparison, Allocation, Performance, Risk, Views, and Exposure.

- **Add and remove holdings.** The Portfolio tab has a type-ahead **Search a stock** box: typing queries Yahoo Finance symbol search and shows live suggestions (ticker, name, exchange, currency) before you press anything. Picking a suggestion fills ticker, name, and asset class in the Add form, which still accepts manual entry. The form auto-fills anything left blank from Yahoo Finance `.info` when you are online. The holdings grid is editable, including per-asset min and max weights. Remove holdings from the multiselect, or delete rows in the grid. **Normalize weights to 100%** rescales the column before a run.
- **Weight caps.** Each holding has a minimum and maximum weight. Asset-class caps (Equity, Fixed Income, Commodity, Crypto, and any class you add) constrain the optimized books. Thesis and equal-weight books are reported as entered and are not forced inside those caps.
- **Black-Litterman views.** The Views tab is an editable table: ticker, absolute or relative view, optional second ticker, expected annual return (or spread) in percent, and confidence from 0 to 100. After the first download, editing a view refreshes the posterior weights on the prices already in memory.
- **SQLite.** Books are stored in `portfolio_store.db` next to the app (gitignored) through Python's `sqlite3`. The sidebar can load any saved portfolio, save or save-as under a name, delete a book, or reset the starter. The first launch seeds **Starter €10M Mandate**. That row can be reset from `starter_portfolio.json` and cannot be deleted.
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

Figures use simple returns and a 252-day year. The risk-free rate defaults to 2.5% annual. VaR and CVaR are losses: a positive number is a loss. The same block is reported for your book, every optimized book, and the benchmark.

| Metric | Definition |
| --- | --- |
| Expected return | Annualized arithmetic mean. This is the return used by the mean-variance optimizers. |
| CAGR | Compound annual growth of the same simple returns. |
| Volatility | Sample standard deviation (`ddof=1`) times `sqrt(252)`. |
| Sharpe | `(expected return − risk-free rate) / volatility`. |
| Sortino | `(expected return − risk-free rate) / downside deviation`. Downside deviation is `sqrt(mean(min(r − r_f/252, 0)^2)) * sqrt(252)`. |
| VaR 95% | Historical: the loss at the 5% quantile. Parametric: normal VaR on the same horizon. One-day uses daily returns. One-week historical compounds Friday-to-Friday. One-week parametric scales the daily mean by 5 and the daily volatility by `sqrt(5)`. |
| CVaR 95% | Average loss on returns at or beyond the historical VaR quantile, for the 1-day sample and for the Friday-to-Friday sample. |
| Diversification index | Diversification ratio `sum(w_i σ_i) / σ_p`. A single asset, including the benchmark, is 1. |
| Beta | OLS slope of daily excess portfolio returns on daily excess benchmark returns. Alpha is the annualized intercept (`daily alpha × 252`). R² and annualized tracking error are reported with it. |
| Max drawdown | Lowest point of `wealth / running peak − 1` on the daily wealth path. The drawdown chart uses the Friday sample of that path. Calmar is `CAGR / abs(max drawdown)`. |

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

Deployments run with `READONLY` set, so the app does not create or write `portfolio_store.db`. It opens the starter book from `starter_portfolio.json` in memory. Adding holdings, editing weights and caps, switching algorithms, editing Black-Litterman views, and downloading the PNG/JSON/CSV zip still work for that session. Local runs leave `READONLY` unset and keep save, delete, and reset.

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

`--offline` (and the dashboard checkbox of the same name) builds a seeded factor model instead of calling Yahoo, then runs the same metrics, optimizers, and chart export. The unit tests use that path, plus deterministic series for Sharpe, Sortino, VaR, CVaR, the diversification ratio, beta, drawdown, and the optimizers. SQLite create, load, update, list, and delete are covered in `tests/test_storage.py`.
