# Mandate Portfolio Analyzer

Local long-only portfolio analyzer and optimizer for a €10M mandate. Prices come from Yahoo Finance and are converted into the base currency. Inspired by the Witzard review workflow, drawn in the Zerodha Console palette.

Requires Python 3.10+.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
python analyze.py
```

The dashboard edits holdings, weights, and caps, switches allocation algorithm, and exports PNG charts plus JSON/CSV. The CLI reads `starter_portfolio.json` and writes the same pack to `output/`.

```bash
python analyze.py --portfolio book.csv --as-of 2026-12-04
python analyze.py --offline
python analyze.py --views views.json --book black_litterman
```

`--offline` uses a seeded synthetic market, which is what the tests use. The dashboard stores books in `portfolio_store.db` (created on first launch, gitignored). The starter template can be reset and cannot be deleted.

Sharpe and Sortino use a 252-day year and a 2.5% risk-free rate: annualized arithmetic mean minus the risk-free rate, over annualized volatility or downside deviation. VaR and CVaR are 95% losses. One-day figures use daily returns. One-week historical VaR uses Friday-to-Friday returns. One-week parametric VaR scales the daily mean by 5 and daily volatility by sqrt(5). Optimized backtests are in-sample and constant-mix (rebalanced every day).

Allocation choices: thesis / custom, equal weight, max Sharpe, min CVaR (Rockafellar–Uryasev), min volatility, equal risk contribution, hierarchical risk parity, maximum diversification, and Black-Litterman. Long-only bounds and asset-class caps apply to the optimized books.
