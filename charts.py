"""Interactive Plotly figures and high-resolution Matplotlib PNG export.

Both backends read the same report object. PNG files are written at 200 dpi.
Plotly static export is attempted with Kaleido when that package can render.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap
from plotly.subplots import make_subplots

from optimizer import risk_contributions

WHITE = "#FFFFFF"
GRID = "#EAECEF"
INK = "#444444"
MUTED = "#666666"
FAINT = "#9B9B9B"
BLUE = "#045CC4"
PERIWINKLE = "#6C8CDC"
ICE = "#9CB4E4"
TEAL_BLUE = "#047CB4"
EMERALD = "#048C7C"
MINT = "#7BC8B8"
ORCHID = "#C474CC"
PINK = "#FC9CC4"
GOLD = "#F8B400"
CORAL = "#E25B5B"
PALETTE = [BLUE, PERIWINKLE, ICE, TEAL_BLUE, EMERALD, MINT, ORCHID, PINK, GOLD, CORAL]

# Names used by the chart functions. The canvas is white; series follow Zerodha Console.
BG = WHITE
PAPER = WHITE
NAVY = BLUE
TEAL = EMERALD
CRIMSON = CORAL
SLATE = MUTED
PURPLE = ORCHID
CORR_CMAP = LinearSegmentedColormap.from_list("console", [ICE, WHITE, BLUE])

CLASS_COLORS = {
    "Equity": BLUE,
    "Fixed Income": PERIWINKLE,
    "Commodity": EMERALD,
    "Crypto": ORCHID,
    "Unclassified": FAINT,
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "axes.titlecolor": INK,
    }
)

CHART_NAMES = [
    "drawdown",
    "backtest_var",
    "correlation",
    "efficient_frontier",
    "asset_class",
    "country_exposure",
    "relative_performance",
    "holdings_table",
    "allocation",
    "monte_carlo",
    "risk_contribution",
    "algorithm_comparison",
]

MARKERS = {
    "thesis": {"symbol": "circle", "mpl": "o", "color": BLUE, "label": "Thesis / custom"},
    "equal_weight": {"symbol": "circle-open", "mpl": "o", "color": FAINT, "label": "Equal weight"},
    "max_sharpe": {"symbol": "star", "mpl": "*", "color": GOLD, "label": "Max Sharpe"},
    "min_cvar": {"symbol": "diamond", "mpl": "D", "color": CORAL, "label": "Min CVaR"},
    "min_volatility": {"symbol": "square", "mpl": "s", "color": EMERALD, "label": "Min sigma"},
    "risk_parity": {"symbol": "triangle-up", "mpl": "^", "color": TEAL_BLUE, "label": "Risk parity"},
    "hrp": {"symbol": "hexagon", "mpl": "h", "color": ORCHID, "label": "HRP"},
    "max_diversification": {"symbol": "diamond-open", "mpl": "d", "color": PERIWINKLE, "label": "Max diversification"},
    "black_litterman": {"symbol": "x", "mpl": "X", "color": PINK, "label": "Black-Litterman"},
}


def _subtitle(report, extra: str = "") -> str:
    as_of = pd.Timestamp(report.market.as_of).strftime("%Y-%m-%d")
    text = f"In-sample · constant-mix · {report.spec.base_currency} · as of {as_of}"
    return f"{text} · {extra}" if extra else text


def _weekly_drawdown(wealth: pd.Series) -> pd.Series:
    if isinstance(wealth.index, pd.DatetimeIndex):
        sampled = wealth.sort_index().resample("W-FRI").last().dropna()
    else:
        sampled = wealth.dropna()
    if sampled.empty:
        return sampled
    return sampled / sampled.cummax() - 1.0


def _ordered_correlation(report) -> pd.DataFrame:
    table = report.asset_table.sort_values(["asset_class", "ticker"])
    order = [ticker for ticker in table["ticker"] if ticker in report.correlation.columns]
    return report.correlation.loc[order, order]


def _millions(values) -> np.ndarray:
    return np.asarray(values, dtype=float) / 1_000_000.0


def _class_color(name: str) -> str:
    return CLASS_COLORS.get(name, FAINT)


def _cycle(labels: list[str], by_class: bool = False) -> list[str]:
    if by_class:
        return [_class_color(label) for label in labels]
    return [PALETTE[i % len(PALETTE)] for i in range(len(labels))]


def _donut_trace(labels, values, colors, center: str, name: str) -> go.Pie:
    return go.Pie(
        labels=labels,
        values=values,
        hole=0.74,
        sort=False,
        direction="clockwise",
        marker=dict(colors=colors, line=dict(color=WHITE, width=2)),
        textinfo="none",
        hovertemplate="%{label}<br>%{percent}<extra></extra>",
        name=name,
        title=dict(text=center, font=dict(size=14, color=INK)),
    )


def _sample_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if str(column).startswith("s")]


def _best_worst(asset_table: pd.DataFrame, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = asset_table.sort_values("cagr", ascending=False)
    if ranked.empty:
        return ranked, ranked
    k = min(n, max(1, len(ranked) // 2)) if len(ranked) > 1 else 1
    return ranked.head(k), ranked.tail(k).sort_values("cagr")


def _weight_lookup(book, ticker: str):
    if ticker not in book.weights.index:
        return None
    return float(book.weights[ticker])


def _has_legend_entries(fig: go.Figure) -> bool:
    """True when the figure would render legend entries (named traces or pie slices)."""
    for trace in fig.data:
        if getattr(trace, "showlegend", None) is False:
            continue
        if trace.type == "pie":
            return True
        if getattr(trace, "name", None):
            return True
    return False


def _apply_plotly(fig: go.Figure, title: str, subtitle: str, legend: str = "h") -> go.Figure:
    if legend == "v":
        legend_style = dict(orientation="v", y=0.5, yanchor="middle", x=1.02, font=dict(size=11, color=MUTED))
        bottom_margin = 48
    else:
        # Below the axes: a legend at the top lands on the two-line title and subtitle.
        legend_style = dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=11, color=MUTED))
        bottom_margin = 120 if _has_legend_entries(fig) else 48
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{subtitle}</sup>", x=0.0, xanchor="left", font=dict(size=18, color=INK)),
        template="plotly_white",
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family="Arial, Helvetica, sans-serif", color=INK, size=13),
        margin=dict(l=64, r=36, t=88, b=bottom_margin),
        legend=legend_style,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def _style_ax(ax) -> None:
    ax.set_facecolor(WHITE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def _new_figure(figsize=(12.4, 6.7)):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.patch.set_facecolor(WHITE)
    _style_ax(ax)
    return fig, ax


def _mpl_donut(ax, labels, values, colors, center: str) -> None:
    ax.set_facecolor(WHITE)
    ax.set_aspect("equal")
    total = float(sum(values)) or 1.0
    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.26, edgecolor=WHITE, linewidth=2),
    )
    ax.text(0, 0, center, ha="center", va="center", color=INK, fontsize=12)
    captions = [f"{label}   {value / total:.1%}" for label, value in zip(labels, values)]
    ax.legend(wedges, captions, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8, labelcolor=MUTED)


def _title(ax, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=13, color=INK, pad=10)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plotly_drawdown(report, book) -> go.Figure:
    drawdown = _weekly_drawdown(book.wealth)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            name="Weekly drawdown",
            showlegend=True,
            line=dict(color=CRIMSON, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(142,47,58,0.18)",
        )
    )
    if len(drawdown):
        trough = drawdown.idxmin()
        fig.add_annotation(
            x=trough,
            y=float(drawdown.min()),
            text=f"Max DD {drawdown.min():.1%}",
            showarrow=True,
            arrowhead=2,
            ax=40,
            ay=40,
            font=dict(color=CRIMSON),
        )
    fig.update_yaxes(tickformat=".0%")
    return _apply_plotly(fig, f"Drawdown · {book.label}", _subtitle(report, "Weekly wealth path"))


def plotly_backtest(report, book) -> go.Figure:
    bench = report.books["benchmark"]
    window = report.var_window
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=book.wealth.index,
            y=_millions(book.wealth.values),
            name=book.label,
            line=dict(color=NAVY, width=2.4),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=bench.wealth.index,
            y=_millions(bench.wealth.values),
            name=f"Benchmark {report.market.resolved_benchmark}",
            line=dict(color=ICE, width=2.4, dash="dash"),
        ),
        secondary_y=False,
    )
    var = book.rolling_var.dropna()
    fig.add_trace(
        go.Scatter(
            x=var.index,
            y=var.values * 100.0,
            name=f"Rolling VaR 95% ({window}d, 1-day horizon)",
            line=dict(color=GOLD, width=1.8, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Value (€ millions)", secondary_y=False)
    fig.update_yaxes(title_text="1-day historical VaR 95% (%)", secondary_y=True)
    return _apply_plotly(
        fig,
        f"Backtest vs benchmark · {book.label}",
        _subtitle(report, "Left axis is wealth indexed at the mandate capital; right axis is rolling 1-day VaR"),
    )


def plotly_correlation(report) -> go.Figure:
    corr = _ordered_correlation(report)
    text = np.round(corr.to_numpy(dtype=float), 2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.to_numpy(dtype=float),
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, ICE], [0.5, WHITE], [1.0, BLUE]],
            text=text,
            texttemplate="%{text:.2f}",
            textfont={"size": 8},
            colorbar=dict(title="ρ"),
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_plotly(fig, "Correlation matrix", _subtitle(report, "Pearson correlation of daily simple returns"))


def plotly_frontier(report) -> go.Figure:
    fig = go.Figure()
    frontier = report.frontier
    if frontier is not None and not frontier.empty:
        fig.add_trace(
            go.Scatter(
                x=frontier["volatility"],
                y=frontier["expected_return"],
                name="Frontier",
                mode="lines",
                line=dict(color=NAVY, width=2.4),
            )
        )
    assets = report.asset_table
    fig.add_trace(
        go.Scatter(
            x=assets["volatility"],
            y=assets["annualized_mean"],
            name="Holdings",
            mode="markers+text",
            text=assets["ticker"],
            textposition="top center",
            textfont=dict(size=9, color=SLATE),
            marker=dict(size=8, color=SLATE),
        )
    )
    for key, style in MARKERS.items():
        book = report.books.get(key)
        if book is None or not np.isfinite(book.stats.get("volatility", np.nan)):
            continue
        fig.add_trace(
            go.Scatter(
                x=[book.stats["volatility"]],
                y=[book.stats["expected_return"]],
                name=style["label"],
                mode="markers",
                marker=dict(size=14, symbol=style["symbol"], color=style["color"], line=dict(width=1, color=INK)),
            )
        )
    fig.update_xaxes(title="Annualized volatility σ", tickformat=".0%")
    fig.update_yaxes(title="Expected return", tickformat=".0%")
    return _apply_plotly(
        fig,
        "Efficient frontier",
        _subtitle(report, "Long-only, asset bounds and asset-class caps"),
    )


def _positive_rows(rows: list[dict]) -> list[dict]:
    kept = [row for row in rows if float(row.get("weight", 0)) > 1e-4]
    return kept or rows


def _group_figure(rows: list[dict], coverage: float, title: str, subtitle: str, value_key: str, value_name: str) -> go.Figure:
    rows = _positive_rows(rows)
    names = [row["name"] for row in rows]
    weights = [row["weight"] for row in rows]
    values = [row.get(value_key, np.nan) for row in rows]
    colors = [_class_color(name) if name in CLASS_COLORS else PALETTE[i % len(PALETTE)] for i, name in enumerate(names)]
    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "domain"}, {"type": "xy"}, {"type": "xy"}]],
        subplot_titles=("Weight allocation", "Weight by group", value_name),
        column_widths=[0.30, 0.35, 0.35],
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        _donut_trace(names, weights, colors, "Mix", "Weight"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=names, y=weights, marker_color=colors, name="Weight", showlegend=False),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(x=names, y=values, marker_color=colors, name=value_name, showlegend=False),
        row=1,
        col=3,
    )
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_yaxes(tickformat=".1%", row=1, col=3)
    fig = _apply_plotly(fig, f"{title} · coverage {coverage:.0%}", subtitle)
    # Fixed height plus a tall bottom band: on narrow containers Plotly rotates
    # tick labels fully vertical and the legend wraps, so the defaults made them
    # overlap and clip. Sized for that worst case.
    fig.update_layout(
        height=660,
        margin=dict(l=64, r=36, t=88, b=200),
        legend=dict(orientation="h", yanchor="top", y=-0.34, x=0, font=dict(size=11, color=MUTED)),
    )
    return fig


def plotly_asset_class(report, book) -> go.Figure:
    return _group_figure(
        book.class_rows,
        book.class_coverage,
        "Asset class breakdown",
        _subtitle(report, "Sleeve return is the constant-mix CAGR of the class"),
        "cagr",
        "Annualized sleeve return",
    )


def plotly_country(report, book) -> go.Figure:
    return _group_figure(
        book.country_rows,
        book.country_coverage,
        "Country exposure",
        _subtitle(report, "Contribution is the sum of weight × holding CAGR"),
        "contribution",
        "Return contribution",
    )


def plotly_relative(report) -> go.Figure:
    table = report.asset_table.sort_values("cagr", ascending=True)
    colors = [TEAL if value >= 0 else CRIMSON for value in table["cagr"]]
    fig = go.Figure(
        go.Bar(
            x=table["cagr"],
            y=table["ticker"] + " · " + table["name"],
            orientation="h",
            marker_color=colors,
            showlegend=False,
            hovertemplate="%{y}<br>CAGR %{x:.1%}<extra></extra>",
        )
    )
    for label, color in (("CAGR above 0%", TEAL), ("CAGR below 0%", CRIMSON)):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(color=color, symbol="square", size=10),
                name=label,
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title="Average annual return (CAGR)", tickformat=".0%")
    return _apply_plotly(fig, "Relative performance", _subtitle(report, "Compound annual return of each holding"))


def _table_columns(frame: pd.DataFrame, book) -> tuple[list[str], list[list]]:
    headers = ["Ticker", "Name", "Weight", "CAGR", "Volatility", "Sharpe"]
    columns = [[], [], [], [], [], []]
    for _, row in frame.iterrows():
        weight = _weight_lookup(book, row["ticker"])
        columns[0].append(row["ticker"])
        columns[1].append(str(row["name"])[:28])
        columns[2].append("—" if weight is None else f"{weight:.1%}")
        columns[3].append(f"{row['cagr']:.1%}" if np.isfinite(row["cagr"]) else "n/a")
        columns[4].append(f"{row['volatility']:.1%}" if np.isfinite(row["volatility"]) else "n/a")
        columns[5].append(f"{row['sharpe']:.2f}" if np.isfinite(row["sharpe"]) else "n/a")
    return headers, columns


def plotly_holdings_table(report, book) -> go.Figure:
    best, worst = _best_worst(report.asset_table)
    fig = make_subplots(
        rows=2,
        cols=1,
        specs=[[{"type": "domain"}], [{"type": "domain"}]],
        subplot_titles=("Best performers", "Worst performers"),
        vertical_spacing=0.12,
    )
    for index, frame in enumerate((best, worst), start=1):
        headers, columns = _table_columns(frame, book)
        fig.add_trace(
            go.Table(
                header=dict(values=headers, fill_color=NAVY, font=dict(color="white", size=12), align="left"),
                cells=dict(values=columns, fill_color=PAPER, align="left", font=dict(color=INK, size=12), height=26),
            ),
            row=index,
            col=1,
        )
    return _apply_plotly(fig, f"Best and worst holdings · {book.label}", _subtitle(report, "Ranked by CAGR"))


def plotly_allocation(report, book) -> go.Figure:
    class_labels = [row["name"] for row in book.class_rows]
    class_values = [row["weight"] for row in book.class_rows]
    holding_labels = [row["label"] for row in book.allocation_rows]
    holding_values = [row["weight"] for row in book.allocation_rows]
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "domain"}, {"type": "domain"}]],
        subplot_titles=("By holding", "By sleeve"),
    )
    fig.add_trace(_donut_trace(holding_labels, holding_values, _cycle(holding_labels), "Holdings", "Holdings"), row=1, col=1)
    fig.add_trace(
        _donut_trace(class_labels, class_values, _cycle(class_labels, by_class=True), "Sleeves", "Sleeves"),
        row=1,
        col=2,
    )
    return _apply_plotly(fig, f"Allocation · {book.label}", _subtitle(report, "Thin-ring weights, Zerodha Console palette"), legend="v")


def plotly_monte_carlo(report, book) -> go.Figure:
    frame = report.monte_carlo[book.key]
    meta = report.mc_meta[book.key]
    fig = go.Figure()
    for column in _sample_columns(frame):
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=_millions(frame[column]),
                mode="lines",
                line=dict(color="rgba(156,180,228,0.35)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    bands = [("p95", "p05", "rgba(156,180,228,0.28)", "5th–95th"), ("p75", "p25", "rgba(108,140,220,0.38)", "25th–75th")]
    for upper, lower, color, name in bands:
        fig.add_trace(go.Scatter(x=frame.index, y=_millions(frame[upper]), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=_millions(frame[lower]),
                fill="tonexty",
                fillcolor=color,
                line=dict(width=0),
                name=name,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=_millions(frame["p50"]),
            name="Median",
            line=dict(color=NAVY, width=2.4),
        )
    )
    fig.update_yaxes(title="Portfolio value (€ millions)")
    return _apply_plotly(
        fig,
        f"Monte Carlo · {book.label}",
        _subtitle(report, f"{meta['n_paths']:,} paths · {meta['years']:g} years · {meta['method']}"),
    )


def _risk_frame(report, book) -> pd.DataFrame:
    if book.key == "benchmark" or book.weights.empty:
        frame = pd.DataFrame({"ticker": [report.spec.benchmark.ticker], "weight": [1.0], "risk_share": [1.0]})
        return frame
    frame = risk_contributions(report.asset_returns, book.weights)
    return frame.sort_values("weight", ascending=True)


def plotly_risk(report, book) -> go.Figure:
    frame = _risk_frame(report, book)
    fig = go.Figure()
    fig.add_bar(name="Capital weight", y=frame["ticker"], x=frame["weight"], orientation="h", marker_color=BLUE)
    fig.add_bar(name="Risk contribution", y=frame["ticker"], x=frame["risk_share"], orientation="h", marker_color=GOLD)
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Share of capital or variance", tickformat=".0%")
    return _apply_plotly(fig, f"Risk contribution · {book.label}", _subtitle(report, "w × marginal risk, beside capital weight"))


def plotly_algorithm_bars(report) -> go.Figure:
    labels = []
    sharpe = []
    colors = []
    for key, style in MARKERS.items():
        book = report.books.get(key)
        if book is None or not np.isfinite(book.stats.get("sharpe", np.nan)):
            continue
        labels.append(book.label)
        sharpe.append(book.stats["sharpe"])
        colors.append(style["color"])
    fig = go.Figure(go.Bar(x=sharpe, y=labels, orientation="h", marker_color=colors, name="Sharpe", showlegend=False))
    fig.update_xaxes(title="Sharpe ratio")
    return _apply_plotly(fig, "Algorithm comparison", _subtitle(report, "In-sample Sharpe of every constructed book"))


def plotly_figures(report, book_key: str) -> dict[str, go.Figure]:
    book = report.books[book_key]
    return {
        "drawdown": plotly_drawdown(report, book),
        "backtest_var": plotly_backtest(report, book),
        "correlation": plotly_correlation(report),
        "efficient_frontier": plotly_frontier(report),
        "asset_class": plotly_asset_class(report, book),
        "country_exposure": plotly_country(report, book),
        "relative_performance": plotly_relative(report),
        "holdings_table": plotly_holdings_table(report, book),
        "allocation": plotly_allocation(report, book),
        "monte_carlo": plotly_monte_carlo(report, book),
        "risk_contribution": plotly_risk(report, book),
        "algorithm_comparison": plotly_algorithm_bars(report),
    }


def _mpl_drawdown(report, book, path: Path) -> None:
    drawdown = _weekly_drawdown(book.wealth)
    fig, ax = _new_figure()
    ax.fill_between(drawdown.index, drawdown.values, 0, color=CRIMSON, alpha=0.18)
    ax.plot(drawdown.index, drawdown.values, color=CRIMSON, linewidth=1.8)
    ax.axhline(0, color=SLATE, linewidth=0.8)
    if len(drawdown):
        trough = drawdown.idxmin()
        peak = drawdown.loc[:trough]
        peak = peak[peak >= -1e-12].index.max() if len(peak) else trough
        if pd.isna(peak):
            peak = trough
        ax.scatter([trough], [drawdown.min()], color=CRIMSON, zorder=3)
        ax.annotate(
            f"Max drawdown {drawdown.min():.1%}\n{pd.Timestamp(peak):%Y-%m-%d} → {pd.Timestamp(trough):%Y-%m-%d}",
            xy=(trough, drawdown.min()),
            xytext=(12, -28),
            textcoords="offset points",
            color=CRIMSON,
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color=CRIMSON),
        )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    if isinstance(drawdown.index, pd.DatetimeIndex):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _title(ax, f"Drawdown · {book.label}", _subtitle(report, "Weekly wealth path"))
    ax.set_ylabel("Drawdown")
    _save(fig, path)


def _mpl_backtest(report, book, path: Path) -> None:
    bench = report.books["benchmark"]
    fig, ax = _new_figure()
    ax.plot(book.wealth.index, _millions(book.wealth.values), color=NAVY, linewidth=2.0, label=book.label)
    ax.plot(
        bench.wealth.index,
        _millions(bench.wealth.values),
        color=ICE,
        linewidth=2.2,
        linestyle="--",
        label=f"Benchmark {report.market.resolved_benchmark}",
    )
    ax.set_ylabel("Value (€ millions)")
    ax2 = ax.twinx()
    var = book.rolling_var.dropna()
    ax2.plot(var.index, var.values * 100.0, color=GOLD, linewidth=1.5, linestyle=":", label="Rolling 1-day VaR 95%")
    ax2.set_ylabel(f"Rolling {report.var_window}-day VaR 95%, 1-day horizon (%)", color=GOLD)
    ax2.tick_params(axis="y", colors=GOLD)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(GRID)
    ax2.grid(False)
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, frameon=False, loc="upper left")
    if isinstance(book.wealth.index, pd.DatetimeIndex):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _title(ax, f"Backtest vs benchmark · {book.label}", _subtitle(report, "Wealth on the left, rolling 1-day historical VaR on the right"))
    _save(fig, path)


def _mpl_correlation(report, path: Path) -> None:
    corr = _ordered_correlation(report)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(11.6, 10.2), constrained_layout=True)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PAPER)
    image = ax.imshow(corr.to_numpy(dtype=float), cmap=CORR_CMAP, vmin=-1, vmax=1, origin="upper")
    ax.set_xticks(range(n), list(corr.columns), rotation=90, fontsize=7, color=INK)
    ax.set_yticks(range(n), list(corr.index), fontsize=7, color=INK)
    for i in range(n):
        for j in range(n):
            value = float(corr.iloc[i, j])
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.2 if n > 12 else 8, color="white" if value > 0.72 else INK)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).set_label("Correlation")
    _title(ax, "Correlation matrix", _subtitle(report, "Pearson correlation of daily simple returns"))
    _save(fig, path)


def _mpl_frontier(report, path: Path) -> None:
    fig, ax = _new_figure()
    frontier = report.frontier
    if frontier is not None and not frontier.empty:
        ax.plot(frontier["volatility"], frontier["expected_return"], color=NAVY, linewidth=2.0, label="Frontier")
    assets = report.asset_table
    ax.scatter(assets["volatility"], assets["annualized_mean"], s=22, color=SLATE, label="Holdings", zorder=3)
    for _, row in assets.iterrows():
        ax.annotate(row["ticker"], (row["volatility"], row["annualized_mean"]), textcoords="offset points", xytext=(4, 4), fontsize=7, color=SLATE)
    for key, style in MARKERS.items():
        book = report.books.get(key)
        if book is None or not np.isfinite(book.stats.get("volatility", np.nan)):
            continue
        ax.scatter(
            [book.stats["volatility"]],
            [book.stats["expected_return"]],
            s=90,
            marker=style["mpl"],
            color=style["color"],
            edgecolor=INK,
            linewidth=0.4,
            label=style["label"],
            zorder=4,
        )
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Annualized volatility σ")
    ax.set_ylabel("Expected return")
    ax.legend(frameon=False, loc="best")
    _title(ax, "Efficient frontier", _subtitle(report, "Long-only, asset bounds and asset-class caps"))
    _save(fig, path)


def _mpl_groups(rows, coverage, path: Path, title: str, subtitle: str, value_key: str, value_label: str) -> None:
    rows = _positive_rows(list(rows))
    names = [row["name"] for row in rows] or ["—"]
    weights = [row["weight"] for row in rows] or [0]
    values = [row.get(value_key, np.nan) for row in rows] or [np.nan]
    colors = [_class_color(name) if name in CLASS_COLORS else PALETTE[i % len(PALETTE)] for i, name in enumerate(names)]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 6.4), constrained_layout=True)
    fig.patch.set_facecolor(WHITE)
    _mpl_donut(axes[0], names, weights, colors, "Mix")
    for ax in axes[1:]:
        _style_ax(ax)
    axes[1].bar(names, weights, color=colors)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[1].set_title("Weight by group", color=INK)
    axes[1].tick_params(axis="x", rotation=30)
    axes[2].bar(names, values, color=colors)
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    axes[2].set_title(value_label, color=INK)
    axes[2].tick_params(axis="x", rotation=30)
    fig.suptitle(f"{title}\n{subtitle} · coverage {coverage:.0%}", color=INK, fontsize=13, x=0.01, ha="left")
    _save(fig, path)


def _mpl_relative(report, path: Path) -> None:
    table = report.asset_table.sort_values("cagr", ascending=True)
    fig, ax = _new_figure((12.4, 7.4))
    colors = [TEAL if value >= 0 else CRIMSON for value in table["cagr"]]
    labels = table["ticker"] + "  " + table["name"]
    ax.barh(labels, table["cagr"], color=colors)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.axvline(0, color=SLATE, linewidth=0.8)
    handles = [
        mpatches.Patch(color=TEAL, label="CAGR above 0%"),
        mpatches.Patch(color=CRIMSON, label="CAGR below 0%"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=9, labelcolor=MUTED)
    _title(ax, "Relative performance", _subtitle(report, "Average annual return is the holding CAGR"))
    ax.set_xlabel("CAGR")
    _save(fig, path)


def _mpl_table(report, book, path: Path) -> None:
    best, worst = _best_worst(report.asset_table)
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 6.8), constrained_layout=True)
    fig.patch.set_facecolor(BG)
    for ax, frame, heading in (
        (axes[0], best, "Best performers"),
        (axes[1], worst, "Worst performers"),
    ):
        ax.set_facecolor(BG)
        ax.axis("off")
        headers, columns = _table_columns(frame, book)
        cells = list(zip(*columns)) if columns[0] else []
        table = ax.table(cellText=cells, colLabels=headers, loc="center", cellLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.35)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor(GRID)
            if row == 0:
                cell.set_facecolor(NAVY)
                cell.get_text().set_color("white")
            else:
                cell.set_facecolor(PAPER)
                cell.get_text().set_color(INK)
        ax.set_title(heading, loc="left", color=INK, fontsize=12)
    fig.suptitle(f"Best and worst holdings · {book.label}\n{_subtitle(report, 'Ranked by CAGR')}", color=INK, fontsize=13, x=0.01, ha="left")
    _save(fig, path)


def _mpl_allocation(report, book, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 7.2), constrained_layout=True)
    fig.patch.set_facecolor(WHITE)
    holding_labels = [row["label"] for row in book.allocation_rows] or ["—"]
    holding_values = [row["weight"] for row in book.allocation_rows] or [1]
    class_labels = [row["name"] for row in book.class_rows] or ["—"]
    class_values = [row["weight"] for row in book.class_rows] or [1]
    _mpl_donut(axes[0], holding_labels, holding_values, _cycle(holding_labels), "Holdings")
    _mpl_donut(axes[1], class_labels, class_values, _cycle(class_labels, by_class=True), "Sleeves")
    fig.suptitle(f"Allocation · {book.label}\n{_subtitle(report, 'Portfolio weights')}", color=INK, fontsize=13, x=0.01, ha="left")
    _save(fig, path)


def _mpl_monte_carlo(report, book, path: Path) -> None:
    frame = report.monte_carlo[book.key]
    meta = report.mc_meta[book.key]
    fig, ax = _new_figure()
    for column in _sample_columns(frame):
        ax.plot(frame.index, _millions(frame[column]), color=ICE, alpha=0.35, linewidth=0.7)
    ax.fill_between(frame.index, _millions(frame["p05"]), _millions(frame["p95"]), color=ICE, alpha=0.35, label="5th–95th")
    ax.fill_between(frame.index, _millions(frame["p25"]), _millions(frame["p75"]), color=PERIWINKLE, alpha=0.45, label="25th–75th")
    ax.plot(frame.index, _millions(frame["p50"]), color=NAVY, linewidth=2.1, label="Median")
    ax.set_ylabel("Portfolio value (€ millions)")
    ax.legend(frameon=False, loc="upper left")
    if isinstance(frame.index, pd.DatetimeIndex):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _title(
        ax,
        f"Monte Carlo · {book.label}",
        _subtitle(report, f"{meta['n_paths']:,} paths · {meta['years']:g} years · block bootstrap"),
    )
    _save(fig, path)


def _mpl_risk(report, book, path: Path) -> None:
    frame = _risk_frame(report, book)
    fig, ax = _new_figure((12.4, 7.2))
    y = np.arange(len(frame))
    height = 0.38
    ax.barh(y - height / 2, frame["weight"], height=height, color=BLUE, label="Capital weight")
    ax.barh(y + height / 2, frame["risk_share"], height=height, color=GOLD, label="Risk contribution")
    ax.set_yticks(y, frame["ticker"])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(frameon=False, loc="lower right")
    _title(ax, f"Risk contribution · {book.label}", _subtitle(report, "Share of variance beside capital weight"))
    _save(fig, path)


def _mpl_algorithm_bars(report, path: Path) -> None:
    labels, sharpe, colors = [], [], []
    for key, style in MARKERS.items():
        book = report.books.get(key)
        if book is None or not np.isfinite(book.stats.get("sharpe", np.nan)):
            continue
        labels.append(book.label)
        sharpe.append(book.stats["sharpe"])
        colors.append(style["color"])
    fig, ax = _new_figure((12.4, 6.6))
    ax.barh(labels, sharpe, color=colors)
    ax.axvline(0, color=GRID, linewidth=0.8)
    _title(ax, "Algorithm comparison", _subtitle(report, "In-sample Sharpe of every constructed book"))
    ax.set_xlabel("Sharpe ratio")
    _save(fig, path)


def export_pngs(report, outdir, book_key: str) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    book = report.books[book_key]
    targets = {
        "drawdown": lambda path: _mpl_drawdown(report, book, path),
        "backtest_var": lambda path: _mpl_backtest(report, book, path),
        "correlation": lambda path: _mpl_correlation(report, path),
        "efficient_frontier": lambda path: _mpl_frontier(report, path),
        "asset_class": lambda path: _mpl_groups(
            book.class_rows,
            book.class_coverage,
            path,
            "Asset class breakdown",
            _subtitle(report, "Sleeve CAGR"),
            "cagr",
            "Annualized sleeve return",
        ),
        "country_exposure": lambda path: _mpl_groups(
            book.country_rows,
            book.country_coverage,
            path,
            "Country exposure",
            _subtitle(report, "Weight × holding CAGR"),
            "contribution",
            "Return contribution",
        ),
        "relative_performance": lambda path: _mpl_relative(report, path),
        "holdings_table": lambda path: _mpl_table(report, book, path),
        "allocation": lambda path: _mpl_allocation(report, book, path),
        "monte_carlo": lambda path: _mpl_monte_carlo(report, book, path),
        "risk_contribution": lambda path: _mpl_risk(report, book, path),
        "algorithm_comparison": lambda path: _mpl_algorithm_bars(report, path),
    }
    written = []
    for name in CHART_NAMES:
        path = outdir / f"{name}.png"
        targets[name](path)
        written.append(path)
    return written


def export_plotly_pngs(report, outdir, book_key: str) -> list[Path]:
    """Write Plotly PNGs through Kaleido. Returns an empty list if Kaleido cannot render."""
    outdir = Path(outdir) / "plotly"
    try:
        figures = plotly_figures(report, book_key)
        probe = next(iter(figures.values()))
        probe_path = outdir / "_probe.png"
        outdir.mkdir(parents=True, exist_ok=True)
        probe.write_image(probe_path, width=1600, height=900, scale=2)
        probe_path.unlink(missing_ok=True)
    except Exception:
        return []
    written = []
    for name, fig in figures.items():
        path = outdir / f"{name}.png"
        try:
            fig.write_image(path, width=1600, height=900, scale=2)
        except Exception:
            return written
        written.append(path)
    return written
