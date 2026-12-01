"""Chart styling and the single-ticker backtest chart."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from .regime import RegimeDetector
from .backtest import DEFAULT_PARAMS
from .metrics import buy_and_hold_equity

def regime_history(data, adx_threshold = DEFAULT_PARAMS["adx_threshold"]):
    #for chart shading only. regime params aren't in the grid, but window warm-ups mean a backtest's
    #ADX can differ very slightly from this single full-history pass
    detector = RegimeDetector(strength_threshold = adx_threshold)
    return pd.Series({bar["date"]: detector.update(bar)["regime"] for bar in data.stream()})

#light chart surface and ink, plus the first three slots of a colorblind-validated categorical palette
CHART_COLORS = {
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "strategy": "#2a78d6",
    "trending_high_vol": "#eb6834",
    "trending_low_vol": "#1baf7a",
}

def _style_axis(ax):
    ax.set_facecolor(CHART_COLORS["surface"])
    ax.grid(True, color=CHART_COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(CHART_COLORS["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=CHART_COLORS["muted"], labelsize=9)
    ax.yaxis.label.set_color(CHART_COLORS["ink_secondary"])

def _dollar_log_axis(ax):
    #plain dollar ticks at 1-2-5 steps instead of matplotlib's default "3 x 10^2" log labels
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda value, _: f"${value:,.0f}" if value >= 10 else f"${value:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

def _label_point(ax, date, value, text, offset = (6, 0)):
    ax.annotate(text, xy=(date, value), xytext=offset, textcoords="offset points",
                ha="left", va="center", fontsize=9, color=CHART_COLORS["ink_secondary"], annotation_clip=False,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": CHART_COLORS["surface"], "edgecolor": "none", "alpha": 0.85})

def plot_backtest(data, results, title, path = None, start = None, end = None):
    equity = results["equity_curve"]["equity"].loc[start:end]
    dates = equity.index
    closes = data.get_close_series().loc[dates]
    regimes = regime_history(data, results["params"]["adx_threshold"]).reindex(dates)
    benchmark = buy_and_hold_equity(closes, equity.iloc[0]) #indexed to the strategy's equity on day one

    trades = results["trades"]
    entries = trades[(trades["entry_date"] >= dates[0]) & (trades["entry_date"] <= dates[-1])] if not trades.empty else trades
    exits = trades[(trades["exit_date"] >= dates[0]) & (trades["exit_date"] <= dates[-1])] if not trades.empty else trades

    with plt.rc_context({"font.family": ["Segoe UI", "DejaVu Sans"]}):
        fig, (ax_price, ax_equity, ax_drawdown) = plt.subplots(
            3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.3]})
        fig.patch.set_facecolor(CHART_COLORS["surface"])

        #price with regime shading and trade markers
        for regime, label in [("trending_low_vol", "Trending, low vol"), ("trending_high_vol", "Trending, high vol")]:
            ax_price.fill_between(dates, 0, 1, where=(regimes == regime).to_numpy(), step="post",
                                  transform=ax_price.get_xaxis_transform(), color=CHART_COLORS[regime],
                                  alpha=0.16, linewidth=0, label=label)
        ax_price.plot(dates, closes, color=CHART_COLORS["ink"], linewidth=1.2, label="Close")
        if not entries.empty:
            ax_price.scatter(entries["entry_date"], entries["entry_price"], marker="^", s=55, zorder=3,
                             color=CHART_COLORS["strategy"], edgecolors=CHART_COLORS["surface"], linewidths=1.5, label="Entry")
        if not exits.empty:
            ax_price.scatter(exits["exit_date"], exits["exit_price"], marker="v", s=55, zorder=3,
                             color=CHART_COLORS["ink"], edgecolors=CHART_COLORS["surface"], linewidths=1.5, label="Exit")
        _dollar_log_axis(ax_price)
        ax_price.set_ylabel("Price (log scale)")
        ax_price.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, frameon=False, fontsize=9,
                        labelcolor=CHART_COLORS["ink_secondary"])

        #equity, both lines on one log axis from the same starting value
        ax_equity.plot(dates, equity, color=CHART_COLORS["strategy"], linewidth=2, label="Strategy")
        ax_equity.plot(dates, benchmark, color=CHART_COLORS["muted"], linewidth=2, label="Buy & hold")
        _label_point(ax_equity, dates[-1], equity.iloc[-1], f"${equity.iloc[-1]:,.0f}")
        _label_point(ax_equity, dates[-1], benchmark.iloc[-1], f"${benchmark.iloc[-1]:,.0f}")
        _dollar_log_axis(ax_equity)
        ax_equity.set_ylabel("Equity (log scale)")
        ax_equity.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=CHART_COLORS["ink_secondary"])

        #drawdown from the running peak, same colors as the equity panel, worst point labelled directly
        for series, color in [(equity, CHART_COLORS["strategy"]), (benchmark, CHART_COLORS["muted"])]:
            drawdown = series / series.cummax() - 1
            ax_drawdown.fill_between(dates, drawdown, 0, color=color, alpha=0.15, linewidth=0)
            ax_drawdown.plot(dates, drawdown, color=color, linewidth=1.5)
            _label_point(ax_drawdown, drawdown.idxmin(), drawdown.min(), f"Max {drawdown.min():.1%}")
        ax_drawdown.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax_drawdown.set_ylabel("Drawdown")

        for ax in (ax_price, ax_equity, ax_drawdown):
            _style_axis(ax)
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=CHART_COLORS["ink"])
        fig.tight_layout()

        if path is not None:
            fig.savefig(path, dpi=150, facecolor=CHART_COLORS["surface"])
    return fig
