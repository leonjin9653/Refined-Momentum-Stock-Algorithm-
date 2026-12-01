"""Performance metrics (Sharpe, Sortino, drawdown, Calmar, trade stats) and report formatting."""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.0 #annual, kept at zero so sharpe/sortino are plain return-to-risk ratios

def equity_metrics(equity, risk_free_rate = RISK_FREE_RATE, periods_per_year = TRADING_DAYS_PER_YEAR):
    returns = equity.pct_change().dropna()
    excess = returns - risk_free_rate / periods_per_year
    years = (equity.index[-1] - equity.index[0]).days / 365.25

    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan
    volatility = returns.std(ddof=1) * np.sqrt(periods_per_year)

    excess_std = excess.std(ddof=1)
    sharpe = excess.mean() / excess_std * np.sqrt(periods_per_year) if excess_std > 0 else np.nan

    #downside deviation uses every day (0 on up days), not just the down days
    downside_dev = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    sortino = excess.mean() / downside_dev * np.sqrt(periods_per_year) if downside_dev > 0 else np.nan

    drawdown = equity / equity.cummax() - 1
    max_drawdown = drawdown.min()
    calmar = cagr / abs(max_drawdown) if max_drawdown < 0 else np.nan

    return {
        "total_return": total_return,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
    }

def trade_metrics(trades, equity_curve):
    time_in_market = (equity_curve["shares"] > 0).mean()

    if trades.empty:
        return {"trades": 0, "win_rate": np.nan, "avg_win": np.nan, "avg_loss": np.nan,
                "payoff_ratio": np.nan, "profit_factor": np.nan, "avg_bars_held": np.nan,
                "time_in_market": time_in_market, "total_costs": 0.0}

    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]

    avg_win = wins["return_pct"].mean() / 100 if not wins.empty else np.nan
    avg_loss = losses["return_pct"].mean() / 100 if not losses.empty else np.nan
    gross_profit = wins["pnl"].sum()
    gross_loss = -losses["pnl"].sum()

    dates = equity_curve.index
    bars_held = [dates.get_loc(exit_date) - dates.get_loc(entry_date)
                 for entry_date, exit_date in zip(trades["entry_date"], trades["exit_date"])]

    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": avg_win / abs(avg_loss) if avg_loss and not np.isnan(avg_loss) else np.nan,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else np.nan,
        "avg_bars_held": float(np.mean(bars_held)),
        "time_in_market": time_in_market,
        "total_costs": trades["costs"].sum(),
    }

def buy_and_hold_equity(closes, starting_cash):
    #frictionless with fractional shares, which slightly flatters the benchmark
    return starting_cash * closes / closes.iloc[0]

def performance_report(data, named_results):
    #one column per backtest, plus buy & hold over the first backtest's dates
    columns = {}
    for name, results in named_results.items():
        equity_curve = results["equity_curve"]
        columns[name] = {**equity_metrics(equity_curve["equity"]),
                         **trade_metrics(results["trades"], equity_curve)}

    first = next(iter(named_results.values()))
    closes = data.get_close_series().loc[first["equity_curve"].index]
    columns["Buy & Hold"] = {**equity_metrics(buy_and_hold_equity(closes, first["params"]["starting_cash"])),
                             "time_in_market": 1.0}

    return pd.DataFrame(columns)

PERCENT_METRICS = {"total_return", "cagr", "volatility", "max_drawdown",
                   "win_rate", "avg_win", "avg_loss", "time_in_market"}

def format_report(report):
    def fmt(metric, value):
        if pd.isna(value):
            return "-"
        if metric in PERCENT_METRICS:
            return f"{value * 100:.2f}%"
        if metric == "trades":
            return f"{int(value)}"
        if metric == "total_costs":
            return f"${value:,.2f}"
        if metric == "sharpe_change":
            return f"{value:+.2f}"
        return f"{value:.2f}"

    return report.apply(lambda column: [fmt(metric, value) for metric, value in column.items()])
