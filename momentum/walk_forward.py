"""Walk-forward parameter selection, in-sample comparison and ablation studies."""

import itertools

import numpy as np
import pandas as pd

from .backtest import DEFAULT_PARAMS, run_backtest
from .metrics import equity_metrics, trade_metrics

#each axis is a list of values for one param, or a list of dicts for params that move together (the two stop multipliers)
#kept small on purpose: 3 x 3 x 2 x 3 = 54 backtests per window
#risk_pct is left out: sharpe barely changes with position size, so picking it by sharpe would be meaningless
PARAM_GRID = {
    "vote_threshold": [2, 3, 4],
    "donchian_period": [10, 20, 40],
    "roc_min_threshold": [0.0, 3.0],
    "stop_k": [{"k_low_vol": 1.5, "k_high_vol": 2.5},
               {"k_low_vol": 2.0, "k_high_vol": 3.5},
               {"k_low_vol": 3.0, "k_high_vol": 5.0}],
}

def expand_grid(param_grid):
    combos = []
    for values in itertools.product(*param_grid.values()):
        params = {}
        for key, value in zip(param_grid, values):
            if isinstance(value, dict):
                params.update(value)
            else:
                params[key] = value
        combos.append(params)
    return combos

def walk_forward_windows(dates, train_years = 3, test_years = 1, warmup_bars = 252):
    #rolling windows: train on train_years, test on the next test_years, then slide forward by test_years
    #the first warmup_bars of data are reserved so even the first training window starts with warm indicators
    windows = []
    train_start = dates[warmup_bars]

    while True:
        test_start = train_start + pd.DateOffset(years = train_years)
        if test_start > dates[-1] - pd.Timedelta(days = 30): #skip a final test window too short to mean anything
            break
        test_end = min(test_start + pd.DateOffset(years = test_years) - pd.Timedelta(days = 1), dates[-1])

        windows.append({
            "train_start": train_start,
            "train_end": test_start - pd.Timedelta(days = 1),
            "test_start": test_start,
            "test_end": test_end,
        })
        train_start = train_start + pd.DateOffset(years = test_years)

    return windows

def select_params(data, window, param_grid, base_params, warmup_bars, min_trades):
    train_data = data.slice(window["train_start"], window["train_end"], warmup_bars)
    best = None

    for grid_params in expand_grid(param_grid):
        params = {**base_params, **grid_params}
        results = run_backtest(train_data, params, trade_start = window["train_start"])

        #a great sharpe from two trades is luck, not skill
        if len(results["trades"]) < min_trades:
            continue
        sharpe = equity_metrics(results["equity_curve"]["equity"])["sharpe"]
        if np.isnan(sharpe):
            continue

        if best is None or sharpe > best["train_sharpe"]:
            best = {"params": params, "train_sharpe": sharpe, "train_trades": len(results["trades"])}

    return best

def stitch_equity_curves(segments, starting_cash):
    #each test segment starts flat with fresh cash, so chain their daily returns rather than their dollar values
    stitched = pd.concat(segments)[["shares"]]
    returns = pd.concat([segment["equity"].pct_change().fillna(0) for segment in segments])
    stitched["equity"] = starting_cash * (1 + returns).cumprod()
    return stitched

def walk_forward(data, param_grid = PARAM_GRID, base_params = None, train_years = 3, test_years = 1,
                 warmup_bars = 252, min_trades = 6, verbose = True):
    base_params = {**DEFAULT_PARAMS, **(base_params or {})}
    windows = walk_forward_windows(data.get_dates(), train_years, test_years, warmup_bars)
    grid_keys = list(expand_grid(param_grid)[0])

    segments, segments_no_costs = [], []
    trades, trades_no_costs = [], []
    summary = []

    for number, window in enumerate(windows, 1):
        best = select_params(data, window, param_grid, base_params, warmup_bars, min_trades)
        if best is None:
            #nothing traded often enough in training, so fall back to the defaults rather than trust a thin sample
            best = {"params": base_params, "train_sharpe": np.nan, "train_trades": 0}
        params = best["params"]

        #parameters are frozen here, the test window has never been seen by the grid search
        test_data = data.slice(window["test_start"], window["test_end"], warmup_bars)
        test = run_backtest(test_data, params, trade_start = window["test_start"])
        test_no_costs = run_backtest(test_data, {**params, "cost_bps": 0}, trade_start = window["test_start"])

        segments.append(test["equity_curve"])
        segments_no_costs.append(test_no_costs["equity_curve"])
        trades.append(test["trades"])
        trades_no_costs.append(test_no_costs["trades"])

        test_metrics = equity_metrics(test["equity_curve"]["equity"])
        summary.append({
            "test_start": window["test_start"].date(),
            "test_end": window["test_end"].date(),
            "train_sharpe": best["train_sharpe"],
            "train_trades": best["train_trades"],
            "test_return": test_metrics["total_return"],
            "test_sharpe": test_metrics["sharpe"],
            "test_trades": len(test["trades"]),
            **{key: params[key] for key in grid_keys},
        })

        if verbose:
            print(f"[{number}/{len(windows)}] test {window['test_start'].date()} to {window['test_end'].date()}: "
                  f"train sharpe {best['train_sharpe']:.2f} ({best['train_trades']} trades), "
                  f"test return {test_metrics['total_return'] * 100:.2f}% ({len(test['trades'])} trades)", flush=True)

    def combine(trade_logs):
        trade_logs = [log for log in trade_logs if not log.empty]
        return pd.concat(trade_logs, ignore_index=True) if trade_logs else pd.DataFrame()

    starting_cash = base_params["starting_cash"]
    return {
        "equity_curve": stitch_equity_curves(segments, starting_cash),
        "trades": combine(trades),
        "params": base_params,
        "windows": pd.DataFrame(summary),
        "no_costs": {
            "equity_curve": stitch_equity_curves(segments_no_costs, starting_cash),
            "trades": combine(trades_no_costs),
            "params": base_params,
        },
    }

def in_sample_optimized(data, start, end, param_grid = PARAM_GRID, warmup_bars = 252, min_trades_per_year = 2):
    #the number walk-forward guards against: the best grid point picked with hindsight over the whole period
    window = {"train_start": pd.Timestamp(start), "train_end": pd.Timestamp(end)}
    years = (window["train_end"] - window["train_start"]).days / 365.25
    best = select_params(data, window, param_grid, DEFAULT_PARAMS, warmup_bars, int(min_trades_per_year * years))
    params = best["params"] if best is not None else DEFAULT_PARAMS

    return run_backtest(data.slice(start, end, warmup_bars), params, trade_start = start)

#each variant switches exactly one component off relative to the full strategy, except the rejected
#components (regime entry gate, weekly filter), which are switched back on so the evidence for dropping them stays reproducible
ABLATIONS = {
    "Full strategy": {},
    "Fixed stop width (no regime)": {"regime_stop_width": False},
    "No ensemble (Donchian only)": {"use_ensemble": False},
    "No crash filter": {"use_crash_filter": False},
    "Simple exit (no trailing stop)": {"use_trailing_stop": False},
    "Add regime entry gate (rejected)": {"use_regime_filter": True},
    "Add weekly filter (rejected)": {"use_weekly_filter": True},
}

def ablation_study(data, start, end, ablations = ABLATIONS, base_params = None, warmup_bars = 252):
    #fixed default params (nothing optimized), so the differences come from the components rather than from fitting
    window = data.slice(start, end, warmup_bars)
    rows = {}
    for name, overrides in ablations.items():
        results = run_backtest(window, {**(base_params or {}), **overrides}, trade_start = start)
        equity_curve = results["equity_curve"]
        rows[name] = {**equity_metrics(equity_curve["equity"]), **trade_metrics(results["trades"], equity_curve)}

    table = pd.DataFrame(rows)
    table.loc["sharpe_change"] = table.loc["sharpe"] - table.loc["sharpe", "Full strategy"]
    return table
