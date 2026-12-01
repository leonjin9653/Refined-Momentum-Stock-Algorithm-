import numpy as np
import pandas as pd
import pytest

from momentum.backtest import ATRTrailingStop, run_backtest
from momentum.data import DataHandler
from momentum.indicators import EMA, WilderAverage, true_range


def test_ema_matches_pandas_after_sma_seed():
    values = np.random.default_rng(0).normal(100, 5, 60)
    ema = EMA(10)
    ours = [ema.update(v) for v in values]

    seeded = pd.Series(values.copy())
    seeded.iloc[9] = values[:10].mean()
    expected = seeded.iloc[9:].ewm(span = 10, adjust = False).mean()

    assert ours[:9] == [None] * 9
    assert ours[9:] == pytest.approx(expected.tolist())


def test_wilder_average_seeds_with_simple_mean():
    avg = WilderAverage(3)
    assert avg.update(1) is None
    assert avg.update(2) is None
    assert avg.update(3) == pytest.approx(2.0)
    assert avg.update(5) == pytest.approx(2.0 + (5 - 2.0) / 3)


def test_true_range_includes_gaps():
    assert true_range(high = 11, low = 10, prev_close = 10.5) == 1
    assert true_range(high = 15, low = 14, prev_close = 10) == 5   # gap up
    assert true_range(high = 8, low = 7, prev_close = 10) == 3     # gap down


def test_trailing_stop_only_moves_up():
    stop = ATRTrailingStop()
    stop.start(entry_price = 100, k = 2, atr = 1)
    assert stop.level == 98
    stop.update(close = 110, atr = 1)
    assert stop.level == 108
    stop.update(close = 105, atr = 5)   # volatility spike must not lower the stop
    assert stop.level == 108
    assert stop.is_hit(107.9)


def test_backtest_runs_and_never_goes_negative():
    idx = pd.bdate_range("2010-01-01", "2014-01-01")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0005, 0.015, len(idx))))
    prices = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                           "Close": close, "Volume": 1e6}, index = idx)
    results = run_backtest(DataHandler.from_frame(prices))
    assert len(results["trades"]) > 0
    assert (results["equity_curve"]["equity"] > 0).all()
