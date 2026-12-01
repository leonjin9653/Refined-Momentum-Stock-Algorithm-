# Regime-Aware Momentum Strategy

A single-stock momentum trading system in Python, built from scratch and tested with walk-forward out-of-sample validation across 18 tickers (2006–2025).

The goal was not the highest backtested return. It was to find out, honestly, which parts of a "textbook" momentum strategy survive out-of-sample testing. Several didn't, and the write-up says so.

![AAPL walk-forward results](reports/AAPL_overview.png)

## What it does

1. **Classifies the market regime** on two axes: trend strength (ADX) and volatility (20-day realized vol, percentile-ranked).
2. **Votes on entries** with four signals: Donchian breakout, MACD histogram slope, rate of change, and ADX slope.
3. **Sizes positions by volatility** so every trade risks about 1% of capital (`shares = risk × capital / (k × ATR)`).
4. **Exits with an ATR trailing (chandelier) stop**, wider in high-volatility regimes.
5. **Flattens on a momentum-crash signal**: a sudden volatility spike after a long calm uptrend (after Daniel & Moskowitz, 2016).
6. **Validates with walk-forward analysis**: grid-search parameters on 3 years, trade the next 1 year unseen, roll forward, and stitch only the out-of-sample years together. Fills happen at the next day's open and transaction costs are included.

All indicators (ADX, EMA, ATR, MACD) are implemented incrementally, bar by bar, so the backtester never sees future data.

## Results (out of sample, 2006–2025)

| | Strategy (median, 18 tickers) | Buy & hold |
|---|---|---|
| Sharpe ratio | 0.37 | 0.60 |
| Max drawdown | −10.4% | −58.8% |
| Time in market | 54% | 100% |

- The strategy beat buy-and-hold on Sharpe for **1 of 18** tickers (AAPL: 1.07 vs 0.92).
- Drawdowns are far smaller, but mostly because the strategy is only partly invested about half the time, not because of better timing.
- Median training-window Sharpe was 0.84 and fell to 0.33 out of sample. That gap is the overfitting the walk-forward exists to expose.

![Sharpe and drawdown by ticker](reports/universe_sharpe_drawdown.png)

### What the ablation tests found

Each component was switched off (or on) and re-run through the same walk-forward:

| Component | Verdict |
|---|---|
| ADX trend-regime entry gate | **Rejected.** Lowered Sharpe on 13 of 18 tickers; ADX lags the move |
| Weekly multi-timeframe filter | **Rejected.** Lowered Sharpe on 15 of 18 (median −0.25) |
| Four-signal ensemble vs plain Donchian breakout | No measurable edge (median −0.05 Sharpe) |
| Regime-based vs fixed stop width | A tie (fixed better on 11 of 18 by +0.01) |
| Crash filter, trailing stop | Close to zero contribution each |

The full reasoning, tables and references are in **[docs/strategy_thesis.md](docs/strategy_thesis.md)**.

## Running it

```bash
pip install -r requirements.txt

python run.py                   # full walk-forward report for AAPL
python run.py SPY               # same report for another ticker
python run.py --universe        # walk-forward + ablation across all 18 tickers
python run.py --compare-regime  # regime-gate variants
python run.py --compare-stop    # stop-width variants

pytest                          # unit tests
```

Price data comes from Yahoo Finance via `yfinance` and is cached in `price_cache/`. Reports (CSV tables and charts) are written to `reports/`.

## Repository layout

```
run.py                   command-line entry point
momentum/
  data.py                price download (cached) and the bar-by-bar DataHandler
  indicators.py          incremental EMA, Wilder average, ATR, ADX, MACD, Donchian, ROC
  regime.py              trend/volatility regimes, weekly filter, momentum-crash filter
  signals.py             four-signal ensemble vote
  backtest.py            portfolio, ATR trailing stop, event-driven backtester
  metrics.py             Sharpe, Sortino, drawdown, Calmar, trade stats
  walk_forward.py        walk-forward selection and ablation studies
  plotting.py            charts
  experiments.py         single-ticker, universe and variant reports
tests/                   unit tests for indicators, stops and the backtester
docs/strategy_thesis.md  design spec, hypotheses, and what testing found
reports/                 generated results (CSV + charts)
prototypes/              early experiments kept for reference
```

## Built with

Python · pandas · NumPy · matplotlib · yfinance · pytest

## References

- Moskowitz, Ooi & Pedersen (2012). *Time Series Momentum.* Journal of Financial Economics.
- Daniel & Moskowitz (2016). *Momentum Crashes.* Journal of Financial Economics.
