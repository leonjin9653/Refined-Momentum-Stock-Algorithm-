"""Price download (cached) and the bar-by-bar DataHandler."""

import os

import pandas as pd
import yfinance as yf

#the repo root, one level above this package
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRICE_CACHE_DIR = os.path.join(REPO_ROOT, "price_cache")

def download_prices(ticker, start, end, cache_dir = PRICE_CACHE_DIR):
    #cached so walk-forward and repeated runs don't hit yfinance every time (delete the file to refresh)
    cache_path = os.path.join(cache_dir, f"{ticker}_{start}_{end}.pkl")
    if os.path.exists(cache_path):
        return pd.read_pickle(cache_path)

    raw_data = yf.download(ticker, start, end, interval="1d", auto_adjust=True)

    if raw_data.empty:
        raise ValueError (f"No data returned for {ticker}.")
    if isinstance(raw_data.columns, pd.MultiIndex):
        raw_data.columns = raw_data.columns.get_level_values(0)

    prices = raw_data[["Open", "High", "Low", "Close", "Volume"]]
    os.makedirs(cache_dir, exist_ok=True)
    prices.to_pickle(cache_path)
    return prices

class DataHandler:
    def __init__(self, ticker, start, end):
        self._load(download_prices(ticker, start, end))

    @classmethod
    def from_frame(cls, prices):
        handler = cls.__new__(cls)
        handler._load(prices)
        return handler

    def _load(self, prices):
        self._data = prices
        self._dates = prices.index
        self._open = prices["Open"].to_numpy()
        self._high = prices["High"].to_numpy()
        self._low = prices["Low"].to_numpy()
        self._close = prices["Close"].to_numpy()
        self._volume = prices["Volume"].to_numpy()

        self.current_index = -1

    def get_dates(self):
        return self._dates

    def slice(self, start, end, warmup_bars = 0):
        #new handler over [start, end], plus warmup_bars bars before start so indicators are already warm at start
        start_index = self._dates.searchsorted(pd.Timestamp(start))
        end_index = self._dates.searchsorted(pd.Timestamp(end), side="right")
        return DataHandler.from_frame(self._data.iloc[max(0, start_index - warmup_bars):end_index])

    def current_date(self):
        if self.current_index < 0:
            return None
        return self._dates[self.current_index]

    def advance(self):
        if self.current_index + 1 < len(self._dates):
            self.current_index += 1
            return True
        return False

    def get_current_bar(self):
        if self.current_index < 0:
            raise RuntimeError("No bar released yet, call advance() first.")
        i = self.current_index
        return {
            "date": self._dates[i],
            "open": float(self._open[i]),
            "high": float(self._high[i]),
            "low": float(self._low[i]),
            "close": float(self._close[i]),
            "volume": float(self._volume[i]),
        }

    def get_data_up_to_current(self):
        return self._data.iloc[:self.current_index + 1].copy()

    def get_close_series(self):
        #full history, only for after-the-fact reporting (benchmarks), never inside the backtest loop
        return self._data["Close"].copy()

    def reset(self):
        self.current_index = -1

    def stream(self):
        self.reset()
        while self.advance():
            yield self.get_current_bar()
