"""Incremental technical indicators: Wilder average, EMA, true range, ADX, and the entry-signal indicators."""

from collections import deque

class WilderAverage:
    def __init__(self, period):
        self.period = period
        self._seed_values = []
        self.value = None

    def update(self, x):
        if self.value is None:
            self._seed_values.append(x)
            if len(self._seed_values) == self.period:
                self.value = sum(self._seed_values) / self.period
        else:
            self.value = self.value + (x - self.value) / self.period
        return self.value

class EMA:
    def __init__(self, period):
        self.period = period
        self.smoothing_constant = 2 / (period + 1)
        self._seed_values = []
        self.value = None

    def update(self, x):
        if x is None:
            return self.value
        if self.value is None:
            self._seed_values.append(x)
            if len(self._seed_values) == self.period:
                self.value = sum(self._seed_values) / self.period
        else:
            self.value = x * self.smoothing_constant + self.value * (1 - self.smoothing_constant)
        return self.value

def true_range(high, low, prev_close):
    current_trading_range = high - low
    upward_gap = abs(high - prev_close)
    downward_gap = abs(low - prev_close)
    return max(current_trading_range, upward_gap, downward_gap)

class ADX:
    #split out of RegimeDetector so the weekly filter can reuse it on weekly bars
    def __init__(self, period = 14):
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None

        self._smoothed_TR = WilderAverage(period)
        self._smoothed_pos_dm = WilderAverage(period)
        self._smoothed_neg_dm = WilderAverage(period)
        self._adx = WilderAverage(period)

        self.pos_di = None
        self.neg_di = None
        self.value = None

    def update(self, high, low, close):
        if self._prev_close is not None:
            self._update_trend_strength(high, low)

        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        return self.value

    def _update_trend_strength(self, high, low):
        tr = true_range(high, low, self._prev_close)

        up_move = high - self._prev_high
        down_move = self._prev_low - low

        if up_move > down_move and up_move > 0:
            pos_dm = up_move
        else:
            pos_dm = 0
        if down_move > up_move and down_move > 0:
            neg_dm = down_move
        else:
            neg_dm = 0

        smoothed_TR = self._smoothed_TR.update(tr)
        smoothed_pos_dm = self._smoothed_pos_dm.update(pos_dm)
        smoothed_neg_dm = self._smoothed_neg_dm.update(neg_dm)

        if smoothed_TR is None:
            return
        if smoothed_TR == 0:
            pos_di = 0
            neg_di = 0
        else:
            pos_di = 100 * smoothed_pos_dm / smoothed_TR
            neg_di = 100 * smoothed_neg_dm / smoothed_TR

        if pos_di == 0 and neg_di == 0:
            d_index = 0
        else:
            d_index = 100 * abs(pos_di - neg_di) / (pos_di + neg_di)

        self.pos_di = pos_di
        self.neg_di = neg_di
        self.value = self._adx.update(d_index)


class MomentumEntryIndicators:
    def __init__(self, atr_period = 14, donchian_period = 20, roc_period = 10, adx_slope_lookback = 5):
        self._prev_close = None

        self._atr = WilderAverage(atr_period)

        self._donchian_highs = deque(maxlen=donchian_period)
        self._donchian_lows = deque(maxlen=donchian_period)

        self._fast_ema = EMA(12)
        self._slow_ema = EMA(26)
        self._signal_line = EMA(9)

        self._roc_closes = deque(maxlen=roc_period + 1)

        self._adx_history = deque(maxlen=adx_slope_lookback + 1)

        self.atr = None
        self.donchian_high = None
        self.donchian_low = None
        self.macd = None
        self.signal_line = None
        self.macd_histogram = None
        self.rate_of_change = None
        self.adx_slope = None

    def update(self, bar, adx):
        high, low, close = bar["high"], bar["low"], bar["close"]

        self._update_atr(high, low)
        self._update_donchian(high, low)
        self._update_macd(close)
        self._update_rate_of_change(close)
        self._update_adx_slope(adx)

        self._prev_close = close

        return {
            "atr": self.atr,
            "donchian_high": self.donchian_high,
            "donchian_low": self.donchian_low,
            "macd": self.macd,
            "signal_line": self.signal_line,
            "macd_histogram": self.macd_histogram,
            "rate_of_change": self.rate_of_change,
            "adx_slope": self.adx_slope,
        }

    def _update_atr(self, high, low):
        if self._prev_close is None:
            return
        self.atr = self._atr.update(true_range(high, low, self._prev_close))

    def _update_donchian(self, high, low):
        if len(self._donchian_highs) == self._donchian_highs.maxlen:
            self.donchian_high = max(self._donchian_highs)
            self.donchian_low = min(self._donchian_lows)
        self._donchian_highs.append(high)
        self._donchian_lows.append(low)

    def _update_macd(self, close):
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)

        if fast is None or slow is None:
            return
        self.macd = fast - slow
        self.signal_line = self._signal_line.update(self.macd)

        if self.signal_line is not None:
            self.macd_histogram = self.macd - self.signal_line

    def _update_rate_of_change(self, close):
        self._roc_closes.append(close)

        if len(self._roc_closes) < self._roc_closes.maxlen:
            return
        old_close = self._roc_closes[0]
        if old_close == 0: #extremely unlikely but why not hehe
            self.rate_of_change = None
        else:
            self.rate_of_change = (close - old_close) / old_close * 100

    def _update_adx_slope(self, adx):
        self._adx_history.append(adx)

        if len(self._adx_history) < self._adx_history.maxlen:
            return
        old_adx = self._adx_history[0]
        if adx is None or old_adx is None:
            self.adx_slope = None
        else:
            self.adx_slope = adx - old_adx
