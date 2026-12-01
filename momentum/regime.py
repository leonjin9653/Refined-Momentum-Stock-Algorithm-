"""Market regime classification plus the weekly trend filter and momentum-crash filter."""

from collections import deque

import numpy as np

from .indicators import ADX

class RegimeDetector:
    def __init__(self, period = 14, strength_threshold = 25, vol_window = 20, vol_lookback = 100, pct_threshold = 0.7):
        self.period = period
        self.strength_threshold = strength_threshold
        self.pct_threshold = pct_threshold

        self._prev_close = None
        self._adx = ADX(period)

        self._returns = deque(maxlen=vol_window)
        self._volatilities = deque(maxlen=vol_lookback)

        self.adx = None
        self.trend = None
        self.rolling_volatility = None
        self.volatility_percentile = None
        self.volatility_classification = None
        self.regime = None

    def update(self, bar):
        high, low, close = bar["high"], bar["low"], bar["close"]

        self.adx = self._adx.update(high, low, close)
        if self._prev_close is not None:
            self._update_volatility(close)
        self._prev_close = close

        self.trend = self.classify_trend(self.adx)
        self.volatility_classification = self.classify_volatility(self.volatility_percentile)
        self.regime = self.classify_regime(self.trend, self.volatility_classification)

        return {
            "adx": self.adx,
            "trend": self.trend,
            "rolling_volatility": self.rolling_volatility,
            "volatility_percentile": self.volatility_percentile,
            "volatility_classification": self.volatility_classification,
            "regime": self.regime,
        }

    def _update_volatility(self, close):
        if self._prev_close == 0:
            return
        self._returns.append(close / self._prev_close - 1)

        if len(self._returns) < self._returns.maxlen:
            return
        self.rolling_volatility = float(np.std(self._returns, ddof=1))
        self._volatilities.append(self.rolling_volatility)

        if len(self._volatilities) < self._volatilities.maxlen:
            return
        below = sum(1 for v in self._volatilities if v < self.rolling_volatility)
        equal = sum(1 for v in self._volatilities if v == self.rolling_volatility)
        self.volatility_percentile = (below + (equal + 1) / 2) / len(self._volatilities)

    def classify_trend(self, adx):
        if adx is None:
            return None
        elif adx >= self.strength_threshold:
            return "trending"
        else:
            return "ranging"

    def classify_volatility(self, volatility_percentile):
        if volatility_percentile is None:
            return None
        elif volatility_percentile >= self.pct_threshold:
            return "high_vol"
        else:
            return "low_vol"

    def classify_regime(self, trend, volatility_classification):
        if trend is None or volatility_classification is None:
            return None
        return f"{trend}_{volatility_classification}"


class WeeklyTrendFilter:
    #builds weekly bars from the daily stream. a week only counts once the first bar of the next week arrives,
    #so the in progress week's high/low/close never leak in (costs a day of lag on fridays, but holidays make "is this the last day of the week" unknowable in real time)
    def __init__(self, period = 14, strength_threshold = 25, require_uptrend = True):
        self.strength_threshold = strength_threshold
        self.require_uptrend = require_uptrend
        self._adx = ADX(period)

        self._week = None
        self._week_high = None
        self._week_low = None
        self._week_close = None

        self.completed_weeks = 0
        self.adx = None
        self.trend = None

    def update(self, bar):
        week = tuple(bar["date"].isocalendar())[:2]

        if week != self._week:
            if self._week is not None:
                self._complete_week()
            self._week = week
            self._week_high = bar["high"]
            self._week_low = bar["low"]
        else:
            self._week_high = max(self._week_high, bar["high"])
            self._week_low = min(self._week_low, bar["low"])
        self._week_close = bar["close"]

        return self.trend

    def _complete_week(self):
        self.adx = self._adx.update(self._week_high, self._week_low, self._week_close)
        self.completed_weeks += 1

        if self.adx is None:
            self.trend = None
        elif self.adx >= self.strength_threshold:
            self.trend = "trending"
        else:
            self.trend = "ranging"

    def allows_entry(self):
        if self.trend != "trending":
            return False
        #ADX alone has no direction, so a strong weekly downtrend would also read "trending"
        if self.require_uptrend:
            return self._adx.pos_di > self._adx.neg_di
        return True

class MomentumCrashFilter:
    #flags a volatility spike right after a long calm uptrend, the setup that tends to precede momentum crashes
    def __init__(self, min_low_vol_streak = 20, jump_threshold = 0.30, window = 5, cooldown_days = 10):
        self.min_low_vol_streak = min_low_vol_streak
        self.jump_threshold = jump_threshold
        self.cooldown_days = cooldown_days

        self._low_vol_streak = 0
        self._recent_percentiles = deque(maxlen=window + 1)
        self._recent_streaks = deque(maxlen=window + 1)

        self.triggered = False
        self.cooldown_remaining = 0
        self.trigger_dates = []

    def update(self, date, regime, volatility_percentile):
        if regime == "trending_low_vol":
            self._low_vol_streak += 1
        else:
            self._low_vol_streak = 0

        self.triggered = False
        if volatility_percentile is not None:
            self._recent_percentiles.append(volatility_percentile)
            self._recent_streaks.append(self._low_vol_streak)

            jump = volatility_percentile - min(self._recent_percentiles)
            #the spike itself usually flips the regime to high vol and resets the streak, so look back over the window
            after_calm_trend = max(self._recent_streaks) >= self.min_low_vol_streak
            self.triggered = jump > self.jump_threshold and after_calm_trend

        if self.triggered:
            if self.cooldown_remaining == 0:
                self.trigger_dates.append(date)
            self.cooldown_remaining = self.cooldown_days
        elif self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        return self.triggered

    def blocks_entry(self):
        return self.cooldown_remaining > 0
