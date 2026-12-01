"""Four-signal ensemble vote that decides entries."""

from collections import deque

class MomentumSignals:
    #use_regime_filter / use_ensemble exist for the ablation study, switching one off shows what it contributes
    def __init__(self, regime, indicators, vote_threshold = 3,
                 roc_min_threshold = 2.0, macd_slope_lookback = 3,
                 use_regime_filter = True, use_ensemble = True):
        self.regime = regime
        self.indicators = indicators
        self.use_regime_filter = use_regime_filter
        self.use_ensemble = use_ensemble
        self.vote_threshold = vote_threshold
        self.roc_min_threshold = roc_min_threshold
        self.macd_slope_lookback = macd_slope_lookback
        self._macd_histogram_history = deque(maxlen=macd_slope_lookback)

    def donchian_breakout_vote(self, bar):
        donchian_high = self.indicators.donchian_high

        if donchian_high is None:
            return False

        return bar["close"] > donchian_high

    def macd_slope_vote(self):
        histogram = self.indicators.macd_histogram

        if histogram is None:
            return False

        self._macd_histogram_history.append(histogram)

        if len(self._macd_histogram_history) < self.macd_slope_lookback:
            return False

        history = list(self._macd_histogram_history)
        is_rising = all(history[i] < history[i+1] for i in range(len(history) -1))

        return histogram > 0 and is_rising

    def roc_vote(self):
        roc = self.indicators.rate_of_change

        if roc is None:
            return False

        return roc >= self.roc_min_threshold

    def adx_slope_vote(self):
        adx_slope = self.indicators.adx_slope

        if adx_slope is None:
            return False

        return adx_slope > 0 

    def regime_allows_entry(self):
        regime = self.regime.regime

        if regime is None:
            return False
        if not self.use_regime_filter:
            return True

        return regime.startswith("trending")

    def generate_signal(self, bar):
        votes = {
            "donchian": self.donchian_breakout_vote(bar),
            "macd_slope": self.macd_slope_vote(),
            "roc": self.roc_vote(),
            "adx_slope": self.adx_slope_vote(),
        }
        score = sum(votes.values())
        regime_ok = self.regime_allows_entry()

        if self.use_ensemble:
            votes_ok = score >= self.vote_threshold
        else:
            votes_ok = votes["donchian"] #a plain donchian breakout, the classic single-signal entry

        return {
            "entry": regime_ok and votes_ok,
            "score": score,
            "votes": votes,
            "regime": self.regime.regime,
        }
