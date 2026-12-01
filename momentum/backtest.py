"""Trailing stop, portfolio accounting, the event-driven Backtester, default parameters and run_backtest()."""

import pandas as pd

from .indicators import MomentumEntryIndicators
from .regime import MomentumCrashFilter, RegimeDetector, WeeklyTrendFilter
from .signals import MomentumSignals

class ATRTrailingStop:
    #k is locked in at entry from the regime at that time, so the stop doesn't jump if the regime flips mid-trade
    #regime_based = False uses one k (the midpoint) everywhere, to test whether the regime adds anything to the stop
    def __init__(self, k_low_vol = 2.0, k_high_vol = 3.5, regime_based = True):
        self.k_low_vol = k_low_vol
        self.k_high_vol = k_high_vol
        self.regime_based = regime_based

        self.k = None
        self.highest_close = None
        self.level = None

    def k_for_regime(self, regime):
        if not self.regime_based:
            return (self.k_low_vol + self.k_high_vol) / 2
        if regime is not None and regime.endswith("high_vol"):
            return self.k_high_vol
        return self.k_low_vol

    def start(self, entry_price, k, atr):
        self.k = k
        self.highest_close = entry_price
        self.level = entry_price - k * atr

    def update(self, close, atr):
        if self.level is None or atr is None:
            return self.level

        self.highest_close = max(self.highest_close, close)
        #uses today's ATR (chandelier style), the max() ratchet stops a volatility spike from lowering it
        self.level = max(self.level, self.highest_close - self.k * atr)
        return self.level

    def is_hit(self, close):
        return self.level is not None and close < self.level

    def reset(self):
        self.k = None
        self.highest_close = None
        self.level = None

class Portfolio:
    def __init__(self, starting_cash = 10000, cost_bps = 5):
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.cost_rate = cost_bps / 10000 #charged per side, so a round trip costs 2x

        self.shares = 0
        self.entry_price = None
        self.entry_date = None
        self._entry_cost = 0
        self._entry_info = {}

        self.trades = []
        self.equity_curve = []

    def is_flat(self):
        return self.shares == 0

    def max_affordable_shares(self, price):
        return int(self.cash // (price * (1 + self.cost_rate)))

    def buy(self, date, price, shares, entry_info = None):
        if shares <= 0 or not self.is_flat():
            return False

        notional = shares * price
        cost = notional * self.cost_rate
        if notional + cost > self.cash:
            raise ValueError(f"Not enough cash to buy {shares} shares at {price:.2f}.")

        self.cash -= notional + cost
        self.shares = shares
        self.entry_price = price
        self.entry_date = date
        self._entry_cost = cost
        self._entry_info = entry_info or {}
        return True

    def sell(self, date, price, reason):
        if self.is_flat():
            return None

        notional = self.shares * price
        exit_cost = notional * self.cost_rate
        self.cash += notional - exit_cost

        total_cost = self._entry_cost + exit_cost
        pnl = (price - self.entry_price) * self.shares - total_cost
        trade = {
            "entry_date": self.entry_date,
            "entry_price": self.entry_price,
            "exit_date": date,
            "exit_price": price,
            "shares": self.shares,
            "pnl": pnl,
            "return_pct": pnl / (self.entry_price * self.shares) * 100,
            "costs": total_cost,
            "exit_reason": reason,
            **self._entry_info,
        }
        self.trades.append(trade)

        self.shares = 0
        self.entry_price = None
        self.entry_date = None
        self._entry_cost = 0
        self._entry_info = {}
        return trade

    def equity(self, price):
        return self.cash + self.shares * price

    def record_equity(self, date, price):
        self.equity_curve.append({
            "date": date,
            "equity": self.equity(price),
            "cash": self.cash,
            "shares": self.shares,
        })

class Backtester:
    #signals are computed on day t's close, orders fill at day t+1's open to avoid lookahead
    #weekly_filter and crash_filter are optional, pass None to switch a component off
    def __init__(self, data, regime, indicators, signals, portfolio, stop,
                 weekly_filter = None, crash_filter = None,
                 risk_pct = 0.01, max_position_pct = 1.0, trade_start = None, use_trailing_stop = True):
        self.data = data
        self.regime = regime
        self.indicators = indicators
        self.signals = signals
        self.portfolio = portfolio
        self.stop = stop
        self.weekly_filter = weekly_filter
        self.crash_filter = crash_filter
        self.risk_pct = risk_pct
        self.max_position_pct = max_position_pct
        #bars before trade_start still update every component (warm-up) but never trade or record equity
        self.trade_start = pd.Timestamp(trade_start) if trade_start is not None else None
        self.use_trailing_stop = use_trailing_stop

        self._pending_order = None
        self.blocked_entries = {"weekly_filter": 0, "crash_cooldown": 0}

    def run(self):
        last_bar = None

        for bar in self.data.stream():
            last_bar = bar
            self._fill_pending_order(bar)

            regime_values = self.regime.update(bar)
            self.indicators.update(bar, regime_values["adx"])
            #called every bar, even while in a position, so the MACD slope history stays contiguous
            signal = self.signals.generate_signal(bar)

            #filters also update every bar so their state (weekly bars, low vol streak) is never stale
            if self.weekly_filter is not None:
                self.weekly_filter.update(bar)
            crash = False
            if self.crash_filter is not None:
                crash = self.crash_filter.update(bar["date"], regime_values["regime"],
                                                 regime_values["volatility_percentile"])

            if regime_values["regime"] is None: #still warming up, no trading and no equity recorded
                continue
            if self.trade_start is not None and bar["date"] < self.trade_start:
                continue

            atr = self.indicators.atr

            #the crash filter overrides everything else
            if crash and not self.portfolio.is_flat():
                self._pending_order = {"side": "sell", "reason": "crash_filter"}
            elif not self.portfolio.is_flat():
                exit_reason = self.check_exit(bar, atr)
                if exit_reason is not None:
                    self._pending_order = {"side": "sell", "reason": exit_reason}
            elif signal["entry"] and atr and self._entry_allowed():
                self._pending_order = {
                    "side": "buy",
                    "reason": "entry_signal",
                    "k": self.stop.k_for_regime(regime_values["regime"]),
                    "atr": atr,
                    "regime": regime_values["regime"],
                }

            self.portfolio.record_equity(bar["date"], bar["close"])

        #no next open to fill at, so any open position is closed at the final close
        if last_bar is not None and not self.portfolio.is_flat():
            self.portfolio.sell(last_bar["date"], last_bar["close"], "end_of_data")
            self.stop.reset()
            self.portfolio.equity_curve.pop()
            self.portfolio.record_equity(last_bar["date"], last_bar["close"])
        self._pending_order = None

        return self.results()

    def _entry_allowed(self):
        #counts which filter vetoed an otherwise valid daily entry signal
        if self.crash_filter is not None and self.crash_filter.blocks_entry():
            self.blocked_entries["crash_cooldown"] += 1
            return False
        if self.weekly_filter is not None and not self.weekly_filter.allows_entry():
            self.blocked_entries["weekly_filter"] += 1
            return False
        return True

    def _fill_pending_order(self, bar):
        order = self._pending_order
        self._pending_order = None

        if order is None:
            return
        if order["side"] == "buy":
            price = bar["open"]
            shares = self.size_position(price, order["k"], order["atr"])
            entry_info = {"entry_regime": order["regime"], "k": order["k"], "entry_atr": order["atr"]}
            if self.portfolio.buy(bar["date"], price, shares, entry_info):
                self.stop.start(price, order["k"], order["atr"])
        elif order["side"] == "sell":
            self.portfolio.sell(bar["date"], bar["open"], order["reason"])
            self.stop.reset()

    def size_position(self, price, k, atr):
        #shares = risk% x equity / stop distance, so a stop-out loses roughly risk% of equity
        #k alone carries the regime adjustment: tight k in low vol -> bigger size, wide k in high vol -> smaller
        equity = self.portfolio.equity(price)
        risk_shares = int(self.risk_pct * equity // (k * atr))

        #cap the position value so quiet, low ATR stocks can't produce a leveraged position
        cap_shares = int(self.max_position_pct * equity // price)

        return min(risk_shares, cap_shares, self.portfolio.max_affordable_shares(price))

    def check_exit(self, bar, atr):
        if not self.use_trailing_stop:
            #simple exit for the ablation study: a close below the prior donchian low
            donchian_low = self.indicators.donchian_low
            if donchian_low is not None and bar["close"] < donchian_low:
                return "donchian_low"
            return None

        self.stop.update(bar["close"], atr)

        if self.stop.is_hit(bar["close"]):
            return "trailing_stop"
        return None

    def results(self):
        equity_curve = pd.DataFrame(self.portfolio.equity_curve)
        if not equity_curve.empty:
            equity_curve = equity_curve.set_index("date")

        return {
            "equity_curve": equity_curve,
            "trades": pd.DataFrame(self.portfolio.trades),
            "blocked_entries": dict(self.blocked_entries),
            "crash_triggers": list(self.crash_filter.trigger_dates) if self.crash_filter is not None else [],
        }

DEFAULT_PARAMS = {
    "starting_cash": 10000,
    "cost_bps": 5,
    "donchian_period": 20,
    "roc_period": 10,
    "roc_min_threshold": 2.0,
    "macd_slope_lookback": 3,
    "vote_threshold": 3,
    "k_low_vol": 2.0,
    "k_high_vol": 3.5,
    "risk_pct": 0.01,
    "max_position_pct": 1.0,
    "use_weekly_filter": False, #tested and rejected: lowered out-of-sample sharpe on 15 of 18 tickers
    "weekly_adx_threshold": 25,
    "use_crash_filter": True,
    "crash_min_low_vol_streak": 20,
    "crash_jump_threshold": 0.30,
    "crash_window": 5,
    "crash_cooldown_days": 10,
    "adx_threshold": 25,
    "use_regime_filter": False, #tested and rejected as an entry gate: entering in any regime beat it on 13 of 18 tickers
    "regime_stop_width": True, #the regime's remaining job: tighter stop in low vol, wider in high vol
    "use_ensemble": True,
    "use_trailing_stop": True,
}

def run_backtest(data, params = None, trade_start = None):
    #fresh components every run, so the same DataHandler can be backtested many times
    params = {**DEFAULT_PARAMS, **(params or {})}

    regime = RegimeDetector(strength_threshold = params["adx_threshold"])
    indicators = MomentumEntryIndicators(donchian_period = params["donchian_period"],
                                         roc_period = params["roc_period"])
    signals = MomentumSignals(regime, indicators,
                              vote_threshold = params["vote_threshold"],
                              roc_min_threshold = params["roc_min_threshold"],
                              macd_slope_lookback = params["macd_slope_lookback"],
                              use_regime_filter = params["use_regime_filter"],
                              use_ensemble = params["use_ensemble"])
    portfolio = Portfolio(params["starting_cash"], params["cost_bps"])
    stop = ATRTrailingStop(params["k_low_vol"], params["k_high_vol"], regime_based = params["regime_stop_width"])

    weekly_filter = None
    if params["use_weekly_filter"]:
        weekly_filter = WeeklyTrendFilter(strength_threshold = params["weekly_adx_threshold"])
    crash_filter = None
    if params["use_crash_filter"]:
        crash_filter = MomentumCrashFilter(min_low_vol_streak = params["crash_min_low_vol_streak"],
                                           jump_threshold = params["crash_jump_threshold"],
                                           window = params["crash_window"],
                                           cooldown_days = params["crash_cooldown_days"])

    backtest = Backtester(data, regime, indicators, signals, portfolio, stop,
                          weekly_filter = weekly_filter, crash_filter = crash_filter,
                          risk_pct = params["risk_pct"], max_position_pct = params["max_position_pct"],
                          trade_start = trade_start, use_trailing_stop = params["use_trailing_stop"])
    results = backtest.run()
    results["params"] = params
    return results
