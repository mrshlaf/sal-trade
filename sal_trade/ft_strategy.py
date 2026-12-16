"""ft_strategy.py - Upstream Freqtrade IStrategy-compatible adapter for Sal-Trade MT5.

Adopts the core strategy architecture of `freqtrade/freqtrade` (`freqtrade/strategy/interface.py`):
  - Declarative `IStrategy` lifecycle:
      `populate_indicators()` -> `populate_entry_trend()` -> `populate_exit_trend()`
      -> `confirm_trade_entry()` / `custom_stoploss()` / `custom_exit()` / `minimal_roi`
  - Scale-invariant R-multiple semantics (`minimal_roi` maps holding minutes -> R target,
    `custom_stoploss` maps peak/current R -> locked SL price) so one rule works uniformly
    across BTC, ETH, Forex Majors, and JPY pairs on Exness Cent (`USC`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def parse_minimal_roi(raw_roi: Optional[Dict[Union[str, int], float]]) -> Dict[int, float]:
    """Normalizes a Freqtrade-style `{minutes: target_r}` ROI table to sorted `{int: float}`."""
    if not isinstance(raw_roi, dict):
        return {}
    parsed: Dict[int, float] = {}
    for k, v in raw_roi.items():
        try:
            mins = int(k)
            target_r = float(v)
        except (TypeError, ValueError):
            continue
        if mins >= 0 and np.isfinite(target_r) and target_r > 0:
            parsed[mins] = target_r
    return dict(sorted(parsed.items()))


def min_roi_target_r(minimal_roi: Optional[Dict[Union[str, int], float]], elapsed_minutes: float) -> Optional[float]:
    """Freqtrade `min_roi_reached_entry` equivalent: returns the active R target for `elapsed_minutes`."""
    table = parse_minimal_roi(minimal_roi)
    if not table or not np.isfinite(elapsed_minutes) or elapsed_minutes < 0:
        return None
    eligible = [m for m in table if m <= elapsed_minutes]
    if not eligible:
        return None
    return table[max(eligible)]


def min_roi_reached(
    minimal_roi: Optional[Dict[Union[str, int], float]],
    current_r: float,
    elapsed_minutes: float,
) -> Optional[float]:
    """Returns the triggered ROI threshold (in R) if `current_r >= target_r`, else None."""
    target_r = min_roi_target_r(minimal_roi, elapsed_minutes)
    if target_r is not None and np.isfinite(current_r) and current_r >= target_r:
        return target_r
    return None


def calculate_stepped_custom_stoploss(
    direction: str,
    open_price: float,
    best_price: float,
    current_sl: float,
    initial_risk: float,
    steps: Optional[List[List[float]]] = None,
    digits: int = 2,
    current_price: Optional[float] = None,
) -> Optional[float]:
    """Freqtrade-style `custom_stoploss` profit-locking ratchet (strictly monotonic).

    `steps` is a list of `[trigger_r, lock_r]` pairs, e.g. `[[2.0, 0.5], [3.5, 1.75], [5.0, 3.0]]`:
      - Once best excursion reaches `+2.0R`, SL locks at least `+0.50R` profit (BEP + cushion).
      - Once best excursion reaches `+3.5R`, SL locks at least `+1.75R` profit.
      - Once best excursion reaches `+5.0R`, SL locks at least `+3.00R` profit.
    Validated on 25 months of Exness 1H data + Chandelier 3.5x ATR:
      PF 1.28 (All-12, t=+2.94), PF 1.36 / 9-of-9 positive quarters / 20.5% DD on Core-7!
    """
    if (
        not steps
        or not np.isfinite(initial_risk)
        or initial_risk <= 0
        or not np.isfinite(open_price)
        or not np.isfinite(best_price)
    ):
        return None

    side = str(direction).upper()
    sign = 1.0 if side == "BUY" else -1.0
    best_r = sign * (best_price - open_price) / initial_risk
    if not np.isfinite(best_r):
        return None

    locked_r: Optional[float] = None
    for item in steps:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            trig_r = float(item[0])
            lock_r = float(item[1])
        except (TypeError, ValueError):
            continue
        if np.isfinite(trig_r) and np.isfinite(lock_r) and best_r >= trig_r:
            if locked_r is None or lock_r > locked_r:
                locked_r = lock_r

    if locked_r is None:
        return None

    proposed = round(open_price + sign * locked_r * initial_risk, digits)
    if side == "BUY":
        if (current_sl == 0 or proposed > current_sl) and proposed < best_price:
            if current_price is not None and proposed >= current_price:
                return None
            return proposed
    else:
        if (current_sl == 0 or proposed < current_sl) and proposed > best_price:
            if current_price is not None and proposed <= current_price:
                return None
            return proposed
    return None


class BaseMT5Strategy(ABC):
    """Freqtrade `IStrategy`-compatible base class adapted for Exness MT5 execution & causal replay."""

    timeframe: str = "1h"
    startup_candle_count: int = 55
    minimal_roi: Dict[str, float] = {"0": 10.0}
    use_custom_stoploss: bool = True
    custom_stoploss_steps: List[Tuple[float, float]] = [(2.0, 0.5), (3.5, 1.75), (5.0, 3.0)]
    use_exit_signal: bool = False
    exit_profit_only: bool = False
    ignore_roi_if_entry_signal: bool = False

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = config or {}

    def bot_loop_start(self, current_time: datetime) -> None:
        """Freqtrade `bot_loop_start` lifecycle hook executed once per engine tick."""
        return None

    @abstractmethod
    def populate_indicators(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        """Compute indicators strictly causally on closed bars."""

    @abstractmethod
    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        """Set `enter_long` / `enter_short` boolean columns."""

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        """Set `exit_long` / `exit_short` boolean columns (optional)."""
        df = dataframe.copy()
        df["exit_long"] = False
        df["exit_short"] = False
        return df

    def confirm_trade_entry(
        self,
        pair: str,
        side: str,
        spread_price: float,
        sl_distance: float,
        dataframe: pd.DataFrame,
        metadata: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        """Freqtrade `confirm_trade_entry` equivalent (last-mile microstructure guard)."""
        return True, None

    def custom_stoploss(
        self,
        direction: str,
        open_price: float,
        best_price: float,
        current_sl: float,
        initial_risk: float,
        digits: int = 2,
        current_price: Optional[float] = None,
    ) -> Optional[float]:
        steps = self.config.get("custom_stoploss_steps", self.custom_stoploss_steps)
        return calculate_stepped_custom_stoploss(
            direction, open_price, best_price, current_sl, initial_risk,
            steps=steps, digits=digits, current_price=current_price,
        )

    def min_roi_reached(self, current_r: float, current_time: datetime, open_time: datetime) -> Optional[float]:
        roi_cfg = self.config.get("minimal_roi", self.minimal_roi)
        elapsed_min = max(0.0, (current_time.timestamp() - open_time.timestamp()) / 60.0)
        return min_roi_reached(roi_cfg, current_r, elapsed_min)

    def custom_exit(
        self,
        pair: str,
        direction: str,
        open_price: float,
        current_price: float,
        current_r: float,
        open_time: datetime,
        current_time: datetime,
        dataframe: Optional[pd.DataFrame] = None,
    ) -> Optional[str]:
        return None

    def confirm_trade_exit(
        self,
        pair: str,
        direction: str,
        volume: float,
        current_price: float,
        exit_reason: str,
        current_time: datetime,
    ) -> Tuple[bool, Optional[str]]:
        """Freqtrade `confirm_trade_exit` equivalent before closing an open position."""
        return True, None


class SwingDonchianStrategy(BaseMT5Strategy):
    """v4.1.0 Freqtrade-adopted Swing Donchian Strategy:
    - `populate_indicators`: causal ATR(14), RSI(14), ADX(14), Donchian(40) shifted, D1 EMA20/50 bias
    - `populate_entry_trend`: Donchian breakout aligned with D1 macro EMA20/50 trend
    - `custom_stoploss`: Stepped profit-lock ladder [(2.0R->+0.5R), (3.5R->+1.75R), (5.0R->+3.0R)]
      (monotonically combined with Chandelier 3.5x ATR trailing stop in engine/replay)
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config=config)
        sd_cfg = (self.config or {}).get("swing_donchian") or {}
        ch_period = int(sd_cfg.get("channel_period", 40))
        d1_slow = int(sd_cfg.get("d1_slow_ema", 50))
        self.startup_candle_count = max(ch_period + 5, d1_slow + 2, 55)

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        from sal_trade.strategy import populate_indicators, calculate_ema

        sd_cfg = (self.config or {}).get("swing_donchian") or {}
        ch_period = int(sd_cfg.get("channel_period", 40))
        d1_fast = int(sd_cfg.get("d1_fast_ema", 20))
        d1_slow = int(sd_cfg.get("d1_slow_ema", 50))

        df = populate_indicators(dataframe)
        # Strictly causal prior-bar Donchian channel (excludes current candle)
        df["dc_high"] = df["high"].shift(1).rolling(ch_period).max()
        df["dc_low"] = df["low"].shift(1).rolling(ch_period).min()

        multi_tf = (metadata or {}).get("multi_tf_dfs") or {}
        df_1d = multi_tf.get("1d") if isinstance(multi_tf, dict) else None
        d1_bias = "NEUTRAL"
        if isinstance(df_1d, pd.DataFrame) and len(df_1d) >= d1_slow + 2 and "close" in df_1d.columns:
            try:
                d1_c_s = pd.to_numeric(df_1d["close"], errors="raise").astype(float)
                if np.isfinite(d1_c_s.to_numpy()).all() and (d1_c_s > 0).all():
                    c1 = float(d1_c_s.iloc[-1])
                    ef = float(calculate_ema(d1_c_s, d1_fast).iloc[-1])
                    es = float(calculate_ema(d1_c_s, d1_slow).iloc[-1])
                    if c1 > ef and ef > es:
                        d1_bias = "BULLISH"
                    elif c1 < ef and ef < es:
                        d1_bias = "BEARISH"
                else:
                    d1_bias = "INVALID"
            except (TypeError, ValueError):
                d1_bias = "INVALID"
        else:
            d1_bias = "UNAVAILABLE"
        df["d1_bias"] = d1_bias
        return df

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        df = dataframe.copy()
        df["enter_long"] = (df["close"] > df["dc_high"]) & (df["d1_bias"] == "BULLISH")
        df["enter_short"] = (df["close"] < df["dc_low"]) & (df["d1_bias"] == "BEARISH")
        return df

    def confirm_trade_entry(
        self,
        pair: str,
        side: str,
        spread_price: float,
        sl_distance: float,
        dataframe: pd.DataFrame,
        metadata: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        sd_cfg = (self.config or {}).get("swing_donchian") or {}
        return _check_spread_to_sl(sd_cfg, spread_price, sl_distance)


def _check_spread_to_sl(
    cfg_section: Dict[str, Any],
    spread_price: float,
    sl_distance: float,
) -> Tuple[bool, Optional[str]]:
    max_spread_sl = float(cfg_section.get("max_spread_to_sl", 0.25))
    if spread_price > 0 and sl_distance > 0 and max_spread_sl > 0:
        spread_to_sl = spread_price / sl_distance
        if spread_to_sl > max_spread_sl:
            return False, f"Spread too wide vs SL (Spread/SL = {spread_to_sl:.2f} > {max_spread_sl:.2f})"
    return True, None


def _apply_quant_trend_metrics(df: pd.DataFrame, min_strength: float) -> pd.DataFrame:
    ema_sep_atr = (df["ema_fast"] - df["ema_slow"]).abs() / df["atr"].replace(0, np.nan)
    ema_score = (ema_sep_atr / 1.5).clip(0.0, 1.0).fillna(0.0)
    adx_score = ((df["adx"] - 12.0) / 28.0).clip(0.0, 1.0).fillna(0.0)
    # Require meaningful EMA20/EMA50 separation so tangled EMAs remain SIDEWAYS even on ADX spikes.
    df["trend_strength"] = (0.60 * ema_score + 0.40 * adx_score).clip(0.0, 1.0)
    df["regime"] = np.where(df["trend_strength"] >= min_strength, "TRENDING", "SIDEWAYS")
    return df


class QuantTrendStrategy(BaseMT5Strategy):
    """v5.0.0 Quant Trend Strategy (15m EMA20/50 + Regime Detection + AI Filter)."""

    timeframe: str = "15m"
    startup_candle_count: int = 60

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config=config)
        self.timeframe = "15m"
        try:
            self.startup_candle_count = max(self.indicator_history_count(), 60)
        except (TypeError, ValueError):
            self.startup_candle_count = 60

    def indicator_periods(self) -> Dict[str, int]:
        qt_cfg = (self.config or {}).get("quant_trend") or {}
        periods = {}
        for key, default in (("ema_fast", 20), ("ema_slow", 50), ("rsi_period", 14), ("atr_period", 14)):
            value = qt_cfg.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"quant_trend.{key} must be a positive integer")
            periods[key] = value
        if periods["ema_fast"] >= periods["ema_slow"]:
            raise ValueError("quant_trend.ema_fast must be less than ema_slow")
        return periods

    def indicator_history_count(self) -> int:
        periods = self.indicator_periods()
        return max(periods["ema_slow"], periods["rsi_period"] + 1, periods["atr_period"], 27)

    def _technical_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        from sal_trade.strategy import calculate_atr, calculate_ema, calculate_rsi, populate_indicators

        periods = self.indicator_periods()
        df = populate_indicators(dataframe)
        for key in ("ema_fast", "ema_slow"):
            period = periods[key]
            cached_key = f"ema_{period}"
            df[key] = df[cached_key] if cached_key in df else calculate_ema(df["close"], period)
        if periods["rsi_period"] != 14:
            df["rsi"] = calculate_rsi(df["close"], periods["rsi_period"])
        if periods["atr_period"] != 14:
            df["atr"] = calculate_atr(df, periods["atr_period"])

        df["rvol"] = np.nan
        if "volume" in df:
            volume = pd.to_numeric(df["volume"], errors="coerce")
            volume = volume.where(np.isfinite(volume) & (volume >= 0))
            prior_mean = volume.shift(1).rolling(window=19, min_periods=19).mean()
            df["rvol"] = volume / prior_mean.where(np.isfinite(prior_mean) & (prior_mean > 0))

        qt_cfg = (self.config or {}).get("quant_trend") or {}
        return _apply_quant_trend_metrics(df, float(qt_cfg.get("min_trend_strength", 0.5)))

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        from sal_trade.strategy import get_tf_from_dict

        df = self._technical_indicators(dataframe)
        cutoff = None
        if "date" in df and not df.empty:
            cutoff = pd.to_datetime(df["date"].iloc[-1], errors="coerce", utc=True) + pd.Timedelta(minutes=15)

        multi_tf = (metadata or {}).get("multi_tf_dfs") or {}
        htf_regimes: Dict[str, Dict[str, Any]] = {}
        if isinstance(multi_tf, dict):
            for tf_name, minutes in (("5m", 5), ("1h", 60)):
                df_tf = get_tf_from_dict(multi_tf, tf_name)
                if not isinstance(df_tf, pd.DataFrame):
                    continue
                if cutoff is not None:
                    if "date" not in df_tf:
                        continue
                    tf_dates = pd.to_datetime(df_tf["date"], errors="coerce", utc=True)
                    if tf_dates.isna().any() or tf_dates.duplicated().any() or not tf_dates.is_monotonic_increasing:
                        continue
                    if (tf_dates != tf_dates.dt.floor(f"{minutes}min")).any():
                        continue
                    df_tf = df_tf[tf_dates + pd.Timedelta(minutes=minutes) <= cutoff]
                if len(df_tf) < self.indicator_history_count():
                    continue
                if not {"open", "high", "low", "close"}.issubset(df_tf.columns):
                    continue
                try:
                    ohlc = df_tf[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
                except (TypeError, ValueError):
                    continue
                if (not np.isfinite(ohlc).all() or (ohlc <= 0).any()
                        or (ohlc[:, 1] < np.maximum(ohlc[:, 0], ohlc[:, 3])).any()
                        or (ohlc[:, 2] > np.minimum(ohlc[:, 0], ohlc[:, 3])).any()):
                    continue
                df_tf = df_tf.assign(**dict(zip(("open", "high", "low", "close"), ohlc.T)))
                ind_tf = self._technical_indicators(df_tf)
                last_tf = ind_tf.iloc[-1]
                raw_atr = last_tf.get("atr")
                if raw_atr is None or pd.isna(raw_atr) or not np.isfinite(float(raw_atr)) or float(raw_atr) <= 0:
                    continue
                tf_strength = float(last_tf["trend_strength"])
                tf_regime = str(last_tf["regime"])
                tf_ema_fast = float(last_tf["ema_fast"])
                tf_ema_slow = float(last_tf["ema_slow"])
                tf_close = float(last_tf["close"])
                if tf_regime == "TRENDING" and tf_ema_fast > tf_ema_slow:
                    tf_bias = "BULLISH"
                elif tf_regime == "TRENDING" and tf_ema_fast < tf_ema_slow:
                    tf_bias = "BEARISH"
                else:
                    tf_bias = "NEUTRAL"
                raw_adx = last_tf.get("adx")
                raw_rsi = last_tf.get("rsi")
                tf_adx = float(raw_adx) if raw_adx is not None and pd.notna(raw_adx) and np.isfinite(float(raw_adx)) else 20.0
                tf_rsi = float(raw_rsi) if raw_rsi is not None and pd.notna(raw_rsi) and np.isfinite(float(raw_rsi)) else 50.0
                htf_regimes[tf_name] = {
                    "bias": tf_bias,
                    "regime": tf_regime,
                    "trend_strength": round(tf_strength, 4),
                    "ema_fast": tf_ema_fast,
                    "ema_slow": tf_ema_slow,
                    "ema_20": float(last_tf["ema_20"]),
                    "ema_50": float(last_tf["ema_50"]),
                    "close": tf_close,
                    "adx": round(tf_adx, 2),
                    "rsi": round(tf_rsi, 2),
                }

        if "1h" in htf_regimes:
            htf_bias = htf_regimes["1h"]["bias"]
        elif "5m" in htf_regimes:
            htf_bias = htf_regimes["5m"]["bias"]
        else:
            htf_bias = "UNAVAILABLE"

        df["htf_bias"] = htf_bias
        df.attrs["htf_regimes"] = htf_regimes
        df.attrs["htf_bias"] = htf_bias
        return df

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        df = dataframe.copy()
        df.attrs = dict(dataframe.attrs)
        qt_cfg = (self.config or {}).get("quant_trend") or {}
        min_vol = float(qt_cfg.get("min_volume_ratio", 1.0))
        min_strength = float(qt_cfg.get("min_trend_strength", 0.5))
        rsi_l_min = float(qt_cfg.get("rsi_long_min", 45.0))
        rsi_l_max = float(qt_cfg.get("rsi_long_max", 75.0))
        rsi_s_min = float(qt_cfg.get("rsi_short_min", 25.0))
        rsi_s_max = float(qt_cfg.get("rsi_short_max", 55.0))
        rvol = df["rvol"] if "rvol" in df.columns else pd.Series(np.nan, index=df.index)

        df["enter_long"] = (
            (df["trend_strength"] >= min_strength)
            & (rvol >= min_vol)
            & (df["ema_fast"] > df["ema_slow"])
            & (df["close"] > df["ema_fast"])
            & (df["rsi"] >= rsi_l_min)
            & (df["rsi"] <= rsi_l_max)
        )
        df["enter_short"] = (
            (df["trend_strength"] >= min_strength)
            & (rvol >= min_vol)
            & (df["ema_fast"] < df["ema_slow"])
            & (df["close"] < df["ema_fast"])
            & (df["rsi"] >= rsi_s_min)
            & (df["rsi"] <= rsi_s_max)
        )
        return df

    def confirm_trade_entry(
        self,
        pair: str,
        side: str,
        spread_price: float,
        sl_distance: float,
        dataframe: pd.DataFrame,
        metadata: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        qt_cfg = (self.config or {}).get("quant_trend") or {}
        return _check_spread_to_sl(qt_cfg, spread_price, sl_distance)


def get_strategy_adapter(config: Optional[dict] = None) -> BaseMT5Strategy:
    """Factory returning the configured Freqtrade-style strategy adapter."""
    if (config or {}).get("strategy_mode") == "quant_trend":
        return QuantTrendStrategy(config=config)
    return SwingDonchianStrategy(config=config)
