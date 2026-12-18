"""
strategy.py - Freqtrade-Style Technical Strategy & Signal Generator for MT5.
Implements pure-Python indicators (EMA, RSI, ATR, BB) and dual-direction setup detection.
Includes descriptive Monte Carlo path diagnostics; these are not an entry gate.
"""

import hashlib
import inspect
import math
import time
from collections import OrderedDict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple

# Exact-input memoization. Higher-timeframe frames only change when a new bar
# closes, yet were recomputed every minute (live) / every candle (replay).
# Keys hash the full input values, so a hit always returns the identical result.
_MEMO_MAX = 4096
_RSI_MEMO: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_BIAS_MEMO: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()


def _values_key(values: np.ndarray) -> tuple:
    array = np.ascontiguousarray(values, dtype=np.float64)
    return (array.shape[0], hashlib.blake2b(array.tobytes(), digest_size=16).digest())


def _memo_put(memo, key, value):
    memo[key] = value
    if len(memo) > _MEMO_MAX:
        memo.popitem(last=False)


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculates Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculates Relative Strength Index (RSI) using pure pandas (memoized on exact input)."""
    try:
        key = (period,) + _values_key(series.to_numpy())
    except (TypeError, ValueError):
        return _calculate_rsi(series, period)
    cached = _RSI_MEMO.get(key)
    if cached is None:
        cached = _calculate_rsi(series, period).to_numpy(copy=True)
        _memo_put(_RSI_MEMO, key, cached)
    return pd.Series(cached.copy(), index=series.index, name=series.name)


def _calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return rsi.fillna(50.0)


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates Average True Range (ATR) using Wilder's smoothing (RMA)."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def calculate_obv(df: pd.DataFrame) -> pd.Series:
    """Calculates causal On-Balance Volume (OBV)."""
    if "volume" not in df.columns or "close" not in df.columns or len(df) == 0:
        return pd.Series(0.0, index=df.index if df is not None else None)
    close = pd.to_numeric(df["close"], errors="coerce").fillna(0.0)
    vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * vol).cumsum()


def calculate_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculates Moving Average Convergence Divergence (MACD) line, signal, and histogram."""
    ema_fast = calculate_ema(series, fast)
    ema_slow = calculate_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates Average Directional Index (ADX) using Wilder's smoothing (RMA)."""
    if df is None or len(df) < period or not {"high", "low", "close"}.issubset(df.columns):
        return pd.Series(20.0, index=df.index if df is not None else None)
    try:
        high, low, close = df["high"], df["low"], df["close"]
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        alpha = 1.0 / period
        atr = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()

        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        plus_di = 100 * (plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan))
        minus_di = 100 * (minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan))

        di_sum = plus_di + minus_di
        dx = (100 * (plus_di - minus_di).abs() / di_sum.replace(0, np.nan)).where(di_sum > 0, 0.0).where(atr.notna(), np.nan)
        return dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean().fillna(20.0)
    except Exception:
        return pd.Series(20.0, index=df.index if df is not None else None)


def get_market_session(stamp: Optional[float] = None) -> str:
    """Returns active global trading session in UTC (ASIAN, LONDON, NEW_YORK, LONDON_NY_OVERLAP)."""
    t = datetime.fromtimestamp(stamp or time.time(), tz=timezone.utc)
    hour = t.hour
    if 0 <= hour < 7:
        return "ASIAN"
    elif 7 <= hour < 12:
        return "LONDON"
    elif 12 <= hour < 16:
        return "LONDON_NY_OVERLAP"
    elif 16 <= hour < 21:
        return "NEW_YORK"
    else:
        return "PACIFIC_TRANSITION"


def populate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Populates technical indicators on DataFrame (Freqtrade interface style)."""
    df = df.copy()
    
    # EMAs
    df["ema_9"] = calculate_ema(df["close"], 9)
    df["ema_20"] = calculate_ema(df["close"], 20)
    df["ema_21"] = calculate_ema(df["close"], 21)
    df["ema_50"] = calculate_ema(df["close"], 50)
    df["ema_200"] = calculate_ema(df["close"], 200)
    
    # RSI
    df["rsi"] = calculate_rsi(df["close"], 14)
    
    # ATR
    df["atr"] = calculate_atr(df, 14)
    
    # Breakout levels (20 bars)
    df["high_20"] = df["high"].rolling(window=20).max()
    df["low_20"] = df["low"].rolling(window=20).min()
    
    # Bollinger Bands (20, 2)
    sma_20 = df["close"].rolling(window=20).mean()
    std_20 = df["close"].rolling(window=20).std()
    df["bb_upper"] = sma_20 + (std_20 * 2)
    df["bb_lower"] = sma_20 - (std_20 * 2)
    df["bb_mid"] = sma_20
    df["bb_width_pct"] = ((df["bb_upper"] - df["bb_lower"]) / sma_20.replace(0, np.nan)).fillna(0.0)

    # ADX (14)
    if {"high", "low", "close"}.issubset(df.columns):
        df["adx"] = calculate_adx(df, 14)
    else:
        df["adx"] = pd.Series(20.0, index=df.index)

    # MACD (12, 26, 9)
    macd_line, macd_sig, macd_hist = calculate_macd(df["close"], 12, 26, 9)
    df["macd_line"] = macd_line
    df["macd_sig"] = macd_sig
    df["macd_hist"] = macd_hist
    
    # Volume Indicators (OBV, Volume SMA, Relative Volume RVOL)
    if "volume" in df.columns:
        vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        vol_sma20 = vol.shift(1).rolling(window=19, min_periods=5).mean()
        df["vol_sma20"] = vol_sma20
        df["rvol"] = (vol / vol_sma20.replace(0, np.nan)).fillna(1.0)
        df["obv"] = calculate_obv(df)
        df["obv_ema"] = calculate_ema(df["obv"], 20)
    
    return df


def simulate_monte_carlo(df: pd.DataFrame, direction: str, entry: float, sl: float, tp: float, replays: int = 1000) -> Dict[str, Any]:
    """Describe barrier hits in bootstrapped candle returns, not calibrated live odds."""
    max_steps = 48
    result = {
        "available": False, "win_rate_pct": 0.0, "target_prob_pct": 0.0,
        "stop_prob_pct": 0.0, "unresolved_pct": 100.0, "edge": "unavailable",
        "horizon_bars": max_steps, "horizon_minutes": None,
        "method": "bootstrap_candle_returns", "calibrated": False,
    }
    if (not isinstance(df, pd.DataFrame) or len(df) < 30
            or not {"open", "close"}.issubset(df.columns)
            or direction not in ("BUY", "SELL")
            or not isinstance(replays, (int, np.integer)) or replays <= 0):
        return result
    try:
        prices = np.asarray([entry, sl, tp], dtype=float)
    except (TypeError, ValueError):
        return result
    if not np.isfinite(prices).all() or (prices <= 0).any():
        return result
    entry, sl, tp = prices
    if not (sl < entry < tp if direction == "BUY" else tp < entry < sl):
        return result
    try:
        candle_prices = df[["open", "close"]].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return result
    if not np.isfinite(candle_prices).all() or (candle_prices <= 0).any():
        return result
    closes = candle_prices[:, 1]
    returns = closes[1:] / closes[:-1] - 1.0
    if np.allclose(returns, 0.0):
        returns = candle_prices[:, 1] / candle_prices[:, 0] - 1.0
    if "date" in df:
        dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
        intervals = dates.diff().dt.total_seconds().iloc[1:]
        if not intervals.empty and intervals.notna().all() and (intervals > 0).all():
            if np.allclose(intervals, intervals.iloc[0]):
                result["horizon_minutes"] = max_steps * float(intervals.iloc[0]) / 60.0
    target_hit = stop_hit = unresolved = 0
    rng = np.random.default_rng(42)
    for _ in range(replays):
        cur_price = entry
        for r in rng.choice(returns, size=max_steps, replace=True):
            cur_price *= 1.0 + r
            if (cur_price >= tp if direction == "BUY" else cur_price <= tp):
                target_hit += 1
                break
            if (cur_price <= sl if direction == "BUY" else cur_price >= sl):
                stop_hit += 1
                break
        else:
            unresolved += 1
    target_pct = target_hit / replays * 100.0
    rr = abs(tp - entry) / abs(entry - sl)
    ev = target_hit * rr - stop_hit
    result.update(
        available=True, win_rate_pct=round(target_pct, 1),
        target_prob_pct=round(target_pct, 1),
        stop_prob_pct=round(stop_hit / replays * 100.0, 1),
        unresolved_pct=round(unresolved / replays * 100.0, 1),
        edge="positive" if ev > 1e-9 else ("negative" if ev < -1e-9 else "neutral"),
    )
    return result


# Multi-Timeframe Scoring Matrix weights (5 timeframes totaling 100%)
MULTI_TF_WEIGHTS: Dict[str, float] = {
    "5m": 0.15,   # 15% - Micro-momentum & near-term wave alignment
    "15m": 0.25,  # 25% - Primary swing structure & dynamic trend
    "30m": 0.20,  # 20% - Intermediate session trend
    "1h": 0.25,   # 25% - Major intraday trend filter
    "4h": 0.15    # 15% - Macro horizon momentum
}
CONFLUENCE_THRESHOLD_PCT: float = 70.0  # Must achieve >= 70% confluence for execution

CANONICAL_TF_MAP: Dict[str, str] = {
    "1H": "1h", "H1": "1h", "1h": "1h", "h1": "1h",
    "4H": "4h", "H4": "4h", "4h": "4h", "h4": "4h",
    "5M": "5m", "M5": "5m", "5m": "5m", "m5": "5m",
    "15M": "15m", "M15": "15m", "15m": "15m", "m15": "15m",
    "30M": "30m", "M30": "30m", "30m": "30m", "m30": "30m",
}


def is_crypto_symbol(symbol: str) -> bool:
    """Returns True if the symbol belongs to crypto assets (BTC, ETH, SOL)."""
    s = (symbol or "").upper()
    return any(coin in s for coin in ["BTC", "ETH", "SOL"])


def get_tf_from_dict(tf_dict: Dict[str, Optional[pd.DataFrame]], tf_name: str) -> Optional[pd.DataFrame]:
    """Retrieves DataFrame for a timeframe supporting case variations and H/M prefixes."""
    if tf_name in tf_dict and tf_dict[tf_name] is not None:
        return tf_dict[tf_name]
    target_canon = CANONICAL_TF_MAP.get(tf_name.strip().upper(), CANONICAL_TF_MAP.get(tf_name.strip(), tf_name))
    for k, v in tf_dict.items():
        k_canon = CANONICAL_TF_MAP.get(k.strip().upper(), CANONICAL_TF_MAP.get(k.strip(), k))
        if k_canon == target_canon and v is not None:
            return v
    return None


def extract_htf_dfs(multi_tf_dfs: Dict[str, Optional[pd.DataFrame]]) -> Dict[str, pd.DataFrame]:
    """Extracts valid H1 and H4 DataFrames from multi_tf_dfs with alias normalization."""
    found: Dict[str, pd.DataFrame] = {}
    for canon_tf, label in [("1h", "H1"), ("4h", "H4")]:
        df = get_tf_from_dict(multi_tf_dfs, canon_tf)
        if evaluate_single_tf_bias(df)["valid"]:
            found[label] = df
    return found


def is_htf_bullish(eval_tf: Dict[str, Any]) -> bool:
    """Checks if higher timeframe is unambiguously bullish (mutually exclusive with is_htf_bearish)."""
    if not eval_tf or not eval_tf.get("valid", True):
        return False
    bias = eval_tf.get("bias", "NEUTRAL")
    if bias == "BULLISH":
        return True
    if bias == "BEARISH":
        return False
    bullish_score = float(eval_tf.get("bullish_score", 0.0) or 0.0)
    bearish_score = float(eval_tf.get("bearish_score", 0.0) or 0.0)
    return bullish_score > bearish_score and bullish_score > 0.50


def is_htf_bearish(eval_tf: Dict[str, Any]) -> bool:
    """Checks if higher timeframe is unambiguously bearish (mutually exclusive with is_htf_bullish)."""
    if not eval_tf or not eval_tf.get("valid", True):
        return False
    bias = eval_tf.get("bias", "NEUTRAL")
    if bias == "BEARISH":
        return True
    if bias == "BULLISH":
        return False
    bullish_score = float(eval_tf.get("bullish_score", 0.0) or 0.0)
    bearish_score = float(eval_tf.get("bearish_score", 0.0) or 0.0)
    return bearish_score > bullish_score and bearish_score > 0.50



def check_wick_rejection(df: Optional[pd.DataFrame], direction: str) -> Tuple[bool, Optional[str]]:
    """Checks for severe institutional wick rejection on closed candle at swing extremes."""
    if df is None or len(df) < 5 or not {"open", "high", "low", "close"}.issubset(df.columns):
        return False, None
    last = df.iloc[-1]
    try:
        o, h, l, c = map(float, (last["open"], last["high"], last["low"], last["close"]))
    except (TypeError, ValueError):
        return False, None
    rng = h - l
    if rng <= 0:
        return False, None
    # Reject micro-dojis whose range is negligible relative to timeframe volatility.
    atr_val = None
    if len(df) >= 15:
        try:
            atr_series = calculate_atr(df, 14)
            cand_atr = float(atr_series.iloc[-1])
            if np.isfinite(cand_atr) and cand_atr > 0:
                atr_val = cand_atr
        except Exception:
            atr_val = None
    if atr_val is not None and rng < 0.5 * atr_val:
        return False, None
    body = abs(c - o)
    n = min(len(df), 10)
    high_n = float(df["high"].iloc[-n:].max())
    low_n = float(df["low"].iloc[-n:].min())
    tol = (0.15 * atr_val) if atr_val is not None else max(high_n * 0.0002, 1e-8)

    if direction == "BUY":
        upper_wick = h - max(o, c)
        at_swing_high = (h >= high_n - tol)
        if at_swing_high and upper_wick >= 2.0 * max(body, 1e-8) and (upper_wick / rng) >= 0.60:
            return True, f"Severe upper rejection wick at swing high ({upper_wick / rng * 100:.0f}% of range)"
    else:
        lower_wick = min(o, c) - l
        at_swing_low = (l <= low_n + tol)
        if at_swing_low and lower_wick >= 2.0 * max(body, 1e-8) and (lower_wick / rng) >= 0.60:
            return True, f"Severe lower rejection wick at swing low ({lower_wick / rng * 100:.0f}% of range)"
    return False, None


def detect_rsi_divergence(df: Optional[pd.DataFrame], direction: str, lookback: int = 25) -> Tuple[bool, Optional[str]]:
    """Detects recent classical RSI divergence indicating active momentum exhaustion."""
    if df is None or len(df) < lookback or not {"close", "rsi"}.issubset(df.columns):
        return False, None
    try:
        close = df["close"].to_numpy(dtype=float)[-lookback:]
        rsi = df["rsi"].to_numpy(dtype=float)[-lookback:]
    except (TypeError, ValueError):
        return False, None
    if len(close) < lookback or not np.isfinite(close).all() or not np.isfinite(rsi).all():
        return False, None
    mid = len(close) // 2
    if direction == "BUY":
        i1 = int(np.argmax(close[:mid]))
        i2 = mid + int(np.argmax(close[mid:]))
        is_pivot1 = (i1 == 0 or close[i1] >= close[i1 - 1]) and (i1 == len(close) - 1 or close[i1] >= close[i1 + 1])
        is_pivot2 = (i2 == 0 or close[i2] >= close[i2 - 1]) and (i2 == len(close) - 1 or close[i2] >= close[i2 + 1])
        if (is_pivot1 and is_pivot2 and (i2 - i1) >= 3
                and close[i2] > close[i1] and rsi[i2] < rsi[i1] - 3.0 and rsi[i1] >= 55.0):
            return True, f"Bearish RSI Divergence (Price {close[i1]:.2f} -> {close[i2]:.2f}, RSI {rsi[i1]:.1f} -> {rsi[i2]:.1f})"
    else:
        i1 = int(np.argmin(close[:mid]))
        i2 = mid + int(np.argmin(close[mid:]))
        is_pivot1 = (i1 == 0 or close[i1] <= close[i1 - 1]) and (i1 == len(close) - 1 or close[i1] <= close[i1 + 1])
        is_pivot2 = (i2 == 0 or close[i2] <= close[i2 - 1]) and (i2 == len(close) - 1 or close[i2] <= close[i2 + 1])
        if (is_pivot1 and is_pivot2 and (i2 - i1) >= 3
                and close[i2] < close[i1] and rsi[i2] > rsi[i1] + 3.0 and rsi[i1] <= 45.0):
            return True, f"Bullish RSI Divergence (Price {close[i1]:.2f} -> {close[i2]:.2f}, RSI {rsi[i1]:.1f} -> {rsi[i2]:.1f})"
    return False, None


def evaluate_adversarial_debate(
    symbol: str,
    direction: str,
    df: pd.DataFrame,
    multi_tf_dfs: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
    config: Optional[dict] = None
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Adversarial Bull vs Bear Debate (inspired by TauricResearch/TradingAgents):
    Systematically interrogates candidate entry signals from the opposing perspective
    to eliminate bull/bear traps, institutional supply/demand blocks, and overextensions.
    Returns: (is_vetoed: bool, veto_reason: Optional[str], debate_details: dict)
    """
    cfg = config or {}
    adv_cfg = cfg.get("adversarial_debate", {})
    if not adv_cfg.get("enabled", True):
        return False, None, {"status": "disabled"}

    # 1. Directional Overextension / Rubberband Check on trigger TF
    if adv_cfg.get("check_overextension", True) and len(df) >= 50:
        last = df.iloc[-1]
        c = float(last["close"])
        ema50 = float(last.get("ema_50", 0.0) or 0.0)
        atr = float(last.get("atr", 0.0) or 0.0)
        if ema50 > 0 and atr > 0:
            sign = 1.0 if direction == "BUY" else -1.0
            dist = sign * (c - ema50)
            max_stretch = float(adv_cfg.get("max_stretch_atr", 5.0))
            if dist > max_stretch * atr:
                reason = f"Adversarial Debate VETO: Parabolic overextension ({dist / atr:.1f}x ATR beyond EMA50)"
                return True, reason, {"veto": True, "pillar": "overextension", "details": reason}

    # 2. HTF Rejection Wick Check (Institutional Supply/Demand Blocks on M15 and H1)
    if adv_cfg.get("check_htf_wicks", True) and multi_tf_dfs:
        # htf_wick_timeframes (default both) lets research test each veto separately.
        for tf_label in tuple(adv_cfg.get("htf_wick_timeframes") or ("15m", "1h")):
            df_htf = get_tf_from_dict(multi_tf_dfs, tf_label)
            has_wick, wick_desc = check_wick_rejection(df_htf, direction)
            if has_wick:
                reason = f"Adversarial Debate VETO: Institutional rejection on {tf_label.upper()} ({wick_desc})"
                return True, reason, {"veto": True, "pillar": "htf_wick", "details": reason}

    # 3. RSI Divergence Trap on M5 and M15
    if adv_cfg.get("check_rsi_divergence", True) and multi_tf_dfs:
        for tf_label in ("5m", "15m"):
            df_tf = get_tf_from_dict(multi_tf_dfs, tf_label)
            if df_tf is not None and len(df_tf) >= 25:
                if "rsi" not in df_tf.columns:
                    df_tf = df_tf.copy()
                    df_tf["rsi"] = calculate_rsi(df_tf["close"], 14)
                has_div, div_desc = detect_rsi_divergence(df_tf, direction)
                if has_div:
                    reason = f"Adversarial Debate VETO: Momentum divergence trap on {tf_label.upper()} ({div_desc})"
                    return True, reason, {"veto": True, "pillar": "rsi_divergence", "details": reason}

    return False, None, {"veto": False, "status": "approved", "consensus": "High-Probability Alpha Approved"}


def is_value_zone_retest(df: Optional[pd.DataFrame], direction: str) -> bool:
    """
    Detects whether an intermediate timeframe (5m, 15m, 30m) is testing its dynamic
    ATR-scaled value support/resistance band with a confirming directional bounce candle.
    Mutually exclusive between BUY and SELL and scale-invariant across FX, Metals, and Crypto.
    """
    if df is None or len(df) < 20 or not {"close"}.issubset(df.columns):
        return False
    try:
        c_arr = pd.to_numeric(df["close"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(c_arr) < 20:
            return False
        close = float(c_arr[-1])
        if close <= 0 or (np.std(c_arr) / close) < 1e-6:
            return False
        low = float(df["low"].iloc[-1]) if "low" in df.columns else close
        high = float(df["high"].iloc[-1]) if "high" in df.columns else close
        c_series = pd.Series(c_arr)
        ema21 = float(calculate_ema(c_series, 21).iloc[-1])
        ema50 = float(calculate_ema(c_series, 50).iloc[-1])
        ema200 = float(calculate_ema(c_series, 200).iloc[-1]) if len(c_arr) >= 200 else None
        rsi = float(calculate_rsi(c_series, 14).iloc[-1])
        if {"high", "low", "close"}.issubset(df.columns):
            atr_val = float(calculate_atr(df, 14).iloc[-1])
        else:
            atr_val = float(pd.Series(c_arr).diff().abs().rolling(14).mean().iloc[-1])
        if not np.isfinite(atr_val) or atr_val <= 0:
            return False
    except Exception:
        return False

    if direction == "BUY":
        # Strictly mutually exclusive with SELL via EMA21 >= EMA50 uptrend structure.
        macro_up = (ema21 >= ema50) and (ema200 is None or close >= ema200 - 0.5 * atr_val or ema50 >= ema200)
        testing_support = (
            (low <= ema21 + 0.35 * atr_val or low <= ema50 + 0.35 * atr_val)
            and (close >= ema50 - 0.5 * atr_val)
        )
        rsi_healthy = (35.0 <= rsi <= 65.0)
        return bool(macro_up and testing_support and rsi_healthy)
    elif direction == "SELL":
        # Strictly mutually exclusive with BUY via EMA21 < EMA50 downtrend structure.
        macro_down = (ema21 < ema50) and (ema200 is None or close <= ema200 + 0.5 * atr_val or ema50 <= ema200)
        testing_resist = (
            (high >= ema21 - 0.35 * atr_val or high >= ema50 - 0.35 * atr_val)
            and (close <= ema50 + 0.5 * atr_val)
        )
        rsi_healthy = (35.0 <= rsi <= 65.0)
        return bool(macro_down and testing_resist and rsi_healthy)
    return False


def validate_volume_confirmation(
    df: pd.DataFrame,
    direction: str,
    setup_name: str,
    config: Optional[dict] = None
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Validates institutional volume expansion and participation (inspired by TauricResearch/TradingAgents).
    Ensures breakouts are backed by smart money volume expansion and screens out illiquid dead markets.
    """
    cfg = config or {}
    vol_cfg = cfg.get("volume_confirmation", {})
    if not vol_cfg.get("enabled", True):
        return True, None, {"status": "disabled"}

    if "volume" not in df.columns or len(df) < 20:
        return True, None, {"status": "insufficient_volume_data"}

    try:
        vols = df["volume"].to_numpy(dtype=float)[-20:]
    except (TypeError, ValueError):
        return True, None, {"status": "invalid_volume_format"}

    if not np.isfinite(vols).all() or (vols < 0).any() or np.std(vols) < 1e-4:
        return True, None, {"status": "uniform_mock_volume", "rvol": 1.0}

    last_vol = vols[-1]
    sma_vol = np.mean(vols[:-1])
    rvol = float(last_vol / sma_vol) if sma_vol > 0 else 1.0

    dead_floor = float(vol_cfg.get("dead_market_floor_rvol", 0.25))
    if rvol < dead_floor:
        return False, f"Volume Rejection: Market starved (RVOL {rvol:.2f} < {dead_floor:.2f}); high slippage risk", {"rvol": rvol}

    min_bo_rvol = float(vol_cfg.get("min_breakout_rvol", 1.10))
    if ("Breakout" in setup_name or "Breakdown" in setup_name) and rvol < min_bo_rvol:
        return False, f"Volume Rejection: Breakout lacks volume surge (RVOL {rvol:.2f} < {min_bo_rvol:.2f})", {"rvol": rvol}

    # OBV flow confirmation
    if vol_cfg.get("check_obv_trend", True) and "obv" in df.columns and len(df) >= 4:
        try:
            obv = df["obv"].to_numpy(dtype=float)
            obv_ema = df.get("obv_ema", pd.Series(dtype=float)).to_numpy(dtype=float) if "obv_ema" in df.columns else None
            if obv_ema is not None and len(obv_ema) >= 4 and np.isfinite(obv[-4:]).all() and np.isfinite(obv_ema[-4:]).all():
                if direction == "BUY" and obv[-1] < obv_ema[-1] and (obv[-1] < obv[-2] < obv[-3]):
                    return False, "Volume Rejection: Net On-Balance Volume (OBV) distribution trend", {"rvol": rvol, "obv": obv[-1]}
                elif direction == "SELL" and obv[-1] > obv_ema[-1] and (obv[-1] > obv[-2] > obv[-3]):
                    return False, "Volume Rejection: Net On-Balance Volume (OBV) accumulation trend", {"rvol": rvol, "obv": obv[-1]}
        except Exception:
            pass

    return True, None, {"volume_confirmed": True, "rvol": round(rvol, 2)}

def evaluate_single_tf_bias(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Evaluates a single timeframe DataFrame for directional bias and momentum.
    Returns structured analysis with normalized bullish/bearish scores (0.0 to 1.0).
    Only the close column is read, so results are memoized on the exact closes.
    """
    if isinstance(df, pd.DataFrame) and "close" in df and len(df) >= 20:
        try:
            key = _values_key(pd.to_numeric(df["close"], errors="raise").to_numpy(dtype=float))
        except (TypeError, ValueError):
            key = None
        if key is not None:
            cached = _BIAS_MEMO.get(key)
            if cached is None:
                cached = _evaluate_single_tf_bias(df)
                _memo_put(_BIAS_MEMO, key, cached)
            return dict(cached)
    return _evaluate_single_tf_bias(df)


def _evaluate_single_tf_bias(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    invalid = {
        "valid": False, "bias": "NEUTRAL", "close": 0.0, "ema50": 0.0,
        "ema200": None, "rsi": 50.0, "bullish_score": 0.0, "bearish_score": 0.0,
    }
    if not isinstance(df, pd.DataFrame) or len(df) < 20 or "close" not in df:
        return invalid
    try:
        close = pd.to_numeric(df["close"], errors="raise").astype(float)
    except (TypeError, ValueError):
        return invalid
    if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
        return invalid
    last_close = float(close.iloc[-1])
    n = len(df)

    ema20 = float(calculate_ema(close, min(20, n)).iloc[-1])
    ema50 = float(calculate_ema(close, min(50, n)).iloc[-1])
    ema200 = float(calculate_ema(close, 200).iloc[-1]) if n >= 200 else None
    rsi = float(calculate_rsi(close, 14).iloc[-1]) if n >= 15 else 50.0

    # Trend component (0.0 to 0.70)
    bullish_trend = 0.0
    bearish_trend = 0.0

    if ema200 is not None:
        if last_close > ema200 and last_close > ema50:
            bullish_trend = 0.70
        elif last_close > ema200:
            bullish_trend = 0.35
        elif last_close < ema200 and last_close < ema50:
            bearish_trend = 0.70
        elif last_close < ema200:
            bearish_trend = 0.35
        elif last_close > ema50:
            bullish_trend = 0.50
        elif last_close < ema50:
            bearish_trend = 0.50
    else:
        if last_close > ema50 and ema20 > ema50:
            bullish_trend = 0.70
        elif last_close > ema50:
            bullish_trend = 0.50
        elif last_close < ema50 and ema20 < ema50:
            bearish_trend = 0.70
        elif last_close < ema50:
            bearish_trend = 0.50

    # Momentum / RSI component (0.0 to 0.30)
    # Never award momentum points to the side opposing an established trend.
    bullish_mom = 0.0
    bearish_mom = 0.0

    # For Bullish: RSI between 45 and 65 is optimal expansion room (only when not bearish trend)
    if bearish_trend == 0.0:
        if 45.0 <= rsi <= 65.0:
            bullish_mom = 0.30
        elif 65.0 < rsi <= 72.0:
            bullish_mom = 0.15
        elif 35.0 <= rsi < 45.0 and last_close >= ema50:
            bullish_mom = 0.20
        elif rsi > 72.0:
            bullish_mom = 0.05

    # For Bearish: RSI between 35 and 55 is optimal downward expansion room (only when not bullish trend)
    if bullish_trend == 0.0:
        if 35.0 <= rsi <= 55.0:
            bearish_mom = 0.30
        elif 28.0 <= rsi < 35.0:
            bearish_mom = 0.15
        elif 55.0 < rsi <= 65.0 and last_close <= ema50:
            bearish_mom = 0.20
        elif rsi < 28.0:
            bearish_mom = 0.05

    total_bullish = min(1.0, bullish_trend + bullish_mom)
    total_bearish = min(1.0, bearish_trend + bearish_mom)

    if total_bullish >= 0.65 and total_bullish > total_bearish:
        bias = "BULLISH"
    elif total_bearish >= 0.65 and total_bearish > total_bullish:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    return {
        "valid": True,
        "bias": bias,
        "close": last_close,
        "ema50": ema50,
        "ema200": ema200,
        "rsi": round(rsi, 1),
        "bullish_score": round(total_bullish, 2),
        "bearish_score": round(total_bearish, 2)
    }


def calculate_multi_tf_matrix(
    multi_tf_dfs: Dict[str, Optional[pd.DataFrame]],
    direction: str,
    threshold_pct: Optional[float] = None
) -> Dict[str, Any]:
    """
    Computes weighted Multi-Timeframe Confluence Matrix across 5 timeframes:
    M5 (15%), M15 (25%), M30 (20%), H1 (25%), H4 (15%).
    Requires >= 70.0% score for setup confirmation.
    """
    weights = MULTI_TF_WEIGHTS
    tf_breakdown = {}
    total_score_pct = 0.0
    aligned_tfs = []
    opposing_tfs = []
    invalid_tfs = []

    for tf_name, weight in weights.items():
        weight_pct = weight * 100.0
        df_tf = get_tf_from_dict(multi_tf_dfs, tf_name)
        eval_tf = evaluate_single_tf_bias(df_tf)
        bias = eval_tf["bias"]
        if not eval_tf["valid"]:
            invalid_tfs.append(tf_name)

        # Check alignment with candidate direction
        if direction == "BUY":
            earned_factor = eval_tf["bullish_score"]
            is_opposing = (bias == "BEARISH")
            is_aligned = (bias == "BULLISH")
            # Pullback Paradox Resolution:
            # Intermediate TF (5m, 15m, 30m) testing support in macro uptrend is a healthy discount, not opposing!
            if is_opposing and tf_name in ("5m", "15m", "30m") and is_value_zone_retest(df_tf, "BUY"):
                is_opposing = False
                earned_factor = max(earned_factor, 0.65)
                is_aligned = True
        elif direction == "SELL":
            earned_factor = eval_tf["bearish_score"]
            is_opposing = (bias == "BULLISH")
            is_aligned = (bias == "BEARISH")
            # Pullback Paradox Resolution:
            # Intermediate TF testing resistance in macro downtrend is a healthy discount, not opposing!
            if is_opposing and tf_name in ("5m", "15m", "30m") and is_value_zone_retest(df_tf, "SELL"):
                is_opposing = False
                earned_factor = max(earned_factor, 0.65)
                is_aligned = True
        else:
            earned_factor = 0.0
            is_opposing = False
            is_aligned = False

        earned_pct = weight_pct * earned_factor
        total_score_pct += earned_pct

        if is_aligned:
            aligned_tfs.append(tf_name)
        elif is_opposing:
            opposing_tfs.append(tf_name)

        tf_breakdown[tf_name] = {
            "valid": eval_tf["valid"],
            "bias": bias,
            "weight_pct": weight_pct,
            "earned_pct": round(earned_pct, 1),
            "rsi": eval_tf["rsi"],
            "aligned": is_aligned
        }

    total_score_pct = round(total_score_pct, 1)
    thresh = float(threshold_pct) if threshold_pct is not None else CONFLUENCE_THRESHOLD_PCT
    passes = not invalid_tfs and direction in ("BUY", "SELL") and total_score_pct >= thresh

    return {
        "confluence_score_pct": total_score_pct,
        "passes_threshold": passes,
        "data_complete": not invalid_tfs,
        "invalid_tfs": invalid_tfs,
        "threshold_pct": thresh,
        "tf_breakdown": tf_breakdown,
        "aligned_tfs": aligned_tfs,
        "opposing_tfs": opposing_tfs
    }


def get_htf_trend_bias(df_htf: Optional[pd.DataFrame]) -> str:
    """
    Evaluates Higher Timeframe (M15) macro trend bias using EMA50 and EMA200.
    Returns: 'BULLISH', 'BEARISH', or 'NEUTRAL'
    """
    if not evaluate_single_tf_bias(df_htf)["valid"] or len(df_htf) < 30:
        return "NEUTRAL"
    
    close = df_htf["close"]
    last_close = float(close.iloc[-1])
    ema50 = float(calculate_ema(close, 50).iloc[-1])
    
    if len(df_htf) >= 200:
        ema200 = float(calculate_ema(close, 200).iloc[-1])
        if last_close > ema50 and last_close > ema200:
            return "BULLISH"
        elif last_close < ema50 and last_close < ema200:
            return "BEARISH"
        return "NEUTRAL"
    else:
        if last_close > ema50:
            return "BULLISH"
        elif last_close < ema50:
            return "BEARISH"
            
    return "NEUTRAL"


def check_entry_filters(direction, last, atr, ema21, multi_tf_dfs, config) -> Optional[str]:
    """Optional entry-quality filters from config["entry_filters"]. Returns a
    rejection reason or None. Every filter is disabled unless configured.

    - max_trigger_candle_atr: reject when the trigger candle's range exceeds
      N x ATR (entering on an exhaustion spike; "LATE_ENTRY" losses).
    - max_ema21_distance_atr: reject when close is more than N x ATR away from
      EMA21 in the trade direction (chasing an extended move).
    - htf_direction_filter: "off" (default), "not_opposing" (block BUY when the
      4h bias is BEARISH and SELL when BULLISH) or "aligned" (4h bias must match).
    """
    filters = (config or {}).get("entry_filters") or {}
    if not isinstance(filters, dict) or not atr or atr <= 0:
        return None
    try:
        max_candle = filters.get("max_trigger_candle_atr")
        if max_candle:
            candle_range = float(last["high"]) - float(last["low"])
            if candle_range > float(max_candle) * atr:
                return (f"Entry filter: trigger candle {candle_range / atr:.1f}x ATR "
                        f"> {float(max_candle):.1f}x (late/exhaustion entry)")
        max_dist = filters.get("max_ema21_distance_atr")
        if max_dist:
            stretch = (float(last["close"]) - ema21) * (1 if direction == "BUY" else -1)
            if stretch > float(max_dist) * atr:
                return (f"Entry filter: price {stretch / atr:.1f}x ATR beyond EMA21 "
                        f"> {float(max_dist):.1f}x (extended move)")
    except (TypeError, ValueError, KeyError):
        return None
    mode = str(filters.get("htf_direction_filter", "off") or "off").lower()
    # The engine's quick pre-check runs without multi-TF data (multi_tf_dfs=None);
    # the direction filter is applied in the full evaluation that follows.
    if mode in ("not_opposing", "aligned") and multi_tf_dfs is not None:
        df_4h = get_tf_from_dict(multi_tf_dfs, "4h")
        bias = evaluate_single_tf_bias(df_4h) if df_4h is not None else {"valid": False}
        if not bias.get("valid"):
            return "Entry filter: 4h trend unavailable for direction filter"
        wanted, opposite = ("BULLISH", "BEARISH") if direction == "BUY" else ("BEARISH", "BULLISH")
        if bias["bias"] == opposite or (mode == "aligned" and bias["bias"] != wanted):
            return f"Entry filter: {direction} against 4h trend ({bias['bias']})"
    return None


def detect_entry_trigger(last, prev, config: Optional[dict] = None) -> Tuple[Optional[str], Optional[str]]:
    """Six symmetric 1m entry triggers on the last closed (indicator-populated) candle.

    Uses ATR-scaled tolerances for Value Bounce so behavior is uniform across
    Forex, Metals, Oil, and Crypto. Shared by live evaluation and signal-feature logging."""
    close = float(last["close"])
    opened = float(last["open"])
    rsi = float(last["rsi"])
    prev_rsi = float(prev["rsi"])
    ema9 = float(last["ema_9"])
    ema21 = float(last["ema_21"])
    ema50 = float(last["ema_50"])
    ema200 = float(last["ema_200"])
    atr = float(last.get("atr", 0.0) or 0.0)
    if not np.isfinite(atr) or atr <= 0:
        atr = max(abs(float(last["high"]) - float(last["low"])), close * 0.0005, 1e-8)

    td_enabled = bool(((config or {}).get("top_down_bounce") or {}).get("enabled", True))

    # Signal Check: Bullish (Macro Trend Filter: close must be >= ema200)
    is_bullish_trend = (close > ema50) and (ema9 >= ema21) and (close >= ema200)
    is_bullish_reversal = (close >= ema200 and close > ema50) or (close > opened and prev_rsi < 30.0 and rsi > prev_rsi)
    # Breakout only valid if RSI has room to expand (not already overbought > 68)
    bullish_breakout = (close >= prev["high_20"]) and (rsi <= 68.0)
    # Oversold bounce only valid if recovering from oversold, not chasing
    bullish_rsi_bounce = ((prev_rsi < 35 and rsi >= 35) or (prev_rsi < 30 and rsi > prev_rsi)) and (rsi <= 55.0)
    # Pullback continuation in established uptrend (healthy dip to EMA21)
    bullish_pullback = (float(last["low"]) <= ema21) and (close > ema9) and (ema9 > ema21) and (close >= ema200) and (40.0 <= rsi <= 68.0)
    # Momentum EMA 9/21 cross in uptrend
    bullish_cross = (float(prev["ema_9"]) <= float(prev["ema_21"])) and (ema9 > ema21) and (close > ema50) and (close >= ema200) and (45.0 <= rsi <= 68.0)
    # Shallow EMA9 micro-dip in established trend (healthy bounce off 9 EMA)
    bullish_micro_dip = (float(last["low"]) <= ema9) and (close > ema9) and (ema9 > ema21) and (close > ema50) and (close >= ema200) and (45.0 <= rsi <= 68.0)
    # Top-Down Dynamic Value Bounce (ATR-scaled support touch + bullish rejection candle)
    bullish_value_bounce = td_enabled and (
        (float(last["low"]) <= ema21 + 0.35 * atr or float(last["low"]) <= ema50 + 0.35 * atr)
        and (close > opened)
        and (close >= ema9 - 0.25 * atr or close >= ema21 - 0.25 * atr)
        and (close >= ema200 - 0.5 * atr or ema50 >= ema200)
        and (38.0 <= rsi <= 68.0)
    )
    
    # Signal Check: Bearish (symmetric to Bullish)
    is_bearish_trend = (close < ema50) and (ema9 <= ema21) and (close <= ema200)
    is_bearish_reversal = (close <= ema200 and close < ema50) or (close < opened and prev_rsi > 70.0 and rsi < prev_rsi)
    # Breakdown only valid if RSI has room to expand lower (not already oversold < 32)
    bearish_breakdown = (close <= prev["low_20"]) and (rsi >= 32.0)
    # Overbought rejection only valid if turning down from overbought, not chasing
    bearish_rsi_reject = ((prev_rsi > 65 and rsi <= 65) or (prev_rsi > 70 and rsi < prev_rsi)) and (rsi >= 45.0)
    # Pullback continuation in established downtrend (healthy bounce to EMA21)
    bearish_pullback = (float(last["high"]) >= ema21) and (close < ema9) and (ema9 < ema21) and (close <= ema200) and (32.0 <= rsi <= 60.0)
    # Momentum EMA 9/21 cross in downtrend
    bearish_cross = (float(prev["ema_9"]) >= float(prev["ema_21"])) and (ema9 < ema21) and (close < ema50) and (close <= ema200) and (32.0 <= rsi <= 55.0)
    # Shallow EMA9 micro-dip in established downtrend (healthy rejection off 9 EMA)
    bearish_micro_dip = (float(last["high"]) >= ema9) and (close < ema9) and (ema9 < ema21) and (close < ema50) and (close <= ema200) and (32.0 <= rsi <= 55.0)
    # Top-Down Dynamic Value Bounce (ATR-scaled resistance touch + bearish rejection candle)
    bearish_value_bounce = td_enabled and (
        (float(last["high"]) >= ema21 - 0.35 * atr or float(last["high"]) >= ema50 - 0.35 * atr)
        and (close < opened)
        and (close <= ema9 + 0.25 * atr or close <= ema21 + 0.25 * atr)
        and (close <= ema200 + 0.5 * atr or ema50 <= ema200)
        and (32.0 <= rsi <= 62.0)
    )

    direction = None
    setup_name = None

    if is_bullish_trend and bullish_breakout:
        direction = "BUY"
        setup_name = "Bullish Trend Breakout"
    elif bullish_value_bounce:
        direction = "BUY"
        setup_name = "Top-Down Value Bounce"
    elif is_bullish_reversal and bullish_rsi_bounce:
        direction = "BUY"
        setup_name = "RSI Oversold Reclaim"
    elif bullish_pullback:
        direction = "BUY"
        setup_name = "EMA Pullback Continuation"
    elif bullish_cross:
        direction = "BUY"
        setup_name = "EMA Momentum Cross"
    elif bullish_micro_dip:
        direction = "BUY"
        setup_name = "EMA Micro-Dip Continuation"
    elif is_bearish_trend and bearish_breakdown:
        direction = "SELL"
        setup_name = "Bearish Trend Breakdown"
    elif bearish_value_bounce:
        direction = "SELL"
        setup_name = "Top-Down Value Bounce"
    elif is_bearish_reversal and bearish_rsi_reject:
        direction = "SELL"
        setup_name = "RSI Overbought Rejection"
    elif bearish_pullback:
        direction = "SELL"
        setup_name = "EMA Pullback Continuation"
    elif bearish_cross:
        direction = "SELL"
        setup_name = "EMA Momentum Cross"
    elif bearish_micro_dip:
        direction = "SELL"
        setup_name = "EMA Micro-Dip Continuation"
    return direction, setup_name


def plan_stop_target(symbol, direction, setup_name, close, atr, spread_price, digits,
                     df_htf=None, config=None, query_broker=True) -> Dict[str, Any]:
    """Stop/target plan for a signal: ATR stop with asset/broker floors, 1.25R
    (1.5R crypto) target or a 15m swing target for Value Bounce setups."""
    # SL & TP calculations with asset-class noise floor buffer
    sym_upper = symbol.upper()
    if "BTC" in sym_upper:
        min_sl = max(spread_price * 10.0, 75.0)  # Symmetric minimum $75 USD for both BUY and SELL
    elif "ETH" in sym_upper:
        min_sl = max(spread_price * 8.0, 15.0)  # Realistic ETH swing floor ($15 USD) avoiding broker stops violations
    elif "SOL" in sym_upper:
        min_sl = max(spread_price * 6.0, 2.5)
    elif "XAU" in sym_upper:
        min_sl = max(spread_price * 8.0, 3.5)
    elif "XAG" in sym_upper:
        min_sl = max(spread_price * 8.0, 0.30)
    elif "OIL" in sym_upper:
        min_sl = max(spread_price * 6.0, 0.60)
    elif "JPY" in sym_upper:
        min_sl = max(spread_price * 4.0, 0.20)
    else:
        min_sl = max(spread_price * 4.0, 0.0018)

    # Dynamic broker stops level query: ensure min_sl is at least 1.5x trade_stops_level + spread
    try:
        if not query_broker:
            raise LookupError("offline evaluation")
        import MetaTrader5 as mt5
        s_info = mt5.symbol_info(symbol)
        if s_info:
            s_point = float(getattr(s_info, "point", 0) or 10 ** -s_info.digits)
            s_stops = float(getattr(s_info, "trade_stops_level", 0) or 0) * s_point
            if s_stops > 0:
                min_sl = max(min_sl, s_stops * 1.5 + spread_price)
    except Exception:
        pass

    # stop_loss.atr_mult (default 2.0 = original behaviour) lets walk-forward test
    # wider stops; the asset/broker floors above still apply.
    try:
        atr_mult = float(((config or {}).get("stop_loss") or {}).get("atr_mult", 2.0))
    except (TypeError, ValueError, AttributeError):
        atr_mult = 2.0
    if not np.isfinite(atr_mult) or atr_mult <= 0:
        atr_mult = 2.0
    sl_distance = max(atr_mult * atr, min_sl)

    # Dynamic Take Profit: 1.80R for Forex/Commodities vs 2.00R for Crypto (configurable)
    sym_upper = symbol.upper()
    is_crypto = ("BTC" in sym_upper or "ETH" in sym_upper or "SOL" in sym_upper)
    tp_cfg = (config or {}).get("take_profit") or {}
    default_rr = float(tp_cfg.get("crypto_target_rr", 2.00) if is_crypto else tp_cfg.get("target_rr", 1.80))
    if not np.isfinite(default_rr) or default_rr <= 0:
        default_rr = 2.00 if is_crypto else 1.80
    target_rr = default_rr
    tp_distance = sl_distance * target_rr

    # Spread-aware execution entry: BUY opens at Ask (bid close + spread), SELL opens at Bid (close).
    spread_adj = max(0.0, float(spread_price or 0.0))
    exec_entry = (close + spread_adj) if direction == "BUY" else close

    # Dynamic Structural Swing Take Profit for Top-Down Value Bounce (never shrinks below target_rr)
    td_cfg = (config or {}).get("top_down_bounce", {})
    if td_cfg.get("use_swing_tp", True) and setup_name == "Top-Down Value Bounce" and df_htf is not None and len(df_htf) >= 20:
        min_swing_rr = max(target_rr, float(td_cfg.get("min_swing_rr", target_rr)))
        max_swing_rr = max(min_swing_rr, float(td_cfg.get("max_swing_rr", 3.00)))
        if direction == "BUY" and "high" in df_htf.columns:
            swing_high = float(df_htf["high"].iloc[-20:].max())
            if swing_high > exec_entry:
                candidate_reward = swing_high - exec_entry
                candidate_rr = candidate_reward / sl_distance
                if candidate_rr >= min_swing_rr:
                    clamped_rr = min(candidate_rr, max_swing_rr)
                    tp_distance = round(sl_distance * clamped_rr, digits)
                    target_rr = round(clamped_rr, 2)
        elif direction == "SELL" and "low" in df_htf.columns:
            swing_low = float(df_htf["low"].iloc[-20:].min())
            if swing_low < exec_entry:
                candidate_reward = exec_entry - swing_low
                candidate_rr = candidate_reward / sl_distance
                if candidate_rr >= min_swing_rr:
                    clamped_rr = min(candidate_rr, max_swing_rr)
                    tp_distance = round(sl_distance * clamped_rr, digits)
                    target_rr = round(clamped_rr, 2)
    
    if direction == "BUY":
        stop_price = round(exec_entry - sl_distance, digits)
        target_price = round(exec_entry + tp_distance, digits)
    else:
        stop_price = round(exec_entry + sl_distance, digits)
        target_price = round(exec_entry - tp_distance, digits)
    return {"entry_price": round(exec_entry, digits), "sl_distance": sl_distance, "tp_distance": tp_distance,
            "target_rr": target_rr, "stop_price": stop_price, "target_price": target_price}


def evaluate_swing_donchian_setup(
    symbol: str,
    df: pd.DataFrame,
    spread_price: float = 0.0,
    digits: int = 2,
    multi_tf_dfs: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
    config: Optional[dict] = None,
    query_broker: bool = True,
) -> Dict[str, Any]:
    """v4.1.0 Swing Trend-Following Setup: 1H Donchian Channel Breakout + D1 EMA20/50 Regime Filter.

    Single-source-of-truth adapter delegating indicator, entry, and confirmation logic
    to `ft_strategy.get_strategy_adapter(config)` (Freqtrade `IStrategy` lifecycle).
    """
    from sal_trade.ft_strategy import get_strategy_adapter

    sd_cfg = (config or {}).get("swing_donchian") or {}
    channel_period = int(sd_cfg.get("channel_period", 40))
    sl_atr_mult = float(sd_cfg.get("sl_atr_mult", 2.0))
    safety_tp_rr = float(sd_cfg.get("safety_tp_rr", 10.0))

    min_bars = max(channel_period + 5, 55)
    if not isinstance(df, pd.DataFrame) or len(df) < min_bars:
        return {"has_setup": False, "symbol": symbol, "reason": "Insufficient candle history"}
    if not {"open", "high", "low", "close"}.issubset(df.columns):
        return {"has_setup": False, "symbol": symbol, "reason": "Missing OHLC columns"}
    try:
        ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return {"has_setup": False, "symbol": symbol, "reason": "Invalid OHLC data"}
    if (not np.isfinite(ohlc).all() or (ohlc <= 0).any()
            or (ohlc[:, 1] < np.maximum(ohlc[:, 0], ohlc[:, 3])).any()
            or (ohlc[:, 2] > np.minimum(ohlc[:, 0], ohlc[:, 3])).any()):
        return {"has_setup": False, "symbol": symbol, "reason": "Invalid OHLC data"}
    if not np.isfinite(spread_price) or spread_price < 0:
        return {"has_setup": False, "symbol": symbol, "reason": "Invalid spread"}

    strat = get_strategy_adapter(config)
    metadata = {"pair": symbol, "multi_tf_dfs": multi_tf_dfs}
    df_ind = strat.populate_indicators(df, metadata)
    df_sig = strat.populate_entry_trend(df_ind, metadata)
    last = df_sig.iloc[-1]
    close = float(last["close"])
    atr = float(last["atr"])
    rsi = float(last["rsi"])
    if not np.isfinite(atr) or atr <= 0:
        return {"has_setup": False, "symbol": symbol, "reason": "ATR is zero or negative"}

    dc_high_raw = last.get("dc_high")
    dc_low_raw = last.get("dc_low")
    if pd.isna(dc_high_raw) or pd.isna(dc_low_raw):
        return {"has_setup": False, "symbol": symbol, "reason": "Insufficient Donchian channel bars"}
    dc_high = float(dc_high_raw)
    dc_low = float(dc_low_raw)
    d1_bias = str(last.get("d1_bias", "UNAVAILABLE"))

    if d1_bias == "UNAVAILABLE":
        return {
            "has_setup": False, "symbol": symbol, "close": close, "rsi": round(rsi, 2),
            "atr": round(atr, digits), "dc_high": round(dc_high, digits), "dc_low": round(dc_low, digits),
            "htf_bias": "UNAVAILABLE", "reason": "Missing or insufficient D1 candle history for regime filter",
        }
    if d1_bias == "INVALID":
        return {"has_setup": False, "symbol": symbol, "htf_bias": "INVALID", "reason": "Invalid D1 candle data"}

    enter_long = bool(last.get("enter_long", False))
    enter_short = bool(last.get("enter_short", False))
    direction = "BUY" if (enter_long and not enter_short) else ("SELL" if (enter_short and not enter_long) else None)

    if not direction:
        if close > dc_high and d1_bias != "BULLISH":
            reason = f"Donchian-{channel_period} BUY breakout blocked by D1 regime ({d1_bias})"
        elif close < dc_low and d1_bias != "BEARISH":
            reason = f"Donchian-{channel_period} SELL breakout blocked by D1 regime ({d1_bias})"
        else:
            reason = "No entry trigger fired"
        return {
            "has_setup": False, "symbol": symbol, "close": close, "rsi": round(rsi, 2),
            "atr": round(atr, digits), "dc_high": round(dc_high, digits), "dc_low": round(dc_low, digits),
            "trend": d1_bias, "htf_bias": d1_bias,
            "adx": round(float(last.get("adx", 20.0) or 20.0), 1),
            "rvol": round(float(last.get("rvol", 1.0) or 1.0), 2),
            "market_session": get_market_session(),
            "reason": reason,
        }

    # Dynamic ATR-scaled stop distance with broker stops-level cushion (no arbitrary huge fixed floors)
    sl_distance = max(sl_atr_mult * atr, spread_price * 3.0)
    try:
        if query_broker:
            import MetaTrader5 as mt5
            s_info = mt5.symbol_info(symbol)
            if s_info:
                s_point = float(getattr(s_info, "point", 0) or 10 ** -s_info.digits)
                s_stops = float(getattr(s_info, "trade_stops_level", 0) or 0) * s_point
                if s_stops > 0:
                    sl_distance = max(sl_distance, s_stops * 1.5 + spread_price)
    except Exception:
        pass

    confirmed, confirm_reason = strat.confirm_trade_entry(symbol, direction, spread_price, sl_distance, df_sig, metadata)
    if not confirmed:
        return {
            "has_setup": False, "symbol": symbol, "close": close, "htf_bias": d1_bias,
            "dc_high": round(dc_high, digits), "dc_low": round(dc_low, digits),
            "reason": confirm_reason or "Rejected by confirm_trade_entry",
        }

    spread_adj = max(0.0, float(spread_price or 0.0))
    exec_entry = round((close + spread_adj) if direction == "BUY" else close, digits)
    tp_distance = sl_distance * safety_tp_rr
    if direction == "BUY":
        stop_price = round(exec_entry - sl_distance, digits)
        target_price = round(exec_entry + tp_distance, digits)
    else:
        stop_price = round(exec_entry + sl_distance, digits)
        target_price = round(exec_entry - tp_distance, digits)

    candle_stamp = None
    if "date" in df.columns:
        try:
            ts = pd.Timestamp(last["date"])
            if pd.notna(ts):
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                candle_stamp = ts.timestamp()
        except Exception:
            candle_stamp = None

    return {
        "has_setup": True,
        "symbol": symbol,
        "direction": direction,
        "setup_name": f"Donchian-{channel_period} D1 Trend Breakout",
        "strategy_mode": "swing_donchian",
        "htf_bias": d1_bias,
        "confluence_score_pct": 100.0,
        "multi_tf_matrix": {
            "confluence_score_pct": 100.0,
            "passes_threshold": True,
            "data_complete": True,
            "tf_breakdown": {"1d": {"valid": True, "bias": d1_bias, "aligned": True}},
            "aligned_tfs": ["1d"],
            "opposing_tfs": [],
        },
        "entry_price": exec_entry,
        "stop_price": stop_price,
        "target_price": target_price,
        "sl_distance": round(sl_distance, digits),
        "tp_distance": round(tp_distance, digits),
        "risk_reward_ratio": round(safety_tp_rr, 2),
        "rsi": round(rsi, 2),
        "atr": round(atr, digits),
        "dc_high": round(dc_high, digits),
        "dc_low": round(dc_low, digits),
        "adx": round(float(last.get("adx", 20.0) or 20.0), 1),
        "rvol": round(float(last.get("rvol", 1.0) or 1.0), 2),
        "macd_hist": round(float(last.get("macd_hist", 0.0) or 0.0), 4),
        "bb_width_pct": round(float(last.get("bb_width_pct", 0.0) or 0.0), 4),
        "market_session": get_market_session(candle_stamp),
        "monte_carlo": {"available": False, "method": "not_used_in_swing_donchian"},
        "time": str(last["date"]) if "date" in df.columns else "",
        "adversarial_debate": {"status": "disabled_in_swing_donchian"},
        "volume_confirmation": {"status": "disabled_in_swing_donchian", "rvol": round(float(last.get("rvol", 1.0) or 1.0), 2)},
    }


def _invoke_ai_evaluator(ai_evaluator, ai_context: Dict[str, Any], config: Optional[dict]) -> Dict[str, Any]:
    sig = inspect.signature(ai_evaluator)
    params = list(sig.parameters.values())
    accepts_two = (
        any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        or sum(1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)) >= 2
    )
    if accepts_two:
        return ai_evaluator(ai_context, config)
    return ai_evaluator(ai_context)


def evaluate_quant_trend_setup(
    symbol: str,
    df: pd.DataFrame,
    spread_price: float = 0.0,
    digits: int = 2,
    multi_tf_dfs: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
    config: Optional[dict] = None,
    query_broker: bool = True,
    run_ai_filter: bool = True,
    ai_evaluator: Optional[Any] = None,
    as_of: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Quant Trend M15, optional closed M5 retest, then AI approval."""
    from sal_trade import retest
    from sal_trade.ai_filter import evaluate_ai_filter
    from sal_trade.ft_strategy import QuantTrendStrategy

    qt_cfg = (config or {}).get("quant_trend") or {}
    dyn_cfg = (config or {}).get("dynamic_lot_sizing") or {}
    base_info = {"has_setup": False, "symbol": symbol, "strategy_mode": "quant_trend"}

    def reject(stage, reason_code, reason, **details):
        return {**base_info, "stage": stage, "reason_code": reason_code, "reason": reason, **details}

    strat = QuantTrendStrategy(config=config)
    try:
        if not isinstance(qt_cfg, dict) or str((config or {}).get("timeframe", "15m")).lower() != "15m":
            raise ValueError("Quant Trend requires quant_trend settings and a 15m decision timeframe")
        periods = strat.indicator_periods()
        min_bars = max(int(qt_cfg.get("min_bars", strat.startup_candle_count)), strat.indicator_history_count(), 55)
    except (TypeError, ValueError, OverflowError) as error:
        return reject("data", "INVALID_CONFIG", str(error))
    if not isinstance(df, pd.DataFrame) or len(df) < min_bars:
        return reject("data", "INSUFFICIENT_HISTORY", f"Insufficient candle history (need {min_bars})")
    columns = ["open", "high", "low", "close"]
    if not set(columns).issubset(df.columns):
        return reject("data", "INVALID_CANDLES", "Missing OHLC columns")
    try:
        ohlc = df[columns].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return reject("data", "INVALID_CANDLES", "Invalid OHLC data")
    if (not np.isfinite(ohlc).all() or (ohlc <= 0).any()
            or (ohlc[:, 1] < np.maximum(ohlc[:, 0], ohlc[:, 3])).any()
            or (ohlc[:, 2] > np.minimum(ohlc[:, 0], ohlc[:, 3])).any()):
        return reject("data", "INVALID_CANDLES", "Invalid OHLC data")
    if "date" in df:
        dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
        if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
            return reject("data", "INVALID_CANDLES", "Candle timestamps must be valid, unique and ordered")
        if (dates != dates.dt.floor("15min")).any():
            return reject("data", "INVALID_CANDLES", "Candle timestamps must align with the 15m timeframe")
    if not np.isfinite(spread_price) or spread_price < 0:
        return reject("data", "INVALID_SPREAD", "Invalid spread")

    df = df.assign(**dict(zip(columns, ohlc.T)))
    use_retest = retest.enabled(config)
    # Retests use the trigger's cutoff, not the earlier M15 close.
    metadata = {"pair": symbol, "multi_tf_dfs": {} if use_retest else multi_tf_dfs}
    df_ind = strat.populate_indicators(df, metadata)
    df_sig = strat.populate_entry_trend(df_ind, metadata)
    last = df_sig.iloc[-1]

    def _fval(val, default):
        if val is None or isinstance(val, bool):
            return default
        try:
            num = float(val)
            return num if math.isfinite(num) else default
        except (TypeError, ValueError):
            return default

    def _fpos(val, default):
        num = _fval(val, default)
        return num if num > 0 else default

    close = float(last["close"])
    atr = float(last["atr"])
    rsi = _fval(last.get("rsi"), 50.0)
    ema_20 = float(last["ema_20"])
    ema_50 = float(last["ema_50"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])
    adx = _fval(last.get("adx"), 20.0)
    rvol = _fval(last.get("rvol"), None)
    trend_strength = _fval(last.get("trend_strength"), 0.0)
    regime = str(last.get("regime", "SIDEWAYS"))
    htf_regimes = dict(df_ind.attrs.get("htf_regimes") or df_sig.attrs.get("htf_regimes") or {})
    htf_bias = str(df_ind.attrs.get("htf_bias") or last.get("htf_bias") or "UNAVAILABLE")

    candle_stamp = None
    if "date" in df.columns:
        try:
            ts = pd.Timestamp(last["date"])
            if pd.notna(ts):
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                candle_stamp = ts.timestamp()
        except Exception:
            candle_stamp = None
    market_session = get_market_session(candle_stamp)

    base_info.update({
        "close": close,
        "regime": regime,
        "trend_strength": round(trend_strength, 4),
        "trend_strength_raw": trend_strength,
        "volume_ratio": round(rvol, 6) if rvol is not None else None,
        "rvol": rvol if rvol is not None else None,
        "rvol_raw": rvol,
        "rsi": round(rsi, 2),
        "rsi_raw": rsi,
        "rsi_period": periods["rsi_period"],
        "atr": round(atr, digits) if np.isfinite(atr) and atr > 0 else 0.0,
        "atr_raw": atr if np.isfinite(atr) else None,
        "atr_period": periods["atr_period"],
        "adx": round(adx, 1),
        "ema_20": round(ema_20, digits),
        "ema_50": round(ema_50, digits),
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "ema_fast_period": periods["ema_fast"],
        "ema_slow_period": periods["ema_slow"],
        "htf_bias": htf_bias,
        "htf_regimes": htf_regimes,
        "htf_missing": [tf for tf in retest.timeframes(config) if tf not in htf_regimes],
        "market_session": market_session,
        "time": str(last["date"]) if "date" in df.columns else "",
    })

    if not np.isfinite(atr) or atr <= 0:
        return reject("data", "INVALID_ATR", "ATR is unavailable or non-positive")

    if rvol is None:
        return reject("data", "INVALID_VOLUME", "Tick volume or its 19-bar reference is unavailable")

    if regime == "SIDEWAYS":
        min_strength = float(qt_cfg.get("min_trend_strength", 0.5))
        return reject("technical", "SIDEWAYS", "Sideways market (trend_strength < min)",
                      actual=trend_strength, limit=min_strength)

    enter_long = bool(last.get("enter_long", False))
    enter_short = bool(last.get("enter_short", False))
    direction = "BUY" if (enter_long and not enter_short) else ("SELL" if (enter_short and not enter_long) else None)

    if not direction:
        min_vol = float(qt_cfg.get("min_volume_ratio", 1.0))
        if rvol < min_vol:
            return reject("technical", "RVOL_BELOW_MIN", f"Volume ratio {rvol:.6g} < min {min_vol:.6g}",
                          actual=rvol, limit=min_vol)
        if ema_fast > ema_slow and close > ema_fast:
            side = "BUY"
            low = float(qt_cfg.get("rsi_long_min", 45.0))
            high = float(qt_cfg.get("rsi_long_max", 75.0))
        elif ema_fast < ema_slow and close < ema_fast:
            side = "SELL"
            low = float(qt_cfg.get("rsi_short_min", 25.0))
            high = float(qt_cfg.get("rsi_short_max", 55.0))
        else:
            return reject("technical", "PRICE_EMA_MISMATCH", "Price is not aligned with EMA direction",
                          actual=close, limit=ema_fast)
        return reject("technical", "RSI_OUT_OF_RANGE",
                      f"RSI {rsi:.6g} is outside the {side} range [{low:g}, {high:g}]",
                      actual=rsi, limit=[low, high], direction_candidate=side)

    if use_retest:
        try:
            reaction = retest.check(df_sig, multi_tf_dfs, direction, periods["ema_fast"],
                                    periods["ema_slow"], as_of=as_of)
        except retest.RetestBlocked as error:
            return reject("technical", error.code, str(error), direction_candidate=direction)
        htf_regimes = reaction["trends"]
        htf_bias = htf_regimes["4h"]["bias"]
        base_info.update(htf_regimes=htf_regimes, htf_bias=htf_bias, htf_missing=[],
                         m15_close=close, **{k: v for k, v in reaction.items() if k != "trends"})
        # SL, TP and the broker's drift check must reference the reaction price.
        close = reaction["trigger_close"]
        base_info["close"] = close

    default_risk_pct = _fpos(dyn_cfg.get("risk_pct"), 1.5)
    default_sl_atr = _fpos(qt_cfg.get("sl_atr_mult"), 2.0)
    default_tp_rr = _fpos(qt_cfg.get("tp_rr"), 2.0)

    ai_context = {
        "symbol": symbol,
        "timeframe": "15m",
        "direction": direction,
        "close": close,
        "regime": regime,
        "trend_strength": round(trend_strength, 4),
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "ema_fast_period": periods["ema_fast"],
        "ema_slow_period": periods["ema_slow"],
        "rsi": rsi,
        "rsi_period": periods["rsi_period"],
        "atr": atr,
        "atr_period": periods["atr_period"],
        "adx": round(adx, 1),
        "volume_ratio": rvol,
        "macd_hist": round(float(last.get("macd_hist", 0.0) or 0.0), 4),
        "bb_width_pct": round(float(last.get("bb_width_pct", 0.0) or 0.0), 4),
        "spread_price": spread_price,
        "htf_bias": htf_bias,
        "htf_regimes": htf_regimes,
        "htf_missing": base_info["htf_missing"],
        "market_session": market_session,
        "time": str(last["date"]) if "date" in df.columns else "",
    }

    spread_to_atr = spread_price / atr
    if use_retest:
        ai_context.update(setup_type="retest_m5",
                          trigger_time=reaction["trigger_time"], m15_close=base_info["m15_close"],
                          retest_m5={
                              "ema_8": reaction["ema_8"], "ema_21": reaction["ema_21"],
                              "ema_55": reaction["ema_55"],
                              "body_atr_m15": round(reaction["body_size"] / atr, 4),
                              "wick_depth_atr_m15": round(reaction["wick_depth_from_ema8"] / atr, 4),
                              "extension_from_ema8_atr_m15": round(abs(close - reaction["ema_8"]) / atr, 4),
                              "rechecked_m15": reaction["rechecked_m15"],
                          },
                          spread_to_atr=round(spread_to_atr, 4),
                          spread_to_base_sl=round(spread_to_atr / default_sl_atr, 4),
                          base_sl_atr_mult=default_sl_atr, base_tp_rr=default_tp_rr,
                          maximum_risk_pct=default_risk_pct)
    else:
        open_px = float(last["open"])
        high_px = float(last["high"])
        low_px = float(last["low"])
        sign = 1.0 if direction == "BUY" else -1.0
        upper_wick = max(0.0, high_px - max(open_px, close))
        lower_wick = max(0.0, min(open_px, close) - low_px)
        adverse_wick = upper_wick if direction == "BUY" else lower_wick
        support_wick = lower_wick if direction == "BUY" else upper_wick
        ai_context.update(setup_type="m15_quant_trend",
                          m15_candle={
                              "body_atr": round(abs(close - open_px) / atr, 4),
                              "directional_body_atr": round(sign * (close - open_px) / atr, 4),
                              "adverse_wick_atr": round(adverse_wick / atr, 4),
                              "support_wick_atr": round(support_wick / atr, 4),
                              "extension_from_ema_fast_atr": round(abs(close - ema_fast) / atr, 4),
                              "ema_separation_atr": round(abs(ema_fast - ema_slow) / atr, 4),
                          },
                          spread_to_atr=round(spread_to_atr, 4),
                          spread_to_base_sl=round(spread_to_atr / default_sl_atr, 4),
                          base_sl_atr_mult=default_sl_atr, base_tp_rr=default_tp_rr,
                          maximum_risk_pct=default_risk_pct)
    if not run_ai_filter:
        ai_res = {
            "enabled": False,
            "provider": "none",
            "mode": "preview",
            "status": "preview",
            "approved": True,
            "confidence": None,
            "confidence_raw": None,
            "quality": "A",
            "risk_pct": default_risk_pct,
            "sl_atr_mult": default_sl_atr,
            "tp_rr": default_tp_rr,
            "reason": "AI filter skipped (offline preview)",
            "adaptive_applied": False,
        }
    elif ai_evaluator is not None:
        ai_res = _invoke_ai_evaluator(ai_evaluator, ai_context, config)
    else:
        ai_res = evaluate_ai_filter(ai_context, config)

    ai_approved = bool(ai_res.get("approved", False))
    raw_conf = ai_res.get("confidence_raw")
    if raw_conf is None:
        raw_conf = ai_res.get("confidence")
    ai_score = _fval(raw_conf, None)
    ai_reason = str(ai_res.get("reason") or "")
    if use_retest and run_ai_filter and ai_approved and not retest.confirmed(ai_res, config):
        return reject("ai", "AI_CONFIRMATION_REQUIRED", "Retest M5 memerlukan konfirmasi AI yang valid",
                      direction_candidate=direction, ai_filter=dict(ai_res, approved=False))
    if not ai_approved:
        score_label = f"{ai_score:.12g}%" if ai_score is not None else "unavailable"
        return reject("ai", ai_res.get("reason_code") or "AI_REJECTED",
                      f"AI Filter rejected ({score_label}): {ai_reason}",
                      direction_candidate=direction, ai_filter=ai_res, actual=ai_score)

    used_risk_pct = _fpos(ai_res.get("risk_pct"), default_risk_pct)
    used_sl_atr = _fpos(ai_res.get("sl_atr_mult"), default_sl_atr)
    used_tp_rr = _fpos(ai_res.get("tp_rr"), default_tp_rr)
    quality = str(ai_res.get("quality") or "A")

    stops_cushion = 0.0
    try:
        if query_broker:
            import MetaTrader5 as mt5
            s_info = mt5.symbol_info(symbol)
            if s_info:
                s_point = float(getattr(s_info, "point", 0) or 10 ** -s_info.digits)
                s_stops = float(getattr(s_info, "trade_stops_level", 0) or 0) * s_point
                if s_stops > 0:
                    stops_cushion = s_stops * 1.5 + spread_price
    except Exception:
        pass

    sl_distance = max(used_sl_atr * atr, spread_price * 3.0, stops_cushion)
    tp_distance = sl_distance * used_tp_rr

    confirmed, confirm_reason = strat.confirm_trade_entry(
        symbol, direction, spread_price, sl_distance, df_sig, metadata
    )
    if not confirmed:
        return reject("broker_preflight", "SPREAD_TOO_WIDE", confirm_reason or "Rejected by confirm_trade_entry",
                      direction_candidate=direction, ai_filter=ai_res,
                      actual=spread_price / sl_distance, limit=float(qt_cfg.get("max_spread_to_sl", 0.25)))

    spread_adj = max(0.0, float(spread_price or 0.0))
    exec_entry = round((close + spread_adj) if direction == "BUY" else close, digits)
    if direction == "BUY":
        stop_price = round(exec_entry - sl_distance, digits)
        target_price = round(exec_entry + tp_distance, digits)
    else:
        stop_price = round(exec_entry + sl_distance, digits)
        target_price = round(exec_entry - tp_distance, digits)

    tf_breakdown = {
        tf: {
            "valid": True,
            "bias": info["bias"],
            "regime": info.get("regime"),
            "trend_strength": info.get("trend_strength"),
            "aligned": (
                (direction == "BUY" and info["bias"] == "BULLISH")
                or (direction == "SELL" and info["bias"] == "BEARISH")
            ),
        }
        for tf, info in htf_regimes.items()
    }
    aligned_tfs = [tf for tf, info in tf_breakdown.items() if info["aligned"]]
    opposing_tfs = [
        tf for tf, info in tf_breakdown.items()
        if (direction == "BUY" and info["bias"] == "BEARISH")
        or (direction == "SELL" and info["bias"] == "BULLISH")
    ]
    aligned_pct = 100.0 * len(aligned_tfs) / len(tf_breakdown) if tf_breakdown else None
    multi_tf_matrix = {
        "confluence_score_pct": aligned_pct,
        "passes_threshold": None,
        "data_complete": not base_info["htf_missing"],
        "tf_breakdown": tf_breakdown,
        "aligned_tfs": aligned_tfs,
        "opposing_tfs": opposing_tfs,
    }

    return {
        **base_info,
        "has_setup": True,
        "direction": direction,
        "stage": "candidate",
        "reason_code": "SETUP_READY",
        "setup_name": "Quant Trend H4/M30 + M15 + Retest M5" if use_retest else
                      f"Quant Trend 15m (EMA{periods['ema_fast']}/{periods['ema_slow']})",
        "quality": quality,
        "risk_pct": round(used_risk_pct, 4),
        "ai_risk_pct": round(used_risk_pct, 4),
        "sl_atr_mult": round(used_sl_atr, 4),
        "tp_rr": round(used_tp_rr, 4),
        "ai_filter": ai_res,
        "risk_reward_ratio": round(used_tp_rr, 2),
        "entry_price": exec_entry,
        "stop_price": stop_price,
        "target_price": target_price,
        "sl_distance": round(sl_distance, digits),
        "tp_distance": round(tp_distance, digits),
        "macd_hist": round(float(last.get("macd_hist", 0.0) or 0.0), 4),
        "bb_width_pct": round(float(last.get("bb_width_pct", 0.0) or 0.0), 4),
        "confluence_score_pct": aligned_pct,
        "multi_tf_matrix": multi_tf_matrix,
        "monte_carlo": {"available": False, "method": "not_used_in_quant_trend"},
        "adversarial_debate": {"status": "disabled_in_quant_trend"},
        "volume_confirmation": {"volume_confirmed": True, "rvol": rvol},
    }


def evaluate_market_setup(
    symbol: str,
    df: pd.DataFrame,
    spread_price: float = 0.0,
    digits: int = 2,
    df_htf: Optional[pd.DataFrame] = None,
    multi_tf_dfs: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
    confluence_threshold_pct: Optional[float] = None,
    config: Optional[dict] = None,
    query_broker: bool = True,
    monte_carlo: bool = True,
    run_ai_filter: bool = True,
    ai_evaluator: Optional[Any] = None,
    as_of: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """
    Evaluates current candle pattern for entry setup.
    Routes to v5.0.0 `quant_trend` when config['strategy_mode'] == 'quant_trend',
    v4.0.0 `swing_donchian` when config['strategy_mode'] == 'swing_donchian',
    otherwise runs legacy 1m/5m multi-TF setup for backward compatibility.
    """
    if (config or {}).get("strategy_mode") == "quant_trend":
        return evaluate_quant_trend_setup(
            symbol, df, spread_price=spread_price, digits=digits,
            multi_tf_dfs=multi_tf_dfs, config=config, query_broker=query_broker,
            run_ai_filter=run_ai_filter, ai_evaluator=ai_evaluator, as_of=as_of,
        )
    if (config or {}).get("strategy_mode") == "swing_donchian":
        return evaluate_swing_donchian_setup(
            symbol, df, spread_price=spread_price, digits=digits,
            multi_tf_dfs=multi_tf_dfs, config=config, query_broker=query_broker,
        )
    if not isinstance(df, pd.DataFrame) or len(df) < 55:
        return {"has_setup": False, "reason": "Insufficient candle history"}
    if not {"open", "high", "low", "close"}.issubset(df.columns):
        return {"has_setup": False, "reason": "Missing OHLC columns"}
    try:
        ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return {"has_setup": False, "reason": "Invalid OHLC data"}
    if (not np.isfinite(ohlc).all() or (ohlc <= 0).any()
            or (ohlc[:, 1] < np.maximum(ohlc[:, 0], ohlc[:, 3])).any()
            or (ohlc[:, 2] > np.minimum(ohlc[:, 0], ohlc[:, 3])).any()):
        return {"has_setup": False, "reason": "Invalid OHLC data"}
    if not np.isfinite(spread_price) or spread_price < 0:
        return {"has_setup": False, "reason": "Invalid spread"}

    df_ind = populate_indicators(df)
    last = df_ind.iloc[-1]
    prev = df_ind.iloc[-2]
    
    close = float(last["close"])
    atr = float(last["atr"])
    rsi = float(last["rsi"])
    ema21 = float(last["ema_21"])
    ema50 = float(last["ema_50"])
    
    if not np.isfinite(atr) or atr <= 0:
        return {"has_setup": False, "reason": "ATR is zero or negative"}

    htf_bias = get_htf_trend_bias(df_htf)

    # Spread Surge / Flash Spread Expansion Guard (e.g. rollover or news blowout)
    # If spread alone exceeds 2.0x ATR, execution friction makes statistical edge negative
    if spread_price > 0 and atr > 0:
        spread_to_atr = spread_price / atr
        if spread_to_atr > 2.0:
            return {
                "has_setup": False,
                "symbol": symbol,
                "close": close,
                "rsi": round(rsi, 2),
                "trend": "BULLISH" if close > ema50 else "BEARISH",
                "htf_bias": htf_bias,
                "reason": f"Spread surge / rollover friction (Spread/ATR = {spread_to_atr:.2f} > 2.0)"
            }

    direction, setup_name = detect_entry_trigger(last, prev, config=config)

    if not direction:
        return {
            "has_setup": False,
            "symbol": symbol,
            "close": close,
            "rsi": round(rsi, 2),
            "trend": "BULLISH" if close > ema50 else "BEARISH",
            "htf_bias": htf_bias,
            "adx": round(float(last.get("adx", 20.0) or 20.0), 1),
            "rvol": round(float(last.get("rvol", 1.0) or 1.0), 2),
            "macd_hist": round(float(last.get("macd_hist", 0.0) or 0.0), 4),
            "bb_width_pct": round(float(last.get("bb_width_pct", 0.0) or 0.0), 4),
            "market_session": get_market_session(),
            "reason": "No entry trigger fired"
        }

    # 0. Optional entry-quality filters (config.entry_filters; all off by default).
    filter_reason = check_entry_filters(direction, last, atr, ema21, multi_tf_dfs, config)
    if filter_reason:
        return {
            "has_setup": False, "symbol": symbol, "direction_candidate": direction,
            "setup_name": setup_name, "close": close, "rsi": round(rsi, 2),
            "trend": "BULLISH" if direction == "BUY" else "BEARISH", "htf_bias": htf_bias,
            "reason": filter_reason,
        }

    # 1. Multi-Timeframe Matrix Confluence Evaluation (5m, 15m, 30m, 1h, 4h)
    multi_tf_result = None
    confluence_score_pct = None
    if multi_tf_dfs is not None:
        thresh = float(confluence_threshold_pct) if confluence_threshold_pct is not None else CONFLUENCE_THRESHOLD_PCT
        multi_tf_result = calculate_multi_tf_matrix(multi_tf_dfs, direction, threshold_pct=thresh)
        confluence_score_pct = multi_tf_result["confluence_score_pct"]
        if not multi_tf_result["data_complete"]:
            return {
                "has_setup": False, "symbol": symbol,
                "confluence_score_pct": confluence_score_pct,
                "multi_tf_matrix": multi_tf_result,
                "reason": "Missing or invalid timeframe data: " + ", ".join(multi_tf_result["invalid_tfs"]),
            }

        # Crypto Higher-Timeframe (H1/H4) Trend Invalidation Veto Guard
        # Empirically prevents counter-trend flash losses (e.g. shorting crypto during parabolic H1/H4 bull runs)
        crypto_veto_cfg = (config or {}).get("crypto_macro_veto", {})
        crypto_veto_enabled = crypto_veto_cfg.get("enabled", True) if isinstance(crypto_veto_cfg, dict) else bool(crypto_veto_cfg)

        if is_crypto_symbol(symbol) and crypto_veto_enabled:
            htf_dfs = extract_htf_dfs(multi_tf_dfs)
            if htf_dfs:
                htf_evals = {tf: evaluate_single_tf_bias(df_tf) for tf, df_tf in htf_dfs.items()}
                # Allow high-confluence reversal / value bounce if lower TFs are strongly aligned
                min_reversal_confluence = float(crypto_veto_cfg.get("min_reversal_confluence", 75.0)) if isinstance(crypto_veto_cfg, dict) else 75.0
                has_high_alpha_reversal = confluence_score_pct >= min_reversal_confluence

                if direction == "SELL" and any(is_htf_bullish(ev) for ev in htf_evals.values()) and not has_high_alpha_reversal:
                    return {
                        "has_setup": False,
                        "symbol": symbol,
                        "close": close,
                        "rsi": round(rsi, 2),
                        "trend": "BEARISH",
                        "htf_bias": htf_bias,
                        "confluence_score_pct": confluence_score_pct,
                        "multi_tf_matrix": multi_tf_result,
                        "reason": "Crypto SELL vetoed: H1/H4 Macro Trend is Bullish (counter-trend crypto short prohibited)"
                    }
                elif direction == "BUY" and any(is_htf_bearish(ev) for ev in htf_evals.values()) and not has_high_alpha_reversal:
                    return {
                        "has_setup": False,
                        "symbol": symbol,
                        "close": close,
                        "rsi": round(rsi, 2),
                        "trend": "BULLISH",
                        "htf_bias": htf_bias,
                        "confluence_score_pct": confluence_score_pct,
                        "multi_tf_matrix": multi_tf_result,
                        "reason": "Crypto BUY vetoed: H1/H4 Macro Trend is Bearish (counter-trend crypto long prohibited)"
                    }

        if not multi_tf_result["passes_threshold"]:
            opposing_str = f" (Opposing: {', '.join(multi_tf_result['opposing_tfs'])})" if multi_tf_result["opposing_tfs"] else ""
            return {
                "has_setup": False,
                "symbol": symbol,
                "close": close,
                "rsi": round(rsi, 2),
                "trend": "BULLISH" if direction == "BUY" else "BEARISH",
                "htf_bias": htf_bias,
                "confluence_score_pct": confluence_score_pct,
                "multi_tf_matrix": multi_tf_result,
                "reason": f"Multi-TF Matrix confluence insufficient ({confluence_score_pct:.1f}% < {thresh:.0f}%){opposing_str}"
            }

        # Adversarial Bull vs Bear Debate (TauricResearch/TradingAgents framework)
        is_vetoed, veto_reason, debate_details = evaluate_adversarial_debate(
            symbol, direction, df_ind, multi_tf_dfs, config=config
        )
        if is_vetoed:
            return {
                "has_setup": False,
                "symbol": symbol,
                "close": close,
                "rsi": round(rsi, 2),
                "trend": "BULLISH" if direction == "BUY" else "BEARISH",
                "htf_bias": htf_bias,
                "confluence_score_pct": confluence_score_pct,
                "multi_tf_matrix": multi_tf_result,
                "reason": veto_reason,
                "adversarial_debate": debate_details
            }
    elif df_htf is not None:
        # Fallback to single HTF (M15) filter for backward compatibility
        if direction == "BUY" and htf_bias == "BEARISH":
            return {
                "has_setup": False,
                "symbol": symbol,
                "close": close,
                "rsi": round(rsi, 2),
                "trend": "BULLISH",
                "htf_bias": htf_bias,
                "reason": "Blocked by HTF Bearish Trend (counter-trend against M15)"
            }
        elif direction == "SELL" and htf_bias == "BULLISH":
            return {
                "has_setup": False,
                "symbol": symbol,
                "close": close,
                "rsi": round(rsi, 2),
                "trend": "BEARISH",
                "htf_bias": htf_bias,
                "reason": "Blocked by HTF Bullish Trend (counter-trend against M15)"
            }

    # Volume Expansion & Institutional Confirmation (TauricResearch/TradingAgents framework)
    vol_passed, vol_reason, vol_details = validate_volume_confirmation(
        df_ind, direction, setup_name, config=config
    )
    if not vol_passed:
        return {
            "has_setup": False,
            "symbol": symbol,
            "close": close,
            "rsi": round(rsi, 2),
            "trend": "BULLISH" if direction == "BUY" else "BEARISH",
            "htf_bias": htf_bias,
            "confluence_score_pct": confluence_score_pct,
            "multi_tf_matrix": multi_tf_result,
            "reason": vol_reason,
            "volume_confirmation": vol_details
        }

    plan = plan_stop_target(symbol, direction, setup_name, close, atr, spread_price, digits,
                            df_htf=df_htf, config=config, query_broker=query_broker)
    sl_distance, tp_distance = plan["sl_distance"], plan["tp_distance"]
    target_rr, stop_price, target_price = plan["target_rr"], plan["stop_price"], plan["target_price"]
    exec_entry = float(plan.get("entry_price", close))

    # Spread-to-SL ratio guard: ensure spread friction never consumes excessive share of SL
    max_spread_sl = float((config or {}).get("max_spread_to_sl", 0.35))
    if spread_price > 0 and sl_distance > 0 and max_spread_sl > 0:
        spread_to_sl = spread_price / sl_distance
        if spread_to_sl > max_spread_sl:
            return {
                "has_setup": False,
                "symbol": symbol,
                "close": close,
                "rsi": round(rsi, 2),
                "trend": "BULLISH" if close > ema50 else "BEARISH",
                "htf_bias": htf_bias,
                "confluence_score_pct": confluence_score_pct,
                "multi_tf_matrix": multi_tf_result,
                "reason": f"Spread too wide vs SL (Spread/SL = {spread_to_sl:.2f} > {max_spread_sl:.2f})"
            }

    # Descriptive diagnostics; this result does not approve an entry.
    mc = (simulate_monte_carlo(df, direction, exec_entry, stop_price, target_price, replays=1000)
          if monte_carlo else {"available": False, "method": "skipped_offline"})

    candle_stamp = None
    if "date" in df.columns:
        try:
            ts = pd.Timestamp(last["date"])
            if pd.notna(ts):
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                candle_stamp = ts.timestamp()
        except Exception:
            candle_stamp = None

    return {
        "has_setup": True,
        "symbol": symbol,
        "direction": direction,
        "setup_name": setup_name,
        "htf_bias": htf_bias,
        "confluence_score_pct": confluence_score_pct,
        "multi_tf_matrix": multi_tf_result,
        "entry_price": exec_entry,
        "stop_price": stop_price,
        "target_price": target_price,
        "sl_distance": round(sl_distance, digits),
        "tp_distance": round(tp_distance, digits),
        "risk_reward_ratio": target_rr,
        "rsi": round(rsi, 2),
        "atr": round(atr, digits),
        "adx": round(float(last.get("adx", 20.0) or 20.0), 1),
        "rvol": round(float(last.get("rvol", 1.0) or 1.0), 2),
        "macd_hist": round(float(last.get("macd_hist", 0.0) or 0.0), 4),
        "bb_width_pct": round(float(last.get("bb_width_pct", 0.0) or 0.0), 4),
        "market_session": get_market_session(candle_stamp),
        "monte_carlo": mc,
        "time": str(last["date"]),
        "adversarial_debate": debate_details if multi_tf_dfs is not None else {"status": "skipped_no_mtf"},
        "volume_confirmation": vol_details if "volume" in df.columns else {"status": "no_volume_column"}
    }


def check_custom_exit(
    symbol: str,
    direction: str,
    open_price: float,
    current_price: float,
    current_sl: float,
    open_time_ts: float,
    df: pd.DataFrame,
    initial_risk: Optional[float] = None
) -> Tuple[bool, Optional[str], float]:
    """
    Freqtrade custom_exit() equivalent:
    Monitors running trade bar-by-bar.
    If trend invalidates while trade is in positive floating profit,
    triggers instant market exit to prevent a winning trade from reversing into a loss.
    Also handles time-based exit for stagnant positions.
    Returns: (should_exit: bool, exit_reason: str, r_multiple: float)
    """
    if df is None or len(df) < 30:
        return False, None, 0.0

    if initial_risk is None or initial_risk <= 0:
        initial_risk = abs(open_price - current_sl) if current_sl > 0 else 0.0
    if initial_risk <= 0:
        return False, None, 0.0

    profit_dist = (current_price - open_price) if direction == "BUY" else (open_price - current_price)
    r_multiple = profit_dist / initial_risk

    # 1. Strict 45-Minute Stagnant Decay Cut-Loss (elapsed >= 45 mins and R <= -0.25R)
    # Empirical evidence across 1,030 snapshots: 0% recovery for trades <= -0.25R at >= 45m.
    # Cuts stagnant bleeding positions before suffering full -1.0R stop loss.
    trade_age_minutes = (time.time() - open_time_ts) / 60.0
    if trade_age_minutes >= 45.0 and r_multiple <= -0.25:
        return True, "stagnant_decay_45m", r_multiple

    # 2. Dynamic Early Cut-Loss for Stagnant Loss Trades (> 35 mins, drawdown <= -0.40R, and M1 technical failure)
    # Cuts stagnant bleeding trades before suffering a full -1.0R stop loss.
    if trade_age_minutes >= 35.0 and r_multiple <= -0.40:
        df_ind = populate_indicators(df)
        last = df_ind.iloc[-1]
        close = float(last["close"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        ema50 = float(last["ema_50"])

        if direction == "BUY":
            if close < ema50 and ema9 < ema21:
                return True, "custom_exit_stagnant_decay", r_multiple
        else:  # SELL
            if close > ema50 and ema9 > ema21:
                return True, "custom_exit_stagnant_decay", r_multiple

    # 3. Time-based stale trade exit (stagnant for > 60 mins with < 0.20R profit)
    if trade_age_minutes >= 60.0 and r_multiple < 0.20:
        return True, "time_based_stale_exit", r_multiple

    # 4. Dynamic Trend Reversal Exit (only if position is in floating profit >= +0.50R)
    if r_multiple >= 0.50:
        df_ind = populate_indicators(df)
        last = df_ind.iloc[-1]
        prev = df_ind.iloc[-2]
        
        close = float(last["close"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        ema50 = float(last["ema_50"])
        rsi = float(last["rsi"])
        prev_rsi = float(prev["rsi"])

        if direction == "BUY":
            # Major Invalidation: Price broken below baseline EMA 50 with EMA 9/21 cross
            recent_rsi = df_ind["rsi"].iloc[-4:]
            trend_broken = (close < ema50) and (ema9 < ema21)
            momentum_exhausted = (rsi < 40.0 and (prev_rsi > 60.0 or float(recent_rsi.max()) > 60.0))
            if trend_broken:
                return True, "custom_exit_ema_reversal", r_multiple
            if momentum_exhausted:
                return True, "custom_exit_rsi_exhaustion", r_multiple
        else:  # SELL
            recent_rsi = df_ind["rsi"].iloc[-4:]
            trend_broken = (close > ema50) and (ema9 > ema21)
            momentum_exhausted = (rsi > 60.0 and (prev_rsi < 40.0 or float(recent_rsi.min()) < 40.0))
            if trend_broken:
                return True, "custom_exit_ema_reversal", r_multiple
            if momentum_exhausted:
                return True, "custom_exit_rsi_exhaustion", r_multiple
    return False, None, r_multiple


def calculate_trailing_stop_level(
    direction: str,
    open_price: float,
    best_price: float,
    current_sl: float,
    initial_risk: float,
    activation_r: float = 0.70,
    trail_dist_r: float = 0.40,
    digits: int = 2,
    current_price: Optional[float] = None
) -> Optional[float]:
    """
    Freqtrade Continuous Dynamic Trailing Stop:
    - Triggers once best_r >= activation_r (default: 0.70R).
    - Base protection: guarantees locking at least BEP buffer (+0.05R):
        BUY:  target_bep = open_price + (0.05 * initial_risk)
        SELL: target_bep = open_price - (0.05 * initial_risk)
    - Continuous dynamic trailing at trail_dist_r (default: 0.40R) behind best peak price:
        BUY:  dynamic_sl = best_price - (trail_dist_r * initial_risk)
              target_sl = max(target_bep, dynamic_sl)
        SELL: dynamic_sl = best_price + (trail_dist_r * initial_risk)
              target_sl = min(target_bep, dynamic_sl)
    - Monotonic guard:
        BUY:  proposed_sl > current_sl (or current_sl == 0) and proposed_sl < best_price.
              If current_price is provided, proposed_sl < current_price.
        SELL: proposed_sl < current_sl (or current_sl == 0) and proposed_sl > best_price.
              If current_price is provided, proposed_sl > current_price.
    Returns: new_sl (float) if valid tighter step, else None
    """
    if initial_risk <= 0:
        return None

    best_profit_dist = (best_price - open_price) if direction == "BUY" else (open_price - best_price)
    best_r = best_profit_dist / initial_risk

    if best_r < activation_r:
        return None

    if direction == "BUY":
        target_bep = open_price + (0.05 * initial_risk)
        dynamic_sl = best_price - (trail_dist_r * initial_risk)
        target_sl = max(target_bep, dynamic_sl)

        proposed_sl = round(target_sl, digits)
        if (current_sl == 0 or proposed_sl > current_sl) and proposed_sl < best_price:
            if current_price is not None and proposed_sl >= current_price:
                return None
            return proposed_sl
    else:  # SELL
        target_bep = open_price - (0.05 * initial_risk)
        dynamic_sl = best_price + (trail_dist_r * initial_risk)
        target_sl = min(target_bep, dynamic_sl)

        proposed_sl = round(target_sl, digits)
        if (current_sl == 0 or proposed_sl < current_sl) and proposed_sl > best_price:
            if current_price is not None and proposed_sl <= current_price:
                return None
            return proposed_sl

    return None


def calculate_chandelier_trailing_stop(
    direction: str,
    best_price: float,
    current_sl: float,
    current_atr: float,
    atr_mult: float = 3.5,
    digits: int = 2,
    current_price: Optional[float] = None,
) -> Optional[float]:
    """v4.0.0 Chandelier ATR Trailing Stop (strictly monotonic, no premature BEP choke).

    Trails `atr_mult * current_atr` behind the best favorable price seen since entry.
    With initial stop at 2.0x ATR and trail at 3.5x ATR, stop only starts ratcheting once
    price advances > +1.5x ATR (+0.75R) and reaches BEP only at +3.5x ATR (+1.75R).
    """
    if not np.isfinite(current_atr) or current_atr <= 0 or not np.isfinite(atr_mult) or atr_mult <= 0:
        return None
    if direction == "BUY":
        proposed = round(best_price - atr_mult * current_atr, digits)
        if (current_sl == 0 or proposed > current_sl) and proposed < best_price:
            if current_price is not None and proposed >= current_price:
                return None
            return proposed
    else:
        proposed = round(best_price + atr_mult * current_atr, digits)
        if (current_sl == 0 or proposed < current_sl) and proposed > best_price:
            if current_price is not None and proposed <= current_price:
                return None
            return proposed
    return None
