"""Closed-bar H4/M30 trend filter and first M5 reaction for Quant Trend."""

import numpy as np
import pandas as pd

# Use the same EMA warm-up in the MT5 scanner, replay and shadow comparisons.
HISTORY = 250


def enabled(config):
    return bool(((config or {}).get("quant_trend") or {}).get("retest_enabled", False))


def timeframes(config):
    return ["5m", "30m", "4h"] if enabled(config) else ["5m", "1h"]


def confirmed(ai, config):
    """Used at the strategy gate and again before dispatch to the broker."""
    settings = ((config or {}).get("ai_filter") or {}).get("openai") or {}
    score = ai.get("confidence_raw", ai.get("confidence"))
    try:
        return (
            settings.get("enabled") is True
            and ai.get("enabled") is True
            and ai.get("approved") is True
            and ai.get("quality") in ("A", "B")
            and not isinstance(score, bool)
            and float(settings.get("min_confidence", 72)) <= float(score) <= 100
        )
    except (TypeError, ValueError, OverflowError):
        return False


class RetestBlocked(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _bars(frames, name, minutes, cutoff, minimum):
    from sal_trade.strategy import get_tf_from_dict

    frame = get_tf_from_dict(frames, name)
    cols = ["open", "high", "low", "close"]
    error = RetestBlocked("RETEST_DATA", f"Data {name} belum lengkap, tidak valid atau kedaluwarsa")
    if not isinstance(frame, pd.DataFrame) or not {"date", *cols}.issubset(frame):
        raise error
    dates = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    freq = f"{minutes}min"
    if (
        dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
        or not dates.eq(dates.dt.floor(freq)).all()
    ):
        raise error
    # Index by close. Only closed candles known at the decision time can contribute.
    closes = dates + pd.Timedelta(minutes=minutes)
    valid = closes <= cutoff
    data = frame.loc[valid, cols].apply(pd.to_numeric, errors="coerce")
    data.index = pd.DatetimeIndex(closes[valid])
    if len(data) < minimum or data.index[-1] != cutoff.floor(freq):
        raise error
    prices = data.to_numpy(dtype=float)
    if (
        not np.isfinite(prices).all()
        or (prices <= 0).any()
        or (prices[:, 1] < np.maximum(prices[:, 0], prices[:, 3])).any()
        or (prices[:, 2] > np.minimum(prices[:, 0], prices[:, 3])).any()
    ):
        raise error
    return data


def _trend(frame, cutoff, minutes, fast, slow):
    history = frame.loc[:cutoff, "close"]
    if len(history) < slow or history.index[-1] != cutoff.floor(f"{minutes}min"):
        raise RetestBlocked("RETEST_DATA", f"Tren {minutes}m belum tersedia")
    a, b = (float(history.ewm(span=n, adjust=False).mean().iloc[-1]) for n in (fast, slow))
    return {"bias": "BULLISH" if a > b else "BEARISH" if a < b else "NEUTRAL", "ema_fast": a, "ema_slow": b}


def check(signals, frames, direction, fast, slow, as_of=None):
    """Recover the waiting window from history, including after a restart.

    At minute 15 the final M5 belongs to the preceding setup. Both M15
    setups must pass and both trend snapshots must agree. The caller has
    already validated the current M15 signal, including the RSI/RVOL gates.
    """
    if "date" not in signals or not isinstance(frames, dict):
        raise RetestBlocked("RETEST_DATA", "Data waktu M15 atau multi-TF tidak tersedia")
    m15 = pd.Timestamp(pd.to_datetime(signals["date"].iloc[-1], utc=True)) + pd.Timedelta(minutes=15)
    if as_of is None:
        from sal_trade.strategy import get_tf_from_dict

        m5 = get_tf_from_dict(frames, "5m")
        if not isinstance(m5, pd.DataFrame) or m5.empty or "date" not in m5:
            raise RetestBlocked("RETEST_DATA", "Candle M5 belum tersedia")
        as_of = pd.to_datetime(m5["date"].iloc[-1], utc=True, errors="coerce") + pd.Timedelta(minutes=5)
    now = pd.to_datetime(as_of, utc=True, errors="coerce")
    if pd.isna(now) or now.floor("15min") != m15:
        raise RetestBlocked("CANDLE_EXPIRED", "Candle M15 belum sesuai waktu keputusan")
    cutoff = now.floor("5min")
    roll = cutoff == m15
    start = m15 - pd.Timedelta(minutes=15) if roll else m15
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    trends = {}
    for name, minutes in (("4h", 240), ("30m", 30)):
        data = _bars(frames, name, minutes, cutoff, slow)
        trends[name] = _trend(data, cutoff, minutes, fast, slow)
        if trends[name]["bias"] != expected:
            raise RetestBlocked("HTF_MISMATCH", f"Tren {name} belum searah {direction}")
        if roll and _trend(data, start, minutes, fast, slow)["bias"] != expected:
            raise RetestBlocked("WAIT_RETEST", "Tren berubah. Tunggu retest M5 baru")
    if roll:
        key = "enter_long" if direction == "BUY" else "enter_short"
        previous = signals.iloc[-2]
        if (
            not bool(previous[key])
            or pd.to_datetime(previous["date"], utc=True) + pd.Timedelta(minutes=15) != start
        ):
            raise RetestBlocked("WAIT_RETEST", "Setup M15 baru. Tunggu retest M5")

    bars = _bars(frames, "5m", 5, cutoff, 55)
    window = pd.date_range(start, cutoff, freq="5min")
    if not bars.index[-len(window) :].equals(window):
        raise RetestBlocked("RETEST_DATA", "Urutan candle M5 terputus")
    side = 1 if direction == "BUY" else -1
    close = side * bars["close"]
    e8, e21, e55 = (close.ewm(span=n, adjust=False).mean() for n in (8, 21, 55))
    wick = bars["low"] if side == 1 else -bars["high"]
    bounced = (
        (e8 > e21)
        & (e21 > e55)
        & (close.shift() > e8.shift())
        & (wick <= e8)
        & (wick >= e55)
        & (close > e8)
        & (close > side * bars["open"])
    )
    # Never act on a previous reaction that was missed, rejected or expired.
    if not bounced.iloc[-1] or bounced.loc[window[1:-1]].any():
        raise RetestBlocked("WAIT_RETEST", "Tunggu retest pertama EMA 8/21/55 M5")
    return {
        "trends": trends,
        "trigger_time": str(cutoff - pd.Timedelta(minutes=5)),
        "trigger_close": float(bars["close"].iloc[-1]),
        "ema_8": float(side * e8.iloc[-1]),
        "ema_21": float(side * e21.iloc[-1]),
        "ema_55": float(side * e55.iloc[-1]),
        "wick_depth_from_ema8": float(e8.iloc[-1] - wick.iloc[-1]),
        "body_size": float(close.iloc[-1] - side * bars["open"].iloc[-1]),
        "rechecked_m15": roll,
    }
