"""signal_features.py - Feature logging for every triggered signal + shadow outcomes.

Two files (both git-ignored, both rotated):

- signal_features.csv : one row per triggered signal (taken OR rejected) with ~70
  normalized features (ATR units / percentages, comparable across symbols), the
  engine decision and the planned stop/target.
- signal_outcomes.csv : one row per logged signal once its shadow horizon has
  elapsed: which of target/stop was touched first, MFE/MAE and R at horizon end,
  measured on closed 1m bid candles as if the signal had been taken.

Everything here is best-effort: failures are logged as warnings and never stop
trading. Price-direction conventions match replay.py (BUY exits on bid, SELL
exits on bid + spread at signal time).
"""

import csv
import json
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from sal_trade.error_logger import log_warning
from sal_trade.runtime import atomic_json

BASE_DIR = os.path.dirname(__file__)
FEATURES_PATH = os.path.join(BASE_DIR, "signal_features.csv")
OUTCOMES_PATH = os.path.join(BASE_DIR, "signal_outcomes.csv")
PENDING_PATH = os.path.join(BASE_DIR, "shadow_pending.json")
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PENDING = 4000          # ~175 signals/h x 4h horizon, with headroom
DEFAULT_HORIZON_MIN = 60
DEFAULT_CHECKPOINT_MIN = 60
TIMEFRAMES = ("5m", "15m", "30m", "1h", "4h")
_LOCK = threading.RLock()

META_COLUMNS = [
    "signal_id", "timestamp", "candle_time", "symbol", "direction", "setup_name", "decision", "reason",
    "ticket", "lot", "version",
]
PLAN_COLUMNS = ["entry_price", "stop_price", "target_price", "risk_price", "target_rr", "sl_atr_mult_plan",
                "spread_price"]
TRIGGER_COLUMNS = [
    "atr", "atr_pct", "spread_atr", "rsi", "rsi_prev", "rsi_slope3", "adx", "macd_hist_atr", "bb_width_pct",
    "rvol", "obv_slope_norm", "dist_ema9_atr", "dist_ema21_atr", "dist_ema50_atr", "dist_ema200_atr",
    "ema9_21_atr", "ema21_50_atr", "ema50_200_atr", "candle_range_atr", "candle_body_ratio",
    "upper_wick_ratio", "lower_wick_ratio", "candle_dir", "dist_high20_atr", "dist_low20_atr",
    "ret5_atr", "ret15_atr", "ret60_atr", "range60_atr",
]
TF_COLUMNS = [f"{tf}_{name}" for tf in TIMEFRAMES for name in ("bias", "score", "rsi", "adx", "dist_ema50_atr")]
CONTEXT_COLUMNS = [
    "confluence_score_pct", "aligned_count", "opposing_count", "htf_bias", "market_session", "hour_utc",
    "weekday", "open_positions", "available_budget_usc", "minutes_since_symbol_loss",
]
RESEARCH_META_COLUMNS = [
    "decision_id", "ai_status", "ai_model", "ai_prompt_version", "ai_confidence", "ai_quality",
    "ai_reason", "ai_total_tokens", "ai_cost_idr", "ai_risk_pct",
    "pre_ai_sl_atr", "pre_ai_tp_rr", "post_ai_sl_atr", "post_ai_tp_rr",
    "risk_cap_usc", "projected_risk_usc", "actual_risk_usc",
    "cluster_snapshot", "fill_time_utc", "signal_age_sec",
]
FEATURE_COLUMNS = META_COLUMNS + PLAN_COLUMNS + TRIGGER_COLUMNS + TF_COLUMNS + CONTEXT_COLUMNS + RESEARCH_META_COLUMNS
OUTCOME_COLUMNS = [
    "signal_id", "symbol", "direction", "setup_name", "decision", "reason", "candle_time",
    "horizon_min", "bars", "first_hit", "minutes_to_hit", "mfe_r", "mae_r", "close_r", "outcome_r",
    # v3.2.4: outcome at a fixed checkpoint (default 60 min) so results stay comparable
    # when horizon_minutes is longer; entry_quote = executable entry (ask for BUY).
    "checkpoint_min", "first_hit_cp", "outcome_r_cp", "entry_quote",
    # P1.2: explicit completeness, tie ordering and gap-adjusted barrier tracking.
    "expected_bars", "coverage_pct", "outcome_status", "complete", "tie_rule", "gap_hit",
]


def _f(value, digits=4):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return round(value, digits) if math.isfinite(value) else ""


def _safe_div(a, b):
    try:
        return a / b if b else float("nan")
    except (TypeError, ZeroDivisionError):
        return float("nan")


# --------------------------------------------------------------------------- features
def extract_signal_features(symbol: str, direction: str, df_ind: pd.DataFrame,
                            multi_tf_dfs: Optional[Dict[str, Optional[pd.DataFrame]]],
                            spread_price: float, plan: Dict[str, Any],
                            setup: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalized features of the last closed trigger candle and the 5 confirmation TFs.

    Distances are signed toward the trade direction: positive = price already moved
    in the trade's favour / is extended in that direction.
    """
    from sal_trade.strategy import calculate_adx, calculate_atr, evaluate_single_tf_bias, get_tf_from_dict

    sign = 1.0 if direction == "BUY" else -1.0
    last, prev = df_ind.iloc[-1], df_ind.iloc[-2]
    close = float(last["close"])
    atr = float(last["atr"])
    high, low, opened = float(last["high"]), float(last["low"]), float(last["open"])
    candle_range = high - low
    rsi_series = df_ind["rsi"].astype(float)
    closes = df_ind["close"].astype(float)

    def ret(bars):
        return _safe_div(sign * (close - float(closes.iloc[-1 - bars])), atr) if len(closes) > bars else float("nan")

    obv_slope = float("nan")
    if "obv" in df_ind and "vol_sma20" in df_ind and len(df_ind) > 6:
        obv_slope = sign * (float(df_ind["obv"].iloc[-1]) - float(df_ind["obv"].iloc[-6])) / (
            5 * max(float(df_ind["vol_sma20"].iloc[-1] or 0), 1e-9))

    row: Dict[str, Any] = {
        "atr": _f(atr, 6), "atr_pct": _f(_safe_div(100 * atr, close)), "spread_atr": _f(_safe_div(spread_price, atr)),
        "rsi": _f(last["rsi"], 2), "rsi_prev": _f(prev["rsi"], 2),
        "rsi_slope3": _f(sign * (float(rsi_series.iloc[-1]) - float(rsi_series.iloc[-4])) if len(rsi_series) > 4 else "", 2),
        "adx": _f(last.get("adx"), 2), "macd_hist_atr": _f(_safe_div(sign * float(last.get("macd_hist", 0) or 0), atr)),
        "bb_width_pct": _f(last.get("bb_width_pct")), "rvol": _f(last.get("rvol"), 3),
        "obv_slope_norm": _f(obv_slope, 3),
        "dist_ema9_atr": _f(_safe_div(sign * (close - float(last["ema_9"])), atr)),
        "dist_ema21_atr": _f(_safe_div(sign * (close - float(last["ema_21"])), atr)),
        "dist_ema50_atr": _f(_safe_div(sign * (close - float(last["ema_50"])), atr)),
        "dist_ema200_atr": _f(_safe_div(sign * (close - float(last["ema_200"])), atr)),
        "ema9_21_atr": _f(_safe_div(sign * (float(last["ema_9"]) - float(last["ema_21"])), atr)),
        "ema21_50_atr": _f(_safe_div(sign * (float(last["ema_21"]) - float(last["ema_50"])), atr)),
        "ema50_200_atr": _f(_safe_div(sign * (float(last["ema_50"]) - float(last["ema_200"])), atr)),
        "candle_range_atr": _f(_safe_div(candle_range, atr)),
        "candle_body_ratio": _f(_safe_div(abs(close - opened), candle_range)),
        "upper_wick_ratio": _f(_safe_div(high - max(close, opened), candle_range)),
        "lower_wick_ratio": _f(_safe_div(min(close, opened) - low, candle_range)),
        "candle_dir": int(sign * np.sign(close - opened)) if (math.isfinite(close) and math.isfinite(opened)) else "",
        "dist_high20_atr": _f(_safe_div(float(prev.get("high_20", np.nan)) - close, atr)),
        "dist_low20_atr": _f(_safe_div(close - float(prev.get("low_20", np.nan)), atr)),
        "ret5_atr": _f(ret(5)), "ret15_atr": _f(ret(15)), "ret60_atr": _f(ret(60)),
        "range60_atr": _f(_safe_div(float(df_ind["high"].iloc[-60:].max()) - float(df_ind["low"].iloc[-60:].min()), atr)),
    }

    aligned = opposing = 0
    for tf in TIMEFRAMES:
        frame = get_tf_from_dict(multi_tf_dfs, tf) if multi_tf_dfs else None
        bias = evaluate_single_tf_bias(frame) if frame is not None else {"valid": False}
        if not bias.get("valid"):
            row.update({f"{tf}_bias": "", f"{tf}_score": "", f"{tf}_rsi": "", f"{tf}_adx": "",
                        f"{tf}_dist_ema50_atr": ""})
            continue
        code = {"BULLISH": 1, "BEARISH": -1}.get(bias["bias"], 0) * int(sign)
        aligned += code > 0
        opposing += code < 0
        score = bias["bullish_score"] if direction == "BUY" else bias["bearish_score"]
        adx_series = calculate_adx(frame, 14)
        tf_atr_series = calculate_atr(frame, 14) if {"high", "low", "close"}.issubset(frame.columns) else pd.Series(dtype=float)
        tf_atr = float(tf_atr_series.iloc[-1]) if len(tf_atr_series) and np.isfinite(tf_atr_series.iloc[-1]) else float("nan")
        row.update({
            f"{tf}_bias": code, f"{tf}_score": _f(score, 3), f"{tf}_rsi": _f(bias["rsi"], 1),
            f"{tf}_adx": _f(adx_series.iloc[-1] if len(adx_series) else "", 1),
            f"{tf}_dist_ema50_atr": _f(_safe_div(sign * (bias["close"] - bias["ema50"]), tf_atr)),
        })

    risk = float(plan.get("sl_distance") or 0)
    now = datetime.now(timezone.utc)
    if "date" in df_ind.columns:
        try:
            candle_dt = pd.Timestamp(last["date"])
            if pd.notna(candle_dt):
                candle_dt = candle_dt.tz_localize("UTC") if candle_dt.tzinfo is None else candle_dt.tz_convert("UTC")
                now = candle_dt.to_pydatetime()
        except Exception:
            pass
    setup = setup or {}
    row.update({
        "entry_price": _f(plan.get("entry_price", close), 6), "stop_price": _f(plan.get("stop_price"), 6),
        "target_price": _f(plan.get("target_price"), 6), "risk_price": _f(risk, 6),
        "target_rr": _f(plan.get("target_rr"), 3), "sl_atr_mult_plan": _f(_safe_div(risk, atr), 3),
        "spread_price": _f(spread_price, 6),
        "confluence_score_pct": _f(setup.get("confluence_score_pct"), 2),
        "aligned_count": aligned, "opposing_count": opposing,
        "htf_bias": setup.get("htf_bias", ""),
        "hour_utc": now.hour, "weekday": now.weekday(),
    })
    return row


# --------------------------------------------------------------------------- writing
def _migrate(path: str, columns: List[str]):
    """Rewrites a CSV whose header is a prefix of `columns` (older schema) in place."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _append(path: str, columns: List[str], row: Dict[str, Any]):
    with _LOCK:
        if os.path.exists(path):
            size = os.path.getsize(path)
            header_ok = True
            if size:
                with open(path, encoding="utf-8", newline="") as handle:
                    header = next(csv.reader(handle), [])
                header_ok = header == columns
                if not header_ok and header and columns[:len(header)] == header and size <= MAX_FILE_BYTES:
                    _migrate(path, columns)   # older schema: keep rows, add new columns
                    header_ok = True
            if size > MAX_FILE_BYTES or not header_ok:
                os.replace(path, path + (".1" if header_ok else ".oldschema"))
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)


class SignalRecorder:
    """Logs feature rows and keeps shadow trades until their horizon elapses."""

    def __init__(self, features_path=None, outcomes_path=None, pending_path=None):
        self.features_path = features_path or FEATURES_PATH
        self.outcomes_path = outcomes_path or OUTCOMES_PATH
        self.pending_path = pending_path or PENDING_PATH
        self._seen: Dict[str, str] = {}
        self._pending: Optional[List[Dict[str, Any]]] = None

    # pending persistence ------------------------------------------------
    def _load(self):
        if self._pending is None:
            try:
                with open(self.pending_path, encoding="utf-8") as handle:
                    data = json.load(handle)
                self._pending = data if isinstance(data, list) else []
            except (OSError, ValueError):
                self._pending = []
        return self._pending

    def _save(self):
        try:
            atomic_json(self.pending_path, self._pending or [])
        except (OSError, ValueError, TypeError) as error:
            log_warning("signal_features.pending", f"Shadow state not saved: {type(error).__name__}")

    # recording ------------------------------------------------------------
    def record(self, *, symbol: str, direction: str, setup_name: str, candle_time, decision: str,
               reason: str = "", features: Optional[Dict[str, Any]] = None, ticket=None, lot=None,
               version: str = "", context: Optional[Dict[str, Any]] = None, bar_minutes: int = 1) -> Optional[str]:
        """Writes one feature row (deduplicated per symbol+candle+direction+decision) and queues
        its shadow outcome. Returns the signal_id, or None when skipped."""
        if not features:
            return None
        key = f"{candle_time}|{direction}|{decision}"
        if self._seen.get(symbol) == key and decision not in ("EXECUTED",):
            return None
        self._seen[symbol] = key
        signal_id = uuid.uuid4().hex[:16]
        row = dict(features)
        row.update(context or {})
        row.update(signal_id=signal_id, timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                   candle_time=str(candle_time), symbol=symbol, direction=direction, setup_name=setup_name or "",
                   decision=decision, reason=str(reason or "")[:200], ticket=ticket or "",
                   lot="" if lot is None else lot, version=version)
        try:
            _append(self.features_path, FEATURE_COLUMNS, row)
        except (OSError, ValueError) as error:
            log_warning("signal_features.write", f"Feature row not written: {type(error).__name__}")
            return None
        stop, target, entry = row.get("stop_price"), row.get("target_price"), row.get("entry_price")
        if all(isinstance(v, (int, float)) and v > 0 for v in (stop, target, entry)):
            pending = self._load()
            pending.append({"signal_id": signal_id, "symbol": symbol, "direction": direction,
                            "setup_name": setup_name or "", "decision": decision, "reason": row["reason"],
                            "candle_time": str(candle_time), "entry": entry, "stop": stop, "target": target,
                            "spread": row.get("spread_price") or 0.0, "entry_is_exec": True,
                            "bar_minutes": max(1, int(bar_minutes or 1)), "created": time.time()})
            del pending[:-MAX_PENDING]
            self._save()
        return signal_id

    # shadow outcomes --------------------------------------------------------
    def process_due(self, fetch_bars: Callable[[str, datetime, datetime], Optional[pd.DataFrame]],
                    horizon_min: int = DEFAULT_HORIZON_MIN, now: Optional[float] = None,
                    checkpoint_min: int = DEFAULT_CHECKPOINT_MIN) -> int:
        """Resolves shadows whose horizon has elapsed. fetch_bars(symbol, start, end)
        returns closed 1m bid candles (columns date/high/low/close). Returns count."""
        pending = self._load()
        if not pending:
            return 0
        now = now or time.time()
        resolved, keep = 0, []
        for item in pending:
            try:
                bar_min = max(1, int(item.get("bar_minutes") or 1))
                start = pd.Timestamp(item["candle_time"])
                if pd.isna(start):
                    continue
                start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            except (KeyError, TypeError, ValueError):
                continue
            start += pd.Timedelta(minutes=bar_min)  # signal candle closes here; entry at next open
            end = start + pd.Timedelta(minutes=horizon_min)
            if now < end.timestamp() + 90:  # allow the last candle to close
                keep.append(item)
                continue
            if now - end.timestamp() > 3 * 86400:
                continue  # too old to resolve reliably (bot was down); drop
            try:
                bars = fetch_bars(item["symbol"], start.to_pydatetime(), end.to_pydatetime())
                outcome = shadow_outcome(item, bars, horizon_min, checkpoint_min)
            except Exception as error:
                log_warning("signal_features.shadow", f"{item['symbol']}: {type(error).__name__}")
                keep.append(item)
                continue
            if outcome is None:
                # Retry only if bars were unavailable; drop permanently invalid stop/target geometry.
                if bars is None or len(bars) == 0:
                    keep.append(item)
                continue
            try:
                _append(self.outcomes_path, OUTCOME_COLUMNS, outcome)
                resolved += 1
            except (OSError, ValueError) as error:
                log_warning("signal_features.outcome", f"Outcome not written: {type(error).__name__}")
                keep.append(item)
        if resolved or len(keep) != len(pending):
            self._pending = keep
            self._save()
        return resolved


def _barrier(bars, sign, entry, stop, target, risk, ask_offset, start):
    """First barrier touch on a bar sequence with gap handling and STOP_FIRST ties."""
    first_hit, minutes_to_hit, gap_hit = "NONE", "", ""
    hit_price = None
    mfe = mae = 0.0
    for _, bar in bars.iterrows():
        opened = float(bar.get("open", bar["high"])) + ask_offset if "open" in bar.index else None
        hi, lo = float(bar["high"]) + ask_offset, float(bar["low"]) + ask_offset
        favourable = (hi - entry) if sign > 0 else (entry - lo)
        adverse = (lo - entry) if sign > 0 else (entry - hi)
        mfe = max(mfe, favourable / risk)
        mae = min(mae, adverse / risk)
        when = pd.Timestamp(bar["date"])
        when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
        if opened is not None and math.isfinite(opened):
            stop_gap = (opened <= stop) if sign > 0 else (opened >= stop)
            target_gap = (opened >= target) if sign > 0 else (opened <= target)
            if stop_gap or target_gap:
                first_hit = "STOP" if stop_gap else "TARGET"
                gap_hit = "STOP_GAP" if stop_gap else "TARGET_GAP"
                hit_price = opened
                minutes_to_hit = round((when - start).total_seconds() / 60 + 1, 1)
                break
        stop_hit = lo <= stop if sign > 0 else hi >= stop
        target_hit = hi >= target if sign > 0 else lo <= target
        if stop_hit or target_hit:
            first_hit = "STOP" if stop_hit else "TARGET"   # stop wins ties (as replay)
            hit_price = stop if stop_hit else target
            # Each source timestamp is the open of an M1 candle. Count its close
            # relative to the actual entry, independent of the signal timeframe.
            minutes_to_hit = round((when - start).total_seconds() / 60 + 1, 1)
            break
    return first_hit, minutes_to_hit, mfe, mae, gap_hit, hit_price


def shadow_outcome(item: Dict[str, Any], bars: Optional[pd.DataFrame], horizon_min: int,
                   checkpoint_min: int = DEFAULT_CHECKPOINT_MIN) -> Optional[Dict[str, Any]]:
    """Barrier outcome of a hypothetical entry at the signal close (pure function).

    Quotes follow the live order: BUY enters at ask (bid close + spread) and exits on
    bid; SELL enters at bid and exits on ask (bid + spread). Reports horizon completeness
    explicitly so short/session-truncated windows are never mistaken for resolved NONEs.
    """
    if bars is None or len(bars) == 0:
        return None
    sign = 1.0 if item["direction"] == "BUY" else -1.0
    spread = float(item.get("spread") or 0.0)
    ask_offset = spread if sign < 0 else 0.0           # exit side: SELL closes on ask
    raw_entry = float(item["entry"])
    # New v3.3.0 plans already record Ask as entry_price for BUY; preserve backward compat
    # for legacy pending items (entry == bid close) via explicit flag.
    entry = raw_entry if item.get("entry_is_exec") else (raw_entry + (spread if sign > 0 else 0.0))
    stop, target = float(item["stop"]), float(item["target"])
    risk = abs(entry - stop)
    if (risk <= 0
            or (sign > 0 and not (stop < entry < target))
            or (sign < 0 and not (target < entry < stop))):
        return None
    bar_min = max(1, int(item.get("bar_minutes") or 1))
    start = pd.Timestamp(item["candle_time"])
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    start += pd.Timedelta(minutes=bar_min)
    target_r = abs(target - entry) / risk
    expected_bars = max(1, int(horizon_min))
    coverage_pct = round(min(100.0, 100.0 * len(bars) / expected_bars), 1)

    def summarize(frame):
        hit, minutes, mfe, mae, gap_hit, hit_price = _barrier(frame, sign, entry, stop, target, risk, ask_offset, start)
        close_r = sign * (float(frame["close"].iloc[-1]) + ask_offset - entry) / risk
        if hit in ("STOP", "TARGET") and hit_price is not None:
            outcome_r = sign * (hit_price - entry) / risk if gap_hit else (-1.0 if hit == "STOP" else target_r)
        else:
            outcome_r = close_r
        return hit, minutes, mfe, mae, close_r, outcome_r, gap_hit

    first_hit, minutes_to_hit, mfe, mae, close_r, outcome_r, gap_hit = summarize(bars)
    end_ts = start + pd.Timedelta(minutes=expected_bars)
    last_bar_ts = pd.to_datetime(bars["date"].iloc[-1], utc=True, errors="coerce")
    if first_hit in ("STOP", "TARGET"):
        outcome_status = "HIT_BEFORE_END"
    elif len(bars) >= expected_bars:
        outcome_status = "COMPLETE"
    elif pd.notna(last_bar_ts) and (end_ts - last_bar_ts).total_seconds() >= 300.0:
        outcome_status = "INCOMPLETE_SESSION_END"
    else:
        outcome_status = "INCOMPLETE_MISSING_DATA"
    complete = outcome_status in ("HIT_BEFORE_END", "COMPLETE")

    cp_cutoff = start + pd.Timedelta(minutes=max(1, int(checkpoint_min)))
    bar_dates = pd.to_datetime(bars["date"], utc=True, errors="coerce")
    checkpoint = bars[bar_dates < cp_cutoff]
    if len(checkpoint) == 0:
        checkpoint = bars.iloc[:1]
    hit_cp, _, _, _, _, outcome_cp, _ = summarize(checkpoint)
    return {"signal_id": item["signal_id"], "symbol": item["symbol"], "direction": item["direction"],
            "setup_name": item.get("setup_name", ""), "decision": item.get("decision", ""),
            "reason": item.get("reason", ""), "candle_time": item["candle_time"], "horizon_min": horizon_min,
            "bars": len(bars), "first_hit": first_hit, "minutes_to_hit": minutes_to_hit,
            "mfe_r": round(mfe, 3), "mae_r": round(mae, 3), "close_r": round(close_r, 3),
            "outcome_r": round(outcome_r, 3), "checkpoint_min": int(checkpoint_min),
            "first_hit_cp": hit_cp, "outcome_r_cp": round(outcome_cp, 3), "entry_quote": round(entry, 6),
            "expected_bars": expected_bars, "coverage_pct": coverage_pct,
            "outcome_status": outcome_status, "complete": complete,
            "tie_rule": "STOP_FIRST", "gap_hit": gap_hit}


def get_entry_feature_by_ticket(ticket: int, features_path: Optional[str] = None) -> Dict[str, Any]:
    """Returns the latest signal_features.csv row recorded for `ticket`, or {} if missing."""
    path = features_path or FEATURES_PATH
    try:
        target = str(int(ticket))
    except (TypeError, ValueError):
        return {}
    if not path or not os.path.exists(path):
        return {}
    try:
        with _LOCK:
            with open(path, "r", newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
    except (OSError, csv.Error):
        return {}
    matched = {}
    for row in rows:
        if str(row.get("ticket") or "").strip() == target:
            matched = dict(row)
    return matched


RECORDER = SignalRecorder()
