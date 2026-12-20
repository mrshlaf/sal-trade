import csv
import json
import math
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

import MetaTrader5 as mt5

from sal_trade.error_logger import log_error, log_warning
from sal_trade.mt5_client import deal_net, load_config
from sal_trade.runtime import atomic_json


CSV_PATH = os.path.join(os.path.dirname(__file__), "trade_snapshots.csv")
DAILY_PROFIT_LOG_PATH = os.path.join(os.path.dirname(__file__), "daily_profit_log.csv")
TRACKER_STATE_PATH = os.path.join(os.path.dirname(__file__), "telemetry_state.json")
DAILY_PROFIT_HEADERS = [
    "date", "realized_pnl_usc", "floating_pnl_usc", "total_pnl_usc", "total_pnl_idr",
    "daily_peak_pnl_usc", "profit_lock_floor_usc", "profit_lock_triggered",
    "remaining_budget_usc", "ai_calls", "ai_cost_idr", "halt_type", "updated_at_utc",
]
CSV_HEADERS = [
    "timestamp", "ticket", "symbol", "direction", "volume", "event_type",
    "elapsed_minutes", "price", "profit_usc", "r_multiple", "sl_level",
    "tp_level", "mfe_r", "mae_r", "rsi_1m", "exit_reason", "notes",
    "entry_price", "initial_sl", "initial_risk_price", "initial_risk_usc",
    "gross_profit_usc", "commission_usc", "swap_usc", "fee_usc",
    "open_time_utc", "exit_time_utc", "account_login", "strategy_version",
    "signal_price", "requested_price", "entry_slippage", "spread_price", "atr",
    "confluence_score_pct", "setup_name", "initial_risk_source", "pnl_basis",
    # Pilar 1: Market Regime Metrics
    "adx", "rvol", "macd_hist", "bb_width_pct", "market_session", "htf_bias",
    # Pilar 2: Trade Excursion & Timing Metrics
    "mfe_minutes", "mae_minutes", "partial_tp_hit",
    # Pilar 3: Exit Efficiency & Post-Mortem Metrics
    "exit_efficiency_pct", "left_on_table_r", "exit_grade",
    # Pilar 4: Entry context & automatic loss diagnosis (v3.2.1)
    "risk_tier", "target_rr", "rsi_entry", "sl_atr_mult", "aligned_tfs", "opposing_tfs",
    "tf_biases", "stop_stage", "loss_diagnosis",
]
LEGACY_HEADER_LENGTHS = (17, 38, 44, 47, 50)
SIGNAL_LOG_PATH = os.path.join(os.path.dirname(__file__), "signal_decisions.csv")
SIGNAL_HEADERS = ["timestamp", "symbol", "direction", "setup_name", "confluence_score_pct",
                  "entry_price", "stop_price", "target_price", "atr", "spread_price", "rsi",
                  "adx", "rvol", "market_session", "lot", "decision", "reason",
                  "decision_id", "time", "timeframe", "stage", "reason_code", "ai_status",
                  "ai_confidence", "ai_mode", "ai_model_approved", "ai_confidence_min",
                  "ai_latency_ms", "ai_total_tokens", "ai_cost_milli_idr",
                  "projected_risk_usc", "actual_risk_usc", "risk_variance_usc",
                  "retcode", "ticket",
                  "event_kind", "attempt", "data_age_sec", "strategy_version",
                  "cancel_reason", "is_final"]
SIGNAL_LOG_MAX_BYTES = 20 * 1024 * 1024
SNAPSHOT_INTERVAL_MIN = 5
_CSV_LOCK = threading.RLock()
ACTIVE_TRACKERS: Dict[int, Dict[str, Any]] = {}
_LOADED_FROM = None


def _utc(timestamp):
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _rows():
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        return []
    with open(CSV_PATH, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def ensure_csv_initialized():
    with _CSV_LOCK:
        rows = _rows()
        if os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH):
            with open(CSV_PATH, encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle), [])
            if header == CSV_HEADERS:
                return
            if header not in tuple(CSV_HEADERS[:n] for n in LEGACY_HEADER_LENGTHS):
                raise ValueError("Unexpected telemetry CSV schema; file left unchanged")
        destination = Path(CSV_PATH)
        fd, temporary = tempfile.mkstemp(dir=destination.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_HEADERS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


_LOGGED_ENTRIES: Dict[str, set] = {}


def _remember_entry(ticket) -> None:
    _LOGGED_ENTRIES.setdefault(CSV_PATH, set()).add(str(ticket))


def is_entry_already_logged(ticket: int) -> bool:
    # Called every 2s per open position; only positive answers are cached
    # (keyed by CSV path) so the CSV is not re-parsed on every cycle.
    with _CSV_LOCK:
        if str(ticket) in _LOGGED_ENTRIES.get(CSV_PATH, ()):
            return True
        found = any(str(r["ticket"]) == str(ticket)
                    and r["event_type"] in ("ENTRY", "RECOVERED_POSITION") for r in _rows())
        if found:
            _remember_entry(ticket)
        return found


def get_initial_risk_from_csv(ticket: int) -> Optional[float]:
    with _CSV_LOCK:
        for row in _rows():
            if str(row["ticket"]) != str(ticket) or row["event_type"] not in ("ENTRY", "RECOVERED_POSITION"):
                continue
            if row.get("initial_risk_price"):
                risk = float(row["initial_risk_price"])
            elif row["event_type"] == "ENTRY" and float(row["sl_level"]) > 0:
                risk = abs(float(row["price"]) - float(row["sl_level"]))
            else:
                continue
            if math.isfinite(risk) and risk > 0:
                return risk
    return None


def append_telemetry_row(ticket, symbol, direction, volume, event_type,
                         elapsed_minutes, price, profit_usc, r_multiple, sl_level,
                         tp_level, mfe_r, mae_r, rsi_1m=None, exit_reason="", notes="",
                         *, event_time=None, **metadata):
    with _CSV_LOCK:
        ensure_csv_initialized()
        if event_type in ("ENTRY", "RECOVERED_POSITION", "EXIT"):
            rows = [r for r in _rows() if str(r["ticket"]) == str(ticket)]
            if event_type == "EXIT":
                exists = any(r["event_type"] == "EXIT" for r in rows)
            else:
                exists = any(r["event_type"] in ("ENTRY", "RECOVERED_POSITION") for r in rows)
            if exists:
                return True
        row = dict(timestamp=_utc(event_time or time.time()), ticket=ticket,
                   symbol=symbol, direction=direction, volume=volume,
                   event_type=event_type, elapsed_minutes=round(elapsed_minutes, 1),
                   price=price, profit_usc=round(profit_usc, 2),
                   r_multiple=round(r_multiple, 2), sl_level=sl_level, tp_level=tp_level,
                   mfe_r=round(mfe_r, 2), mae_r=round(mae_r, 2),
                   rsi_1m=round(rsi_1m, 1) if rsi_1m is not None else "",
                   exit_reason=exit_reason, notes=notes)
        row.update({key: value for key, value in metadata.items() if key in CSV_HEADERS})
        with open(CSV_PATH, "a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=CSV_HEADERS).writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        if event_type in ("ENTRY", "RECOVERED_POSITION"):
            _remember_entry(ticket)
    return True


def _persist():
    atomic_json(TRACKER_STATE_PATH, {str(k): v for k, v in ACTIVE_TRACKERS.items()})


def _load_trackers():
    global _LOADED_FROM
    origin = (CSV_PATH, TRACKER_STATE_PATH)
    if _LOADED_FROM == origin:
        return
    if os.path.exists(TRACKER_STATE_PATH):
        try:
            with open(TRACKER_STATE_PATH, encoding="utf-8") as handle:
                loaded_state = json.load(handle)
            if isinstance(loaded_state, dict):
                ACTIVE_TRACKERS.update({int(k): v for k, v in loaded_state.items() if isinstance(v, dict)})
        except (AttributeError, ValueError, TypeError, OSError) as error:
            log_warning("telemetry.recovery", f"Tracker state unavailable: {type(error).__name__}")
    rows = _rows()
    closed = set()
    for r in rows:
        if r.get("event_type") == "EXIT":
            try:
                closed.add(int(r["ticket"]))
            except (KeyError, TypeError, ValueError):
                continue
    for ticket in closed:
        ACTIVE_TRACKERS.pop(ticket, None)
    grouped = {}
    for row in rows:
        try:
            ticket = int(row["ticket"])
        except (KeyError, TypeError, ValueError):
            continue
        if ticket not in closed:
            grouped.setdefault(ticket, []).append(row)
    for ticket, history in grouped.items():
        if ticket in ACTIVE_TRACKERS:
            continue
        entry = next((r for r in history if r.get("event_type") in ("ENTRY", "RECOVERED_POSITION")), None)
        if not entry:
            continue
        last = history[-1]
        try:
            risk = get_initial_risk_from_csv(ticket) or 0.0
            latest_ts = datetime.strptime(last["timestamp"], "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
            elapsed = float(last["elapsed_minutes"])
            opened = latest_ts - elapsed * 60
            if entry.get("open_time_utc"):
                opened = datetime.strptime(entry["open_time_utc"], "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
            ACTIVE_TRACKERS[ticket] = dict(
                symbol=entry["symbol"], direction=entry["direction"], volume=float(entry["volume"]),
                open_price=float(entry.get("entry_price") or entry["price"]),
                sl=float(last.get("sl_level") or 0.0), tp=float(last.get("tp_level") or 0.0),
                initial_sl=float(entry.get("initial_sl") or entry.get("sl_level") or 0.0),
                initial_risk=risk, open_ts=opened,
                next_bucket_min=(int(elapsed // 5) + 1) * 5,
                mfe_r=max(float(r.get("mfe_r") or 0.0) for r in history),
                mae_r=min(float(r.get("mae_r") or 0.0) for r in history),
                initial_risk_source=entry.get("initial_risk_source") or "legacy_entry",
            )
        except (KeyError, TypeError, ValueError) as error:
            log_warning("telemetry.recovery", f"Skipped corrupt tracker #{ticket}: {type(error).__name__}")
    _LOADED_FROM = origin


def get_position_tracking(ticket):
    with _CSV_LOCK:
        _load_trackers()
        return dict(ACTIVE_TRACKERS.get(ticket, {}))


def _metadata(tracker):
    result = {k: tracker[k] for k in CSV_HEADERS[17:] if k in tracker}
    result.update(entry_price=tracker["open_price"], initial_sl=tracker.get("initial_sl", ""),
                  initial_risk_price=tracker["initial_risk"],
                  open_time_utc=_utc(tracker["open_ts"]))
    return result


def entry_context(setup, execution):
    """Entry-time facts needed later to explain a loss (all optional)."""
    matrix = setup.get("multi_tf_matrix") or {}
    breakdown = matrix.get("tf_breakdown") or {}
    biases = ",".join(f"{tf}:{str(info.get('bias', '?'))[:4]}" for tf, info in breakdown.items()
                      if isinstance(info, dict))
    atr = setup.get("atr") or 0
    try:
        sl_atr = round(abs(float(execution["price"]) - float(execution["sl"])) / float(atr), 2) if atr else ""
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        sl_atr = ""
    risk_info = execution.get("risk_info") or {}
    return dict(risk_tier=risk_info.get("risk_tier") or setup.get("risk_tier", ""),
                target_rr=setup.get("risk_reward_ratio", ""), rsi_entry=setup.get("rsi", ""),
                sl_atr_mult=sl_atr, aligned_tfs=" ".join(matrix.get("aligned_tfs") or []),
                opposing_tfs=" ".join(matrix.get("opposing_tfs") or []), tf_biases=biases)


def stop_stage(tracker):
    """Where the protective stop was at exit: INITIAL, BEP (≈entry) or TRAIL (locked profit)."""
    try:
        sl_val = float(tracker["sl"])
        if sl_val <= 0:
            return "INITIAL"
        init_sl = float(tracker.get("initial_sl") or sl_val)
        sign = 1 if tracker["direction"] == "BUY" else -1
        moved = sign * (sl_val - init_sl)
        if moved <= 0:
            return "INITIAL"
        locked = sign * (sl_val - float(tracker["open_price"]))
        risk = float(tracker.get("initial_risk") or 0)
        if risk > 0 and locked > 0.1 * risk:
            return "TRAIL"
        if risk > 0 and locked >= -0.02 * risk:
            return "BEP"
        return "INITIAL"
    except (TypeError, ValueError, KeyError):
        return ""


def diagnose_loss(final_r, mfe_r, mae_r, minutes, reason, partial_hit=False):
    """Rule-based label explaining a losing/flat trade; '' for winners.

    NOISE_STOP          stopped within 10 min without ever reaching +0.2R (SL inside 1m noise)
    REVERSAL_AFTER_PROFIT  reached >= +0.3R then came back to the stop (protection too late)
    NEVER_WORKED        never above +0.1R (entry against the move)
    SLOW_BLEED          drifted to a loss over > 60 min
    GAVE_BACK_PARTIAL   TP1 banked but runner stopped out negative overall
    LATE_ENTRY          small profit peak (<0.3R) then stop: entered at the end of the move
    """
    try:
        final_r, mfe_r, minutes = float(final_r), float(mfe_r or 0), float(minutes or 0)
    except (TypeError, ValueError):
        return ""
    if final_r > 0.05:
        return ""
    if partial_hit:
        return "GAVE_BACK_PARTIAL"
    if minutes < 10 and mfe_r < 0.2:
        return "NOISE_STOP"
    if mfe_r >= 0.3:
        return "REVERSAL_AFTER_PROFIT"
    if mfe_r < 0.1:
        return "SLOW_BLEED" if minutes > 60 else "NEVER_WORKED"
    if minutes > 60:
        return "SLOW_BLEED"
    return "LATE_ENTRY"


_LAST_DECISION: Dict[str, str] = {}


def log_signal_decision(setup, decision, reason="", lot=None):
    """Appends one row per actionable signal: EXECUTED / REJECTED_* / SKIPPED_* / FAILED.

    Lets an offline review see which filter blocked which signal. The scan repeats
    every 30s on the same closed candle, so an identical (candle, decision, reason)
    for a symbol is written once. Never raises.
    """
    key = (
        f"{setup.get('time', '')}|{decision}|{str(reason)[:60]}"
        f"|{setup.get('attempt', '')}|{setup.get('cancel_reason', '')}"
    )
    symbol = str(setup.get("symbol", ""))
    try:
        with _CSV_LOCK:
            if decision != "EXECUTED" and (setup.get("time") or setup.get("stage")) and _LAST_DECISION.get(symbol) == key:
                return
            if os.path.exists(SIGNAL_LOG_PATH) and os.path.getsize(SIGNAL_LOG_PATH) > SIGNAL_LOG_MAX_BYTES:
                os.replace(SIGNAL_LOG_PATH, SIGNAL_LOG_PATH + ".1")
            new = not os.path.exists(SIGNAL_LOG_PATH) or os.path.getsize(SIGNAL_LOG_PATH) == 0
            if not new:
                with open(SIGNAL_LOG_PATH, encoding="utf-8-sig", newline="") as handle:
                    existing_headers = next(csv.reader(handle), [])
                if existing_headers != SIGNAL_HEADERS:
                    # Keep the old rows intact so the operator can join both exports.
                    os.replace(SIGNAL_LOG_PATH, SIGNAL_LOG_PATH + f".schema-{time.time_ns()}")
                    new = True
            row = {key: setup.get(key, "") for key in SIGNAL_HEADERS if key in setup}
            row.update(timestamp=_utc(time.time()), decision=decision, reason=str(reason)[:200],
                       lot="" if lot is None else lot)
            with open(SIGNAL_LOG_PATH, "a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=SIGNAL_HEADERS, extrasaction="ignore")
                if new:
                    writer.writeheader()
                writer.writerow(row)
            _LAST_DECISION[symbol] = key
    except Exception as error:
        log_warning("telemetry.signal_log", f"Signal decision not logged: {type(error).__name__}")


def register_execution(execution, setup):
    with _CSV_LOCK:
        _load_trackers()
        ticket = execution["ticket"]
        now = execution["time"]
        tracker = dict(symbol=execution["symbol"], direction=execution["direction"],
                       volume=execution["volume"], open_price=execution["price"],
                       sl=execution["sl"], tp=execution["tp"], initial_sl=execution["sl"],
                       initial_risk=abs(execution["price"] - execution["sl"]),
                       open_ts=now, next_bucket_min=5, mfe_r=0.0, mae_r=0.0,
                       mfe_minutes=0.0, mae_minutes=0.0, partial_tp_hit=False,
                       exit_efficiency_pct="", left_on_table_r="", exit_grade="",
                       initial_risk_source="execution_fill",
                       initial_risk_usc=execution.get("fill_risk_usc") or "",
                       signal_price=execution.get("signal_price", ""),
                       requested_price=execution.get("requested_price", ""),
                       entry_slippage=execution.get("entry_slippage", ""),
                       spread_price=setup.get("spread_price", ""), atr=setup.get("atr", ""),
                       confluence_score_pct=setup.get("confluence_score_pct", ""),
                       setup_name=setup.get("setup_name", ""),
                       account_login=load_config().get("mt5", {}).get("expected_login", ""),
                       strategy_version=load_config().get("version", ""),
                       adx=setup.get("adx", ""),
                       rvol=setup.get("rvol", ""),
                       macd_hist=setup.get("macd_hist", ""),
                       bb_width_pct=setup.get("bb_width_pct", ""),
                       market_session=setup.get("market_session", ""),
                       htf_bias=setup.get("htf_bias", ""),
                       **entry_context(setup, execution))
        ACTIVE_TRACKERS[ticket] = tracker
        _persist()
        append_telemetry_row(ticket, tracker["symbol"], tracker["direction"], tracker["volume"],
                             "ENTRY", 0, tracker["open_price"], 0, 0, tracker["sl"], tracker["tp"],
                             0, 0, event_time=now, notes="Broker fill; fees reconciled at exit",
                             pnl_basis="entry_fill", **_metadata(tracker))


def update_position_telemetry(position: Dict[str, Any], rsi_1m: Optional[float] = None,
                              *, rsi_provider=None):
    """Updates MFE/MAE and writes RECOVERED/SNAPSHOT rows when due.

    rsi_provider: optional zero-arg callable; only invoked when a CSV row is
    actually written, so the engine avoids a 250-bar indicator pass every 2s.
    """
    def current_rsi():
        nonlocal rsi_1m
        if rsi_1m is None and rsi_provider is not None:
            try:
                rsi_1m = rsi_provider()
            except Exception:
                rsi_1m = None
        return rsi_1m

    with _CSV_LOCK:
        _load_trackers()
        ticket = position["ticket"]
        now = time.time()
        opened = position.get("open_time_ts", now)
        elapsed = max(0.0, (now - opened) / 60)
        first_seen = ticket not in ACTIVE_TRACKERS
        changed = first_seen
        if first_seen:
            initial = get_initial_risk_from_csv(ticket)
            source = "legacy_entry"
            if not initial:
                protective = (position["direction"] == "BUY" and 0 < position["sl"] < position["price_open"]
                              or position["direction"] == "SELL" and position["sl"] > position["price_open"])
                initial = abs(position["price_open"] - position["sl"]) if protective else 0.0
                source = "observed_sl" if initial else "unavailable"
            ACTIVE_TRACKERS[ticket] = dict(
                symbol=position["symbol"], direction=position["direction"], volume=position["volume"],
                open_price=position["price_open"], sl=position["sl"], tp=position["tp"],
                initial_sl=position["sl"], initial_risk=initial, initial_risk_source=source,
                open_ts=opened, next_bucket_min=(int(elapsed // 5) + 1) * 5,
                mfe_r=0.0, mae_r=0.0, mfe_minutes=0.0, mae_minutes=0.0, partial_tp_hit=False,
                exit_efficiency_pct="", left_on_table_r="", exit_grade="")
        tracker = ACTIVE_TRACKERS[ticket]
        distance = position["price_current"] - tracker["open_price"]
        if tracker["direction"] == "SELL":
            distance = -distance
        r = distance / tracker["initial_risk"] if tracker["initial_risk"] > 0 else 0.0
        if (tracker.get("sl"), tracker.get("tp"), tracker.get("volume")) != (
                position["sl"], position["tp"], position["volume"]):
            changed = True
        tracker.update(sl=position["sl"], tp=position["tp"], volume=position["volume"],
                       last_price=position["price_current"])
        if r > tracker["mfe_r"]:
            tracker["mfe_r"] = r
            tracker["mfe_minutes"] = round(elapsed, 1)
            changed = True
        if r < tracker["mae_r"]:
            tracker["mae_r"] = r
            tracker["mae_minutes"] = round(elapsed, 1)
            changed = True
        if not is_entry_already_logged(ticket):
            append_telemetry_row(ticket, tracker["symbol"], tracker["direction"], tracker["volume"],
                                 "RECOVERED_POSITION", elapsed, position["price_current"],
                                 position["profit"] + position.get("swap", 0), r,
                                 tracker["sl"], tracker["tp"], tracker["mfe_r"], tracker["mae_r"],
                                 rsi_1m=current_rsi(), notes="First observation; original fill not recorded",
                                 pnl_basis="floating_plus_swap", **_metadata(tracker))
        if elapsed >= tracker["next_bucket_min"]:
            bucket = tracker["next_bucket_min"]
            append_telemetry_row(ticket, tracker["symbol"], tracker["direction"], tracker["volume"],
                                 f"SNAPSHOT_{bucket}M", elapsed, position["price_current"],
                                 position["profit"] + position.get("swap", 0), r,
                                 tracker["sl"], tracker["tp"], tracker["mfe_r"], tracker["mae_r"],
                                 rsi_1m=current_rsi(), notes=f"Observed at {elapsed:.1f}m",
                                 pnl_basis="floating_plus_swap", **_metadata(tracker))
            tracker["next_bucket_min"] = (int(elapsed // 5) + 1) * 5
            changed = True
        if changed:
            _persist()


def record_stop_change(ticket, new_sl):
    with _CSV_LOCK:
        _load_trackers()
        if ticket in ACTIVE_TRACKERS:
            ACTIVE_TRACKERS[ticket]["sl"] = new_sl
            _persist()

def record_partial_tp_hit(ticket: int):
    with _CSV_LOCK:
        _load_trackers()
        if ticket in ACTIVE_TRACKERS:
            ACTIVE_TRACKERS[ticket]["partial_tp_hit"] = True
            _persist()



_MISSING_DEAL_COUNTS: Dict[int, int] = {}
MAX_MISSING_DEAL_CHECKS = 150


def record_closed_positions_telemetry(active_tickets: list, bot=None):
    with _CSV_LOCK:
        _load_trackers()
        for ticket in list(ACTIVE_TRACKERS):
            if ticket in active_tickets:
                _MISSING_DEAL_COUNTS.pop(ticket, None)
                continue
            tracker = ACTIVE_TRACKERS[ticket]
            deals = mt5.history_deals_get(position=ticket)
            if not deals:
                misses = _MISSING_DEAL_COUNTS.get(ticket, 0) + 1
                _MISSING_DEAL_COUNTS[ticket] = misses
                if misses >= MAX_MISSING_DEAL_CHECKS:
                    _MISSING_DEAL_COUNTS.pop(ticket, None)
                    ACTIVE_TRACKERS.pop(ticket, None)
                    _persist()
                    log_warning("telemetry.close", f"Pruned orphaned tracker #{ticket} after {misses} empty broker lookups")
                continue
            _MISSING_DEAL_COUNTS.pop(ticket, None)
            if any(d.entry == mt5.DEAL_ENTRY_INOUT for d in deals):
                log_warning("telemetry.close", f"Netting reversal history requires manual reconciliation: {ticket}")
                continue
            exits = [d for d in deals if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
            entries = [d for d in deals if d.entry == mt5.DEAL_ENTRY_IN]
            if not exits or not entries:
                continue
            out_volume = sum(d.volume for d in exits)
            in_volume = sum(d.volume for d in entries)
            if out_volume + 1e-8 < in_volume or out_volume <= 0:
                continue
            last = max(exits, key=lambda d: getattr(d, "time_msc", d.time * 1000))
            exit_ts = last.time
            duration = max(0.0, (exit_ts - tracker["open_ts"]) / 60)
            exit_price = sum(d.price * d.volume for d in exits) / out_volume
            final_profit = sum(deal_net(d) for d in deals)
            comment = last.comment
            distance = exit_price - tracker["open_price"]
            if tracker["direction"] == "SELL":
                distance = -distance
            r = distance / tracker["initial_risk"] if tracker["initial_risk"] > 0 else 0.0
            if r > tracker["mfe_r"]:
                tracker["mfe_r"] = r
                tracker["mfe_minutes"] = round(duration, 1)
            if r < tracker["mae_r"]:
                tracker["mae_r"] = r
                tracker["mae_minutes"] = round(duration, 1)
            if "[tp" in comment.lower():
                reason = "TAKE_PROFIT"
            elif "[sl" in comment.lower():
                reason = "TRAILING_STOP_PROFIT" if final_profit > 0.05 else (
                    "BREAKEVEN" if abs(final_profit) <= 0.05 else "STOP_LOSS")
            elif "ce-" in comment.lower() or "custom" in comment.lower() or comment.lower().startswith("roi-"):
                reason = "CUSTOM_EXIT"
            else:
                reason = "MANUAL_CLOSE"
            # Pilar 3: Exit Efficiency & Post-Mortem Metrics
            mfe_val = float(tracker.get("mfe_r") or 0.0)
            final_r_val = float(r)
            if reason == "MANUAL_CLOSE" and final_r_val <= 0.05:
                eff_pct = ""
                left_r = round(max(0.0, mfe_val), 2) if mfe_val > 0 else 0.0
                grade = "MANUAL"
            elif reason in ("BREAKEVEN", "STOP_LOSS") or final_r_val <= 0.05:
                eff_pct = 0.0 if mfe_val > 0.3 else ""
                left_r = round(max(0.0, mfe_val), 2) if mfe_val > 0 else 0.0
                grade = "DEFENSIVE"
            elif final_r_val > 0.05 and mfe_val > 0.0:
                eff_pct = round(min(100.0, max(0.0, (final_r_val / mfe_val) * 100.0)), 1)
                left_r = round(max(0.0, mfe_val - final_r_val), 2)
                if eff_pct >= 85.0 or reason == "TAKE_PROFIT":
                    grade = "OPTIMAL"
                elif eff_pct >= 70.0:
                    grade = "BAGUS"
                elif eff_pct >= 50.0:
                    grade = "WAJAR"
                else:
                    grade = "TERGERUS"
            else:
                eff_pct = ""
                left_r = ""
                grade = "MANUAL"
            tracker["exit_efficiency_pct"] = eff_pct
            tracker["left_on_table_r"] = left_r
            tracker["exit_grade"] = grade
            tracker["stop_stage"] = stop_stage(tracker)
            tracker["loss_diagnosis"] = diagnose_loss(
                r, tracker.get("mfe_r"), tracker.get("mae_r"), duration, reason,
                partial_hit=bool(tracker.get("partial_tp_hit")) and final_profit <= 0)
            metadata = _metadata(tracker)
            metadata.update(
                gross_profit_usc=sum(d.profit for d in deals),
                commission_usc=sum(getattr(d, "commission", 0) for d in deals),
                swap_usc=sum(getattr(d, "swap", 0) for d in deals),
                fee_usc=sum(getattr(d, "fee", 0) for d in deals),
                exit_time_utc=_utc(exit_ts), pnl_basis="net_all_position_deals")
            append_telemetry_row(ticket, tracker["symbol"], tracker["direction"], in_volume,
                                 "EXIT", duration, exit_price, final_profit, r,
                                 tracker["sl"], tracker["tp"], tracker["mfe_r"], tracker["mae_r"],
                                 exit_reason=reason, notes=comment, event_time=exit_ts, **metadata)
            ACTIVE_TRACKERS.pop(ticket)
            _persist()
            if bot:
                from sal_trade.telegram_bot import format_closed_trade_card
                bot.send_message(format_closed_trade_card(dict(
                    symbol=tracker["symbol"], direction=tracker["direction"],
                    ticket=ticket, volume=in_volume, open_price=tracker["open_price"],
                    exit_price=exit_price, final_profit=final_profit, final_r=r,
                    duration_min=duration, exit_reason=reason, exit_comment=comment,
                    mfe_r=tracker["mfe_r"], mfe_minutes=tracker.get("mfe_minutes", 0.0),
                    mae_r=tracker["mae_r"], mae_minutes=tracker.get("mae_minutes", 0.0),
                    partial_tp_hit=tracker.get("partial_tp_hit", False),
                    exit_efficiency_pct=tracker.get("exit_efficiency_pct", ""),
                    left_on_table_r=tracker.get("left_on_table_r", ""),
                    exit_grade=tracker.get("exit_grade", ""),
                    loss_diagnosis=tracker.get("loss_diagnosis", ""),
                    stop_stage=tracker.get("stop_stage", ""))))


REPORT_STATE_PATH = os.path.join(os.path.dirname(__file__), "report_state.json")


def daily_summary(day, zone_name="Asia/Jakarta"):
    """Summary of trades closed on local calendar `day` (datetime.date) from the CSV.

    Uses EXIT rows only (net PnL incl. costs). Never raises on bad rows.
    """
    from collections import Counter, defaultdict
    from zoneinfo import ZoneInfo
    zone = ZoneInfo(zone_name)
    with _CSV_LOCK:
        rows = _rows()
    exits = []
    for row in rows:
        if row.get("event_type") != "EXIT":
            continue
        stamp = row.get("exit_time_utc") or row.get("timestamp") or ""
        try:
            closed = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
            profit = round(float(row["profit_usc"]), 2)
            r_multiple = float(row.get("r_multiple") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(profit) and math.isfinite(r_multiple) and closed.astimezone(zone).date() == day:
            exits.append((row, profit, r_multiple))
    wins = [p for _, p, _ in exits if p > 0]
    losses = [p for _, p, _ in exits if p < 0]
    by_symbol, by_setup = defaultdict(float), defaultdict(float)
    diagnosis = Counter()
    diagnosis_net = defaultdict(float)
    for row, profit, _ in exits:
        by_symbol[row.get("symbol") or "?"] += profit
        by_setup[row.get("setup_name") or "?"] += profit
        label = row.get("loss_diagnosis") or ""
        if profit < 0 and label:
            diagnosis[label] += 1
            diagnosis_net[label] += profit
    gross_loss = -sum(losses)
    return {
        "date": day.isoformat(), "trades": len(exits), "wins": len(wins), "losses": len(losses),
        "breakeven": len(exits) - len(wins) - len(losses),
        "gross_profit_usc": round(sum(wins), 2),
        "net_usc": round(sum(p for _, p, _ in exits), 2),
        "win_rate_pct": round(100 * len(wins) / len(exits), 1) if exits else None,
        "profit_factor": round(sum(wins) / gross_loss, 2) if gross_loss > 0 else None,
        "avg_r": round(sum(r for _, _, r in exits) / len(exits), 3) if exits else None,
        "by_symbol": dict(sorted(by_symbol.items(), key=lambda kv: kv[1])),
        "by_setup": dict(sorted(by_setup.items(), key=lambda kv: kv[1])),
        "diagnosis": {k: {"count": v, "net_usc": round(diagnosis_net[k], 2)} for k, v in diagnosis.most_common()},
    }


def load_report_state():
    try:
        with open(REPORT_STATE_PATH, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_report_state(state):
    atomic_json(REPORT_STATE_PATH, state)


def record_daily_profit_snapshot(
    risk_state: Dict[str, Any],
    *,
    ai_budget: Optional[Dict[str, Any]] = None,
    rate_idr: float = 165.0,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """Upserts one persistent daily profit row per local date into daily_profit_log.csv."""
    target = Path(path or DAILY_PROFIT_LOG_PATH)
    date_str = str(risk_state.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    realized = round(float(risk_state.get("realized_pnl_usc") or 0.0), 2)
    floating = round(float(risk_state.get("floating_pnl_usc") or 0.0), 2)
    total_usc = round(float(risk_state.get("total_pnl_usc") or 0.0), 2)
    total_idr = int(round(total_usc * float(rate_idr or 165.0)))
    peak_usc = round(float(risk_state.get("daily_peak_pnl_usc") or 0.0), 2)
    floor_raw = risk_state.get("profit_lock_floor_usc")
    floor_str = f"{float(floor_raw):.2f}" if isinstance(floor_raw, (int, float)) and math.isfinite(floor_raw) else ""
    ai_calls = int((ai_budget or {}).get("count") or 0)
    ai_cost = round(float((ai_budget or {}).get("cost_idr") or 0.0), 2)
    row = {
        "date": date_str,
        "realized_pnl_usc": f"{realized:.2f}",
        "floating_pnl_usc": f"{floating:.2f}",
        "total_pnl_usc": f"{total_usc:.2f}",
        "total_pnl_idr": str(total_idr),
        "daily_peak_pnl_usc": f"{peak_usc:.2f}",
        "profit_lock_floor_usc": floor_str,
        "profit_lock_triggered": "1" if risk_state.get("profit_lock_triggered") else "0",
        "remaining_budget_usc": f"{float(risk_state.get('remaining_budget_usc') or 0.0):.2f}",
        "ai_calls": str(ai_calls),
        "ai_cost_idr": f"{ai_cost:.2f}",
        "halt_type": str(risk_state.get("halt_type") or ""),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    with _CSV_LOCK:
        existing_rows = []
        if target.exists() and target.stat().st_size > 0:
            try:
                with target.open("r", encoding="utf-8", newline="") as source:
                    existing_rows = [dict(r) for r in csv.DictReader(source) if r.get("date")]
            except (OSError, csv.Error):
                existing_rows = []
        by_date = {r["date"]: r for r in existing_rows}
        by_date[date_str] = row
        ordered = [by_date[d] for d in sorted(by_date.keys())]
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=DAILY_PROFIT_HEADERS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(ordered)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return row


def read_daily_profit_log(*, limit: int = 30, path: Optional[str] = None) -> list[Dict[str, Any]]:
    """Reads recorded daily profit log rows ordered newest-first."""
    target = Path(path or DAILY_PROFIT_LOG_PATH)
    if not target.exists() or target.stat().st_size == 0:
        return []
    with _CSV_LOCK:
        try:
            with target.open("r", encoding="utf-8", newline="") as source:
                rows = [dict(r) for r in csv.DictReader(source) if r.get("date")]
        except (OSError, csv.Error):
            return []
    rows.sort(key=lambda r: r.get("date", ""), reverse=True)
    return rows[: max(1, int(limit))]
