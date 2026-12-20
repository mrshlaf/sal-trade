"""
broker.py - Direct MT5 Execution Engine with SL/TP & Auto-BEP Protection.
Sends instant market deals to Exness Cent terminal with broker-side stops.
"""

import time
import math
from decimal import Decimal, ROUND_DOWN, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from typing import Dict, Any, Optional
import MetaTrader5 as mt5
import pandas as pd
from sal_trade import retest

from sal_trade.mt5_client import (
    load_config, ensure_mt5_connected, resolve_symbol, get_open_positions,
    is_market_open
)
from sal_trade.risk_guardian import calculate_dynamic_lot, load_risk_state, save_risk_state, sync_risk_status, validate_order
from sal_trade.entry_journal import account_scope, begin_entry, finish_entry, reconcile_entries
from sal_trade.error_logger import log_error, log_warning
from sal_trade.trade_costs import estimate_trade_costs, estimate_net_outcomes

_LAST_MARKET_CLOSED_LOG: Dict[int, float] = {}


def reconcile_pending_entries(now, *, stale_pending_sec: float = 180.0):
    return reconcile_entries(mt5, now, stale_pending_sec=stale_pending_sec)


def normalize_stop_price(price, info, *, upward):
    price = float(price)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Stop price must be positive and finite")
    quantum = float(getattr(info, "trade_tick_size", 0) or 10 ** -info.digits)
    if not math.isfinite(quantum) or quantum <= 0:
        raise ValueError("Invalid symbol tick size")
    units = Decimal(str(price)) / Decimal(str(quantum))
    nearest = units.to_integral_value(rounding=ROUND_HALF_EVEN)
    if abs(units - nearest) <= Decimal("1e-8"):
        units = nearest
    result = units.to_integral_value(
        rounding=ROUND_CEILING if upward else ROUND_FLOOR) * Decimal(str(quantum))
    value = float(result)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Normalized stop price must remain positive")
    return value


def validate_stop_distance(info, tick, direction, sl, tp=0, *, modifying=False, old_sl=0):
    point = float(getattr(info, "point", 0) or 10 ** -info.digits)
    stops = float(getattr(info, "trade_stops_level", 0) or 0) * point
    freeze = float(getattr(info, "trade_freeze_level", 0) or 0) * point if modifying else 0
    quote = float(tick.bid if direction == "BUY" else tick.ask)
    if not all(math.isfinite(v) and v >= 0 for v in (stops, freeze)) or not math.isfinite(quote) or quote <= 0:
        raise ValueError("Invalid broker stop constraints or quote")
    if modifying and freeze and old_sl and abs(quote - old_sl) <= freeze + point * 1e-6:
        raise ValueError("Existing stop is inside broker freeze level")
    distances = [quote - sl if direction == "BUY" else sl - quote]
    if tp:
        distances.append(tp - quote if direction == "BUY" else quote - tp)
    for distance in distances:
        if distance <= 0 or distance + point * 1e-6 < stops:
            raise ValueError("Stop/target violates broker stops level")
        if modifying and freeze and distance <= freeze + point * 1e-6:
            raise ValueError("Stop/target is inside broker freeze level")


def find_cost_covering_stop(pos, info, total_cost, slippage_points):
    """Find the nearest cost-covering grid price using broker monetary outcomes."""
    if not math.isfinite(total_cost) or total_cost < 0:
        raise ValueError("Invalid monetary BEP cost")
    sign = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
    point = float(info.point)
    quantum = float(getattr(info, "trade_tick_size", 0) or point)
    if not all(math.isfinite(v) and v > 0 for v in (point, quantum, pos.price_current, pos.price_open)):
        raise ValueError("Invalid BEP prices or symbol precision")
    # In MT5, entry spread is already paid in pos.price_open (BUY enters on Ask, exits on Bid;
    # SELL enters on Bid, exits on Ask). Starting at price_open avoids double-charging spread.
    base = normalize_stop_price(pos.price_open, info, upward=sign == 1)
    distance = sign * (Decimal(str(pos.price_current)) - Decimal(str(base))) / Decimal(str(quantum))
    max_steps = int(distance.to_integral_value(rounding=ROUND_CEILING)) - 1
    if max_steps < 0:
        raise ValueError("Current quote has insufficient room for monetary BEP")

    def candidate(steps):
        return float(Decimal(str(base)) + sign * steps * Decimal(str(quantum)))

    def profit_at(stop):
        adverse_exit = stop - sign * slippage_points * point
        if adverse_exit <= 0 or not math.isfinite(adverse_exit):
            raise ValueError("Invalid adverse BEP exit")
        profit = mt5.order_calc_profit(pos.type, pos.symbol, pos.volume, pos.price_open, adverse_exit)
        if profit is None or not math.isfinite(profit):
            raise ValueError("Cannot verify monetary BEP outcome")
        return float(profit)

    low_profit = profit_at(base)
    if low_profit >= total_cost:
        return base
    high_profit = profit_at(candidate(max_steps))
    if high_profit < total_cost or high_profit <= low_profit:
        raise ValueError("Current quote cannot cover monetary BEP costs")
    low, high = 0, max_steps
    for _ in range(64):
        if high - low <= 1:
            break
        middle = (low + high) // 2
        if profit_at(candidate(middle)) >= total_cost:
            high = middle
        else:
            low = middle
    if high - low > 1:
        raise ValueError("BEP grid search exceeds precision bounds")
    stop = candidate(high)
    if profit_at(stop) < total_cost:
        raise ValueError("Monetary BEP could not be verified")
    return stop


def get_filling_type(symbol_info) -> int:
    """Determines appropriate filling type for broker symbol."""
    filling = symbol_info.filling_mode
    # In MT5 filling_mode bitmask: Bit 1 (2) = IOC support, Bit 0 (1) = FOK support
    if filling & 2:
        return mt5.ORDER_FILLING_IOC
    elif filling & 1:
        return mt5.ORDER_FILLING_FOK
    return mt5.ORDER_FILLING_RETURN


def execute_order(symbol: str, direction: str, volume: float, sl: float, tp: float, comment: str = "FreqTrade-MT5", *, signal_price: Optional[float] = None, setup_info: Optional[dict] = None) -> Dict[str, Any]:
    """
    Executes instant market order with broker-side Stop Loss and Take Profit.
    """
    entry_signal = (setup_info or {}).get("entry_signal")
    if not ensure_mt5_connected():
        return {"success": False, "error": "MT5 not connected", "retryable_pre_send": True}

    resolved = resolve_symbol(symbol)
    if not resolved:
        return {"success": False, "error": f"Symbol {symbol} cannot be resolved in MT5"}

    info = mt5.symbol_info(resolved)
    if not info:
        return {"success": False, "error": f"Failed to get info for {resolved}", "retryable_pre_send": True}

    if not info.visible:
        mt5.symbol_select(resolved, True)

    if not is_market_open(resolved):
        return {"success": False, "error": f"Market closed untuk {resolved}"}

    tick = mt5.symbol_info_tick(resolved)
    if not tick:
        return {"success": False, "error": f"No live tick for {resolved}", "retryable_pre_send": True}

    cfg = load_config()
    if cfg.get("strategy_mode") == "quant_trend" and retest.enabled(cfg):
        ai = (setup_info or {}).get("ai_filter") or {}
        if (not entry_signal or not entry_signal.get("trigger_time")
                or entry_signal["trigger_time"] != setup_info.get("trigger_time")
                or entry_signal.get("direction") != direction.upper()
                or not retest.confirmed(ai, cfg)):
            return {"success": False, "error": "Retest M5 atau konfirmasi AI tidak tersedia",
                    "reason_code": "RETEST_REQUIRED"}
    magic = cfg.get("mt5", {}).get("magic", 777888)
    deviation = cfg.get("mt5", {}).get("deviation", 20)
    filling = get_filling_type(info)

    direction = direction.upper()
    if direction not in ("BUY", "SELL"):
        return {"success": False, "error": "Direction must be BUY or SELL"}
    if direction == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid

    try:
        volume = float(volume)
        sl, tp = float(sl), float(tp)
        step, minimum, maximum = map(float, (info.volume_step, info.volume_min, info.volume_max))
        if not all(math.isfinite(v) and v > 0 for v in (volume, step, minimum, maximum)):
            raise ValueError("Volume or broker lot limits are invalid")
        if not minimum <= volume <= maximum:
            raise ValueError("Requested volume is outside broker lot limits")
        step_decimal = Decimal(str(step))
        vol = float((Decimal(str(volume)) / step_decimal).to_integral_value(
            rounding=ROUND_DOWN
        ) * step_decimal)
        if vol < minimum:
            raise ValueError("Rounded volume is below broker minimum")

        point = float(getattr(info, "point", 0) or 10 ** -info.digits)
        stops = float(getattr(info, "trade_stops_level", 0) or 0) * point
        quote = float(tick.bid if direction == "BUY" else tick.ask)
        sized_sl = sl

        # v4.0.0 Stale-SL Drift Guard & Re-Anchor for automated engine orders:
        # Strategy SL/TP are computed on the last closed bar's close. If live fill price
        # drifted significantly before order_send, reject excessive drift (> max_entry_drift_r)
        # or re-anchor SL/TP distances cleanly around the live fill price so stops never shrink
        # below ATR/min_sl and planned RR never distorts (fixes live RR=4.43 / RR=1.07 bug).
        if setup_info is not None and signal_price is not None:
            try:
                sig_p = float(signal_price)
            except (TypeError, ValueError):
                sig_p = 0.0
            if math.isfinite(sig_p) and sig_p > 0:
                sign_dir = 1.0 if direction == "BUY" else -1.0
                planned_sl_dist = sign_dir * (sig_p - sl)
                planned_tp_dist = sign_dir * (tp - sig_p)
                if planned_sl_dist > 0 and planned_tp_dist > 0:
                    drift_r = abs(price - sig_p) / planned_sl_dist
                    max_drift_r = float(cfg.get("max_entry_drift_r", 0.35))
                    if max_drift_r > 0 and drift_r > max_drift_r:
                        return {
                            "success": False,
                            "reason_code": "PRICE_DRIFT",
                            "error": (
                                f"Live price drifted {drift_r:.2f}R from signal candle "
                                f"(max {max_drift_r:.2f}R); stale entry rejected"
                            ),
                        }
                    if cfg.get("reanchor_stops_on_fill", True):
                        sl = price - sign_dir * planned_sl_dist
                        tp = price + sign_dir * planned_tp_dist

        # Dynamic stops level enforcement for automated engine orders
        if setup_info is not None and stops > 0:
            safe_cushion = max(stops * 1.20, stops + 5 * point)
            fallback_rr = 2.00 if "BTC" in resolved.upper() or "ETH" in resolved.upper() or "SOL" in resolved.upper() else 1.80
            raw_rr = setup_info.get("risk_reward_ratio")
            target_rr = float(fallback_rr if raw_rr is None else raw_rr)
            if direction == "BUY":
                if quote - sl < safe_cushion:
                    sl = quote - safe_cushion
                    if tp:
                        sl_dist = price - sl
                        tp = max(tp, price + sl_dist * target_rr, quote + safe_cushion)
                elif tp and tp - quote < safe_cushion:
                    tp = quote + safe_cushion
            else:
                if sl - quote < safe_cushion:
                    sl = quote + safe_cushion
                    if tp:
                        sl_dist = sl - price
                        tp = min(tp, price - sl_dist * target_rr, quote - safe_cushion)
                elif tp and quote - tp < safe_cushion:
                    tp = quote - safe_cushion

        sl = normalize_stop_price(sl, info, upward=direction == "BUY")
        tp = normalize_stop_price(tp, info, upward=direction == "SELL")
        validate_stop_distance(info, tick, direction, sl, tp)

        # The lot was sized on the strategy entry/SL. If spread, drift, or broker cushion
        # widened the actual stop distance, shrink the lot proportionally so risk stays capped.
        if entry_signal:
            spread_limit = float((cfg.get("quant_trend") or {}).get("max_spread_to_sl", 0.25))
            live_spread = float(tick.ask) - float(tick.bid)
            if not math.isfinite(live_spread) or live_spread < 0:
                return {"success": False, "error": "Invalid live spread", "retryable_pre_send": True}
            if spread_limit > 0 and live_spread > spread_limit * abs(price - sl):
                return {"success": False, "error": "Live spread exceeds limit against final stop",
                        "reason_code": "SPREAD_TOO_WIDE"}
        if setup_info is not None and not entry_signal:
            ref_price = price
            if signal_price is not None:
                try:
                    sp = float(signal_price)
                    if math.isfinite(sp) and sp > 0:
                        ref_price = sp
                except (TypeError, ValueError):
                    pass
            sized_dist = abs(ref_price - sized_sl)
            final_dist = abs(price - sl)
            if sized_dist > 0 and final_dist > sized_dist * (1 + 1e-6):
                scaled = float((Decimal(str(vol * sized_dist / final_dist)) / step_decimal)
                               .to_integral_value(rounding=ROUND_DOWN) * step_decimal)
                if scaled < minimum:
                    dyn_cfg = cfg.get("dynamic_lot_sizing", {})
                    if dyn_cfg.get("hard_risk_pct_cap", False):
                        raise ValueError(f"Scaled volume below broker minimum {minimum} under strict equity risk cap")
                    raw_max = dyn_cfg.get("max_risk_usc")
                    if raw_max is None:
                        raw_max = cfg.get("max_loss_per_trade_usc", 25.0)
                    max_risk = float(25.0 if raw_max is None else raw_max)
                    min_loss = mt5.order_calc_profit(order_type, resolved, minimum, price, sl)
                    if min_loss is not None and math.isfinite(min_loss) and abs(min_loss) > max_risk + 1e-9:
                        raise ValueError(f"Minimum lot {minimum} risks {abs(min_loss):.2f} USC > max_risk_usc {max_risk:.2f}")
                    vol = minimum
                else:
                    vol = scaled
    except (TypeError, ValueError, ArithmeticError) as err:
        return {"success": False, "error": str(err)}

    if entry_signal and cfg.get("dynamic_lot_sizing", {}).get("enabled"):
        state = sync_risk_status()
        if state.get("halted") or not state.get("data_available", False):
            return {"success": False, "risk_rejected": True,
                    "error": state.get("halt_reason") or state.get("data_error") or "Risk data unavailable"}
        vol = calculate_dynamic_lot(
            resolved, direction, price, sl, config=cfg, setup_info=setup_info,
            available_budget_usc=state.get("available_entry_budget_usc"), symbol_info=info,
        )
        if not vol:
            sizing = setup_info.get("lot_sizing", {})
            return {"success": False, "risk_rejected": True,
                    "reason_code": sizing.get("code"),
                    "retryable_pre_send": sizing.get("code") == "SIZING_DATA_UNAVAILABLE",
                    "error": sizing.get("reason") or "No admissible lot at the final broker price"}

    allowed, reason, risk_info = validate_order(
        resolved, direction, vol, price, sl, tp, require_broker_pricing=True, setup_info=setup_info
    )
    if not allowed:
        return {"success": False, "error": reason, "risk_rejected": True}

    if entry_signal:
        from sal_trade.mt5_client import get_ohlcv, get_recent_loss_closes, bot_magics
        from sal_trade.protections import protection_status
        from sal_trade.engine import effective_exposure_direction, get_symbol_cluster

        magics = bot_magics(cfg)
        loss_cd = int(cfg.get("loss_cooldown_sec", 900))
        if loss_cd > 0:
            losses = get_recent_loss_closes(magics, lookback_sec=max(loss_cd, 60))
            if resolved in losses and losses[resolved] < loss_cd:
                return {"success": False, "risk_rejected": True, "reason_code": "SKIPPED_LOSS_COOLDOWN",
                        "error": f"Loss cooldown active for {resolved}"}
        prot = protection_status(cfg, magics, [resolved])
        if prot.get("global_pause"):
            return {"success": False, "risk_rejected": True, "reason_code": "BLOCKED_PROTECTION",
                    "error": prot["global_pause"]}
        if resolved in prot.get("paused_symbols", {}):
            return {"success": False, "risk_rejected": True, "reason_code": "SKIPPED_PROTECTION",
                    "error": prot["paused_symbols"][resolved]}
        open_pos = get_open_positions(magics=magics)
        if any(p.get("symbol") == resolved for p in open_pos):
            return {"success": False, "risk_rejected": True, "reason_code": "POSITION_OPEN",
                    "error": f"Position already open for {resolved}"}
        max_trades = int(cfg.get("max_open_trades", 0) or 0)
        if max_trades > 0 and len(open_pos) >= max_trades:
            return {"success": False, "risk_rejected": True, "reason_code": "CAPACITY_FULL",
                    "error": f"Max open trades ({max_trades}) reached"}
        same_cap = int(cfg.get("max_same_direction_positions") or 0)
        cluster_cap = int(cfg.get("max_positions_per_cluster") or 0)
        if same_cap > 0 or cluster_cap > 0:
            eff_dir = effective_exposure_direction(resolved, direction)
            if same_cap > 0 and sum(1 for p in open_pos if effective_exposure_direction(p.get("symbol", ""), p.get("direction", "BUY")) == eff_dir) >= same_cap:
                return {"success": False, "risk_rejected": True, "reason_code": "SKIPPED_EXPOSURE",
                        "error": f"Same-direction cap ({same_cap}) reached for {eff_dir}"}
            cl = get_symbol_cluster(resolved)
            if cluster_cap > 0 and sum(1 for p in open_pos if get_symbol_cluster(p.get("symbol", "")) == cl) >= cluster_cap:
                return {"success": False, "risk_rejected": True, "reason_code": "SKIPPED_CLUSTER",
                        "error": f"Cluster cap ({cluster_cap}) reached for {cl}"}

        bars = get_ohlcv(symbol, timeframe=entry_signal["timeframe"], count=1, closed_only=True)
        if bars is None or bars.empty:
            return {"success": False, "error": "Signal candle is unavailable or expired",
                    "reason_code": "CANDLE_EXPIRED"}
        bar_ts = pd.to_datetime(bars["date"].iloc[-1], utc=True, errors="coerce") if "date" in bars.columns else None
        sig_ts = pd.to_datetime(entry_signal["time"], utc=True, errors="coerce")
        same_bar = pd.notna(bar_ts) and pd.notna(sig_ts) and bar_ts == sig_ts
        if same_bar and entry_signal.get("trigger_time"):
            m5 = get_ohlcv(symbol, timeframe="5m", count=1, closed_only=True)
            trigger = pd.to_datetime(entry_signal["trigger_time"], utc=True, errors="coerce")
            last = (pd.to_datetime(m5["date"].iloc[-1], utc=True, errors="coerce")
                    if m5 is not None and not m5.empty and "date" in m5 else None)
            same_bar = (pd.notna(trigger) and trigger == last
                        and (trigger + pd.Timedelta(minutes=5)).floor("15min") == sig_ts + pd.Timedelta(minutes=15)
                        and trigger.timestamp() + 300 <= time.time() < trigger.timestamp() + 600
                        and entry_signal["expires_at"] <= trigger.timestamp() + 600)
        if not same_bar or time.time() >= entry_signal["expires_at"]:
            return {"success": False, "error": "Signal candle is unavailable or expired",
                    "reason_code": "CANDLE_EXPIRED"}

    safe_comment = str(comment)[:31]
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": resolved,
        "volume": vol,
        "type": order_type,
        "price": price,
        "sl": float(sl),
        "tp": float(tp),
        "deviation": deviation,
        "magic": magic,
        "comment": safe_comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling,
    }

    # Verify order parameters before sending
    check_result = mt5.order_check(request)
    if check_result is None or check_result.retcode != 0:
        err_msg = check_result.comment if check_result else f"Error {mt5.last_error()}"
        log_warning("broker.order_check", f"{resolved} check rejected: {err_msg}", extra={"direction": direction, "volume": vol})
        return {"success": False, "error": f"Order check rejected: {err_msg}",
                "retcode": check_result.retcode if check_result else None,
                "reason_code": "ORDER_CHECK_REJECTED", "retryable_pre_send": check_result is None}

    reference = None
    if entry_signal:
        try:
            if time.time() >= entry_signal["expires_at"]:
                return {"success": False, "error": "Signal candle expired before dispatch",
                        "reason_code": "CANDLE_EXPIRED"}
            reference = begin_entry(account_scope(mt5.account_info()), request, entry_signal, time.time())
            request["comment"] = reference
        except (OSError, ValueError, KeyError) as error:
            return {"success": False, "error": str(error), "reason_code": "ENTRY_JOURNAL_BLOCKED"}
    try:
        result = mt5.order_send(request)
    except Exception:
        if reference:
            return {"success": False, "pending": True, "reference": reference,
                    "error": "MT5 disconnected during order dispatch"}
        raise
    if result is None or result.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_DONE_PARTIAL):
        err_msg = result.comment if result else f"Error {mt5.last_error()}"
        log_error("broker.order_send", f"{resolved} send failed: {err_msg}", extra={"direction": direction, "volume": vol, "price": price})
        if reference:
            # Only explicit server refusals can close the journal without broker history.
            definite_rejections = {
                10004, 10006, 10007, 10013, 10014, 10015, 10016, 10017, 10018, 10019,
                10020, 10021, 10022, 10026, 10027, 10030, 10033, 10034, 10035, 10040,
                10042, 10043, 10044,
            }
            if result is None or result.retcode not in definite_rejections:
                return {"success": False, "pending": True, "reference": reference,
                        "error": f"Order result requires reconciliation: {err_msg}"}
            try:
                finish_entry(reference, "rejected", retcode=int(result.retcode))
            except OSError:
                return {"success": False, "pending": True, "reference": reference,
                        "error": "Could not persist broker rejection"}
        return {"success": False, "error": f"Order send failed: {err_msg}",
                "retcode": result.retcode if result else None}

    if reference:
        try:
            finish_entry(
                reference,
                "filled",
                ticket=int(getattr(result, "order", 0) or 0),
                deal=int(getattr(result, "deal", 0) or 0),
                volume=float(getattr(result, "volume", vol) or vol),
                retcode=int(result.retcode),
            )
        except (OSError, ValueError, TypeError, KeyError):
            log_warning("broker.entry_journal", f"{reference} filled but journal needs reconciliation")

    fill_risk = None
    fill_net_outcomes = None
    try:
        fill_profit = mt5.order_calc_profit(order_type, resolved, result.volume, result.price, sl)
        if fill_profit is not None and math.isfinite(fill_profit) and fill_profit < 0:
            fill_risk = -fill_profit
            if risk_info.get("costs_configured"):
                def fill_calculator(side, symbol_name, filled_volume, filled_entry, exit_price):
                    if exit_price == sl:
                        return fill_profit
                    return mt5.order_calc_profit(order_type, symbol_name, filled_volume, filled_entry, exit_price)
                fill_net_outcomes = estimate_net_outcomes(
                    cfg, resolved, direction, result.volume, result.price, sl, tp, info, fill_calculator)
    except Exception:
        log_warning("broker.fill_risk", "Fill risk unavailable; retained validated request estimate")

    projected_risk = risk_info.get("risk_usc") if isinstance(risk_info, dict) else None
    risk_limit_usc = risk_info.get("risk_limit_usc") if isinstance(risk_info, dict) else None
    actual_net_risk = fill_net_outcomes["risk_usc"] if fill_net_outcomes else fill_risk
    risk_limit_breached = bool(
        isinstance(risk_limit_usc, (int, float))
        and math.isfinite(risk_limit_usc)
        and isinstance(actual_net_risk, (int, float))
        and math.isfinite(actual_net_risk)
        and float(actual_net_risk) > float(risk_limit_usc) + 1e-9
    )
    risk_variance = None
    if (isinstance(projected_risk, (int, float)) and math.isfinite(projected_risk)
            and isinstance(actual_net_risk, (int, float)) and math.isfinite(actual_net_risk)):
        risk_variance = round(float(actual_net_risk) - float(projected_risk), 4)
        if abs(risk_variance) > max(0.25, 0.10 * float(projected_risk)):
            log_warning(
                "broker.risk_variance",
                f"{resolved} fill risk variance {risk_variance:+.4f} USC "
                f"(projected {float(projected_risk):.2f} -> actual {float(actual_net_risk):.2f})",
                extra={"symbol": resolved, "ticket": getattr(result, "order", None)},
            )
    if risk_limit_breached:
        log_error(
            "broker.risk_limit_breached",
            f"{resolved} post-fill actual risk {float(actual_net_risk):.2f} USC exceeds limit {float(risk_limit_usc):.2f} USC",
            extra={"symbol": resolved, "ticket": getattr(result, "order", None)},
        )

    return {
        "success": True,
        "reference": reference,
        "ticket": result.order,
        "deal": result.deal,
        "symbol": resolved,
        "direction": direction,
        "volume": result.volume,
        "partial_fill": result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL,
        "price": result.price,
        "requested_price": price,
        "signal_price": signal_price,
        "entry_slippage": (result.price - price) if direction == "BUY" else (price - result.price),
        "risk_reward_ratio": (
            abs(tp - result.price) / abs(result.price - sl)
            if (sl < result.price < tp if direction == "BUY" else tp < result.price < sl)
            else None
        ),
        "net_risk_reward_ratio": (fill_net_outcomes["risk_reward_ratio"] if fill_net_outcomes
                                  else risk_info.get("risk_reward_ratio")),
        "net_rr_basis": "actual_fill_estimate" if fill_net_outcomes else "validated_quote_before_fill",
        "projected_risk_usc": round(float(projected_risk), 4) if isinstance(projected_risk, (int, float)) and math.isfinite(projected_risk) else None,
        "fill_net_risk_usc": fill_net_outcomes["risk_usc"] if fill_net_outcomes else None,
        "risk_limit_usc": round(float(risk_limit_usc), 4) if isinstance(risk_limit_usc, (int, float)) and math.isfinite(risk_limit_usc) else None,
        "risk_limit_breached": risk_limit_breached,
        "risk_variance_usc": risk_variance,
        "risk_info": risk_info,
        "fill_risk_usc": fill_risk,
        "sl": sl,
        "tp": tp,
        "magic": magic,
        "time": time.time()
    }


def modify_position_bep(ticket: int) -> Dict[str, Any]:
    """
    Requests an estimated cost-covering stop; execution gaps can still cause loss.
    """
    if not ensure_mt5_connected():
        return {"success": False, "error": "MT5 not connected"}

    positions = mt5.positions_get(ticket=ticket)
    if not positions or len(positions) == 0:
        return {"success": False, "error": f"Position #{ticket} not found"}

    pos = positions[0]
    info = mt5.symbol_info(pos.symbol)
    if not info:
        return {"success": False, "error": f"Cannot get info for {pos.symbol}"}

    if pos.type == mt5.ORDER_TYPE_BUY:
        if pos.price_current <= pos.price_open:
            return {"success": False, "error": "Harga saat ini belum cukup jauh untuk digeser ke BEP"}
    else:  # SELL
        if pos.price_current >= pos.price_open:
            return {"success": False, "error": "Harga saat ini belum cukup jauh untuk digeser ke BEP"}

    try:
        cfg = load_config()
        # Missing entry cost configuration must not disable protective management.
        cfg = {**cfg, "trade_costs": {**cfg.get("trade_costs", {}), "require_configured": False}}
        costs = estimate_trade_costs(cfg, pos.symbol, pos.volume, closing_only=True)
        if not costs["configured"]:
            return {"success": False, "error": "Explicit cost reserves required for monetary BEP; existing stop retained",
                    "costs_configured": False, "protection_basis": "unknown_costs"}
        entry_cost = 0.0
        history_known = False
        try:
            deals = mt5.history_deals_get(position=getattr(pos, "identifier", pos.ticket))
            entries = [d for d in deals or () if d.entry == mt5.DEAL_ENTRY_IN]
            entry_volume = sum(float(d.volume) for d in entries)
            if entry_volume > 0:
                entry_cost = sum(max(0.0, -float(getattr(d, "commission", 0))
                                     - float(getattr(d, "fee", 0))) for d in entries)
                entry_cost *= float(pos.volume) / entry_volume
                history_known = True
        except Exception:
            log_warning("broker.bep_costs", "Entry deal costs unavailable; using configured reserve")
        # Avoid double-counting commission or swap: reserve remaining exit commission and max(accrued, expected) swap.
        remaining_comm = max(0.0, costs["commission_usc"] - entry_cost) if history_known else costs["commission_usc"]
        swap_reserve = max(costs["swap_usc"], max(0.0, -float(getattr(pos, "swap", 0))))
        total_cost = entry_cost + remaining_comm + swap_reserve
        sign = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
        new_sl = find_cost_covering_stop(pos, info, total_cost, costs["slippage_points"])
    except (TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "error": f"Cannot estimate BEP: {error}"}
    try:
        new_sl = normalize_stop_price(new_sl, info, upward=sign == 1)
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"success": False, "error": str(error)}
    if pos.sl and ((sign == 1 and new_sl <= pos.sl) or (sign == -1 and new_sl >= pos.sl)):
        result = {"success": True, "ticket": ticket, "symbol": pos.symbol,
                  "new_sl": pos.sl, "tp": pos.tp, "already_set": True}
    else:
        result = modify_position_sl(ticket, new_sl)
    result.update(costs_configured=costs["configured"], entry_costs_known=history_known,
                  estimated_cost_usc=total_cost, protection_basis="estimated_costs")
    return result

def modify_position_sl(ticket: int, new_sl: float) -> Dict[str, Any]:
    """
    Modifies Stop Loss of an open position to new_sl (used by Freqtrade Trailing Stop).
    """
    if not ensure_mt5_connected():
        return {"success": False, "error": "MT5 not connected"}

    positions = mt5.positions_get(ticket=ticket)
    if not positions or len(positions) == 0:
        return {"success": False, "error": f"Position #{ticket} not found"}

    pos = positions[0]
    info = mt5.symbol_info(pos.symbol)
    if not info:
        return {"success": False, "error": f"Cannot get info for {pos.symbol}"}

    try:
        target_sl = normalize_stop_price(new_sl, info, upward=pos.type == mt5.ORDER_TYPE_BUY)
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"success": False, "error": str(error)}
    new_sl = target_sl
    if pos.sl and target_sl == pos.sl:
        return {"success": True, "ticket": ticket, "symbol": pos.symbol,
                "new_sl": target_sl, "tp": pos.tp, "already_set": True}
    if pos.type == mt5.ORDER_TYPE_BUY:
        if new_sl <= pos.sl and pos.sl != 0:
            return {"success": False, "error": "New SL must be higher than current SL for BUY"}
        if pos.price_current <= new_sl:
            return {"success": False, "error": "Current price must be above new SL for BUY"}
        if pos.tp > 0 and new_sl >= pos.tp:
            return {"success": False, "error": "New SL cannot be at or above TP for BUY"}
    else:  # SELL
        if new_sl >= pos.sl and pos.sl != 0:
            return {"success": False, "error": "New SL must be lower than current SL for SELL"}
        if pos.price_current >= new_sl:
            return {"success": False, "error": "Current price must be below new SL for SELL"}
        if pos.tp > 0 and new_sl <= pos.tp:
            return {"success": False, "error": "New SL cannot be at or below TP for SELL"}

    tick = mt5.symbol_info_tick(pos.symbol)
    if tick is None:
        return {"success": False, "error": "Live tick unavailable for stop modification"}
    try:
        validate_stop_distance(info, tick, "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                               target_sl, float(pos.tp), modifying=True, old_sl=float(pos.sl))
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"success": False, "error": str(error)}

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": pos.ticket,
        "symbol": pos.symbol,
        "sl": target_sl,
        "tp": float(pos.tp),
    }

    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        # Gracefully handle TRADE_RETCODE_NO_CHANGES (10025) without polluting error.log
        if result and (result.retcode == 10025 or "no changes" in str(result.comment).lower()):
            return {
                "success": True,
                "ticket": ticket,
                "symbol": pos.symbol,
                "new_sl": target_sl,
                "tp": pos.tp,
                "already_set": True
            }
        err_msg = result.comment if result else f"Error {mt5.last_error()}"
        log_warning("broker.modify_sl", f"Ticket #{ticket} SL modify failed: {err_msg}", extra={"new_sl": new_sl})
        return {"success": False, "error": f"Gagal modifikasi SL: {err_msg}"}

    return {
        "success": True,
        "ticket": ticket,
        "symbol": pos.symbol,
        "new_sl": target_sl,
        "tp": pos.tp
    }


def close_position_by_ticket(ticket: int, comment: str = "FreqTrade-Close") -> Dict[str, Any]:
    """Closes an open position at market price with specified comment."""
    if not ensure_mt5_connected():
        return {"success": False, "error": "MT5 not connected"}

    positions = mt5.positions_get(ticket=ticket)
    if not positions or len(positions) == 0:
        return {"success": False, "error": f"Position #{ticket} not found"}

    pos = positions[0]
    info = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    if not info or not tick:
        return {"success": False, "error": f"Tick info unavailable for {pos.symbol}"}

    close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    filling = get_filling_type(info)

    safe_comment = str(comment)[:31]
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": pos.ticket,
        "symbol": pos.symbol,
        "volume": pos.volume,
        "type": close_type,
        "price": close_price,
        "deviation": max(int(load_config().get("mt5", {}).get("deviation", 20)), 50 if any(k in str(pos.symbol).upper() for k in ("BTC", "ETH", "XAU")) else 20),
        "magic": pos.magic,
        "comment": safe_comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling,
    }

    result = mt5.order_send(request)
    if result is None or result.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_DONE_PARTIAL):
        err_msg = result.comment if result else f"Error {mt5.last_error()}"
        now_ts = time.time()
        is_market_closed = "market closed" in str(err_msg).lower()
        if not is_market_closed or (now_ts - _LAST_MARKET_CLOSED_LOG.get(ticket, 0.0) >= 300.0):
            if is_market_closed:
                _LAST_MARKET_CLOSED_LOG[ticket] = now_ts
                log_warning("broker.close_position", f"Ticket #{ticket} close deferred: Pasar {pos.symbol} sedang tutup (Market closed)")
            else:
                log_error("broker.close_position", f"Ticket #{ticket} close failed: {err_msg}", extra={"symbol": pos.symbol})
        return {"success": False, "error": f"Gagal menutup posisi: {err_msg}"}

    reported_partial = result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL
    filled_vol = float(getattr(result, "volume", None) or (0.0 if reported_partial else pos.volume))
    remaining = max(Decimal("0"), Decimal(str(pos.volume)) - Decimal(str(filled_vol)))
    return {
        "success": True,
        "ticket": ticket,
        "symbol": pos.symbol,
        "price": result.price,
        "volume": filled_vol,
        "partial_fill": reported_partial or remaining > 0,
        "remaining_volume": float(remaining),
    }


def partial_close_position(ticket: int, ratio: float = 0.50, comment: str = "TP1-Partial") -> Dict[str, Any]:
    """Partially closes an open position at market price by a given ratio (e.g. 0.35 for 35%)."""
    if not ensure_mt5_connected():
        return {"success": False, "error": "MT5 not connected"}

    try:
        ratio_val = float(ratio)
    except (TypeError, ValueError):
        return {"success": False, "permanent": True, "error": "Invalid partial close ratio"}
    if not math.isfinite(ratio_val) or not (0.0 < ratio_val < 1.0):
        return {"success": False, "permanent": True, "error": f"Partial close ratio must be in (0, 1): {ratio}"}

    positions = mt5.positions_get(ticket=ticket)
    if not positions or len(positions) == 0:
        return {"success": False, "error": f"Position #{ticket} not found"}

    pos = positions[0]
    info = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    if not info or not tick:
        return {"success": False, "error": f"Tick info unavailable for {pos.symbol}"}

    try:
        step, minimum, maximum = map(float, (info.volume_step, info.volume_min, info.volume_max))
        current_vol = float(pos.volume)
    except (TypeError, ValueError):
        return {"success": False, "error": f"Invalid broker volume specification for {pos.symbol}"}
    if not all(math.isfinite(v) and v > 0 for v in (step, minimum, maximum, current_vol)):
        return {"success": False, "error": f"Invalid broker volume bounds for {pos.symbol}"}

    target_close = current_vol * ratio_val
    step_decimal = Decimal(str(step))
    close_vol = float((Decimal(str(target_close)) / step_decimal).to_integral_value(
        rounding=ROUND_DOWN
    ) * step_decimal)
    close_vol = min(close_vol, maximum)

    rem_vol = float(Decimal(str(current_vol)) - Decimal(str(close_vol)))
    # "permanent": retrying can never succeed (position too small to split).
    if close_vol < minimum:
        return {"success": False, "permanent": True,
                "error": f"Close volume {close_vol} is below broker minimum {minimum}"}
    if rem_vol < minimum:
        return {"success": False, "permanent": True,
                "error": f"Remaining volume {rem_vol} would be below broker minimum {minimum}"}

    close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    filling = get_filling_type(info)

    safe_comment = str(comment)[:31]
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": pos.ticket,
        "symbol": pos.symbol,
        "volume": close_vol,
        "type": close_type,
        "price": close_price,
        "deviation": max(int(load_config().get("mt5", {}).get("deviation", 20)), 50 if any(k in str(pos.symbol).upper() for k in ("BTC", "ETH", "XAU", "XAG", "OIL")) else 20),
        "magic": pos.magic,
        "comment": safe_comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling,
    }

    result = mt5.order_send(request)
    if result is None or result.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_DONE_PARTIAL):
        err_msg = result.comment if result else f"Error {mt5.last_error()}"
        now_ts = time.time()
        is_market_closed = "market closed" in str(err_msg).lower()
        if not is_market_closed or (now_ts - _LAST_MARKET_CLOSED_LOG.get(ticket, 0.0) >= 300.0):
            if is_market_closed:
                _LAST_MARKET_CLOSED_LOG[ticket] = now_ts
                log_warning("broker.partial_close", f"Ticket #{ticket} partial close deferred: Pasar {pos.symbol} sedang tutup (Market closed)")
            else:
                log_warning("broker.partial_close", f"Ticket #{ticket} partial close failed: {err_msg}", extra={"symbol": pos.symbol})
        return {"success": False, "error": f"Gagal partial close: {err_msg}"}

    reported_partial = result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL
    actual_closed = float(getattr(result, "volume", None) or (0.0 if reported_partial else close_vol))
    actual_rem = max(0.0, float(Decimal(str(current_vol)) - Decimal(str(actual_closed))))
    return {
        "success": True,
        "ticket": ticket,
        "symbol": pos.symbol,
        "closed_volume": actual_closed,
        "remaining_volume": actual_rem,
        "price": result.price,
        "partial_fill": reported_partial or actual_closed + 1e-9 < close_vol,
    }


def emergency_lockdown(*, manual: bool = True) -> Dict[str, Any]:
    """
    Emergency circuit breaker action:
    Halts bot state and closes all bot positions.
    """
    cfg = load_config()
    magic = cfg.get("mt5", {}).get("magic", 777888)
    
    errors = []
    try:
        state = load_risk_state()
    except Exception as error:
        state = {}
        errors.append(f"Risk state unavailable: {type(error).__name__}")
    state["halted"] = True
    if manual:
        state["halt_reason"] = "EMERGENCY LOCKDOWN DI-AKTIFKAN OLEH OPERATOR"
        state["halt_type"] = "manual"
    try:
        save_risk_state(state)
    except Exception as error:
        errors.append(f"Lockdown state persistence failed: {type(error).__name__}")

    try:
        positions = get_open_positions(magics=[magic, 959595])
    except Exception as error:
        positions = []
        errors.append(f"Cannot enumerate positions: {type(error).__name__}")
    closed_count = 0

    for p in positions:
        try:
            res = close_position_by_ticket(p["ticket"])
        except Exception as error:
            errors.append(f"Ticket #{p['ticket']}: {type(error).__name__}")
            continue
        if res.get("success") and res.get("partial_fill"):
            errors.append(f"Ticket #{p['ticket']}: penutupan sebagian, sisa {res['remaining_volume']:g} lot")
        elif res.get("success"):
            closed_count += 1
        else:
            errors.append(f"Ticket #{p['ticket']}: {res.get('error')}")

    return {
        "halted": True,
        "closed_count": closed_count,
        "errors": errors
    }
