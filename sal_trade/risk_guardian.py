"""
risk_guardian.py - Strict Risk Management & Circuit Breaker for Cent Accounts.
Enforces dynamic daily risk limit (base 100.0 USC) with profit cushion,
lot sizing constraints, and MT5 sync.
"""

import os
import json
import math
import threading
from sal_trade.position_sizing import (
    compute_risk_limits,
    determine_risk_tier as determine_risk_tier,
    dynamic_risk_cap,
    equity_risk_cap,
    size_dynamic_volume,
)
from sal_trade.runtime import atomic_json, day_window, MT5DataError
from sal_trade.trade_costs import estimate_trade_costs, estimate_net_outcomes, estimate_net_stop_loss
from sal_trade.daily_baseline import BASELINE_PATH, account_scope, read_baseline
from sal_trade.flat_recovery import create_recovery, validate_recovery, control_pnl
from typing import Dict, Any, Tuple, Optional, List
import MetaTrader5 as mt5

from sal_trade.mt5_client import (
    load_config, get_account_summary, get_open_positions,
    get_today_deals_profit, get_day_start_position_ids, get_day_start_position_volumes,
    ensure_mt5_connected, idr_rate
)

STATE_PATH = os.path.join(os.path.dirname(__file__), "risk_state.json")
_STATE_LOCK = threading.RLock()
_DAILY_PROFIT_LOG_TS: Dict[str, Any] = {"ts": 0.0, "date": None, "halted": None, "floor": None}


def _daily_limit(config):
    try:
        value = float(config.get("max_daily_loss_usc", 100.0))
    except (TypeError, ValueError, OverflowError) as error:
        raise MT5DataError("Invalid daily loss limit") from error
    if not math.isfinite(value) or value <= 0:
        raise MT5DataError("Daily loss limit must be positive and finite")
    return value


def _persist_status(state):
    try:
        save_risk_state(state)
    except (OSError, ValueError, TypeError) as error:
        state.update(data_available=False, available_entry_budget_usc=0.0,
                     persistence_error=str(error))
    return state


def load_risk_state(*, persist: bool = True) -> Dict[str, Any]:
    cfg = load_config()
    today_str = day_window(cfg)[2]
    config_error = None
    try:
        base_daily_loss = _daily_limit(cfg)
    except MT5DataError as error:
        base_daily_loss, config_error = 100.0, str(error)
    default_state = {
        "date": today_str,
        "budget_day_wib": today_str,
        "daily_timezone": cfg.get("daily_timezone", "Asia/Jakarta"),
        "halted": False,
        "block_new_entries": False,
        "liquidation_required": False,
        "halt_reason": None,
        "halt_type": None,
        "initial_halt_type": None,
        "initial_halt_reason": None,
        "halt_escalated": False,
        "halt_escalated_at_utc": None,
        "trades_count": 0,
        "base_daily_loss_usc": base_daily_loss,
        "profit_buffer_usc": 0.0,
        "effective_daily_loss_limit_usc": base_daily_loss,
        "daily_loss_limit_usc": base_daily_loss,
        "realized_pnl_usc": 0.0,
        "floating_pnl_usc": 0.0,
        "total_pnl_usc": 0.0,
        "remaining_budget_usc": base_daily_loss,
        "daily_baseline_available": False,
        "daily_baseline_status": "pending",
        "baseline_scope": None,
        "day_start_floating_usc": None,
        "daily_pnl_usc": None,
        "risk_accounting_basis": "unavailable",
        "risk_basis_available": False,
        "risk_pnl_usc": None,
        "flat_recovery": None,
        "realized_pnl_offset": 0.0,
        "daily_peak_pnl_usc": 0.0,
        "profit_lock_floor_usc": None,
        "profit_lock_triggered": False,
    }
    if config_error:
        default_state.update(halted=True, block_new_entries=True, halt_type="config_error", halt_reason=config_error)

    if os.path.exists(STATE_PATH):
        try:
            with _STATE_LOCK, open(STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("Invalid risk state")
                if data.get("halted") and not data.get("halt_type"):
                    data["halt_type"] = "manual"
                if data.get("halted"):
                    data.setdefault("block_new_entries", True)
                    if data.get("halt_type") in ("daily_loss", "manual"):
                        data["liquidation_required"] = True
                if data.get("date") == today_str:
                    for k, v in default_state.items():
                        if k not in data:
                            data[k] = v
                    data["budget_day_wib"] = today_str
                    data["daily_timezone"] = cfg.get("daily_timezone", "Asia/Jakarta")
                    if config_error and not data.get("halted"):
                        data.update(halted=True, block_new_entries=True, halt_type="config_error", halt_reason=config_error)
                    if data.get("halted") and data.get("halt_type") in ("daily_loss", "manual"):
                        data["liquidation_required"] = True
                        data["block_new_entries"] = True
                    return data
                if data.get("halted") and data.get("halt_type") not in ("daily_loss", "daily_profit_lock", "config_error", "risk_breach"):
                    is_manual = data.get("halt_type", "manual") == "manual"
                    default_state.update(
                        halted=True,
                        block_new_entries=True,
                        liquidation_required=bool(data.get("liquidation_required") or is_manual),
                        halt_type=data.get("halt_type", "manual"),
                        halt_reason=data.get("halt_reason"),
                        initial_halt_type=data.get("initial_halt_type"),
                        initial_halt_reason=data.get("initial_halt_reason"),
                        halt_escalated=bool(data.get("halt_escalated", False)),
                        halt_escalated_at_utc=data.get("halt_escalated_at_utc"),
                    )
        except (ValueError, TypeError, OSError):
            default_state.update(halted=True, block_new_entries=True, halt_type="state_error",
                                 halt_reason="Risk state unreadable; manual recovery required")

    if persist:
        try:
            save_risk_state(default_state)
        except OSError:
            pass
    return default_state



def save_risk_state(state: Dict[str, Any]):
    with _STATE_LOCK:
        atomic_json(STATE_PATH, state)


def calculate_dynamic_lot(
    symbol: str,
    direction: str,
    entry: float,
    sl: float,
    *,
    config: Optional[dict] = None,
    account_equity: Optional[float] = None,
    setup_info: Optional[dict] = None,
    available_budget_usc: Optional[float] = None,
    symbol_info: Any = None,
    max_volume: Optional[float] = None,
) -> float:
    """Calculate dynamic volume from MT5 pricing, including adverse exit costs."""
    cfg = config if config is not None else load_config()
    if not cfg.get("dynamic_lot_sizing", {}).get("enabled", False):
        return cfg.get("fixed_lots", {}).get(symbol, 0.01)
    details = setup_info if isinstance(setup_info, dict) else {}
    try:
        if not ensure_mt5_connected():
            raise MT5DataError("Koneksi MT5 tidak tersedia untuk menghitung lot")
        if account_equity is None:
            acc = get_account_summary()
            account_equity = float(acc.get("equity") or 0.0)
        info = symbol_info if symbol_info is not None else mt5.symbol_info(symbol)

        def net_loss(volume):
            def calc_profit(side, market_symbol, lots, start, end):
                order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
                return mt5.order_calc_profit(order_type, market_symbol, lots, start, end)
            return estimate_net_stop_loss(cfg, symbol, direction, volume, entry, sl, info, calc_profit)["risk_usc"]

        volume = size_dynamic_volume(cfg, details, account_equity, info, net_loss,
                                     available_budget_usc=available_budget_usc, max_volume=max_volume)
        if volume > 0:
            return volume
    except Exception as error:
        details["lot_sizing"] = {"code": "SIZING_DATA_UNAVAILABLE", "reason": str(error)}
    from sal_trade.error_logger import log_warning
    log_warning("risk.dynamic_lot", f"{symbol}: {details['lot_sizing']['reason']}")
    return 0.0


def get_symbol_lot(
    symbol: str,
    *,
    entry: Optional[float] = None,
    sl: Optional[float] = None,
    direction: Optional[str] = None,
    setup_info: Optional[dict] = None,
    available_budget_usc: Optional[float] = None,
) -> float:
    """Returns safe lot size for Cent account (dynamic compounding or fixed)."""
    cfg = load_config()
    if cfg.get("dynamic_lot_sizing", {}).get("enabled", False) and entry is not None and sl is not None and direction is not None:
        return calculate_dynamic_lot(symbol, direction, entry, sl, config=cfg, setup_info=setup_info,
                                     available_budget_usc=available_budget_usc)
    fixed_lots = cfg.get("fixed_lots", {})
    return fixed_lots.get(symbol, 0.01)


def calculate_trade_risk(symbol: str, direction: str, volume: float, entry: float, sl: float) -> float:
    """
    Calculates estimated loss in USC if SL is hit.
    Uses MT5 order_calc_profit for broker-precise arithmetic.
    Falls back to asset-class contract sizing if offline.
    """
    ensure_mt5_connected()
    side_upper = str(direction).upper()
    if (side_upper == "BUY" and sl >= entry) or (side_upper == "SELL" and sl <= entry):
        return 0.0
    order_type = mt5.ORDER_TYPE_BUY if side_upper == "BUY" else mt5.ORDER_TYPE_SELL
    
    # Calculate profit if price moves from entry to SL (which is a negative number)
    loss = mt5.order_calc_profit(order_type, symbol, volume, entry, sl)
    if loss is not None and math.isfinite(loss) and loss < 0 and abs(round(loss, 2)) > 0:
        return abs(round(loss, 2))
    
    # Precise asset-class fallback approximation for cent accounts
    price_diff = abs(entry - sl)
    sym_upper = symbol.upper()
    if any(coin in sym_upper for coin in ("BTC", "ETH", "SOL")):
        return abs(round(price_diff * volume * 1.0, 2))
    elif "XAU" in sym_upper:
        return abs(round(price_diff * volume * 100.0, 2))
    elif "XAG" in sym_upper:
        return abs(round(price_diff * volume * 5000.0, 2))
    elif "OIL" in sym_upper:
        return abs(round(price_diff * volume * 1000.0, 2))
    elif "USDJPY" in sym_upper:
        rate = max(float(sl), float(entry), 1.0)
        return abs(round(price_diff * volume * (100000.0 / rate), 2))
    elif "JPY" in sym_upper:
        usdjpy_rate = 155.0
        try:
            tick = mt5.symbol_info_tick("USDJPYc") or mt5.symbol_info_tick("USDJPY")
            if tick and getattr(tick, "bid", 0) > 0:
                usdjpy_rate = float(tick.bid)
        except Exception:
            pass
        return abs(round(price_diff * volume * (100000.0 / usdjpy_rate), 2))
    elif "USDCAD" in sym_upper:
        rate = max(float(sl), float(entry), 1.0)
        return abs(round(price_diff * volume * (100000.0 / rate), 2))
    else:  # Standard USD-quoted Forex Cent (EURUSD, GBPUSD, AUDUSD)
        return abs(round(price_diff * volume * 100000.0, 2))


def sync_risk_status() -> Dict[str, Any]:
    """
    Synchronizes real MT5 closed history and floating positions.
    Evaluates dynamic daily risk & profit cushion circuit breaker against base daily loss.
    """
    cfg = load_config()
    try:
        base_daily_loss = _daily_limit(cfg)
    except MT5DataError as error:
        state = load_risk_state()
        state.update(data_available=False, available_entry_budget_usc=0.0, data_error=str(error))
        return _persist_status(state)
    magic = cfg.get("mt5", {}).get("magic", 777888)
    
    state = load_risk_state()
    errors = []
    state.update(data_available=False, pnl_data_available=False,
                 available_entry_budget_usc=0.0)
    raw_realized = None
    try:
        raw_realized = get_today_deals_profit(magics=[magic, 959595])
        positions = get_open_positions(magics=[magic, 959595])
        floating_pnl = sum(p["profit"] + p.get("swap", 0.0) for p in positions)
        if not all(math.isfinite(value) for value in (raw_realized, floating_pnl,
                                                       raw_realized + floating_pnl)):
            raise MT5DataError("Non-finite position/history PnL")
    except (MT5DataError, KeyError, TypeError, ValueError) as error:
        state["data_error"] = str(error)
        pnl_offset = float(state.get("realized_pnl_offset", 0.0) or 0.0)
        adj_realized = (raw_realized - pnl_offset) if isinstance(raw_realized, (int, float)) else None
        if (isinstance(adj_realized, (int, float)) and math.isfinite(adj_realized)
                and adj_realized <= -base_daily_loss):
            _escalate_daily_loss_halt(
                state,
                f"Observed realized daily loss exhausted the limit ({adj_realized:.2f} <= -{base_daily_loss:.2f} USC); position PnL unavailable",
            )
        return _persist_status(state)

    recovery_enabled = cfg.get("intraday_flat_recovery", False)
    if not isinstance(recovery_enabled, bool):
        errors.append("intraday_flat_recovery must be boolean")
        recovery_enabled = False

    strict_baseline = cfg.get("strict_midnight_baseline", True)
    if not strict_baseline:
        state["daily_baseline_available"] = True
        state["daily_baseline_status"] = "continuous_overnight"
        state["day_start_floating_usc"] = 0.0
        state["baseline_scope"] = account_scope(cfg, require_identity=False)
        state["risk_accounting_basis"] = "continuous_equity"
        state["risk_basis_available"] = True
        recovery = None
        can_start_recovery = False
        if "flat_recovery" in state:
            del state["flat_recovery"]
    else:
        recovery = None
        recovery_record_invalid = False
        if recovery_enabled and (state.get("flat_recovery") is not None
                                 or state.get("risk_accounting_basis") == "flat_cash_recovery"):
            try:
                recovery = validate_recovery(state["flat_recovery"], cfg)
                state.update(daily_baseline_available=False, daily_baseline_status="unavailable_overnight",
                             day_start_floating_usc=None)
            except (MT5DataError, ValueError, TypeError, OverflowError) as error:
                recovery_record_invalid = True
                errors.append(str(error))

        if state.get("daily_baseline_available", False):
            try:
                if state.get("daily_baseline_status") == "continuous_overnight":
                    raise MT5DataError("Continuous overnight status cannot bypass strict midnight baseline")
                if state.get("baseline_scope") != account_scope(cfg, require_identity=False):
                    raise MT5DataError("Daily baseline scope no longer matches configured account")
                if not math.isfinite(state.get("day_start_floating_usc")):
                    raise MT5DataError("Imported baseline floating is invalid")
            except (MT5DataError, ValueError, TypeError):
                state.update(daily_baseline_available=False, daily_baseline_status="unavailable_scope")
                # A migrated or changed scope is re-proven against current history.

        # Midnight floating is established by flat exposure or an exact statement,
        # never by treating the first post-midnight sample as the daily boundary.
        can_start_recovery = False
        if not state.get("daily_baseline_available", False) and recovery is None:
            try:
                carried = get_day_start_position_ids([magic, 959595], positions)
                state["overnight_position_ids"] = carried
                imported = read_baseline(cfg, BASELINE_PATH)
                if imported is not None:
                    if {p["position_id"] for p in imported["positions"]} != set(carried):
                        raise MT5DataError("Imported baseline does not cover exactly the carried position IDs")
                    volumes = get_day_start_position_volumes([magic, 959595], positions)
                    if set(volumes) != set(carried) or any(
                            not math.isclose(p["volume"], volumes[p["position_id"]], rel_tol=0, abs_tol=1e-8)
                            for p in imported["positions"]):
                        raise MT5DataError("Imported baseline volume differs from midnight position history")
                    state.update(daily_baseline_available=True, daily_baseline_status="imported_midnight",
                                 day_start_floating_usc=imported["floating_usc"],
                                 baseline_scope=imported["scope"], baseline_source=imported["source"],
                                 baseline_observed_at=imported["observed_at"])
                else:
                    state["daily_baseline_available"] = not carried
                    state["daily_baseline_status"] = "unavailable_overnight" if carried else "flat_midnight"
                    state["day_start_floating_usc"] = None if carried else 0.0
                    state["baseline_scope"] = account_scope(cfg, require_identity=False)
                    can_start_recovery = bool(carried)
            except (MT5DataError, KeyError, ValueError, TypeError, OverflowError) as error:
                state.update(daily_baseline_available=False, daily_baseline_status="unavailable_history")
                errors.append(str(error))
        if (recovery_enabled and recovery is None and not recovery_record_invalid
                and can_start_recovery and not errors and not positions and not state.get("halted")):
            try:
                all_positions = get_open_positions(magics=None)
                account = get_account_summary()
                confirmed_cash = get_today_deals_profit(magics=[magic, 959595])
                if (not isinstance(confirmed_cash, (int, float)) or not math.isfinite(confirmed_cash)
                        or not math.isclose(raw_realized, confirmed_cash, rel_tol=0, abs_tol=0.005)):
                    raise MT5DataError("Flat recovery cash changed during observation; retry with a consistent snapshot")
                pnl_offset_cur = float(state.get("realized_pnl_offset", 0.0) or 0.0)
                recovery = create_recovery(cfg, round(raw_realized - pnl_offset_cur, 2), account, all_positions)
                state["flat_recovery"] = recovery
            except (MT5DataError, ValueError, TypeError, OverflowError) as error:
                errors.append(str(error))
        if not state["daily_baseline_available"] and recovery is None:
            errors.append("Midnight equity baseline unavailable; entries blocked until a verified flat daily boundary")
    try:
        reserved_risk = calculate_reserved_risk(positions)
        if not math.isfinite(reserved_risk) or reserved_risk < 0:
            raise MT5DataError("Non-finite open risk reserve")
    except (MT5DataError, ValueError, TypeError, OverflowError) as error:
        reserved_risk = None
        errors.append(str(error))
    pnl_offset = float(state.get("realized_pnl_offset", 0.0) or 0.0)
    realized_pnl = round(raw_realized - pnl_offset, 2)
    state.update(pnl_data_available=True, reserved_risk_usc=reserved_risk)
    raw_total_pnl = round(realized_pnl + floating_pnl, 2)
    baseline_known = state["daily_baseline_available"]
    try:
        baseline_fl = state.get("day_start_floating_usc")
        fl_deduct = baseline_fl if (baseline_fl is not None) else 0.0
        total_pnl = (control_pnl(recovery, realized_pnl, floating_pnl) if recovery is not None else
                     round(raw_total_pnl - fl_deduct, 2)
                     if baseline_known else min(0.0, raw_total_pnl))
    except (MT5DataError, ValueError, TypeError, OverflowError) as error:
        state.update(data_available=False, data_error=str(error), available_entry_budget_usc=0.0)
        return _persist_status(state)
    if not math.isfinite(total_pnl):
        state.update(data_available=False, data_error="Non-finite baseline-adjusted daily PnL",
                     available_entry_budget_usc=0.0)
        return _persist_status(state)
    state["daily_pnl_usc"] = total_pnl if baseline_known else None
    basis_known = baseline_known or recovery is not None
    state["risk_accounting_basis"] = ("flat_cash_recovery" if recovery is not None else
                                      ("continuous_equity" if state.get("daily_baseline_status") == "continuous_overnight" else "midnight_equity") if baseline_known else "unavailable")
    state["risk_basis_available"] = basis_known
    state["risk_pnl_usc"] = total_pnl if basis_known else None
    state["raw_total_pnl_usc"] = raw_total_pnl
    state.update(data_available=not errors, data_error="; ".join(errors) or None)

    try:
        profit_credit = (control_pnl(recovery, realized_pnl, 0.0) if recovery is not None else
                         min(realized_pnl, total_pnl) if state["daily_baseline_status"] == "imported_midnight"
                         else realized_pnl)
    except (MT5DataError, ValueError, TypeError, OverflowError) as error:
        state.update(data_available=False, data_error=str(error), available_entry_budget_usc=0.0)
        return _persist_status(state)
    profit_buffer = round(max(0.0, profit_credit), 2) if basis_known else 0.0
    effective_daily_loss_limit = round(base_daily_loss + profit_buffer, 2)
    remaining_budget = round(base_daily_loss + total_pnl, 2)
    if not all(math.isfinite(value) for value in (effective_daily_loss_limit, remaining_budget)):
        state.update(data_available=False, data_error="Non-finite aggregate daily budget",
                     available_entry_budget_usc=0.0)
        return _persist_status(state)

    state["base_daily_loss_usc"] = base_daily_loss
    state["profit_buffer_usc"] = profit_buffer
    state["effective_daily_loss_limit_usc"] = effective_daily_loss_limit
    state["daily_loss_limit_usc"] = effective_daily_loss_limit
    state["realized_pnl_usc"] = round(realized_pnl, 2)
    state["floating_pnl_usc"] = round(floating_pnl, 2)
    state["total_pnl_usc"] = total_pnl
    state["remaining_budget_usc"] = remaining_budget

    # Circuit Breaker Evaluation
    # 1. Daily Profit Lock (ratcheting floor when intraday profit crosses configured tiers)
    _apply_daily_profit_lock(
        cfg, state, total_pnl, realized_pnl, floating_pnl,
        basis_known=basis_known, data_available=state["data_available"],
    )

    # 2. Daily Loss Limit ALWAYS overrides profit_lock (and any non-manual halt).
    if total_pnl <= -base_daily_loss:
        loss_reason = (
            f"Batas Rugi Harian ({base_daily_loss:.2f} USC) habis terpakai: "
            f"Total PnL {total_pnl:.2f} USC (Realized: {realized_pnl:+.2f} USC, Floating: {floating_pnl:+.2f} USC)"
        )
        triggered = _escalate_daily_loss_halt(state, loss_reason)
        if triggered:
            try:
                print(f"🛑 CIRCUIT BREAKER TRIGGERED: {state['halt_reason']}")
            except UnicodeEncodeError:
                print(f"[CIRCUIT BREAKER TRIGGERED] {state['halt_reason']}")

    # Maintain liquidation_required whenever halt_type is daily_loss or manual until reset/reconciled.
    if state.get("halted"):
        state["block_new_entries"] = True
        if state.get("halt_type") in ("daily_loss", "manual"):
            state["liquidation_required"] = True

    state["available_entry_budget_usc"] = _compute_entry_room(
        cfg, state, remaining_budget, total_pnl, reserved_risk,
    )

    _maybe_log_daily_profit(cfg, state)
    return _persist_status(state)


def _escalate_daily_loss_halt(state: Dict[str, Any], reason: str) -> bool:
    """Escalates to daily_loss liquidation regardless of prior profit-lock halt.

    Preserves manual halt_type while ensuring liquidation_required stays True.
    Returns True if state transitioned or escalated.
    """
    from datetime import datetime, timezone

    prev_type = state.get("halt_type")
    prev_reason = state.get("halt_reason")
    if prev_type == "manual":
        state["halted"] = True
        state["block_new_entries"] = True
        state["liquidation_required"] = True
        return False
    if prev_type == "daily_loss" and state.get("liquidation_required"):
        state["halted"] = True
        state["block_new_entries"] = True
        return False

    if prev_type and prev_type != "daily_loss":
        if not state.get("initial_halt_type"):
            state["initial_halt_type"] = prev_type
            state["initial_halt_reason"] = prev_reason
        state["halt_escalated"] = True
        state["halt_escalated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    elif not state.get("initial_halt_type"):
        state["initial_halt_type"] = "daily_loss"
        state["initial_halt_reason"] = reason

    state["halted"] = True
    state["block_new_entries"] = True
    state["liquidation_required"] = True
    state["halt_type"] = "daily_loss"
    state["halt_reason"] = reason
    return True


def _compute_entry_room(
    cfg: dict,
    state: Dict[str, Any],
    remaining_budget: float,
    total_pnl: float,
    reserved_risk: Optional[float],
) -> float:
    """Returns 0 whenever data is unreliable, entries are blocked, or bot is halted."""
    if (not state.get("data_available")
            or state.get("halted")
            or state.get("block_new_entries")
            or reserved_risk is None):
        return 0.0
    room = remaining_budget
    lock_cfg = (cfg or {}).get("daily_profit_lock") or {}
    floor = state.get("profit_lock_floor_usc")
    if (lock_cfg.get("limit_entry_to_floor_room", False)
            and isinstance(floor, (int, float))
            and math.isfinite(floor)):
        room = min(room, total_pnl - float(floor))
    return round(max(0.0, room - float(reserved_risk)), 2)


def halt_new_entries(reason: str, *, halt_type: str = "risk_breach") -> Dict[str, Any]:
    """Blocks new entries without forcing liquidation (used on post-fill risk breach)."""
    state = load_risk_state()
    if state.get("halt_type") in ("manual", "daily_loss"):
        return _persist_status(state)
    state.update(
        halted=True,
        block_new_entries=True,
        liquidation_required=False,
        halt_type=halt_type,
        halt_reason=reason,
        available_entry_budget_usc=0.0,
    )
    if not state.get("initial_halt_type"):
        state["initial_halt_type"] = halt_type
        state["initial_halt_reason"] = reason
    return _persist_status(state)


def _maybe_log_daily_profit(cfg: dict, state: Dict[str, Any]) -> None:
    """Persists today's daily profit snapshot cleanly without blocking or polluting test STATE_PATH."""
    if not state.get("data_available"):
        return
    import time as _time
    now = _time.time()
    cur_sig = (state.get("date"), bool(state.get("halted")), state.get("profit_lock_floor_usc"))
    prev_sig = (_DAILY_PROFIT_LOG_TS.get("date"), _DAILY_PROFIT_LOG_TS.get("halted"), _DAILY_PROFIT_LOG_TS.get("floor"))
    if cur_sig == prev_sig and (now - float(_DAILY_PROFIT_LOG_TS.get("ts") or 0.0)) < 60.0:
        return
    try:
        from sal_trade.telemetry_logger import record_daily_profit_snapshot
        from sal_trade.ai_filter import get_daily_ai_budget_status
        log_path = os.path.join(os.path.dirname(os.path.abspath(STATE_PATH)), "daily_profit_log.csv")
        rate = float((cfg.get("telegram") or {}).get("rate_usd_to_idr", 165.0) or 165.0)
        ai_b = get_daily_ai_budget_status(cfg)
        record_daily_profit_snapshot(state, ai_budget=ai_b, rate_idr=rate, path=log_path)
        _DAILY_PROFIT_LOG_TS.update({"ts": now, "date": cur_sig[0], "halted": cur_sig[1], "floor": cur_sig[2]})
    except Exception:
        pass


def _apply_daily_profit_lock(
    cfg: dict,
    state: Dict[str, Any],
    total_pnl: float,
    realized_pnl: float,
    floating_pnl: float,
    *,
    basis_known: bool,
    data_available: bool,
) -> None:
    """Ratchets intraday profit floor upward across tiers and halts new entries if pulled back to floor."""
    lock_cfg = (cfg or {}).get("daily_profit_lock") or {}
    if not lock_cfg.get("enabled", False) or not basis_known or not data_available:
        return
    raw_tiers = lock_cfg.get("tiers") or []
    tiers: List[Tuple[float, float]] = []
    for item in raw_tiers:
        if not isinstance(item, dict):
            continue
        try:
            trig = float(item["trigger_usc"])
            floor = float(item["lock_floor_usc"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(trig) and math.isfinite(floor) and trig > 0:
            tiers.append((trig, floor))
    if not tiers:
        return
    tiers.sort(key=lambda pair: pair[0])

    prev_peak = float(state.get("daily_peak_pnl_usc") or 0.0)
    peak = round(max(prev_peak, float(total_pnl), 0.0), 2)
    state["daily_peak_pnl_usc"] = peak

    prev_floor = state.get("profit_lock_floor_usc")
    new_floor = float(prev_floor) if isinstance(prev_floor, (int, float)) and math.isfinite(prev_floor) else None
    for trig, floor in tiers:
        if peak >= trig:
            new_floor = floor if new_floor is None else max(new_floor, floor)

    state["profit_lock_floor_usc"] = round(new_floor, 2) if new_floor is not None else None
    if new_floor is not None and total_pnl <= new_floor:
        state["profit_lock_triggered"] = True
        if not state.get("halted"):
            reason = (
                f"Kunci Profit Harian (+{new_floor:.2f} USC) tersentuh dari puncak +{peak:.2f} USC: "
                f"Total PnL {total_pnl:+.2f} USC (Realized {realized_pnl:+.2f}, Float {floating_pnl:+.2f})"
            )
            state["halted"] = True
            state["block_new_entries"] = True
            state["liquidation_required"] = False
            state["halt_type"] = "daily_profit_lock"
            state["halt_reason"] = reason
            state["initial_halt_type"] = state.get("initial_halt_type") or "daily_profit_lock"
            state["initial_halt_reason"] = state.get("initial_halt_reason") or reason
            try:
                print(f"🎯 DAILY PROFIT LOCK TRIGGERED: {state['halt_reason']}")
            except UnicodeEncodeError:
                print(f"[DAILY PROFIT LOCK TRIGGERED] {state['halt_reason']}")
    else:
        state["profit_lock_triggered"] = False


def validate_order(symbol: str, direction: str, volume: float, entry: float, sl: float, tp: float, *, require_broker_pricing: bool = False, setup_info: Optional[dict] = None) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Validates whether an order passes all risk limits before execution.
    Returns: (allowed: bool, reason: str, risk_info: dict)
    """
    direction = direction.upper()
    if direction not in ("BUY", "SELL"):
        return False, "Arah order harus BUY atau SELL", {}
    if not all(math.isfinite(value) and value > 0 for value in (volume, entry, sl, tp)):
        return False, "Volume dan harga harus positif serta finite", {}
    if direction == "BUY":
        valid_stops = sl < entry < tp
    else:
        valid_stops = tp < entry < sl
    if not valid_stops:
        return False, "SL/TP berada pada sisi yang salah terhadap harga eksekusi", {}

    cfg = load_config()
    min_rr = float(cfg.get("min_reward_risk", 1.25))
    if not math.isfinite(min_rr) or min_rr <= 0:
        return False, "Konfigurasi min_reward_risk tidak valid", {}
    actual_rr = abs(tp - entry) / abs(entry - sl)
    try:
        min_price_rr = float(cfg.get("min_price_reward_risk", min_rr * 0.90))
    except (TypeError, ValueError):
        return False, "Konfigurasi min_price_reward_risk tidak valid", {}
    if not math.isfinite(min_price_rr) or min_price_rr <= 0:
        return False, "Konfigurasi min_price_reward_risk tidak valid", {}
    if actual_rr + 1e-9 < min_price_rr:
        return False, f"RR aktual ({actual_rr:.3f}) di bawah minimum ({min_price_rr:.3f})", {}
    max_loss_per_trade = float(cfg.get("max_loss_per_trade_usc", 25.0))
    dynamic_cfg = cfg.get("dynamic_lot_sizing") or {}
    sizing = setup_info.get("lot_sizing") if isinstance(setup_info, dict) else None
    if dynamic_cfg.get("enabled") and isinstance(sizing, dict):
        try:
            max_loss_per_trade = dynamic_risk_cap(cfg, dynamic_cfg)
        except (TypeError, ValueError) as error:
            return False, str(error), {}
    max_open_trades = int(cfg.get("max_open_trades", 10))
    magic = cfg.get("mt5", {}).get("magic", 777888)

    state = sync_risk_status()
    if not state.get("data_available", True):
        return False, "Data MT5 belum tersedia; entry diblokir", {}

    # 1. Circuit Breaker Check
    if state.get("halted"):
        return False, f"Bot sedang di-LOCKDOWN: {state.get('halt_reason')}", {}

    # 2. Account Health Check
    acc = get_account_summary()
    if not acc.get("connected") or not acc.get("trade_allowed"):
        return False, "Koneksi MT5 tidak aktif atau trading tidak diizinkan", {}

    expected_currency = cfg.get("balance_currency")
    mt5_cfg = cfg.get("mt5", {})
    if expected_currency and acc.get("currency") != expected_currency:
        return False, "Mata uang akun MT5 tidak cocok dengan konfigurasi", {}
    for field in ("login", "server"):
        expected = mt5_cfg.get("expected_" + field)
        if expected is not None and str(acc.get(field)) != str(expected):
            return False, f"Akun MT5 tidak cocok: {field}", {}
    if not acc.get("algo_trading", True):
        return False, "Algo trading MT5 tidak diizinkan", {}
    if acc["free_margin"] < 10.0:  # Minimum 10 USC free margin
        return False, f"Margin bebas tidak cukup ({acc['free_margin']} USC)", {}

    if dynamic_cfg.get("hard_risk_pct_cap"):
        try:
            limits = compute_risk_limits(cfg, setup_info, acc.get("equity"))
            if not limits["ok"]:
                return False, limits["reason"], {}
            max_loss_per_trade = limits["hard_cap_usc"]
        except (KeyError, ValueError, TypeError, OverflowError):
            return False, "Batas risiko ekuitas tidak valid", {}

    # 3. Concurrent Trades Check
    open_positions = get_open_positions(magics=[magic, 959595])
    if len(open_positions) >= max_open_trades:
        return False, f"Maksimal posisi aktif ({max_open_trades}) telah tercapai", {}

    for pos in open_positions:
        if pos["symbol"] == symbol:
            return False, f"Sudah ada posisi terbuka untuk simbol {symbol} (Ticket #{pos['ticket']})", {}

    # 4. Per-Trade Risk Check
    if require_broker_pricing:
        try:
            outcomes = estimate_net_outcomes(
                cfg, symbol, direction, volume, entry, sl, tp, mt5.symbol_info(symbol),
                lambda side, sym, lot, start, end: mt5.order_calc_profit(
                    mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL,
                    sym, lot, start, end))
        except (ValueError, TypeError) as error:
            return False, f"Estimasi risiko bersih tidak tersedia: {error}", {}
        est_risk = outcomes["risk_usc"]
        actual_rr = outcomes["risk_reward_ratio"]
        try:
            min_net_rr = float(cfg.get("min_net_reward_risk", min_rr))
        except (TypeError, ValueError):
            return False, "Konfigurasi min_net_reward_risk tidak valid", {}
        if not math.isfinite(min_net_rr) or min_net_rr <= 0:
            return False, "Konfigurasi min_net_reward_risk tidak valid", {}
        if actual_rr + 1e-9 < min_net_rr:
            return False, f"RR bersih ({actual_rr:.3f}) di bawah minimum ({min_net_rr:.3f})", {}
    else:
        est_risk = calculate_trade_risk(symbol, direction, volume, entry, sl)
    if not math.isfinite(est_risk) or est_risk <= 0:
        return False, "Estimasi risiko order tidak valid", {}
    if not math.isfinite(max_loss_per_trade) or max_loss_per_trade <= 0:
        return False, "Konfigurasi batas risiko per trade tidak valid", {}
    if est_risk > max_loss_per_trade + 1e-9:
        return False, f"Risiko trade ({est_risk} USC) melebihi batas per trade ({max_loss_per_trade} USC)", {}

    # 5. Remaining Daily Risk Budget Check (Dynamic Risk & Profit Cushion)
    remaining_budget = state.get("available_entry_budget_usc", state.get("remaining_budget_usc", 0.0))
    if not math.isfinite(remaining_budget) or est_risk > remaining_budget + 1e-9:
        return False, f"Risiko trade ({est_risk} USC) melebihi sisa anggaran rugi harian ({remaining_budget:.2f} USC)", {}

    risk_info = {
        "risk_usc": est_risk,
        "risk_limit_usc": max_loss_per_trade,
        "risk_reward_ratio": actual_rr,
        "validated_entry_price": entry,
        "validated_volume": volume,
        "risk_idr": round(est_risk * idr_rate(cfg), 0),
        "balance_usc": acc["balance"],
        "equity_usc": acc["equity"],
        "base_daily_loss_usc": state.get("base_daily_loss_usc", 100.0),
        "profit_buffer_usc": state.get("profit_buffer_usc", 0.0),
        "effective_daily_loss_limit_usc": state.get("effective_daily_loss_limit_usc", 100.0),
        "remaining_budget_usc": round(float(state.get("remaining_budget_usc", remaining_budget)), 2),
        "open_trades_count": len(open_positions),
        "reserved_risk_usc": state.get("reserved_risk_usc", 0.0),
        "available_entry_budget_usc": round(float(remaining_budget), 2),
        "risk_tier": setup_info.get("risk_tier", "Standard") if isinstance(setup_info, dict) else "Standard"
    }

    if require_broker_pricing:
        risk_info.update(outcomes)
        risk_info["net_risk_reward_ratio"] = actual_rr
    if isinstance(sizing, dict):
        risk_info["lot_sizing"] = dict(sizing)
    return True, "Risk validation PASSED", risk_info



def calculate_reserved_risk(positions):
    reserved = 0.0
    cfg = load_config()
    for position in positions:
        sl = position.get("sl", 0)
        current = position.get("price_current", 0)
        if not all(math.isfinite(v) and v > 0 for v in (sl, current, position.get("volume", 0))):
            raise MT5DataError("Open position has no valid protective stop")
        side = mt5.ORDER_TYPE_BUY if position["direction"] == "BUY" else mt5.ORDER_TYPE_SELL
        if (side == mt5.ORDER_TYPE_BUY and sl >= current
                or side == mt5.ORDER_TYPE_SELL and sl <= current):
            raise MT5DataError("Open-position stop is already crossed; await broker reconciliation")
        try:
            costs = estimate_trade_costs(cfg, position["symbol"], position["volume"], closing_only=True)
        except ValueError as error:
            raise MT5DataError(str(error)) from error
        offset = 0.0
        if costs["slippage_points"]:
            info = mt5.symbol_info(position["symbol"])
            point = float(getattr(info, "point", 0) or 0)
            if not math.isfinite(point) or point <= 0:
                raise MT5DataError("Symbol point unavailable for open-risk slippage")
            offset = costs["slippage_points"] * point
        adverse_stop = sl - offset if side == mt5.ORDER_TYPE_BUY else sl + offset
        if not math.isfinite(adverse_stop) or adverse_stop <= 0:
            raise MT5DataError("Invalid adverse stop price for open-risk reserve")
        pnl = mt5.order_calc_profit(side, position["symbol"], position["volume"], current, adverse_stop)
        if pnl is None or not math.isfinite(pnl):
            raise MT5DataError("Cannot reserve open-position risk")
        accrued_neg_swap = max(0.0, -float(position.get("swap", 0.0) or 0.0))
        unaccrued_swap = max(0.0, float(costs.get("swap_usc", 0.0)) - accrued_neg_swap)
        closing_fixed = float(costs.get("commission_usc", 0.0)) + unaccrued_swap
        reserved += max(0.0, -pnl) + closing_fixed
        if not math.isfinite(reserved):
            raise MT5DataError("Non-finite aggregate open risk reserve")
    return reserved


def reconcile_overnight_baseline(cfg: Optional[dict] = None) -> bool:
    """
    Reconciles carried overnight positions ONLY right at midnight (<= 5 min drift)
    and ONLY when every carried position is still open at its exact midnight volume.
    Refuses to fabricate midnight timestamps for stale post-midnight PnL or partial closes.
    """
    cfg = cfg or load_config()
    magic = cfg.get("mt5", {}).get("magic", 777888)
    try:
        start_dt, now_dt, day_str = day_window(cfg)
        if abs((now_dt - start_dt).total_seconds()) > 300.0:
            return False
        positions = get_open_positions(magics=[magic, 959595])
        carried = get_day_start_position_ids([magic, 959595], positions)
        if not carried or not positions:
            return False
        volumes = get_day_start_position_volumes([magic, 959595], positions)
        by_id = {int(p.get("position_id", p["ticket"])): p for p in positions}
        if set(carried) != set(volumes) or not set(carried).issubset(set(by_id)):
            return False
        carried_positions = [by_id[pid] for pid in carried]
        if any(not math.isclose(float(p["volume"]), float(volumes[int(p.get("position_id", p["ticket"]))]),
                                rel_tol=0, abs_tol=1e-8) for p in carried_positions):
            return False
        carried_floating = round(
            sum(round(float(p["profit"]), 2) + round(float(p.get("swap", 0.0)), 2) for p in carried_positions),
            2,
        )
        auto_stmt = {
            "schema_version": 1,
            "scope": account_scope(cfg, require_identity=True),
            "date": day_str,
            "observed_at": start_dt.isoformat(),
            "basis": "position_profit_plus_swap",
            "source": "auto_overnight_reconciliation",
            "positions": [
                {
                    "position_id": int(p.get("position_id", p["ticket"])),
                    "volume": float(p["volume"]),
                    "profit_usc": round(float(p["profit"]), 2),
                    "swap_usc": round(float(p.get("swap", 0.0)), 2)
                }
                for p in carried_positions
            ],
            "floating_usc": carried_floating
        }
        from sal_trade.daily_baseline import import_baseline
        import_baseline(auto_stmt, cfg, BASELINE_PATH)
        return True
    except Exception as auto_err:
        from sal_trade.error_logger import log_warning
        log_warning("risk.auto_overnight_baseline", f"Auto baseline reconciliation failed: {auto_err}")
    return False


def reset_daily_risk(offset_loss: bool = False) -> Dict[str, Any]:
    """Clears a halt and re-syncs risk from MT5.

    offset_loss=False (resume/unlock): today's realized loss keeps counting, so a
    daily-loss halt re-triggers immediately if the limit is still exhausted.
    offset_loss=True (explicit full reset): today's realized PnL so far is
    excluded from the daily budget, giving a fresh base limit.
    """
    state = load_risk_state()
    state.update(
        halted=False,
        block_new_entries=False,
        liquidation_required=False,
        halt_type=None,
        halt_reason=None,
        initial_halt_type=None,
        initial_halt_reason=None,
        halt_escalated=False,
        halt_escalated_at_utc=None,
    )
    if offset_loss:
        state["daily_peak_pnl_usc"] = 0.0
        state["profit_lock_floor_usc"] = None
        state["profit_lock_triggered"] = False
    cfg = load_config()
    strict_baseline = cfg.get("strict_midnight_baseline", True)
    if not strict_baseline:
        # data_available / data_error are recomputed by sync_risk_status below.
        state.update(
            daily_baseline_available=True,
            daily_baseline_status="continuous_overnight",
            day_start_floating_usc=0.0,
            risk_accounting_basis="continuous_equity",
            risk_basis_available=True
        )
        if "flat_recovery" in state:
            del state["flat_recovery"]
    if offset_loss:
        magic = cfg.get("mt5", {}).get("magic", 777888)
        try:
            raw_realized = get_today_deals_profit(magics=[magic, 959595])
            if math.isfinite(raw_realized):
                if state.get("flat_recovery") is not None:
                    # Preserve flat_recovery immutability invariants and offset deficit via realized_pnl_offset.
                    rec = validate_recovery(state["flat_recovery"], cfg)
                    post_anchor = control_pnl(rec, raw_realized, 0.0)
                    state["realized_pnl_offset"] = round(min(post_anchor, 0.0), 2)
                elif (state.get("daily_baseline_status") == "imported_midnight"
                      and state.get("day_start_floating_usc") is not None):
                    fl_base = float(state["day_start_floating_usc"])
                    # Prevent forgiving more than net realized loss below midnight floating baseline.
                    net_loss_basis = raw_realized - fl_base
                    state["realized_pnl_offset"] = round(min(net_loss_basis, 0.0), 2)
                else:
                    # Only forgive losses; offsetting a profit would erase the profit buffer.
                    state["realized_pnl_offset"] = round(min(raw_realized, 0.0), 2)
        except Exception:
            pass
        if (cfg.get("symbol_probation") or {}).get("enabled", False):
            try:
                from sal_trade.probation import clear_symbol_probation
                clear_symbol_probation()
            except Exception:
                pass
    if strict_baseline:
        reconcile_overnight_baseline(cfg)
    save_risk_state(state)
    return sync_risk_status()
