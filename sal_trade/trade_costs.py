"""Explicit account-currency cost reserves; prices already include entry spread."""

import math


def estimate_trade_costs(cfg, symbol, volume, *, closing_only=False):
    volume = float(volume)
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("Invalid volume for cost estimate")
    root = cfg.get("trade_costs", {})
    if not isinstance(root, dict):
        raise ValueError("trade_costs must be an object")
    blocked = root.get("blocked_symbols", [])
    if not isinstance(blocked, list) or any(not isinstance(item, str) or not item.strip() for item in blocked):
        raise ValueError("trade_costs.blocked_symbols must contain symbol names")
    if symbol in blocked:
        raise ValueError(f"Cost profile for {symbol} blocked after unavailable current swap conversion; refresh estimates")
    defaults, symbols = root.get("default", {}), root.get("symbols", {})
    if not isinstance(defaults, dict) or not isinstance(symbols, dict):
        raise ValueError("trade_costs default/symbols must be objects")
    override = symbols.get(symbol, {})
    if not isinstance(override, dict):
        raise ValueError("Symbol trade costs must be an object")
    values = {**defaults, **override}
    allowed = {"commission_per_lot_usc", "expected_swap_per_lot_usc", "slippage_points"}
    if not isinstance(root.get("require_configured", False), bool):
        raise ValueError("trade_costs.require_configured must be boolean")
    configured = allowed <= set(values)
    if root.get("require_configured", False) and not configured:
        raise ValueError(f"Explicit commission, swap and slippage reserves required for {symbol}")
    if set(values) - allowed:
        raise ValueError("Unknown trade cost field")
    parsed = {}
    for key in allowed:
        raw_val = values.get(key, 0)
        if isinstance(raw_val, bool):
            raise ValueError(f"Invalid trade cost: {key}")
        value = float(raw_val)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid trade cost: {key}")
        parsed[key] = value
    # Brokers allocate commissions differently between entry and exit. Without
    # a verified remaining-fee schedule, reserve the complete roundtrip amount.
    commission = parsed["commission_per_lot_usc"] * volume
    swap = parsed["expected_swap_per_lot_usc"] * volume
    return {"commission_usc": commission, "swap_usc": swap,
            "total_fixed_usc": commission + swap,
            "slippage_points": parsed["slippage_points"],
            "configured": configured}


def _adverse_exit(direction, price, info, costs):
    sign = 1 if direction == "BUY" else -1
    point = float(getattr(info, "point", 0) or 0)
    if costs["slippage_points"] and (not math.isfinite(point) or point <= 0):
        raise ValueError("Symbol point is required for slippage reserve")
    offset = costs["slippage_points"] * point if costs["slippage_points"] else 0.0
    adverse_price = price - sign * offset
    if not math.isfinite(adverse_price) or adverse_price <= 0:
        raise ValueError("Adverse stop/target price must remain positive")
    return adverse_price


def _net_stop_loss(symbol, direction, volume, entry, sl, info, calc_profit, costs):
    side_upper = str(direction).upper()
    if side_upper not in ("BUY", "SELL"):
        raise ValueError("Direction must be BUY or SELL")
    if not all(math.isfinite(price) and price > 0 for price in (entry, sl)):
        raise ValueError("Entry and stop prices must be positive and finite")
    if not (sl < entry if side_upper == "BUY" else sl > entry):
        raise ValueError("Stop loss is on the wrong side of entry")
    adverse_sl = _adverse_exit(side_upper, sl, info, costs)
    stop_profit = calc_profit(side_upper, symbol, volume, entry, adverse_sl)
    if stop_profit is None or not math.isfinite(stop_profit) or stop_profit >= 0:
        raise ValueError("Cannot calculate adverse stop outcome")
    gross_risk = -stop_profit
    risk = gross_risk + costs["total_fixed_usc"]
    if not math.isfinite(risk):
        raise ValueError("Net stop loss must be finite")
    return {"gross_risk_usc": gross_risk, "cost_reserve_usc": costs["total_fixed_usc"],
            "risk_usc": risk, "costs_configured": costs["configured"],
            "slippage_reserve_points": costs["slippage_points"]}


def estimate_net_stop_loss(cfg, symbol, direction, volume, entry, sl, info, calc_profit):
    """Estimate loss at the stop with the same cost model used to validate an order."""
    costs = estimate_trade_costs(cfg, symbol, volume)
    return _net_stop_loss(symbol, direction, volume, entry, sl, info, calc_profit, costs)


def estimate_net_outcomes(cfg, symbol, direction, volume, entry, sl, tp, info, calc_profit):
    """Estimate net outcomes at requested stops, including an adverse exit reserve.

    calc_profit accepts (direction, symbol, volume, entry, exit_price). Unknown
    commission/swap remain explicitly unconfigured, rather than inferred as free.
    """
    costs = estimate_trade_costs(cfg, symbol, volume)
    outcomes = _net_stop_loss(symbol, direction, volume, entry, sl, info, calc_profit, costs)
    side_upper = str(direction).upper()
    adverse_tp = _adverse_exit(side_upper, tp, info, costs)
    target_profit = calc_profit(side_upper, symbol, volume, entry, adverse_tp)
    if target_profit is None or not math.isfinite(target_profit):
        raise ValueError("Cannot calculate adverse target outcome")
    reward = target_profit - costs["total_fixed_usc"]
    if not math.isfinite(reward):
        raise ValueError("Net target profit must be finite")
    return {**outcomes, "reward_usc": reward, "risk_reward_ratio": reward / outcomes["risk_usc"]}
