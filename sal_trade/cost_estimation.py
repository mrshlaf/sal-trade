"""Observed cost reserves from complete histories; no broker connection on import."""

import math
from decimal import Decimal, ROUND_FLOOR
from numbers import Integral
from datetime import datetime, timezone


def position_cost_sample(deals, constants, magics):
    if not deals:
        return None
    ordered = sorted(
        deals,
        key=lambda deal: (
            float(getattr(deal, "time_msc", None) or float(deal.time) * 1000.0),
            int(getattr(deal, "ticket", 0) or 0),
        ),
    )
    if ordered[0].entry != constants.DEAL_ENTRY_IN:
        return None
    if any(deal.entry not in (constants.DEAL_ENTRY_IN, constants.DEAL_ENTRY_OUT, constants.DEAL_ENTRY_OUT_BY)
           for deal in ordered):
        return None
    entries = [deal for deal in ordered if deal.entry == constants.DEAL_ENTRY_IN]
    exits = [deal for deal in ordered if deal.entry in (constants.DEAL_ENTRY_OUT, constants.DEAL_ENTRY_OUT_BY)]
    if not exits or not any(deal.magic in magics for deal in entries):
        return None
    symbols = {deal.symbol for deal in ordered}
    ids = {deal.position_id for deal in ordered}
    tickets = [deal.ticket for deal in ordered]
    if len(symbols) != 1 or len(ids) != 1 or len(tickets) != len(set(tickets)):
        return None
    sides = {deal.type for deal in entries}
    if len(sides) != 1 or not sides.issubset({constants.DEAL_TYPE_BUY, constants.DEAL_TYPE_SELL}):
        return None
    adverse_fees = adverse_swap = 0.0
    for deal in ordered:
        values = [float(getattr(deal, key)) for key in ("volume", "commission", "fee", "swap", "time")]
        volume, commission, fee, swap, timestamp = values
        if not all(math.isfinite(value) for value in values) or volume <= 0 or timestamp <= 0:
            return None
        if deal.type not in (constants.DEAL_TYPE_BUY, constants.DEAL_TYPE_SELL):
            return None
        if deal.entry != constants.DEAL_ENTRY_IN and deal.type in sides:
            return None
        adverse_fees += max(0.0, -commission) + max(0.0, -fee)
        adverse_swap += max(0.0, -swap)
    in_volume = sum(float(deal.volume) for deal in entries)
    out_volume = sum(float(deal.volume) for deal in exits)
    if not math.isfinite(in_volume) or abs(in_volume - out_volume) > max(1e-8, in_volume * 1e-8):
        return None
    duration = (float(ordered[-1].time) - float(ordered[0].time)) / 60
    sample = {"commission_per_lot_usc": adverse_fees / in_volume,
              "swap_per_lot_usc": adverse_swap / in_volume,
              "hold_minutes": duration}
    if not all(math.isfinite(value) and value >= 0 for value in sample.values()):
        return None
    return sample


def closed_atr_slippage(rates, point, deviation, *, now=None):
    point, deviation = float(point), float(deviation)
    if not math.isfinite(point) or point <= 0 or not math.isfinite(deviation) or deviation < 0:
        raise ValueError("Point/deviation unavailable")
    if rates is None or len(rates) < 15:
        raise ValueError("Fifteen closed M1 bars required")
    values = []
    previous_close = None
    previous_time = 0
    for row in rates[-15:]:
        high, low, close, timestamp = (float(row[key]) for key in ("high", "low", "close", "time"))
        if not all(math.isfinite(value) and value > 0 for value in (high, low, close, timestamp)):
            raise ValueError("Invalid closed candle values")
        if high < close or close < low or timestamp <= previous_time:
            raise ValueError("Invalid closed candle ordering or range")
        if previous_close is not None:
            values.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))
        previous_close, previous_time = close, timestamp
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    # M1 timestamps are bar opens: the latest completed candle must have ended.
    age = now - previous_time
    if not 60 <= age <= 180:
        raise ValueError("Latest closed M1 bar is stale or still forming")
    atr = sum(values) / 14
    reserve = max(math.ceil(deviation), math.ceil(.10 * atr / point))
    if not math.isfinite(atr) or atr <= 0 or reserve <= 0:
        raise ValueError("ATR cannot support a positive slippage reserve")
    return {"slippage_points": reserve, "atr_m1": atr, "atr_fraction": .10,
            "deviation_floor_points": deviation, "point": point}


def current_swap_reserve(api, symbol, info, tick, *, now=None):
    """Estimate a rollover charge cushion in account currency from supported modes."""
    mode = getattr(info, "swap_mode", None)
    result = {"available": False, "mode": int(mode) if isinstance(mode, Integral) else None,
              "source": "current_terminal_symbol_specification"}
    try:
        if isinstance(mode, bool) or not isinstance(mode, Integral):
            raise ValueError("Swap mode unavailable")
        if mode == 0:
            return {**result, "available": True, "reserve_per_lot_usc": 0.0,
                    "basis": "current_symbol_swap_disabled", "rollover_charge_units": 0}
        for key in ("swap_long", "swap_short"):
            try:
                value = float(getattr(info, key))
            except (AttributeError, ValueError, TypeError, OverflowError):
                continue
            if math.isfinite(value):
                result[key] = value
        if not all(key in result for key in ("swap_long", "swap_short")):
            raise ValueError("Non-finite current swap rates")
        long, short = result["swap_long"], result["swap_short"]
        if mode not in (1, 4, 5, 6):
            raise ValueError("Unsupported current swap unit; historical or explicit rates required")
        days = 3.0
        for day in ("sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"):
            multiplier = getattr(info, "swap_" + day, None)
            if multiplier is not None:
                multiplier = float(multiplier)
                if not math.isfinite(multiplier) or multiplier < 0:
                    raise ValueError("Invalid swap rollover multiplier")
                days = max(days, multiplier)
        if mode == 4:
            reserve = max(0.0, -long, -short) * days
            basis = "current_deposit_currency_swap"
        else:
            point = float(info.point)
            minimum = float(info.volume_min)
            maximum = float(getattr(info, "volume_max", minimum))
            step = float(getattr(info, "volume_step", minimum))
            if (not all(math.isfinite(value) and value > 0 for value in (point, minimum, maximum, step))
                    or maximum < minimum):
                raise ValueError("Symbol precision/probe volume unavailable")
            desired = min(maximum, max(1.0, minimum))
            volume = float((Decimal(str(desired)) / Decimal(str(step))).to_integral_value(
                rounding=ROUND_FLOOR) * Decimal(str(step)))
            if volume < minimum:
                raise ValueError("No valid swap conversion probe volume")
            result["conversion_probe_volume"] = volume
            if mode in (5, 6) and getattr(info, "trade_calc_mode", None) not in (0, 2, 4, 5):
                raise ValueError("Interest swap requires a supported forex/CFD profit model")
            if tick is None:
                raise ValueError("Current quote required for swap conversion")
            quotes = (float(tick.ask), float(tick.bid))
            current = datetime.now(timezone.utc).timestamp() if now is None else now
            age = current - float(tick.time)
            if math.isfinite(age):
                result["tick_age_seconds"] = round(age, 3)
            if (not all(math.isfinite(value) and value > 0 for value in quotes)
                    or quotes[0] < quotes[1] or not math.isfinite(age) or not -2 <= age <= 180):
                raise ValueError("Current swap conversion quote unavailable or stale")
            charges = []
            for side, sign, rate, entry in ((api.ORDER_TYPE_BUY, 1, long, quotes[0]),
                                            (api.ORDER_TYPE_SELL, -1, short, quotes[1])):
                if rate >= 0:
                    charges.append(0.0)
                    continue
                shift = (-rate * point * days if mode == 1
                         else entry * (-rate) / 100 / 360 * days)
                exit_price = entry - sign * shift
                if not math.isfinite(exit_price) or exit_price <= 0:
                    raise ValueError("Invalid current swap conversion price")
                profit = api.order_calc_profit(side, symbol, volume, entry, exit_price)
                if profit is None or not math.isfinite(profit) or profit >= 0:
                    raise ValueError("Cannot convert current swap to account currency")
                charges.append(max(0.0, -profit / volume))
            reserve = max(charges)
            basis = "current_points_swap" if mode == 1 else "current_annual_interest_swap_360_days"
        if not math.isfinite(reserve) or reserve < 0:
            raise ValueError("Current swap reserve overflow")
        return {**result, "available": True, "reserve_per_lot_usc": reserve,
                "basis": basis, "rollover_charge_units": days,
                "limitation": "Charge-day units for a rollover cushion, not calendar holding days; current entry proxy for interest-on-open. Multiple rollovers, rate changes and conversion moves can exceed it"}
    except (AttributeError, ValueError, TypeError, OverflowError) as error:
        return {**result, "reason": str(error)}


def has_current_swap_debit(specification):
    return bool(specification and any(
        isinstance(specification.get(key), (int, float)) and specification[key] < 0
        for key in ("swap_long", "swap_short")))


def rates_from_samples(samples, slip, *, min_samples=3, safety_factor=1.25, swap_disabled=False,
                       current_swap=None):
    if type(min_samples) is not int or min_samples < 3 or not math.isfinite(safety_factor) or safety_factor < 1:
        raise ValueError("At least three samples and a finite safety factor >=1 are required")
    if len(samples) < min_samples:
        return {"ready": False, "samples": len(samples), "reason": "Insufficient complete position histories"}
    commission = max(sample["commission_per_lot_usc"] for sample in samples)
    swap = max(sample["swap_per_lot_usc"] for sample in samples)
    full_day_holds = sum(sample["hold_minutes"] >= 24 * 60 for sample in samples)
    current_available = bool(current_swap and current_swap.get("available"))
    known_current_debit = has_current_swap_debit(current_swap)
    if known_current_debit and not current_available:
        return {"ready": False, "samples": len(samples),
                "reason": "Current swap debit could not be converted; refresh quote and estimate again",
                "invalidate_existing_profile": True, "current_swap_specification": current_swap}
    if current_available:
        current_reserve = float(current_swap["reserve_per_lot_usc"])
        if not math.isfinite(current_reserve) or current_reserve < 0:
            raise ValueError("Invalid current swap reserve")
        swap = max(swap, current_reserve)
    if swap == 0 and not swap_disabled and not full_day_holds and not current_available:
        return {"ready": False, "samples": len(samples), "reason": "Insufficient rollover swap evidence",
                "swap_basis": "Intraday zero swaps do not establish an overnight zero reserve",
                "current_swap_specification": current_swap}
    rates = {"commission_per_lot_usc": commission * safety_factor,
             "expected_swap_per_lot_usc": swap * safety_factor,
             "slippage_points": slip["slippage_points"]}
    if not all(math.isfinite(value) and value >= 0 for value in rates.values()):
        raise ValueError("Observed cost reserve overflow")
    return {"ready": True, "rates": rates, "samples": len(samples),
            "safety_factor": safety_factor, "slippage_basis": slip,
            "hold_minutes_min": min(sample["hold_minutes"] for sample in samples),
            "hold_minutes_max": max(sample["hold_minutes"] for sample in samples),
            "observed_zero_commission": commission == 0,
            "observed_zero_swap": all(sample["swap_per_lot_usc"] == 0 for sample in samples),
            "full_day_hold_samples": full_day_holds,
            "swap_basis": ("max_observed_and_current_specification" if current_available else
                           "current_symbol_swap_disabled" if swap_disabled and swap == 0 else "observed_lifecycle_charges"),
            "current_swap_specification": current_swap,
            "basis": "Max adverse complete-position costs per opened lot; historical hold lifecycle",
            "limitation": "Observed zero is not a zero-fee guarantee; future swaps, longer holds and gaps can exceed reserves"}
