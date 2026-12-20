"""Risk and exposure checks for a single commodity in the M15 shadow."""

import csv
import math

from sal_trade.cost_estimation import current_swap_reserve
from sal_trade.cost_settings import OBSERVED_COST_PROFILE
from sal_trade.engine import effective_exposure_direction, get_symbol_cluster
from sal_trade.position_sizing import compute_risk_limits, size_dynamic_volume
from sal_trade.runtime import MT5DataError
from sal_trade.trade_costs import estimate_net_outcomes

AUDIT_FIELDS = (
    "observed_at", "candle_time", "symbol", "side", "decision", "equity_usc", "risk_cap_usc",
    "minimum_lot", "minimum_risk_usc", "net_rr", "entry_price", "stop_price", "target_price", "spread_price",
)


class CommodityAudit:
    """Record one feasibility decision per technical signal, across restarts."""

    def __init__(self, folder):
        self.path = folder / "commodity_m15_checks.csv"
        self.checked = set()
        if self.path.exists():
            with self.path.open(encoding="utf-8", newline="") as handle:
                self.checked = {(row["symbol"], row["candle_time"]) for row in csv.DictReader(handle)}

    def record(self, report):
        header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, AUDIT_FIELDS)
            if header:
                writer.writeheader()
            writer.writerow(report)
        self.checked.add((report["symbol"], report["candle_time"]))


def minimum_lot_check(feed, config, symbol, setup, now, *, allow_default_costs=False):
    """Read-only estimate in USC using the broker's live contract specification."""
    import MetaTrader5 as mt5

    account = feed.get_account_summary()
    if not account.get("connected") or account.get("currency") != config.get("balance_currency"):
        return "ACCOUNT_UNAVAILABLE", {}
    binding = config.get("mt5") or {}
    if any(binding.get("expected_" + key) is not None
           and str(account.get(key)) != str(binding["expected_" + key]) for key in ("login", "server")):
        return "ACCOUNT_UNAVAILABLE", {}
    dyn = config["dynamic_lot_sizing"]
    try:
        equity = float(account["equity"])
        resolved = feed.resolve_symbol(symbol)
        info = mt5.symbol_info(resolved) if resolved else None
        volume = float(info.volume_min)
        if not math.isfinite(volume) or volume <= 0:
            return "RISK_DATA_UNAVAILABLE", {}
        # Use the exact same limit helper as live risk_guardian/position_sizing.
        sizing_setup = {"quality": setup.get("quality") or "B", "ai_risk_pct": setup.get("ai_risk_pct")}
        if sizing_setup["ai_risk_pct"] is None:
            # Without AI output in shadow, apply strict grade cap / configured risk ceiling.
            b_cap = dyn.get("grade_b_max_risk_pct") if setup.get("quality") == "B" else dyn.get("risk_pct")
            sizing_setup["ai_risk_pct"] = float(dyn.get("risk_pct") if b_cap is None else b_cap)
        limits = compute_risk_limits(config, sizing_setup, equity)
        if not limits["ok"]:
            return limits.get("code") or "RISK_DATA_UNAVAILABLE", {"equity_usc": equity, "minimum_lot": volume}
        cap = limits["hard_cap_usc"]
    except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
        return "RISK_DATA_UNAVAILABLE", {}
    report = {"equity_usc": equity, "risk_cap_usc": cap, "minimum_lot": volume}
    observed = OBSERVED_COST_PROFILE["symbols"].get(symbol)
    if observed is None:
        if not allow_default_costs:
            return "COSTS_UNAVAILABLE", report
        observed = OBSERVED_COST_PROFILE["default"]
    swap = current_swap_reserve(mt5, resolved, info, mt5.symbol_info_tick(resolved), now=now.timestamp())
    if not swap["available"]:
        return "COSTS_UNAVAILABLE", report
    reserves = dict(observed, expected_swap_per_lot_usc=max(
        observed["expected_swap_per_lot_usc"], swap["reserve_per_lot_usc"]))
    costs = {"trade_costs": {"require_configured": True, "symbols": {symbol: reserves}}}

    def calc_profit(direction, _, lot, entry, price):
        side = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        return mt5.order_calc_profit(side, resolved, lot, entry, price)

    try:
        outcome = estimate_net_outcomes(
            costs, symbol, setup["direction"], volume, setup["entry_price"], setup["stop_price"],
            setup["target_price"], info, calc_profit,
        )
    except (ValueError, TypeError, OverflowError):
        return "RISK_DATA_UNAVAILABLE", report
    risk, rr = outcome["risk_usc"], outcome["risk_reward_ratio"]
    report.update(minimum_risk_usc=risk, net_rr=rr)
    # Verify minimum-lot feasibility with the same sizer function as live.
    if hasattr(info, "volume_step") and hasattr(info, "volume_max"):
        sized_setup = dict(sizing_setup)
        sized = size_dynamic_volume(
            config, sized_setup, equity, info,
            lambda lots: estimate_net_outcomes(
                costs, symbol, setup["direction"], lots, setup["entry_price"], setup["stop_price"],
                setup["target_price"], info, calc_profit,
            )["risk_usc"],
        )
        if sized <= 0:
            code = (sized_setup.get("lot_sizing") or {}).get("code") or "MIN_LOT_OVER_TARGET"
            return code, report
    if risk > cap + 1e-9:
        return "MIN_LOT_OVER_TARGET", report
    if rr < float(config.get("min_net_reward_risk", 1.0)):
        return "NET_RR_TOO_LOW", report

    try:
        positions = feed.get_open_positions(magics=feed.bot_magics(config))
    except MT5DataError:
        return "POSITIONS_UNAVAILABLE", report
    if len(positions) >= int(config.get("max_open_trades", 4)):
        return "CAPACITY_FULL", report
    cluster = get_symbol_cluster(symbol)
    cluster_cap = int(config.get("max_positions_per_cluster", 1))
    if cluster_cap > 0 and sum(get_symbol_cluster(p["symbol"]) == cluster for p in positions) >= cluster_cap:
        return "CLUSTER_FULL", report
    exposure = effective_exposure_direction(symbol, setup["direction"])
    exposure_cap = int(config.get("max_same_direction_positions", 0))
    if exposure_cap > 0 and sum(
        effective_exposure_direction(p["symbol"], p["direction"]) == exposure for p in positions
    ) >= exposure_cap:
        return "EXPOSURE_FULL", report
    return "SHADOW_ELIGIBLE", report
