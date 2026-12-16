"""Account-bound host cost settings, independent of terminal/network access."""

import json
import math
from pathlib import Path

from sal_trade.trade_costs import estimate_trade_costs


COST_FIELDS = ("commission_per_lot_usc", "expected_swap_per_lot_usc", "slippage_points")

# Reserves observed on the live Exness Cent account (v3.2.x, 2026-11-19/20, 265 trades):
# commission, swap and fees were 0.0 on every trade; stop-loss exits slipped 0 points
# on forex/oil and on average ~145 points on BTC, ~29 on XAU and ~7 on XAG (rare gaps).
# ETH had too few fills to measure and keeps a conservative 20 points. Applied with
# `python scripts/configure_mt5_costs.py --profile observed`; re-measure if behaviour changes.
OBSERVED_COST_PROFILE = {
    "default": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 1.0},
    "symbols": {
        "BTCUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 150.0},
        "ETHUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 20.0},
        "XAUUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 30.0},
        "XAGUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 10.0},
        "USOILc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 3.0},
        "UKOILc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 3.0},
        "EURUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 2.0},
        "GBPUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 3.0},
        "USDJPYc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 3.0},
        "AUDUSDc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 2.0},
        "USDCADc": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 3.0},
    },
}


class CostConfigurationError(ValueError):
    pass


def account_binding(config):
    settings = config.get("mt5", {})
    binding = {"login": str(settings.get("expected_login") or ""),
               "server": str(settings.get("expected_server") or ""),
               "currency": str(config.get("balance_currency") or "")}
    if not binding["login"].isdigit() or not binding["server"] or binding["currency"] != "USC":
        raise CostConfigurationError("Cost settings require an explicit expected MT5 login/server and USC currency")
    return binding


def validate_cost_table(table):
    if not isinstance(table, dict) or set(table) - {"require_configured", "default", "symbols", "blocked_symbols"}:
        raise CostConfigurationError("Invalid local trade_costs fields")
    if table.get("require_configured", True) is not True:
        raise CostConfigurationError("Local costs must preserve require_configured=true")
    blocked = table.get("blocked_symbols", [])
    if not isinstance(blocked, list) or any(not isinstance(symbol, str) or not symbol.strip() for symbol in blocked):
        raise CostConfigurationError("Blocked cost profiles require a list of symbol names")
    defaults, symbols = table.get("default", {}), table.get("symbols", {})
    if not isinstance(defaults, dict) or not isinstance(symbols, dict):
        raise CostConfigurationError("Cost default/symbols must be objects")
    for values in [defaults, *symbols.values()]:
        if not isinstance(values, dict) or set(values) - set(COST_FIELDS):
            raise CostConfigurationError("Unknown or invalid cost rate field")
        for value in values.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise CostConfigurationError("Cost rates must be finite nonnegative numbers in USC/lot or symbol points")
    if any(not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip() for symbol in symbols):
        raise CostConfigurationError("Cost symbol names must be nonempty strings without surrounding whitespace")
    return table


def merge_local_costs(config, document):
    if (not isinstance(document, dict) or set(document) != {"version", "account", "trade_costs"}
            or type(document.get("version")) is not int or document["version"] != 1):
        raise CostConfigurationError("Invalid costs.local.json schema")
    if document.get("account") != account_binding(config):
        raise CostConfigurationError("Local cost settings belong to a different MT5 account/server/currency")
    local = validate_cost_table(document["trade_costs"])
    base = validate_cost_table(config.get("trade_costs", {}))
    symbols = {key: dict(value) for key, value in base.get("symbols", {}).items()}
    for symbol, values in local.get("symbols", {}).items():
        symbols[symbol] = {**symbols.get(symbol, {}), **values}
    config["trade_costs"] = {
        "require_configured": True,
        "default": {**base.get("default", {}), **local.get("default", {})},
        "symbols": symbols,
    }
    blocked = sorted(set(base.get("blocked_symbols", [])) | set(local.get("blocked_symbols", [])))
    if blocked:
        config["trade_costs"]["blocked_symbols"] = blocked
    return config


def load_local_costs(config, config_path):
    path = Path(config_path).with_name("costs.local.json")
    try:
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                merge_local_costs(config, json.load(handle))
        else:
            validate_cost_table(config.get("trade_costs", {}))
    except (OSError, ValueError, TypeError, AttributeError, OverflowError):
        # Corrupt/mismatched fee data must block entry without suppressing
        # existing-position liquidation or trailing management.
        config["trade_costs"] = {"require_configured": True, "default": {}, "symbols": {}}
        config["cost_settings_error"] = (
            "Local costs.local.json invalid or bound to another account; new entries blocked. "
            "Verify account settings and run python scripts/configure_mt5_costs.py --check.")
    return config


def cost_readiness(config):
    statuses = {}
    try:
        raw_costs = config.get("trade_costs")
        table = {**(raw_costs if isinstance(raw_costs, dict) else {}), "require_configured": True}
        validate_cost_table(table)
    except (CostConfigurationError, TypeError, ValueError) as error:
        reason = config.get("cost_settings_error") or str(error)
        return {symbol: {"ready": False, "reason": reason} for symbol in config.get("watched_symbols", [])}
    for symbol in config.get("watched_symbols", []):
        try:
            estimate_trade_costs({"trade_costs": table}, symbol, 1)
            statuses[symbol] = {"ready": True}
        except (ValueError, TypeError, OverflowError) as error:
            statuses[symbol] = {"ready": False, "reason": config.get("cost_settings_error") or
                                str(error)}
    return statuses
