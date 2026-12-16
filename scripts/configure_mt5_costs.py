"""Configure explicit host-local fee reserves without contacting a terminal."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.cost_settings import (
    COST_FIELDS, OBSERVED_COST_PROFILE, account_binding, cost_readiness, load_local_costs,
    merge_local_costs, validate_cost_table,
)
from sal_trade.runtime import atomic_json


CONFIG_PATH = ROOT / "sal_trade" / "config.json"


def configure(config_path, rates, symbol=None):
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    destination = config_path.with_name("costs.local.json")
    document = {"version": 1, "account": account_binding(raw),
                "trade_costs": {"require_configured": True, "default": {}, "symbols": {}}}
    if destination.exists():
        document = json.loads(destination.read_text(encoding="utf-8"))
        merge_local_costs(dict(raw), document)
    validate_cost_table({"default": rates})
    if set(rates) != set(COST_FIELDS):
        raise ValueError("All three explicit cost rates are required")
    if symbol:
        if symbol not in raw.get("watched_symbols", []):
            raise ValueError("Symbol is not in watched_symbols; use the exact broker symbol")
        document["trade_costs"].setdefault("symbols", {})[symbol] = rates
        blocked = [item for item in document["trade_costs"].get("blocked_symbols", []) if item != symbol]
        if blocked:
            document["trade_costs"]["blocked_symbols"] = blocked
        else:
            document["trade_costs"].pop("blocked_symbols", None)
    else:
        document["trade_costs"]["default"] = rates
    merge_local_costs(dict(raw), document)
    atomic_json(destination, document)
    return destination


def apply_profile(config_path, profile):
    """Atomically writes a clean named reserve profile (clearing stale overrides/blocks)."""
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    watched = set(raw.get("watched_symbols", []))
    symbols = {
        sym: dict(rates)
        for sym, rates in profile.get("symbols", {}).items()
        if sym in watched
    }
    document = {
        "version": 1,
        "account": account_binding(raw),
        "trade_costs": {
            "require_configured": True,
            "default": dict(profile["default"]),
            "symbols": symbols,
        },
    }
    merge_local_costs(dict(raw), document)
    destination = config_path.with_name("costs.local.json")
    atomic_json(destination, document)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--check", action="store_true", help="Offline cost readiness check only")
    parser.add_argument("--symbol", help="Exact watched broker symbol; omitted applies defaults")
    parser.add_argument("--commission", type=float, help="Roundtrip commission/fees USC per lot")
    parser.add_argument("--swap", type=float, help="Adverse swap reserve USC per lot")
    parser.add_argument("--slippage", type=float, help="Adverse exit reserve in symbol points")
    parser.add_argument("--profile", choices=("observed",),
                        help="observed = reserves measured on the live account (see cost_settings.py)")
    args = parser.parse_args(argv)
    try:
        if args.profile:
            destination = apply_profile(args.config, OBSERVED_COST_PROFILE)
            print(f"Saved '{args.profile}' cost reserves to {destination.name}. No connection or order was made.")
            return 0
        if args.check:
            raw = json.loads(args.config.read_text(encoding="utf-8"))
            states = cost_readiness(load_local_costs(raw, args.config))
            for symbol, state in states.items():
                print(f"{symbol}: {'READY' if state['ready'] else 'MISSING COST RESERVES'}")
            print("Offline only; no MT5, Telegram or order calls.")
            return 0 if states and all(state["ready"] for state in states.values()) else 2
        supplied = (args.commission, args.swap, args.slippage)
        if all(value is None for value in supplied):
            print("Use verified broker rates. Explicit zero means your assumption of zero cost.")
            supplied = (float(input("Roundtrip commission/fees (USC per lot): ")),
                        float(input("Adverse swap reserve (USC per lot): ")),
                        float(input("Adverse exit slippage (symbol points): ")))
        elif any(value is None for value in supplied):
            raise ValueError("Provide --commission, --swap and --slippage together")
        destination = configure(args.config, dict(zip(COST_FIELDS, supplied)), args.symbol)
        print(f"Saved account-bound cost reserves to {destination.name}. No connection or order was made.")
        return 0
    except (OSError, ValueError, TypeError, OverflowError, EOFError):
        print("Cost settings invalid or unavailable. Check account binding, exact symbol and finite nonnegative rates.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
