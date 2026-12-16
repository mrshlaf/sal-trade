"""Inspect deployment readiness; offline by default, with opt-in read-only MT5 checks."""

import argparse
import importlib
import importlib.metadata
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.cost_settings import account_binding, cost_readiness
from sal_trade.credentials import load_config_file
from sal_trade.runtime import day_window
from sal_trade.report_output import check_report_destination, write_new_report


CONFIG_PATH = ROOT / "sal_trade" / "config.json"


def _swap_metadata(info):
    result = {}
    for key in ("swap_mode", "swap_long", "swap_short", "swap_rollover3days", "trade_calc_mode"):
        try:
            value = float(getattr(info, key))
            result[key] = value if math.isfinite(value) else None
        except (AttributeError, TypeError, ValueError, OverflowError):
            result[key] = None
    return result


def _baseline_snapshot(config, config_path):
    path = Path(config_path).with_name("risk_state.json")
    if not path.exists():
        return {"status": "not_recorded", "verified_now": False}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        current_date = day_window(config)[2]
        return {"date": state.get("date"), "current_date": current_date,
                "status": state.get("daily_baseline_status", "unknown"),
                "available_in_snapshot": bool(state.get("daily_baseline_available")) if state.get("date") == current_date else False,
                "risk_accounting_basis": state.get("risk_accounting_basis", "unavailable"),
                "risk_basis_available_in_snapshot": bool(state.get("risk_basis_available")) if state.get("date") == current_date else False,
                "halted_in_snapshot": bool(state.get("halted")), "verified_now": False}
    except (OSError, ValueError, TypeError, AttributeError):
        return {"status": "unreadable", "verified_now": False}


def _read_terminal(config, loader=importlib.import_module):
    report = {"connected": False, "ready": False, "read_only": True, "symbols": {}}
    module = None
    try:
        module = loader("MetaTrader5")
        if not module.initialize():
            report["error"] = "MT5 initialization failed"
            return report
        terminal, account = module.terminal_info(), module.account_info()
        if terminal is None or account is None or not getattr(terminal, "connected", False):
            report["error"] = "Connected terminal/account unavailable"
            return report
        expected = account_binding(config)
        actual = {"login": str(account.login), "server": str(account.server), "currency": str(account.currency)}
        report["connected"] = True
        report["account_matches"] = actual == expected
        report["permissions"] = {
            "account_trade_allowed": bool(getattr(account, "trade_allowed", False)),
            "expert_trade_allowed": bool(getattr(account, "trade_expert", False)),
            "terminal_trade_allowed": bool(getattr(terminal, "trade_allowed", False)),
            "api_disabled": bool(getattr(terminal, "tradeapi_disabled", True)),
        }
        if actual != expected:
            report["error"] = "MT5 account/server/currency does not match configuration"
            return report
        for symbol in config.get("watched_symbols", []):
            info, tick = module.symbol_info(symbol), module.symbol_info_tick(symbol)
            if info is None:
                report["symbols"][symbol] = {"ready": False, "error": "Symbol unavailable"}
                continue
            fields = ("point", "trade_tick_size", "volume_min", "volume_max", "volume_step")
            specs = {field: float(getattr(info, field, 0)) for field in fields}
            valid = all(math.isfinite(value) and value > 0 for value in specs.values())
            valid = valid and specs["volume_min"] <= specs["volume_max"]
            current = datetime.now(timezone.utc).timestamp()
            tick_age = current - float(getattr(tick, "time", 0)) if tick is not None else None
            quote_valid = (tick is not None and all(math.isfinite(float(value)) and float(value) > 0
                           for value in (tick.bid, tick.ask)) and tick.ask >= tick.bid)
            fresh = tick_age is not None and -60 <= tick_age <= 180
            trade_mode = getattr(info, "trade_mode", 0)
            symbol_ready = valid and quote_valid and fresh and trade_mode not in (0, 3)
            # Only validated finite values enter JSON; no terminal paths or account credentials are copied.
            report["symbols"][symbol] = {
                "ready": bool(symbol_ready), "specifications_valid": bool(valid),
                "tick_size": specs["trade_tick_size"] if valid else None,
                "volume_step": specs["volume_step"] if valid else None,
                "stops_level_points": int(getattr(info, "trade_stops_level", 0)),
                "freeze_level_points": int(getattr(info, "trade_freeze_level", 0)),
                "quote_valid": bool(quote_valid), "tick_fresh": bool(fresh),
                "tick_age_seconds": round(tick_age, 1) if tick_age is not None and math.isfinite(tick_age) else None,
                "swap_specification": _swap_metadata(info),
            }
        permissions = report["permissions"]
        report["ready"] = (all(permissions[key] for key in ("account_trade_allowed", "expert_trade_allowed", "terminal_trade_allowed"))
                           and not permissions["api_disabled"] and bool(report["symbols"])
                           and all(value["ready"] for value in report["symbols"].values()))
        return report
    except Exception as error:
        report["error"] = f"Read-only terminal inspection failed ({type(error).__name__})"
        return report
    finally:
        if module is not None:
            try:
                module.shutdown()
            except Exception:
                report["ready"] = False
                report["shutdown_error"] = "MT5 shutdown failed"


def diagnose(config_path=CONFIG_PATH, *, connect=False, loader=importlib.import_module):
    report = {"mode": "connected_read_only" if connect else "offline",
              "observed_at_utc": datetime.now(timezone.utc).isoformat(),
              "orders_sent": False, "messages_sent": False, "python": platform.python_version(),
              "platform": platform.system(), "dependencies": {}}
    for package in ("MetaTrader5", "pandas", "numpy", "truststore"):
        try:
            report["dependencies"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["dependencies"][package] = None
    try:
        config = load_config_file(config_path)
        account_binding(config)
        statuses = cost_readiness(config)
        report["costs"] = statuses
        report["costs_ready"] = bool(statuses) and all(value["ready"] for value in statuses.values())
        if config.get("cost_settings_error"):
            report["cost_settings_error"] = config["cost_settings_error"]
        report["baseline_snapshot"] = _baseline_snapshot(config, config_path)
        if connect:
            report["terminal"] = _read_terminal(config, loader)
        report["checks_passed"] = report["costs_ready"] and (not connect or report["terminal"]["ready"])
        report["scope"] = "Readiness checks only; daily risk, strategy edge and order execution are not certified"
    except (OSError, ValueError, TypeError, OverflowError):
        report.update(checks_passed=False, error="Local configuration invalid or account-bound cost settings mismatched")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Offline inspection (default)")
    mode.add_argument("--connect", action="store_true", help="Opt in to read-only terminal inspection; never places orders")
    parser.add_argument("--output", type=Path, help="Save the redacted JSON report")
    args = parser.parse_args(argv)
    if args.output:
        try:
            check_report_destination(args.output, args.config)
        except (OSError, ValueError):
            print("Choose a new report filename; existing files and runtime state are never overwritten.")
            return 2
    report = diagnose(args.config, connect=args.connect)
    if args.output:
        try:
            write_new_report(args.output, report, args.config)
        except (OSError, ValueError, TypeError):
            print("Report output could not be written.")
            return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("checks_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
