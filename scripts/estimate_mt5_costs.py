"""Estimate host cost reserves from observed MT5 history, with explicit read/apply opt-ins."""

import argparse
import importlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.cost_estimation import (
    closed_atr_slippage, current_swap_reserve, has_current_swap_debit,
    position_cost_sample, rates_from_samples,
)
from sal_trade.cost_settings import account_binding, merge_local_costs, validate_cost_table
from sal_trade.credentials import load_config_file
from sal_trade.runtime import atomic_json
from sal_trade.report_output import check_report_destination, write_new_report


CONFIG_PATH = ROOT / "sal_trade" / "config.json"


def estimate(config_path=CONFIG_PATH, *, connect=False, days=30, min_samples=3,
             safety_factor=1.25, loader=importlib.import_module):
    report = {"version": 1, "connected": False, "orders_sent": False,
              "observed_at_utc": datetime.now(timezone.utc).isoformat(), "symbols": {},
              "units": {"commission": "roundtrip USC per lot", "swap": "adverse lifecycle USC per lot",
                        "slippage": "symbol points"}, "lookback_days": days,
              "min_samples": min_samples,
              "safety_factor": safety_factor if isinstance(safety_factor, (int, float)) and math.isfinite(safety_factor) else None}
    module = None
    try:
        if type(days) is not int or not 1 <= days <= 365 or type(min_samples) is not int or min_samples < 3:
            raise ValueError("Invalid history/sample window")
        if not math.isfinite(safety_factor) or safety_factor < 1:
            raise ValueError("Invalid safety factor")
        config = load_config_file(config_path)
        report["account"] = account_binding(config)
        if not connect:
            report["error"] = "No terminal access requested. Run --connect on the intended VPS; --apply additionally writes local rates."
            return report
        module = loader("MetaTrader5")
        if not module.initialize():
            raise ValueError("MT5 initialization failed")
        account, terminal = module.account_info(), module.terminal_info()
        if account is None or terminal is None or not terminal.connected:
            raise ValueError("Connected account/terminal unavailable")
        actual = {"login": str(account.login), "server": str(account.server), "currency": str(account.currency)}
        if actual != report["account"]:
            raise ValueError("Connected account/server/currency mismatch")
        report["connected"] = True
        now = datetime.now(timezone.utc)
        recent = module.history_deals_get(now - timedelta(days=days), now + timedelta(days=1))
        if recent is None:
            raise ValueError("Deal history unavailable")
        symbols = config.get("watched_symbols", [])
        owned_magics = [config.get("mt5", {}).get("magic", 777888), 959595]
        samples = {symbol: [] for symbol in symbols}
        rejected = {symbol: 0 for symbol in symbols}
        ids = {deal.position_id for deal in recent if getattr(deal, "symbol", None) in samples and deal.position_id}
        for position_id in ids:
            history = module.history_deals_get(position=position_id)
            if not history:
                continue
            symbol = getattr(history[0], "symbol", None)
            if symbol not in samples:
                continue
            try:
                sample = position_cost_sample(history, module, owned_magics)
            except (AttributeError, ValueError, TypeError, OverflowError):
                sample = None
            if sample is None:
                rejected[symbol] += 1
            else:
                samples[symbol].append(sample)
        for symbol in symbols:
            swap = None
            try:
                if len(samples[symbol]) < min_samples:
                    report["symbols"][symbol] = rates_from_samples(samples[symbol], {}, min_samples=min_samples,
                                                                 safety_factor=safety_factor)
                else:
                    info = module.symbol_info(symbol)
                    if info is None:
                        raise ValueError("Symbol unavailable")
                    tick = module.symbol_info_tick(symbol)
                    swap = current_swap_reserve(module, symbol, info, tick,
                                                now=datetime.now(timezone.utc).timestamp())
                    rates = module.copy_rates_from_pos(symbol, module.TIMEFRAME_M1, 1, 15)
                    slip = closed_atr_slippage(rates, info.point, config.get("mt5", {}).get("deviation", 20),
                                               now=datetime.now(timezone.utc).timestamp())
                    report["symbols"][symbol] = rates_from_samples(samples[symbol], slip, min_samples=min_samples,
                        safety_factor=safety_factor, swap_disabled=(getattr(info, "swap_mode", None) ==
                            getattr(module, "SYMBOL_SWAP_MODE_DISABLED", 0)), current_swap=swap)
            except (ValueError, TypeError, OverflowError, AttributeError):
                # Invalidate existing profile only if (a) current swap debit failed conversion, OR
                # (b) current swap debit contradicts the existing configured swap reserve (existing < current).
                # Weekend/quiet stale M1 ATR must NOT block symbols whose existing profile already covers swap.
                swap_conv_failed = has_current_swap_debit(swap) and not (swap and swap.get("available"))
                swap_contradicted = False
                if has_current_swap_debit(swap) and swap and swap.get("available"):
                    try:
                        from sal_trade.cost_settings import load_local_costs
                        cur_cfg = load_local_costs(dict(config), config_path)
                        tc = cur_cfg.get("trade_costs") or {}
                        sym_tc = (tc.get("symbols") or {}).get(symbol) or tc.get("default") or {}
                        existing_swap = float(sym_tc.get("expected_swap_per_lot_usc", -1.0))
                        swap_contradicted = existing_swap < float(swap.get("reserve_per_lot_usc", 0.0))
                    except Exception:
                        swap_contradicted = True
                report["symbols"][symbol] = {"ready": False, "samples": len(samples[symbol]),
                                              "reason": "Current symbol precision or closed M1 ATR unavailable/invalid",
                                              "invalidate_existing_profile": swap_conv_failed or swap_contradicted,
                                              "current_swap_specification": swap}
            report["symbols"][symbol]["excluded_histories"] = rejected[symbol]
        report["ready_symbols"] = [symbol for symbol, result in report["symbols"].items() if result["ready"]]
        report["scope"] = "Historical reserves, not a broker fee schedule or certified bound; no orders or Telegram messages"
    except Exception as error:
        report["error"] = f"Cost observation unavailable ({type(error).__name__}); existing rates left untouched"
    finally:
        if module is not None:
            try:
                module.shutdown()
            except Exception:
                report["error"] = "MT5 shutdown failed; rates not eligible for application"
    return report


def apply_estimates(config_path, report):
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if (not report.get("connected") or report.get("error") or report.get("account") != account_binding(raw)):
        raise ValueError("Connected matching-account observation required")
    observed = datetime.fromisoformat(report["observed_at_utc"])
    age = (datetime.now(timezone.utc) - observed).total_seconds()
    if not 0 <= age <= 300:
        raise ValueError("Observation is stale")
    destination = config_path.with_name("costs.local.json")
    document = {"version": 1, "account": account_binding(raw),
                "trade_costs": {"require_configured": True, "default": {}, "symbols": {}}}
    if destination.exists():
        document = json.loads(destination.read_text(encoding="utf-8"))
    merged = merge_local_costs(dict(raw), document)
    applied, untouched = {}, []
    blocked = set(document["trade_costs"].get("blocked_symbols", []))
    newly_blocked = []
    for symbol in raw.get("watched_symbols", []):
        result = report.get("symbols", {}).get(symbol, {})
        if not result.get("ready"):
            if result.get("invalidate_existing_profile"):
                blocked.add(symbol)
                newly_blocked.append(symbol)
                continue
            untouched.append(symbol)
            continue
        proposed = result["rates"]
        validate_cost_table({"default": proposed})
        if set(proposed) != {"commission_per_lot_usc", "expected_swap_per_lot_usc", "slippage_points"}:
            raise ValueError("Incomplete estimated rates")
        table = merged["trade_costs"]
        existing = {**table.get("default", {}), **table.get("symbols", {}).get(symbol, {})}
        selected = {key: max(value, existing.get(key, value)) for key, value in proposed.items()}
        document["trade_costs"].setdefault("symbols", {})[symbol] = selected
        blocked.discard(symbol)
        applied[symbol] = selected
    if not applied and not newly_blocked:
        raise ValueError("No sufficiently supported symbol estimates to apply")
    if blocked:
        document["trade_costs"]["blocked_symbols"] = sorted(blocked)
    else:
        document["trade_costs"].pop("blocked_symbols", None)
    merge_local_costs(dict(raw), document)
    atomic_json(destination, document)
    return {"applied": applied, "untouched_symbols": untouched, "blocked_symbols": sorted(blocked),
            "policy": "Existing higher reserves preserved; contradicted profiles blocked pending valid current conversion"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--connect", action="store_true", help="Read account/history/candles from the intended terminal")
    parser.add_argument("--apply", action="store_true", help="Additionally write supported estimates to account-bound local rates")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--safety-factor", type=float, default=1.25)
    parser.add_argument("--output", type=Path, help="Write the redacted observation/application report")
    args = parser.parse_args(argv)
    if args.apply and not args.connect:
        print("--apply requires --connect; no local rates were changed.")
        return 2
    if args.output:
        try:
            check_report_destination(args.output, args.config)
        except (OSError, ValueError):
            print("Choose a new report filename; existing files and runtime state are never overwritten. No rates changed.")
            return 2
    report = estimate(args.config, connect=args.connect, days=args.days,
                      min_samples=args.min_samples, safety_factor=args.safety_factor)
    if args.apply:
        try:
            report["application"] = apply_estimates(args.config, report)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            report["application_error"] = "No rates written; verify matching local account and sufficiently supported observations"
    public = {key: value for key, value in report.items() if key != "account"}
    public["account_identity_verified"] = bool(report.get("connected"))
    if args.output:
        try:
            write_new_report(args.output, public, args.config)
        except (OSError, ValueError, TypeError):
            print("Report output could not be written; inspect costs.local.json before repeating an application.")
            return 2
    print(json.dumps(public, indent=2, allow_nan=False))
    return 0 if report.get("ready_symbols") and not report.get("error") and not report.get("application_error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
