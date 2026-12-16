"""Export closed bid candles with explicit read-only terminal access."""

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.credentials import load_config_file

CONFIG_PATH = ROOT / "sal_trade" / "config.json"
MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}
MT5_NAMES = {"1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1", "4h": "H4"}


def utc_time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp must include UTC offset, for example 2026-11-01T00:00:00Z")
    return parsed.astimezone(timezone.utc)


def replay_specification(api, config, symbol, timeframe):
    if timeframe not in ("1m", "5m"):
        raise ValueError("Replay specification supports only 1m or 5m base candles")
    info, tick = api.symbol_info(symbol), api.symbol_info_tick(symbol)
    if info is None or tick is None:
        raise ValueError("Symbol specifications and quote required for replay assumptions")
    volume = float(config.get("fixed_lots", {}).get(symbol, 0))
    fields = {name: float(getattr(info, name)) for name in
              ("point", "trade_tick_size", "volume_min", "volume_step", "volume_max")}
    if not all(math.isfinite(v) and v > 0 for v in (*fields.values(), volume, tick.bid, tick.ask)):
        raise ValueError("Invalid replay symbol specifications")
    if (tick.ask < tick.bid or not fields["volume_min"] <= volume <= fields["volume_max"]
            or not math.isclose(volume / fields["volume_step"], round(volume / fields["volume_step"]), abs_tol=1e-8)):
        raise ValueError("Invalid replay quote or configured lot")
    coefficients = []
    for side, sign in ((api.ORDER_TYPE_BUY, 1), (api.ORDER_TYPE_SELL, -1)):
        for fraction in (-.02, -.01, .01, .02):
            target = float(tick.ask) * (1 + fraction)
            profit = api.order_calc_profit(side, symbol, volume, float(tick.ask), target)
            if profit is None or not math.isfinite(profit):
                raise ValueError("Cannot establish a replay monetary coefficient")
            coefficient = profit / (volume * sign * (target - tick.ask))
            if coefficient <= 0:
                raise ValueError("Invalid replay monetary coefficient")
            coefficients.append(coefficient)
    if not all(math.isclose(value, coefficients[0], rel_tol=1e-6) for value in coefficients):
        raise ValueError("Nonlinear conversion: automatic linear replay specification refused")
    return {"symbol": symbol, "volume": volume,
            "money_per_price_unit_per_lot": coefficients[0], "spread_price": float(tick.ask - tick.bid),
            "point": fields["point"], "tick_size": fields["trade_tick_size"],
            "digits": int(info.digits), "base_minutes": MINUTES[timeframe],
            "volume_min": fields["volume_min"], "volume_step": fields["volume_step"],
            "volume_max": fields["volume_max"],
            "stops_level_points": int(info.trade_stops_level),
            "freeze_level_points": int(info.trade_freeze_level)}


def export_candles(api, config, symbol, timeframe, start, end, output, *, now=None, spec_output=None):
    now = now or datetime.now(timezone.utc)
    if timeframe not in MINUTES or start >= end or end > now:
        raise ValueError("Invalid timeframe or historical range")
    if end - start > timedelta(days=31):
        raise ValueError("Export at most 31 days per request")
    output = Path(output)
    if output.exists():
        raise ValueError("Output exists; choose a new filename")
    if spec_output is not None:
        spec_output = Path(spec_output)
        if spec_output.exists() or spec_output.resolve() == output.resolve():
            raise ValueError("Replay specification output exists or overlaps candle output")
    if not api.initialize():
        raise ValueError("MT5 initialization failed; no orders were sent")
    try:
        account = api.account_info()
        if account is None:
            raise ValueError("MT5 account unavailable")
        expected = config.get("mt5", {})
        for field, value in (("login", expected.get("expected_login")),
                             ("server", expected.get("expected_server")),
                             ("currency", config.get("balance_currency"))):
            if value is None or str(getattr(account, field, "")) != str(value):
                raise ValueError(f"Account binding mismatch or missing configuration: {field}")
        info = api.symbol_info(symbol)
        if info is None or getattr(info, "chart_mode", None) != 0:
            raise ValueError("Replay candle export requires a verified bid-based chart")
        rates = api.copy_rates_range(symbol, getattr(api, "TIMEFRAME_" + MT5_NAMES[timeframe]), start, end)
        if rates is None or len(rates) == 0:
            raise ValueError("No candle data returned by MT5")
        rows = []
        previous = None
        for rate in rates:
            opened = datetime.fromtimestamp(int(rate["time"]), tz=timezone.utc)
            if opened < start or opened + timedelta(minutes=MINUTES[timeframe]) > end:
                continue
            if previous is not None and opened <= previous:
                raise ValueError("Duplicate or unordered candles returned by MT5")
            values = [float(rate[key]) for key in ("open", "high", "low", "close")]
            if (not all(math.isfinite(v) and v > 0 for v in values)
                    or values[1] < max(values[0], values[3])
                    or values[2] > min(values[0], values[3])):
                raise ValueError("Invalid OHLC returned by MT5")
            volume = float(rate["tick_volume"])
            if not math.isfinite(volume) or volume < 0:
                raise ValueError("Invalid candle volume")
            rows.append({"date": opened.isoformat(), **dict(zip(("open", "high", "low", "close"), values)),
                         "volume": volume})
            previous = opened
        if not rows:
            raise ValueError("No fully closed candles inside requested range")
        spec = replay_specification(api, config, symbol, timeframe) if spec_output is not None else None
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["date", "open", "high", "low", "close", "volume"])
            writer.writeheader()
            writer.writerows(rows)
        if spec is not None:
            spec_output.parent.mkdir(parents=True, exist_ok=True)
            with spec_output.open("x", encoding="utf-8") as handle:
                json.dump(spec, handle, indent=2, allow_nan=False)
        return {"rows": len(rows), "timeframe": timeframe, "price_basis": "bid",
                "start_utc": rows[0]["date"], "last_open_utc": rows[-1]["date"],
                "output": str(output)}
    finally:
        api.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect", action="store_true", help="Explicitly enable read-only MT5 connection")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", choices=MINUTES, default="1m")
    parser.add_argument("--start", required=True, help="ISO timestamp with UTC offset")
    parser.add_argument("--end", required=True, help="Exclusive ISO timestamp with UTC offset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--spec-output", help="Optional current-quote linear replay assumptions; nonlinear models are refused")
    args = parser.parse_args(argv)
    if not args.connect:
        print("No connection made. Add --connect for an explicit read-only candle export.")
        return 2
    try:
        start, end = utc_time(args.start), utc_time(args.end)
        config = load_config_file(CONFIG_PATH)
        import MetaTrader5 as mt5
        result = export_candles(mt5, config, args.symbol, args.timeframe, start, end, args.output, spec_output=args.spec_output)
    except (ImportError, OSError, ValueError, TypeError) as error:
        print(f"Export failed: {type(error).__name__}. Check account binding, UTC range, terminal data and output path.")
        return 2
    print(f"Exported {result['rows']} closed {args.timeframe} bid candles to {result['output']}. No orders sent.")
    if args.spec_output:
        print("Replay specification uses current spread/conversion and is an approximation for historical candles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
