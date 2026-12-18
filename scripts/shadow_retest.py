"""Compare M15 and retest signals on closed MT5 candles. Never sends orders or calls AI."""

import argparse
import csv
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade import retest
from sal_trade.runtime import single_instance
from sal_trade.signal_features import SignalRecorder
from sal_trade.strategy import evaluate_quant_trend_setup
from scripts.shadow_commodity import CommodityAudit, minimum_lot_check
from sal_trade.cost_settings import OBSERVED_COST_PROFILE


class ShadowLog(SignalRecorder):
    """Limit each profile to one signal per M15 decision, including after restart."""

    def __init__(self, folder, label):
        super().__init__(
            str(folder / f"{label}_signals.csv"),
            str(folder / f"{label}_outcomes.csv"),
            str(folder / f"{label}_pending.json"),
        )
        self.last = {}
        if Path(self.features_path).exists():
            minutes = 5 if label == "retest" else 15
            with open(self.features_path, encoding="utf-8", newline="") as handle:
                latest = {row["symbol"]: row["candle_time"] for row in csv.DictReader(handle)}
            for symbol, stamp in latest.items():
                self.last[symbol] = (pd.Timestamp(stamp) + pd.Timedelta(minutes=minutes)).floor("15min")


def recorders(folder):
    folder.mkdir(parents=True, exist_ok=True)
    return {label: ShadowLog(folder, label) for label in ("m15", "retest")}


def shadow_setup(symbol, config, bars, frames, quote, now, *, use_retest, broker_specs=False):
    qt = dict(config["quant_trend"], retest_enabled=use_retest)
    return evaluate_quant_trend_setup(
        symbol, bars, spread_price=quote["spread_price"], digits=quote["digits"],
        multi_tf_dfs=frames, config=dict(config, quant_trend=qt),
        query_broker=broker_specs, run_ai_filter=False, as_of=now,
    )


def record_setup(log, symbol, setup_time, setup, quote, config, label, *, lot=None):
    features = {key: setup[key] for key in ("entry_price", "stop_price", "target_price", "atr", "rsi", "rvol")}
    features.update(spread_price=quote["spread_price"], risk_price=setup["sl_distance"], target_rr=setup["tp_rr"])
    signal_id = log.record(
        symbol=symbol, direction=setup["direction"], setup_name=setup["setup_name"],
        candle_time=setup.get("trigger_time", setup["time"]), bar_minutes=5 if label == "retest" else 15,
        decision=f"SHADOW_{label.upper()}", features=features, version=config.get("version", ""), lot=lot,
    )
    if signal_id:
        log.last[symbol] = setup_time


def compare_commodity(feed, symbol, config, bars, quote, now, log, audit, *, allow_default_costs=False):
    if bars is None or bars.empty or not quote:
        return {"commodity_m15": "DATA_UNAVAILABLE"}
    stamp = str(bars["date"].iloc[-1])
    setup_time = pd.to_datetime(stamp, utc=True) + pd.Timedelta(minutes=15)
    if now.floor("15min") != setup_time or (symbol, stamp) in audit.checked:
        return {}
    setup = shadow_setup(symbol, config, bars, {}, quote, now, use_retest=False, broker_specs=True)
    if not setup["has_setup"]:
        return {"commodity_m15": setup["reason_code"]}
    status, checks = minimum_lot_check(
        feed, config, symbol, setup, now, allow_default_costs=allow_default_costs
    )
    if status == "SHADOW_ELIGIBLE" and log.last.get(symbol) != setup_time:
        record_setup(log, symbol, setup_time, setup, quote, config, "commodity_m15", lot=checks["minimum_lot"])
        if log.last.get(symbol) != setup_time:
            return {"commodity_m15": "LOG_UNAVAILABLE"}
    audit.record(dict(observed_at=now.isoformat(), candle_time=stamp, symbol=symbol, side=setup["direction"],
                      decision=status, spread_price=quote["spread_price"], **checks,
                      **{key: setup[key] for key in ("entry_price", "stop_price", "target_price")}))
    return {"commodity_m15": status, **checks}


def compare(symbol, config, bars, frames, quote, now, logs):
    """One hypothetical entry per eligible signal, before AI and portfolio checks."""
    if bars is None or bars.empty or not quote:
        return {"feed": "DATA_UNAVAILABLE"}
    setup_time = pd.to_datetime(bars["date"].iloc[-1], utc=True) + pd.Timedelta(minutes=15)
    if now.floor("15min") != setup_time:
        return {"feed": "CANDLE_EXPIRED"}
    result = {}
    for label, log in logs.items():
        use_retest = label == "retest"
        if log.last.get(symbol) == setup_time:
            continue
        if not use_retest and now.floor("5min") != setup_time:
            continue
        setup = shadow_setup(symbol, config, bars, frames if use_retest else {}, quote, now, use_retest=use_retest)
        result[label] = setup["reason_code"]
        if not setup["has_setup"]:
            continue
        record_setup(log, symbol, setup_time, setup, quote, config, label)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Repeat until interrupted. Default: one scan.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research_reports" / "shadow_retest")
    parser.add_argument(
        "--commodity-candidate",
        nargs="+",
        default=[],
        help="Screen one or more non-watched symbols separately on M15 (e.g. XAGUSDc US30c AUDUSDc).",
    )
    args = parser.parse_args(argv)
    from sal_trade import mt5_client as feed

    config = feed.load_config()
    if config.get("strategy_mode") != "quant_trend" or config.get("timeframe") != "15m":
        parser.error("Quant Trend M15 required")
    candidates = list(dict.fromkeys(args.commodity_candidate or []))
    watched = set(config["watched_symbols"])
    if any(sym in watched for sym in candidates):
        parser.error("Commodity candidates must be outside watched_symbols")
    candidate_set = set(candidates)
    settings = config.get("signal_logging") or {}
    horizon = int(settings.get("horizon_minutes", 240))
    checkpoint = min(horizon, int(settings.get("checkpoint_minutes", 60)))
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with single_instance(folder / "shadow.lock"):
        logs = recorders(folder)
        symbols = list(config["watched_symbols"])
        if candidates:
            symbols.extend(candidates)
            commodity = ShadowLog(folder, "commodity_m15")
            audit = CommodityAudit(folder)
            print(f"Commodity shadow active for {', '.join(candidates)} on M15", flush=True)
        last_status = {}
        while True:
            for symbol in symbols:
                if feed.is_market_open(symbol):
                    bars = feed.get_ohlcv(symbol, timeframe="15m", count=retest.HISTORY, closed_only=True)
                    quote = feed.get_current_quote(symbol)
                    if symbol in candidate_set:
                        now = pd.Timestamp.now(tz="UTC")
                        result = compare_commodity(
                            feed, symbol, config, bars, quote, now, commodity, audit, allow_default_costs=True
                        )
                    else:
                        frames = {
                            tf: feed.get_ohlcv(symbol, timeframe=tf, count=retest.HISTORY, closed_only=True)
                            for tf in ("5m", "30m", "4h")
                        }
                        now = pd.Timestamp.now(tz="UTC")
                        result = compare(symbol, config, bars, frames, quote, now, logs)
                else:
                    now = pd.Timestamp.now(tz="UTC")
                    result = {"feed": "MARKET_UNAVAILABLE"}
                status = (now.floor("5min"), result)
                if result and last_status.get(symbol) != status:
                    print(now.isoformat(), symbol, result, flush=True)
                    last_status[symbol] = status
            for log in logs.values():
                log.process_due(feed.get_closed_bars_range, horizon_min=horizon, checkpoint_min=checkpoint)
            if candidates:
                commodity.process_due(feed.get_closed_bars_range, horizon_min=horizon, checkpoint_min=checkpoint)
            if not args.watch:
                break
            time.sleep(max(1, int(config.get("scan_interval_sec", 30))))


if __name__ == "__main__":
    main()
