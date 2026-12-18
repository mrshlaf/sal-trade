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
        qt = dict(config["quant_trend"], retest_enabled=use_retest)
        setup = evaluate_quant_trend_setup(
            symbol,
            bars,
            spread_price=quote["spread_price"],
            digits=quote["digits"],
            multi_tf_dfs=frames if use_retest else {},
            config=dict(config, quant_trend=qt),
            query_broker=False,
            run_ai_filter=False,
            as_of=now,
        )
        result[label] = setup["reason_code"]
        if not setup["has_setup"]:
            continue
        features = {
            key: setup[key] for key in ("entry_price", "stop_price", "target_price", "atr", "rsi", "rvol")
        }
        features.update(
            spread_price=quote["spread_price"], risk_price=setup["sl_distance"], target_rr=setup["tp_rr"]
        )
        if log.record(
            symbol=symbol,
            direction=setup["direction"],
            setup_name=setup["setup_name"],
            candle_time=setup.get("trigger_time", setup["time"]),
            bar_minutes=5 if use_retest else 15,
            decision=f"SHADOW_{label.upper()}",
            features=features,
            version=config.get("version", ""),
        ):
            log.last[symbol] = setup_time
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Repeat until interrupted. Default: one scan.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research_reports" / "shadow_retest")
    args = parser.parse_args(argv)
    from sal_trade import mt5_client as feed

    config = feed.load_config()
    if config.get("strategy_mode") != "quant_trend" or config.get("timeframe") != "15m":
        parser.error("Quant Trend M15 required")
    settings = config.get("signal_logging") or {}
    horizon = int(settings.get("horizon_minutes", 240))
    checkpoint = min(horizon, int(settings.get("checkpoint_minutes", 60)))
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with single_instance(folder / "shadow.lock"):
        logs = recorders(folder)
        last_status = {}
        while True:
            for symbol in config["watched_symbols"]:
                if feed.is_market_open(symbol):
                    bars = feed.get_ohlcv(symbol, timeframe="15m", count=retest.HISTORY, closed_only=True)
                    frames = {
                        tf: feed.get_ohlcv(symbol, timeframe=tf, count=retest.HISTORY, closed_only=True)
                        for tf in ("5m", "30m", "4h")
                    }
                    quote = feed.get_current_quote(symbol)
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
            if not args.watch:
                break
            time.sleep(max(1, int(config.get("scan_interval_sec", 30))))


if __name__ == "__main__":
    main()
