"""Offline candle replay; never connects to MT5 or Telegram."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from sal_trade.credentials import load_config_file
from sal_trade.replay import ReplaySpec, calibrate_observations, replay


def checked_report_path(output, inputs):
    destination = Path(output).resolve()
    protected_names = {"config.json", "secrets.json", "costs.local.json", "risk_state.json",
                       "telemetry_state.json", "trade_snapshots.csv", "daily_baselines.json",
                       "daily_baselines.local.json", "daily_baseline.json", "engine.lock", "error.log",
                       "signal_decisions.csv", "signal_features.csv", "signal_outcomes.csv",
                       "shadow_pending.json", "report_state.json", "probation_state.json"}
    if destination.name.casefold() in protected_names or destination in {Path(path).resolve() for path in inputs}:
        raise ValueError("Report output must not overwrite an input, configuration, credentials, baseline or runtime file")
    if destination.exists():
        raise ValueError("Report output already exists; choose a new filename")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candles", required=True, help="Bid OHLC CSV; date is UTC candle-open timestamp")
    parser.add_argument("--spec", required=True, help="JSON object of ReplaySpec fields; explicit linear account-currency model")
    parser.add_argument("--config", default=str(ROOT / "sal_trade" / "config.json"))
    parser.add_argument("--output", required=True, help="Output report JSON")
    parser.add_argument("--start", help="Timezone-aware evaluation start; earlier candles provide warmup")
    parser.add_argument("--end", help="Timezone-aware exclusive end")
    parser.add_argument("--monte-carlo-replays", type=int, default=200)
    parser.add_argument("--calibrate", action="store_true",
                        help="Fit an offline binary TP mapping with purged chronological holdout; never enables live filters")
    args = parser.parse_args(argv)
    try:
        destination = checked_report_path(args.output, (args.candles, args.spec, args.config))
        if args.monte_carlo_replays <= 0:
            raise ValueError("monte-carlo-replays must be positive")
        spec = ReplaySpec(**json.loads(Path(args.spec).read_text(encoding="utf-8")))
        report = replay(pd.read_csv(args.candles), spec, load_config_file(args.config),
                        start=args.start, end=args.end, monte_carlo_replays=args.monte_carlo_replays)
        if args.calibrate:
            evaluation = report["monte_carlo_evaluation"]
            report["monte_carlo_calibration"] = calibrate_observations(
                evaluation["observations"], evaluation["horizon_minutes"])
        serialized = json.dumps(report, indent=2, allow_nan=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also protects a file created after the early check.
        with destination.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Replay failed: {error}")
        return 2
    print("Offline replay completed; no broker or Telegram connection.")
    print(json.dumps(report["summary"], indent=2))
    print("Monte Carlo evaluated samples: " + str(report["monte_carlo_evaluation"]["evaluated_count"]))
    if args.calibrate:
        fit = report["monte_carlo_calibration"]
        print("Offline calibration: " + ("fitted; inspect holdout scores" if fit["available"] else fit["reason"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
