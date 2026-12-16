"""Prints spacing between bot entries over the last N hours (read-only MT5)."""
import argparse
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import MetaTrader5 as mt5
import numpy as np

from sal_trade.mt5_client import ensure_mt5_connected, bot_magics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=14.0)
    args = parser.parse_args(argv)
    if args.hours <= 0:
        print("ERROR: --hours must be positive")
        return 2
    if not ensure_mt5_connected():
        print("ERROR: Cannot connect to MT5")
        return 2
    try:
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(now - timedelta(hours=args.hours), now + timedelta(days=1))
        if deals is None:
            print(f"ERROR: MT5 history unavailable: {mt5.last_error()}")
            return 2
        magics = set(bot_magics())
        # Deduplicate partial entry fills by position_id so one position counts once.
        raw_entries = sorted((d for d in deals
                              if d.entry == mt5.DEAL_ENTRY_IN
                              and d.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL)
                              and d.magic in magics),
                             key=lambda d: getattr(d, "time_msc", d.time * 1000))
        seen_pos = set()
        entries = []
        for d in raw_entries:
            pid = getattr(d, "position_id", 0) or d.ticket
            if pid not in seen_pos:
                seen_pos.add(pid)
                entries.append(d)
        print(f"Total positions opened in last {args.hours:g} hours: {len(entries)}")
        times = [getattr(d, "time_msc", d.time * 1000) / 1000.0 for d in entries]
        diffs = [(times[i] - times[i - 1]) / 60.0 for i in range(1, len(times))]
        if diffs:
            print(f"Average interval between entries: {np.mean(diffs):.1f} minutes")
            print(f"Median interval between entries:  {np.median(diffs):.1f} minutes")
            print(f"Min interval: {np.min(diffs):.1f} mins | Max interval: {np.max(diffs):.1f} mins")
        print("\nRecent 10 entries timeline:")
        for d in entries[-10:]:
            dt = datetime.fromtimestamp(d.time, tz=timezone.utc)
            d_type = "BUY" if d.type == mt5.DEAL_TYPE_BUY else "SELL"
            print(f"  Deal #{d.ticket} | {d.symbol:<8} {d_type:<4} | Time: {dt.strftime('%H:%M:%S UTC')}")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
