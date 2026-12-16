"""Summarize the latest decision per candle without requiring a trade snapshot."""

import csv
from collections import Counter
from datetime import datetime, timezone


PENDING_DECISIONS = frozenset({
    "AI_RETRY_PENDING", "AI_PENDING", "ORDER_RETRY_PENDING", "ORDER_PENDING",
})


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.strip().removesuffix(" UTC"))
    except (AttributeError, ValueError):
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def read_decision_report(path, since=None):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is not None and "decision" not in reader.fieldnames:
            raise ValueError("Decision CSV has no decision column")
        return summarize_decisions(reader, since=since)


def summarize_decisions(rows, *, since=None):
    latest = {}
    runner_events = Counter()
    for row in rows:
        status = str(row.get("decision") or "").strip()
        if not status:
            continue
        stamp = _timestamp(row.get("timestamp"))
        if since is not None and (stamp is None or stamp < since):
            continue
        key = row.get("decision_id")
        if not key:
            candle = _timestamp(row.get("time") or row.get("candle_time"))
            if row.get("symbol") and candle is not None:
                key = (row["symbol"], row.get("timeframe") or "", candle)
        if not key:
            runner_events[row.get("reason_code") or row.get("reason") or status] += 1
            continue
        previous = latest.get(key)
        if previous and previous[0] is not None and stamp is not None and stamp < previous[0]:
            continue
        latest[key] = (stamp, row)

    decisions = Counter()
    reasons = Counter()
    pending = 0
    for _, row in latest.values():
        status = row["decision"].strip()
        decisions[status] += 1
        if status in PENDING_DECISIONS:
            pending += 1
        elif status != "EXECUTED":
            reasons[row.get("reason_code") or row.get("reason") or status] += 1
    return {
        "recorded_candles": len(latest),
        "decisions": decisions,
        "reasons": reasons,
        "pending": pending,
        "runner_events": runner_events,
    }
