"""Reconstruct unified per-candle decisions without letting data waits overwrite outcomes."""

import csv
from collections import Counter
from datetime import datetime, timezone


PENDING_DECISIONS = frozenset({
    "AI_RETRY_PENDING", "AI_PENDING", "ORDER_RETRY_PENDING", "ORDER_PENDING",
})
NON_FINAL_DECISIONS = frozenset({
    "AI_RETRY_PENDING", "AI_PENDING", "ORDER_RETRY_PENDING",
})
POST_TECH_DECISIONS = frozenset({
    "SKIPPED_EXPOSURE", "SKIPPED_CLUSTER", "SKIPPED_LOT",
    "REJECTED_RISK", "REJECTED_PREFLIGHT", "FAILED", "EXECUTED", "AUTO_DISABLED",
})


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).strip().removesuffix(" UTC"))
    except (AttributeError, ValueError):
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _is_data_wait_row(row) -> bool:
    """True for transient feed-availability CANDLE_EXPIRED events, not real order/retest expiry."""
    status = str(row.get("decision") or "").strip()
    if status != "CANDLE_EXPIRED":
        return False
    event_kind = str(row.get("event_kind") or "").strip().lower()
    if event_kind == "feed_wait":
        return True
    if event_kind in ("order_expiry", "retest_expiry", "final"):
        return False
    stage = str(row.get("stage") or "").strip().lower()
    reason = str(row.get("reason") or "").strip().lower()
    if stage in ("retest", "order", "broker") or "retest" in reason:
        return False
    return stage in ("", "preflight")


def _effective_reason(row) -> str:
    status = str(row.get("decision") or "").strip()
    code = str(row.get("reason_code") or "").strip()
    if status in POST_TECH_DECISIONS and (not code or code == "SETUP_READY"):
        return status
    return code or str(row.get("reason") or "").strip() or status


def _classify_event_kind(row) -> str:
    explicit = str(row.get("event_kind") or "").strip().lower()
    if explicit:
        return explicit
    status = str(row.get("decision") or "").strip()
    if _is_data_wait_row(row):
        return "feed_wait"
    if status in ("AI_PENDING", "AI_RETRY_PENDING"):
        return "ai_attempt"
    if status in ("ORDER_PENDING", "ORDER_RETRY_PENDING"):
        return "order_attempt"
    return "conclusion"


def read_decision_report(path, since=None):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is not None and "decision" not in reader.fieldnames:
            raise ValueError("Decision CSV has no decision column")
        return summarize_decisions(reader, since=since)


def summarize_decisions(rows, *, since=None):
    grouped = {}
    runner_events = Counter()
    feed_events = 0
    ai_attempts = 0
    expiry_events_total = 0

    for seq, row in enumerate(rows):
        status = str(row.get("decision") or "").strip()
        if not status:
            continue
        stamp = _timestamp(row.get("timestamp"))
        if since is not None and (stamp is None or stamp < since):
            continue
        if status == "CANDLE_EXPIRED":
            expiry_events_total += 1
        kind = _classify_event_kind(row)
        if kind == "feed_wait":
            feed_events += 1
        elif kind == "ai_attempt":
            ai_attempts += 1

        key = str(row.get("decision_id") or "").strip()
        if not key:
            candle = _timestamp(row.get("time") or row.get("candle_time"))
            if row.get("symbol") and candle is not None:
                key = (row["symbol"], row.get("timeframe") or "", candle)
        if not key:
            runner_events[_effective_reason(row)] += 1
            continue
        grouped.setdefault(key, []).append((stamp, seq, row))

    decisions = Counter()
    reasons = Counter()
    final_decisions = {}
    unresolved_rows = {}
    data_wait_rows = {}
    unresolved_pending = 0
    data_wait_only = 0
    pending_total = 0

    for key, events in grouped.items():
        # Chronological ordering tolerant of out-of-order writes; seq breaks ties.
        events.sort(key=lambda item: (item[0] is not None, item[0] or datetime.min.replace(tzinfo=timezone.utc), item[1]))
        finals = [item for item in events if item[2].get("decision", "").strip() not in NON_FINAL_DECISIONS
                  and not _is_data_wait_row(item[2])]
        if finals:
            # Prefer EXECUTED if somehow present alongside a stale late row; otherwise latest chronological final.
            execs = [item for item in finals if item[2].get("decision", "").strip() == "EXECUTED"]
            chosen_stamp, _, chosen_row = execs[-1] if execs else finals[-1]
            status = chosen_row["decision"].strip()
            eff_reason = _effective_reason(chosen_row)
            normalized = dict(chosen_row)
            if status in POST_TECH_DECISIONS and normalized.get("reason_code") == "SETUP_READY":
                normalized["reason_code"] = eff_reason
            final_decisions[key] = normalized
            decisions[status] += 1
            if status in PENDING_DECISIONS:
                pending_total += 1
                unresolved_pending += 1
            elif status != "EXECUTED":
                reasons[eff_reason] += 1
            continue

        # No final outcome yet: separate pure feed-wait from pending AI/order attempts.
        non_wait = [item for item in events if not _is_data_wait_row(item[2])]
        if non_wait:
            _, _, chosen_row = non_wait[-1]
            status = chosen_row["decision"].strip()
            unresolved_rows[key] = dict(chosen_row)
            decisions[status] += 1
            if status in PENDING_DECISIONS:
                pending_total += 1
                unresolved_pending += 1
            else:
                reasons[_effective_reason(chosen_row)] += 1
        else:
            _, _, chosen_row = events[-1]
            data_wait_rows[key] = dict(chosen_row)
            data_wait_only += 1
            decisions["CANDLE_EXPIRED"] += 1
            reasons[_effective_reason(chosen_row)] += 1

    return {
        "recorded_candles": len(grouped),
        "final_count": len(final_decisions),
        "data_wait_only": data_wait_only,
        "unresolved_pending": unresolved_pending,
        "pending": pending_total,
        "decisions": decisions,
        "reasons": reasons,
        "runner_events": runner_events,
        "feed_events": feed_events,
        "ai_attempts": ai_attempts,
        "expiry_events_total": expiry_events_total,
        "final_decisions": final_decisions,
        "unresolved_rows": unresolved_rows,
        "data_wait_rows": data_wait_rows,
    }
