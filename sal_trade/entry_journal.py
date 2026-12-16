"""Durable MT5 entry intents. The engine lock serializes all journal writers."""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sal_trade.runtime import atomic_json

JOURNAL_PATH = Path(__file__).with_name("entry_journal.json")


def read_journal():
    try:
        with JOURNAL_PATH.open(encoding="utf-8") as source:
            journal = json.load(source)
    except FileNotFoundError:
        return {}
    if not isinstance(journal, dict) or any(
        not isinstance(row, dict) or row.get("status") not in {"pending", "filled", "rejected"}
        for row in journal.values()
    ):
        raise ValueError("Invalid MT5 entry journal")
    return journal


def account_scope(account):
    if account is None or not account.login or not account.server:
        raise ValueError("MT5 account identity is unavailable")
    return hashlib.sha256(f"{account.login}|{account.server}".encode()).hexdigest()


def begin_entry(scope, request, signal, now):
    journal = read_journal()
    if any(row["status"] == "pending" and row.get("scope") == scope for row in journal.values()):
        raise ValueError("Previous MT5 order still needs reconciliation")
    key = f"{scope}|{request['magic']}|{request['symbol']}|{signal['timeframe']}|{signal['time']}"
    reference = "FT-" + hashlib.sha256(key.encode()).hexdigest()[:23]
    if reference in journal:
        raise ValueError("An order was already sent for this candle")
    journal = {ref: row for ref, row in journal.items() if row["created"] >= now - 7 * 86400}
    journal[reference] = {
        "scope": scope, "status": "pending", "created": now,
        "symbol": request["symbol"], "magic": request["magic"], "direction": signal["direction"],
        "timeframe": signal["timeframe"], "candle": signal["time"],
    }
    atomic_json(JOURNAL_PATH, journal)
    return reference


def finish_entry(reference, status, **details):
    journal = read_journal()
    journal[reference].update(status=status, **details)
    atomic_json(JOURNAL_PATH, journal)


def reconcile_entries(mt5, now, *, stale_pending_sec: float = 180.0):
    """Resolve identifiable broker state (deals, positions, orders). Unknown state stays pending."""
    journal = read_journal()
    pending = {ref: row for ref, row in journal.items() if row["status"] == "pending"}
    if not pending:
        return []
    scope = account_scope(mt5.account_info())
    own = {ref: row for ref, row in pending.items() if row["scope"] == scope}
    if not own:
        return list(pending)

    # Pad history queries +/-1 day to tolerate broker server clocks (e.g. UTC+2/+3).
    start = datetime.fromtimestamp(min(row["created"] for row in own.values()), timezone.utc) - timedelta(days=1)
    end = datetime.fromtimestamp(now, timezone.utc) + timedelta(days=1)
    deals = mt5.history_deals_get(start, end)
    active = mt5.orders_get()
    orders = mt5.history_orders_get(start, end)
    positions_fn = getattr(mt5, "positions_get", None)
    positions = positions_fn() if callable(positions_fn) else ()
    if deals is None or active is None or orders is None or positions is None:
        return list(pending)

    terminal_reject_states = (
        getattr(mt5, "ORDER_STATE_CANCELED", 2),
        getattr(mt5, "ORDER_STATE_REJECTED", 5),
        getattr(mt5, "ORDER_STATE_EXPIRED", 6),
    )
    changed = False
    for ref, row in own.items():
        def matches(item):
            return (getattr(item, "symbol", None) == row["symbol"]
                    and getattr(item, "magic", None) == row["magic"]
                    and getattr(item, "comment", None) == ref)

        if any(matches(order) for order in active):
            continue
        matching_positions = [pos for pos in positions if matches(pos)]
        matching_orders = [order for order in orders if matches(order)]
        tickets = {order.ticket for order in matching_orders}
        side = mt5.DEAL_TYPE_BUY if row["direction"] == "BUY" else mt5.DEAL_TYPE_SELL
        fills = [
            deal for deal in deals
            if deal.entry in (mt5.DEAL_ENTRY_IN, mt5.DEAL_ENTRY_INOUT) and deal.type == side
            and deal.symbol == row["symbol"] and deal.magic == row["magic"]
            and (matches(deal) or deal.order in tickets)
        ]
        if fills:
            row.update(status="filled", ticket=int(fills[0].order),
                       volume=sum(float(deal.volume) for deal in fills))
        elif matching_positions:
            row.update(status="filled", ticket=int(matching_positions[0].ticket),
                       volume=sum(float(pos.volume) for pos in matching_positions))
        elif matching_orders and all(getattr(o, "state", None) in terminal_reject_states for o in matching_orders):
            row.update(status="rejected", ticket=int(matching_orders[0].ticket))
        elif not matching_orders and (now - float(row.get("created", now))) >= float(stale_pending_sec):
            row.update(status="rejected", reason="no_broker_record_after_timeout")
        else:
            continue
        changed = True
        pending.pop(ref)
    if changed:
        atomic_json(JOURNAL_PATH, journal)
    return list(pending)
