"""A dated control window opened only at an observed flat account."""

import math
from datetime import datetime, timedelta, timezone

from sal_trade.daily_baseline import account_scope
from sal_trade.runtime import MT5DataError, day_window


def _finite(value, label):
    if isinstance(value, bool):
        raise MT5DataError(f"Invalid flat recovery {label}")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise MT5DataError(f"Invalid flat recovery {label}") from error
    if not math.isfinite(value):
        raise MT5DataError(f"Invalid flat recovery {label}")
    return value


def create_recovery(config, realized, account, all_positions, *, now=None):
    now = now or datetime.now(timezone.utc)
    scope = account_scope(config)
    if not isinstance(all_positions, (list, tuple)) or all_positions:
        raise MT5DataError("Flat recovery requires no open positions across the entire account")
    if not isinstance(account, dict) or not account.get("connected"):
        raise MT5DataError("Connected account required for flat recovery")
    for field in ("login", "server", "currency"):
        if str(account.get(field)) != str(scope[field]):
            raise MT5DataError(f"Flat recovery account mismatch: {field}")
    balance = _finite(account.get("balance"), "balance")
    equity = _finite(account.get("equity"), "equity")
    credit = _finite(account.get("credit", 0.0), "credit")
    realized = _finite(realized, "realized PnL")
    if balance <= 0 or equity <= 0 or abs((balance + credit) - equity) > 0.01:
        raise MT5DataError("Flat recovery requires positive matching balance and equity")
    return {"schema_version": 1, "date": day_window(config, now)[2], "scope": scope,
            "anchor_realized_usc": realized, "opening_debit_usc": min(0.0, realized),
            "observed_at": now.isoformat(), "equity_usc": equity}


def validate_recovery(record, config, *, now=None):
    now = now or datetime.now(timezone.utc)
    start, end, day = day_window(config, now)
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise MT5DataError("Invalid flat recovery record")
    if record.get("date") != day or record.get("scope") != account_scope(config):
        raise MT5DataError("Flat recovery date/account scope mismatch; entry remains blocked")
    try:
        observed = datetime.fromisoformat(record["observed_at"])
    except (KeyError, TypeError, ValueError) as error:
        raise MT5DataError("Invalid flat recovery observation time") from error
    # Allow small backward NTP clock adjustments (up to 60s) without poisoning the day.
    if observed.tzinfo is None or not start <= observed <= end + timedelta(seconds=60):
        raise MT5DataError("Flat recovery observation outside the current risk day")
    anchor = _finite(record.get("anchor_realized_usc"), "cash anchor")
    debit = _finite(record.get("opening_debit_usc"), "opening debit")
    equity = _finite(record.get("equity_usc"), "equity anchor")
    if debit > min(0.0, anchor) + 1e-9 or equity <= 0:
        raise MT5DataError("Flat recovery cannot erase opening losses or grant initial profit credit")
    return record


def control_pnl(record, realized, floating):
    values = [_finite(record.get("opening_debit_usc"), "opening debit"),
              _finite(realized, "realized PnL"),
              -_finite(record.get("anchor_realized_usc"), "cash anchor"),
              _finite(floating, "floating PnL")]
    try:
        result = math.fsum(values)
    except (OverflowError, ValueError) as error:
        raise MT5DataError("Non-finite flat recovery control PnL") from error
    if not math.isfinite(result):
        raise MT5DataError("Non-finite flat recovery control PnL")
    return round(result, 2)
