"""Validate statement-backed midnight floating without querying a live terminal."""

import json
import math
from datetime import datetime
from pathlib import Path

from sal_trade.runtime import MT5DataError, atomic_json, day_window


BASELINE_PATH = Path(__file__).with_name("daily_baselines.json")
BASIS = "position_profit_plus_swap"


def account_scope(config, *, require_identity=True):
    mt5 = config.get("mt5", {})
    login, server = mt5.get("expected_login"), mt5.get("expected_server")
    currency = config.get("balance_currency")
    if require_identity and (isinstance(login, bool) or not str(login or "").isdigit()
            or int(login) <= 0 or not isinstance(server, str) or not server.strip()
            or not isinstance(currency, str) or not currency.strip()):
        raise MT5DataError("Expected login, server and account currency required for imported baseline")
    magic = mt5.get("magic", 777888)
    if isinstance(magic, bool) or not isinstance(magic, int) or magic <= 0:
        raise MT5DataError("Expected positive integer bot magic for imported baseline")
    magics = sorted({magic, 959595})
    return {"login": int(login) if str(login or "").isdigit() else login,
            "server": server, "currency": currency,
            "timezone": config.get("daily_timezone", "Asia/Jakarta"), "magics": magics}


def _number(value, label, *, positive=False):
    if isinstance(value, bool):
        raise MT5DataError(f"Invalid baseline {label}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise MT5DataError(f"Invalid baseline {label}") from error
    if not math.isfinite(result) or positive and result <= 0:
        raise MT5DataError(f"Invalid baseline {label}")
    return result


def validate_baseline(record, config, *, now=None):
    start, _, day = day_window(config, now)
    scope = account_scope(config)
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise MT5DataError("Unsupported daily baseline schema")
    if record.get("scope") != scope:
        raise MT5DataError("Baseline account, currency, timezone or magic scope mismatch")
    if record.get("date") != day:
        raise MT5DataError("Baseline date does not match current risk day")
    try:
        observed = datetime.fromisoformat(record["observed_at"])
    except (KeyError, TypeError, ValueError) as error:
        raise MT5DataError("Baseline observation timestamp unavailable") from error
    if observed.tzinfo is None or observed != start:
        raise MT5DataError("Baseline must represent the exact configured midnight, not first observation")
    if record.get("basis") != BASIS:
        raise MT5DataError("Baseline must contain position profit plus accrued swap, excluding booked cash fees")
    source = record.get("source")
    if not isinstance(source, str) or not 3 <= len(source.strip()) <= 500:
        raise MT5DataError("Broker statement source reference required")
    positions = record.get("positions")
    if not isinstance(positions, list):
        raise MT5DataError("Baseline positions must be a list")
    normalized = []
    ids = set()
    for position in positions:
        if not isinstance(position, dict):
            raise MT5DataError("Invalid baseline position")
        if set(position) != {"position_id", "volume", "profit_usc", "swap_usc"}:
            raise MT5DataError("Baseline positions require only identity, volume, gross profit and accrued swap")
        identity = position.get("position_id")
        if (isinstance(identity, bool) or not isinstance(identity, int)
                or identity <= 0 or identity in ids):
            raise MT5DataError("Baseline position IDs must be unique positive integers")
        ids.add(identity)
        normalized.append({"position_id": identity,
                           "volume": _number(position.get("volume"), "volume", positive=True),
                           "profit_usc": _number(position.get("profit_usc"), "profit"),
                           "swap_usc": _number(position.get("swap_usc"), "swap")})
    try:
        floating = math.fsum(p["profit_usc"] + p["swap_usc"] for p in normalized)
    except (OverflowError, ValueError) as error:
        raise MT5DataError("Baseline floating aggregate is not finite") from error
    if not math.isfinite(floating):
        raise MT5DataError("Baseline floating aggregate is not finite")
    if "floating_usc" in record and record["floating_usc"] is not None:
        declared = _number(record["floating_usc"], "floating_usc")
        if abs(declared - floating) > 0.02:
            raise MT5DataError("Baseline floating_usc does not match sum of position profit + swap")
    return {"schema_version": 1, "scope": scope, "date": day,
            "observed_at": start.isoformat(), "basis": BASIS, "source": source.strip(),
            "positions": sorted(normalized, key=lambda p: p["position_id"]),
            "floating_usc": floating}


def _records(path):
    try:
        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, TypeError) as error:
        raise MT5DataError("Daily baseline file is unreadable") from error
    if (not isinstance(payload, dict) or payload.get("schema_version") != 1
            or not isinstance(payload.get("records"), list)):
        raise MT5DataError("Invalid daily baseline file schema")
    return payload["records"]


def read_baseline(config, path=BASELINE_PATH, *, now=None):
    records = _records(path)
    day = day_window(config, now)[2]
    current = [record for record in records if isinstance(record, dict) and record.get("date") == day]
    if not current:
        return None
    scope = account_scope(config)
    matching = [record for record in current if record.get("scope") == scope]
    if not matching:
        raise MT5DataError("Current-day baseline exists for a different account or scope")
    if len(matching) != 1:
        raise MT5DataError("Duplicate current-day baselines are not allowed")
    return validate_baseline(matching[0], config, now=now)


def import_baseline(record, config, path=BASELINE_PATH, *, now=None):
    normalized = validate_baseline(record, config, now=now)
    records = _records(path)
    for existing in records:
        if (isinstance(existing, dict) and existing.get("date") == normalized["date"]
                and existing.get("scope") == normalized["scope"]):
            if validate_baseline(existing, config, now=now) == normalized:
                return normalized
            raise MT5DataError("Same-day baseline is immutable; replacement would reset risk accounting")
    records.append(normalized)
    # Retain at most the last 90 daily records to prevent unbounded JSON growth.
    if len(records) > 90:
        records = records[-90:]
    atomic_json(path, {"schema_version": 1, "records": records})
    return normalized
