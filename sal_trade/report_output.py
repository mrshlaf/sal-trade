"""Create diagnostic reports without replacing existing user/runtime data."""

import json
import os
from pathlib import Path


def check_report_destination(path, config_path):
    path, config_path = Path(path), Path(config_path)
    protected = {config_path.resolve(), *(config_path.with_name(name).resolve() for name in
                 ("secrets.json", "costs.local.json", "risk_state.json", "telemetry_state.json",
                  "daily_baselines.json", "trade_snapshots.csv", "engine.lock"))}
    if path.resolve() in protected or path.exists() or path.is_symlink():
        raise ValueError("Choose a new report filename outside configuration/runtime state")


def write_new_report(path, document, config_path):
    serialized = json.dumps(document, indent=2, allow_nan=False)
    path = Path(path)
    check_report_destination(path, config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against another process creating the
    # destination after the preflight check.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
