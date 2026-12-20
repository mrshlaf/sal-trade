"""Independent read-only multi-portfolio shadow comparator (P2/P3).

Strictly read-only: never imports execution modules, sends orders, posts Telegram,
or calls paid AI APIs. Compares frozen candidate portfolios over identical closed
candles, quotes, costs, and optional cached AI decisions (missing AI entries are
tagged explicitly as AI_UNOBSERVED):
  1. control_live_legacy     : 8 core symbols, soft cap baseline reference
  2. control_strict          : 8 core symbols, P0 strict caps (B<=1.0%, A<=1.5%)
  3. h1_priority             : 8 core symbols, H1-aligned priority ordering
  4. audusd_conditional      : 8 core + AUDUSDc when H1 strong & open<=1 & USD empty
  5. h1_priority_audusd      : H1 priority ordering + conditional AUDUSDc
  6. audusd_gbpjpy_secondary : secondary research (8 core + AUDUSDc + GBPJPYc)
  7. tier_a_110_shadow       : P3 shadow-only (A<=1.10% only if AI permits, B<=1.0%)
"""

from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.replay import ReplaySpec, replay_portfolio

CORE_SYMBOLS = (
    "BTCUSDc", "ETHUSDc", "USOILc", "UKOILc",
    "XAUUSDc", "EURUSDc", "GBPUSDc", "USDJPYc",
)
EXTRA_CANDIDATES = ("AUDUSDc", "GBPJPYc")
PORTFOLIO_SYMBOLS = CORE_SYMBOLS + EXTRA_CANDIDATES
STRESS_CONDITIONS = (
    ("base_10x_0m", 1.0, 0),
    ("cost_15x_0m", 1.5, 0),
    ("delay_10x_1m", 1.0, 1),
    ("stress_15x_1m", 1.5, 1),
)
SESSIONS = ("ASIAN", "LONDON", "LONDON_NY_OVERLAP", "NEW_YORK", "PACIFIC_TRANSITION")

PROMOTION_GATES = {
    "min_weeks": 6,
    "min_closed_trades": 100,
    "min_unique_extra_trades": 30,
    "min_freq_gain_pct": 5.0,
    "min_profit_factor": 1.10,
}


def portfolio_definitions(base_config: dict) -> Dict[str, Dict[str, Any]]:
    """Returns frozen independent portfolio configurations sharing identical base rules."""
    from sal_trade.cost_settings import OBSERVED_COST_PROFILE

    base = copy.deepcopy(base_config)
    tc = base.setdefault("trade_costs", {"require_configured": True, "default": {}, "symbols": {}})
    tc["require_configured"] = True
    tc_syms = tc.setdefault("symbols", {})
    for sym in PORTFOLIO_SYMBOLS:
        if sym not in tc_syms:
            tc_syms[sym] = copy.deepcopy(
                OBSERVED_COST_PROFILE["symbols"].get(sym, OBSERVED_COST_PROFILE["default"])
            )
    if not tc.get("default"):
        tc["default"] = copy.deepcopy(OBSERVED_COST_PROFILE["default"])
    base.setdefault("quant_trend", {})["retest_enabled"] = False
    base.setdefault("dynamic_lot_sizing", {}).update(
        enabled=True, risk_pct=1.5, grade_a_max_risk_pct=1.5, grade_b_max_risk_pct=1.0,
        max_risk_usc=22.0,
    )
    base.setdefault("experiments", {}).update(
        h1_priority_ordering=False,
        audusd_conditional_enabled=False,
        gbpjpy_secondary_enabled=False,
        tier_a_110_enabled=False,
    )

    legacy = copy.deepcopy(base)
    legacy["dynamic_lot_sizing"]["hard_risk_pct_cap"] = False

    strict = copy.deepcopy(base)
    strict["dynamic_lot_sizing"]["hard_risk_pct_cap"] = True

    return {
        "control_live_legacy": {
            "config": legacy,
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": [],
            "h1_priority": False,
            "audusd_conditional": False,
            "tier_a_110": False,
            "expansion": False,
        },
        "control_strict": {
            "config": strict,
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": [],
            "h1_priority": False,
            "audusd_conditional": False,
            "tier_a_110": False,
            "expansion": False,
        },
        "h1_priority": {
            "config": copy.deepcopy(strict),
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": [],
            "h1_priority": True,
            "audusd_conditional": False,
            "tier_a_110": False,
            "expansion": False,
        },
        "audusd_conditional": {
            "config": copy.deepcopy(strict),
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": ["AUDUSDc"],
            "h1_priority": False,
            "audusd_conditional": True,
            "tier_a_110": False,
            "expansion": True,
        },
        "h1_priority_audusd": {
            "config": copy.deepcopy(strict),
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": ["AUDUSDc"],
            "h1_priority": True,
            "audusd_conditional": True,
            "tier_a_110": False,
            "expansion": True,
        },
        "audusd_gbpjpy_secondary": {
            "config": copy.deepcopy(strict),
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": ["AUDUSDc", "GBPJPYc"],
            "h1_priority": False,
            "audusd_conditional": False,
            "tier_a_110": False,
            "expansion": True,
        },
        "tier_a_110_shadow": {
            "config": copy.deepcopy(strict),
            "core_symbols": list(CORE_SYMBOLS),
            "extra_symbols": [],
            "h1_priority": False,
            "audusd_conditional": False,
            "tier_a_110": True,
            "expansion": False,
        },
    }


def load_ai_decisions(path: Path) -> Dict[tuple, Dict[str, Any]]:
    """Loads cached AI decisions from JSON dict/list or signal_decisions.csv (read-only)."""
    if not path or not path.exists():
        return {}
    mapping: Dict[tuple, Dict[str, Any]] = {}
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("symbol") and item.get("time"):
                    mapping[(str(item["symbol"]), str(item["time"]))] = item
        elif isinstance(data, dict):
            for key, item in data.items():
                if not isinstance(item, dict):
                    continue
                if "|" in str(key):
                    sym, stamp = str(key).split("|", 1)
                    mapping[(sym, stamp)] = item
                elif item.get("symbol") and item.get("time"):
                    mapping[(str(item["symbol"]), str(item["time"]))] = item
        return mapping

    # CSV (signal_decisions.csv): retain only explicit AI outcomes per (symbol, candle).
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sym = str(row.get("symbol") or "").strip()
            stamp = str(row.get("time") or row.get("candle_time") or "").strip()
            ai_status = str(row.get("ai_status") or "").strip().lower()
            if not sym or not stamp or ai_status not in ("approved", "rejected"):
                continue
            try:
                conf = float(row["ai_confidence"]) if str(row.get("ai_confidence") or "").strip() else None
            except (TypeError, ValueError):
                conf = None
            raw_risk = row.get("ai_risk_pct")
            try:
                risk_pct = float(raw_risk) if raw_risk not in (None, "") else None
            except (TypeError, ValueError):
                risk_pct = None
            quality = str(row.get("ai_quality") or "").strip().upper() or ("B" if ai_status == "approved" else "C")
            mapping[(sym, stamp)] = {
                "approved": ai_status == "approved",
                "confidence": conf,
                "quality": quality,
                "risk_pct": risk_pct,
            }
    return mapping


def _trade_key(t: dict) -> tuple:
    return (t["symbol"], t["entry_time"], t["direction"])


def paired_weekly_bootstrap(
    candidate_trades: List[dict],
    control_trades: List[dict],
    *,
    seed: int = 20261220,
    samples: int = 5000,
) -> Dict[str, Any]:
    """Paired weekly block bootstrap CI (95%) of net PnL delta vs control."""
    def by_week(trades):
        buckets: Dict[str, float] = {}
        for t in trades:
            wk = pd.Timestamp(t["entry_time"]).tz_convert("UTC").strftime("%G-W%V")
            buckets[wk] = buckets.get(wk, 0.0) + float(t["net_pnl_usc"])
        return buckets

    cw = by_week(candidate_trades)
    bw = by_week(control_trades)
    weeks = sorted(set(cw) | set(bw))
    if not weeks:
        return {"weeks": 0, "delta_usc": 0.0, "p025": 0.0, "p975": 0.0, "without_best_week_usc": 0.0}
    deltas = np.array([cw.get(w, 0.0) - bw.get(w, 0.0) for w in weeks], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(weeks), size=(samples, len(weeks)))
    totals = deltas[idx].sum(axis=1)
    lo, hi = np.quantile(totals, [0.025, 0.975])
    return {
        "weeks": len(weeks),
        "delta_usc": round(float(deltas.sum()), 4),
        "p025": round(float(lo), 4),
        "p975": round(float(hi), 4),
        "without_best_week_usc": round(float(deltas.sum() - deltas.max()), 4),
    }


def evaluate_promotion_gates(
    name: str,
    defn: dict,
    base_res: dict,
    control_res: dict,
    cost_res: dict,
    delay_res: dict,
    stress_res: dict,
    stress_control_res: dict,
) -> Dict[str, Any]:
    """Evaluates frozen P2 promotion thresholds strictly without auto-promoting."""
    s = base_res["summary"]
    cs = control_res["summary"]
    ss = stress_res["summary"]
    scs = stress_control_res["summary"]

    cand_keys = {_trade_key(t) for t in base_res["trades"]}
    ctrl_keys = {_trade_key(t) for t in control_res["trades"]}
    added = len(cand_keys - ctrl_keys)
    displaced = len(ctrl_keys - cand_keys)
    net_extra = added - displaced
    boot = paired_weekly_bootstrap(base_res["trades"], control_res["trades"])
    freq_gain_pct = (
        100.0 * (s["fills_per_100_active_hours"] - cs["fills_per_100_active_hours"]) / cs["fills_per_100_active_hours"]
        if cs["fills_per_100_active_hours"] > 0 else 0.0
    )
    is_expansion = bool(defn.get("expansion"))
    pf = s["profit_factor"]
    checks = {
        "min_weeks": boot["weeks"] >= PROMOTION_GATES["min_weeks"],
        "min_closed_trades": s["closed_trades"] >= PROMOTION_GATES["min_closed_trades"],
        "min_extra_trades": (added >= PROMOTION_GATES["min_unique_extra_trades"]) if is_expansion else True,
        "freq_requirement": (
            freq_gain_pct >= PROMOTION_GATES["min_freq_gain_pct"]
            if is_expansion else s["fills_per_100_active_hours"] >= cs["fills_per_100_active_hours"]
        ),
        "net_positive": s["net_pnl_usc"] > 0,
        "profit_factor": pf is not None and pf >= PROMOTION_GATES["min_profit_factor"],
        "drawdown_ok": s["closed_trade_max_drawdown_usc"] <= cs["closed_trade_max_drawdown_usc"] + 1e-9,
        "cost_15x_ok": cost_res["summary"]["net_pnl_usc"] > 0,
        "delay_1m_ok": delay_res["summary"]["net_pnl_usc"] > 0,
        "stress_positive": ss["net_pnl_usc"] > 0 and ss["net_pnl_usc"] >= scs["net_pnl_usc"],
        "bootstrap_above_zero": (boot["p025"] > 0) if name != "control_strict" else True,
        "zero_safety_breaches": s["risk_breaches"] == 0 and s["duplicate_orders"] == 0,
    }
    return {
        "portfolio": name,
        "added_vs_control": added,
        "displaced_vs_control": displaced,
        "net_extra_trades": net_extra,
        "freq_gain_pct": round(freq_gain_pct, 2),
        "bootstrap": boot,
        "checks": checks,
        "ready_for_demo": all(checks.values()),
    }


def run_comparison(
    symbol_frames: dict,
    specs: dict,
    base_config: dict,
    *,
    start=None,
    end=None,
    ai_decisions: Optional[dict] = None,
    portfolios: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Runs all selected portfolios across the full 4-cell cost/delay stress matrix."""
    defs = portfolio_definitions(base_config)
    selected = portfolios or list(defs.keys())
    matrix: Dict[str, Dict[str, dict]] = {label: {} for label, _, _ in STRESS_CONDITIONS}
    tf_cache: Dict[str, Any] = {}
    setup_cache: Dict[tuple, Any] = {}
    for name in selected:
        if name not in defs:
            raise ValueError(f"Unknown shadow portfolio: {name}")
        d = defs[name]
        for label, mult, delay in STRESS_CONDITIONS:
            matrix[label][name] = replay_portfolio(
                symbol_frames, specs, d["config"], start=start, end=end,
                core_symbols=d["core_symbols"], extra_symbols=d["extra_symbols"],
                h1_priority=d["h1_priority"], audusd_conditional=d["audusd_conditional"],
                tier_a_110=d["tier_a_110"], cost_multiplier=mult, delay_bars=delay,
                ai_decisions=ai_decisions, tf_cache=tf_cache, setup_cache=setup_cache,
            )
            print(f"[shadow_portfolios] done {name} ({label})", flush=True)
    ctrl_key = "control_strict" if "control_strict" in matrix["base_10x_0m"] else selected[0]
    gates = {
        name: evaluate_promotion_gates(
            name,
            defs[name],
            matrix["base_10x_0m"][name],
            matrix["base_10x_0m"][ctrl_key],
            matrix["cost_15x_0m"][name],
            matrix["delay_10x_1m"][name],
            matrix["stress_15x_1m"][name],
            matrix["stress_15x_1m"][ctrl_key],
        )
        for name in selected
    }
    return {
        "baseline": matrix["base_10x_0m"],
        "cost_15x_0m": matrix["cost_15x_0m"],
        "delay_10x_1m": matrix["delay_10x_1m"],
        "stress_15x_delay1": matrix["stress_15x_1m"],
        "gates": gates,
        "control": ctrl_key,
    }


def _load_data_dir(data_dir: Path):
    frames, specs = {}, {}
    for csv_path in sorted(data_dir.glob("candles_*.csv")):
        sym = csv_path.stem[len("candles_"):]
        spec_path = data_dir / f"spec_{sym}.json"
        if not spec_path.exists():
            continue
        frames[sym] = pd.read_csv(csv_path)
        specs[sym] = ReplaySpec(**json.loads(spec_path.read_text(encoding="utf-8")))
    return frames, specs


class _SharedMT5Session:
    """Keeps a single read-only MT5 IPC session open across multi-symbol export calls."""

    def __init__(self, module):
        self._mt5 = module

    def initialize(self, *args, **kwargs):
        return True

    def shutdown(self):
        return None

    def __getattr__(self, name):
        return getattr(self._mt5, name)


def fetch_incremental_mt5_data(data_dir: Path, config: dict, *, days: int = 14) -> List[str]:
    """Read-only incremental closed-M1 export + spec refresh for all portfolio symbols."""
    import MetaTrader5 as mt5
    from scripts.export_mt5_candles import export_candles
    from scripts.research_walkforward import research_spec

    data_dir.mkdir(parents=True, exist_ok=True)
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=1)
    fetched = []
    if not mt5.initialize():
        print("[shadow_portfolios] MT5 initialize failed; reusing cached data", flush=True)
        return fetched
    api = _SharedMT5Session(mt5)
    try:
        for sym in PORTFOLIO_SYMBOLS:
            out_csv = data_dir / f"candles_{sym}.csv"
            spec_path = data_dir / f"spec_{sym}.json"
            start = end - timedelta(days=days)
            existing = None
            if out_csv.exists() and out_csv.stat().st_size > 0:
                try:
                    existing = pd.read_csv(out_csv)
                    if not existing.empty and "date" in existing.columns:
                        last_dt = pd.to_datetime(existing["date"], utc=True).max()
                        if pd.notna(last_dt):
                            start = max(start, (last_dt - timedelta(hours=2)).to_pydatetime())
                except Exception:
                    existing = None
            tmp_csv = data_dir / f".tmp_{sym}.csv"
            try:
                if (end - start).total_seconds() >= 120:
                    export_candles(api, config, sym, "1m", start, end, tmp_csv)
                    new_df = pd.read_csv(tmp_csv)
                    if existing is not None and not existing.empty:
                        merged = pd.concat([existing, new_df], ignore_index=True)
                        merged = merged.drop_duplicates("date").sort_values("date").reset_index(drop=True)
                    else:
                        merged = new_df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
                    merged.to_csv(out_csv, index=False)
                spec, _ = research_spec(api, config, sym)
                spec["base_minutes"] = 1
                spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
                if out_csv.exists() and spec_path.exists():
                    fetched.append(sym)
            except Exception as err:
                print(f"[shadow_portfolios] skip {sym}: {type(err).__name__}: {err}", flush=True)
            finally:
                if tmp_csv.exists():
                    tmp_csv.unlink()
    finally:
        mt5.shutdown()
    return fetched


def write_outputs(out_dir: Path, report: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for name, res in report["baseline"].items():
        s = res["summary"]
        cs = report["cost_15x_0m"][name]["summary"]
        ds = report["delay_10x_1m"][name]["summary"]
        ss = report["stress_15x_delay1"][name]["summary"]
        g = report["gates"][name]
        by_sess = s.get("by_session") or {}
        row = {
            "portfolio": name,
            "trades": s["closed_trades"],
            "added": g["added_vs_control"],
            "displaced": g["displaced_vs_control"],
            "net_extra": g["net_extra_trades"],
            "fills_per_100h": s["fills_per_100_active_hours"],
            "weekday_fills_100h": s.get("weekday_fills_per_100h", 0.0),
            "weekend_fills_100h": s.get("weekend_fills_per_100h", 0.0),
            "freq_gain_pct": g["freq_gain_pct"],
            "net_pnl_usc": s["net_pnl_usc"],
            "pf": s["profit_factor"],
            "close_dd_usc": s["closed_trade_max_drawdown_usc"],
            "mtm_dd_usc": s["mtm_max_drawdown_usc"],
            "cost_15x_usc": cs["net_pnl_usc"],
            "delay_1m_usc": ds["net_pnl_usc"],
            "stress_15x_1m_usc": ss["net_pnl_usc"],
            "without_best_week_usc": g["bootstrap"]["without_best_week_usc"],
            "boot_p025": g["bootstrap"]["p025"],
            "boot_p975": g["bootstrap"]["p975"],
            "risk_breaches": s["risk_breaches"],
            "duplicate_orders": s["duplicate_orders"],
            "ai_unobserved": s["ai_unobserved_trades"],
            "ready_for_demo": g["ready_for_demo"],
        }
        for sess in SESSIONS:
            row[f"sess_{sess.lower()}_usc"] = (by_sess.get(sess) or {}).get("net_pnl_usc", 0.0)
        summary_rows.append(row)
    with (out_dir / "portfolio_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (out_dir / "portfolio_report.json").write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "control": report["control"],
                "promotion_gates": PROMOTION_GATES,
                "gates": report["gates"],
                "baseline_summary": {k: v["summary"] for k, v in report["baseline"].items()},
                "cost_15x_summary": {k: v["summary"] for k, v in report["cost_15x_0m"].items()},
                "delay_1m_summary": {k: v["summary"] for k, v in report["delay_10x_1m"].items()},
                "stress_summary": {k: v["summary"] for k, v in report["stress_15x_delay1"].items()},
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with candles_*.csv and spec_*.json")
    parser.add_argument("--config", type=Path, default=ROOT / "sal_trade" / "config.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ai-decisions", type=Path, default=None, help="Optional cached AI JSON or signal_decisions.csv")
    parser.add_argument("--fetch-and-run", action="store_true", help="Read-only incremental MT5 M1 export before running")
    parser.add_argument("--days", type=int, default=14, help="Lookback days for initial --fetch-and-run export")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--portfolios", nargs="*", default=None)
    args = parser.parse_args(argv)

    from sal_trade.credentials import load_config_file

    base_cfg = load_config_file(args.config)
    if args.fetch_and_run:
        fetched = fetch_incremental_mt5_data(args.data_dir, base_cfg, days=args.days)
        print(f"Incremental read-only MT5 export ready for {len(fetched)}/{len(PORTFOLIO_SYMBOLS)} symbols", flush=True)
    frames, specs = _load_data_dir(args.data_dir)
    if not frames:
        parser.error("No candles_*.csv + spec_*.json found in --data-dir")
    ai_map = load_ai_decisions(args.ai_decisions) if args.ai_decisions else None
    report = run_comparison(
        frames, specs, base_cfg, start=args.start, end=args.end,
        ai_decisions=ai_map, portfolios=args.portfolios,
    )
    write_outputs(args.output_dir, report)
    print(f"Saved {len(report['baseline'])} shadow portfolio comparisons to {args.output_dir}")
    for name, g in report["gates"].items():
        s = report["baseline"][name]["summary"]
        ss = report["stress_15x_delay1"][name]["summary"]
        print(
            f"  {name:<24} trades={s['closed_trades']:>4} net={s['net_pnl_usc']:>+8.2f} USC "
            f"cost1.5={report['cost_15x_0m'][name]['summary']['net_pnl_usc']:>+8.2f} "
            f"delay1={report['delay_10x_1m'][name]['summary']['net_pnl_usc']:>+8.2f} "
            f"stress={ss['net_pnl_usc']:>+8.2f} ready={g['ready_for_demo']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
