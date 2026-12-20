"""Independent read-only multi-portfolio shadow comparator (P2/P3).

This module MUST NEVER import order execution or call mt5.order_send / live AI quota.
Compares frozen candidate portfolios over identical candles, quotes, costs, and
optional cached AI decisions (tagging missing AI rows explicitly as AI_UNOBSERVED):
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
import json
import math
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

PROMOTION_GATES = {
    "min_weeks": 6,
    "min_closed_trades": 100,
    "min_unique_extra_trades": 30,
    "min_freq_gain_pct": 5.0,
    "min_profit_factor": 1.10,
}


def portfolio_definitions(base_config: dict) -> Dict[str, Dict[str, Any]]:
    """Returns frozen independent portfolio configurations sharing identical base rules."""
    base = copy.deepcopy(base_config)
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
    """Runs all selected portfolios under baseline and 1.5x-cost + 1-bar-delay stress."""
    defs = portfolio_definitions(base_config)
    selected = portfolios or list(defs.keys())
    results = {}
    stress_results = {}
    for name in selected:
        if name not in defs:
            raise ValueError(f"Unknown shadow portfolio: {name}")
        d = defs[name]
        results[name] = replay_portfolio(
            symbol_frames, specs, d["config"], start=start, end=end,
            core_symbols=d["core_symbols"], extra_symbols=d["extra_symbols"],
            h1_priority=d["h1_priority"], audusd_conditional=d["audusd_conditional"],
            tier_a_110=d["tier_a_110"], cost_multiplier=1.0, delay_bars=0,
            ai_decisions=ai_decisions,
        )
        stress_results[name] = replay_portfolio(
            symbol_frames, specs, d["config"], start=start, end=end,
            core_symbols=d["core_symbols"], extra_symbols=d["extra_symbols"],
            h1_priority=d["h1_priority"], audusd_conditional=d["audusd_conditional"],
            tier_a_110=d["tier_a_110"], cost_multiplier=1.5, delay_bars=1,
            ai_decisions=ai_decisions,
        )
    ctrl_key = "control_strict" if "control_strict" in results else selected[0]
    gates = {
        name: evaluate_promotion_gates(
            name, defs[name], results[name], results[ctrl_key], stress_results[name], stress_results[ctrl_key],
        )
        for name in selected
    }
    return {"baseline": results, "stress_15x_delay1": stress_results, "gates": gates, "control": ctrl_key}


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


def write_outputs(out_dir: Path, report: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for name, res in report["baseline"].items():
        s = res["summary"]
        ss = report["stress_15x_delay1"][name]["summary"]
        g = report["gates"][name]
        summary_rows.append({
            "portfolio": name,
            "trades": s["closed_trades"],
            "added": g["added_vs_control"],
            "displaced": g["displaced_vs_control"],
            "net_extra": g["net_extra_trades"],
            "fills_per_100h": s["fills_per_100_active_hours"],
            "freq_gain_pct": g["freq_gain_pct"],
            "net_pnl_usc": s["net_pnl_usc"],
            "pf": s["profit_factor"],
            "close_dd_usc": s["closed_trade_max_drawdown_usc"],
            "mtm_dd_usc": s["mtm_max_drawdown_usc"],
            "stress_net_usc": ss["net_pnl_usc"],
            "boot_p025": g["bootstrap"]["p025"],
            "boot_p975": g["bootstrap"]["p975"],
            "risk_breaches": s["risk_breaches"],
            "duplicate_orders": s["duplicate_orders"],
            "ai_unobserved": s["ai_unobserved_trades"],
            "ready_for_demo": g["ready_for_demo"],
        })
    with (out_dir / "portfolio_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (out_dir / "portfolio_report.json").write_text(
        json.dumps(
            {
                "control": report["control"],
                "promotion_gates": PROMOTION_GATES,
                "gates": report["gates"],
                "baseline_summary": {k: v["summary"] for k, v in report["baseline"].items()},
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
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--portfolios", nargs="*", default=None)
    args = parser.parse_args(argv)

    from sal_trade.credentials import load_config_file

    base_cfg = load_config_file(args.config)
    frames, specs = _load_data_dir(args.data_dir)
    if not frames:
        parser.error("No candles_*.csv + spec_*.json found in --data-dir")
    report = run_comparison(frames, specs, base_cfg, start=args.start, end=args.end, portfolios=args.portfolios)
    write_outputs(args.output_dir, report)
    print(f"Saved {len(report['baseline'])} shadow portfolio comparisons to {args.output_dir}")
    for name, g in report["gates"].items():
        s = report["baseline"][name]["summary"]
        ss = report["stress_15x_delay1"][name]["summary"]
        print(
            f"  {name:<24} trades={s['closed_trades']:>4} net={s['net_pnl_usc']:>+8.2f} USC "
            f"stress={ss['net_pnl_usc']:>+8.2f} ready={g['ready_for_demo']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
