"""Walk-forward research for the MT5 strategy (offline; never places orders).

Two steps:

  1) fetch  - read-only export of closed 1m bid candles + replay specs from the
              running MT5 terminal (uses export_mt5_candles; 30-day chunks).
     python research_walkforward.py fetch --connect --days 120

  2) run    - rolling walk-forward over every symbol in the data folder:
              for each fold, grid-search parameters on the TRAIN window, then
              trade only the chosen parameters on the next unseen TEST window.
              Only test-window (out-of-sample) trades are counted.
     python research_walkforward.py run --data-dir research_data/<stamp>

Nothing here reads or writes live runtime state (risk_state.json, telemetry,
trade_snapshots.csv) or the live config: config.json is only read, and every
output goes to a new folder. Results are estimates under replay assumptions
(constant current spread, candle-close stop management), not a guarantee.
"""

import argparse
import copy
import csv
import itertools
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG_PATH = ROOT / "sal_trade" / "config.json"
DEFAULT_GRID = "confluence_threshold_pct=65,70,75;exit_r=0.4,0.55,0.7"
QUANT_DEFAULT_GRID = "min_volume_ratio=0.95,1.0,1.05"
QUANT_PERIODS = {"ema_fast", "ema_slow", "rsi_period", "atr_period"}
QUANT_THRESHOLDS = {"min_volume_ratio", "min_trend_strength", "sl_atr_mult", "tp_rr",
                    "rsi_long_min", "rsi_long_max", "rsi_short_min", "rsi_short_max", "max_spread_to_sl"}
HTF_MODES = {0: "off", 1: "not_opposing", 2: "aligned"}   # grid key htf_direction=0,1,2
TF_MINUTES_MAP = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}


# --------------------------------------------------------------------------- fetch
MAX_LINEAR_ERROR = 0.05   # JPY/CAD quotes convert at a moving rate; R metrics are unaffected


def source_timeframe(config):
    if config.get("strategy_mode") == "quant_trend":
        return "1m"
    return str(config.get("timeframe", "1m") or "1m").lower()


def research_spec(api, config, symbol):
    """Replay spec for research. Unlike export_mt5_candles' strict check, the
    money-per-price coefficient is measured on a 1.0 lot (MT5 rounds profit to
    cents, which made small lots look nonlinear) and a small conversion drift
    is accepted and recorded. Read-only."""
    if not api.initialize():
        raise ValueError("MT5 initialization failed")
    try:
        account = api.account_info()
        expected = config.get("mt5", {})
        for field, value in (("login", expected.get("expected_login")), ("server", expected.get("expected_server"))):
            if account is None or (value is not None and str(getattr(account, field, "")) != str(value)):
                raise ValueError(f"Account binding mismatch: {field}")
        info, tick = api.symbol_info(symbol), api.symbol_info_tick(symbol)
        if info is None or tick is None:
            raise ValueError("Symbol specification/quote unavailable")
        coefficients = []
        for side, sign in ((api.ORDER_TYPE_BUY, 1), (api.ORDER_TYPE_SELL, -1)):
            for fraction in (-.02, -.01, .01, .02):
                target = float(tick.ask) * (1 + fraction)
                profit = api.order_calc_profit(side, symbol, 1.0, float(tick.ask), target)
                if profit is None or not math.isfinite(profit):
                    raise ValueError("Cannot measure money per price unit")
                coefficients.append(profit / (sign * (target - float(tick.ask))))
        mid = sorted(coefficients)[len(coefficients) // 2]
        if mid <= 0:
            raise ValueError("Invalid non-positive conversion coefficient")
        error = max(abs(c - mid) / mid for c in coefficients)
        if error > MAX_LINEAR_ERROR:
            raise ValueError(f"Conversion too nonlinear for replay ({error:.1%})")
        tf = source_timeframe(config)
        base_minutes = TF_MINUTES_MAP.get(tf, 1)
        step, vmin, vmax = float(info.volume_step), float(info.volume_min), float(info.volume_max)
        volume = float(config.get("fixed_lots", {}).get(symbol, vmin)) or vmin
        volume = min(vmax, max(vmin, round(round(volume / step) * step, 8)))
        return {"symbol": symbol, "volume": volume, "money_per_price_unit_per_lot": mid,
                "spread_price": float(tick.ask - tick.bid), "point": float(info.point),
                "tick_size": float(info.trade_tick_size), "digits": int(info.digits), "base_minutes": base_minutes,
                "volume_min": vmin, "volume_step": step, "volume_max": float(info.volume_max),
                "stops_level_points": int(info.trade_stops_level),
                "freeze_level_points": int(info.trade_freeze_level)}, error
    finally:
        api.shutdown()


def fetch(symbols, days, out_dir, *, connect):
    if not connect:
        print("No connection made. Add --connect for an explicit read-only candle export.")
        return 2
    import MetaTrader5 as mt5
    from scripts.export_mt5_candles import export_candles
    from sal_trade.credentials import load_config_file

    config = load_config_file(CONFIG_PATH)
    symbols = symbols or config.get("watched_symbols", [])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    chunk_dir = out_dir / "_chunks"
    chunk_dir.mkdir()
    tf = source_timeframe(config)
    base_minutes = TF_MINUTES_MAP.get(tf, 1)
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=base_minutes)
    start = end - timedelta(days=days)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "requested_days": days,
                "timeframe": tf, "strategy_timeframe": config.get("timeframe", tf),
                "start_utc": start.isoformat(), "end_utc": end.isoformat(), "symbols": {}}
    for symbol in symbols:
        info = {"chunks_ok": 0, "chunks_failed": [], "rows": 0}
        parts = []
        chunk_start = start
        index = 0
        chunk_days = 30
        while chunk_start < end:
            chunk_end = min(chunk_start + timedelta(days=chunk_days), end)
            path = chunk_dir / f"{symbol}_{index:02d}.csv"
            try:
                result = export_candles(mt5, config, symbol, tf, chunk_start, chunk_end, path)
                parts.append(path)
                info["chunks_ok"] += 1
                print(f"  {symbol}: {chunk_start:%Y-%m-%d} -> {chunk_end:%Y-%m-%d} {result['rows']} bars", flush=True)
            except Exception as error:  # older chunks may exceed the terminal's history
                info["chunks_failed"].append(f"{chunk_start:%Y-%m-%d}: {type(error).__name__}: {error}")
                print(f"  {symbol}: {chunk_start:%Y-%m-%d} skipped ({error})", flush=True)
            chunk_start = chunk_end
            index += 1
        try:
            spec, linear_error = research_spec(mt5, config, symbol)
            (out_dir / f"spec_{symbol}.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
            info["conversion_linear_error"] = round(linear_error, 6)
        except Exception as error:
            info["spec_error"] = f"{type(error).__name__}: {error}"
            print(f"  {symbol}: spec failed ({error})", flush=True)
            parts = []
        if not parts:
            info["status"] = "failed"
            manifest["symbols"][symbol] = info
            continue
        import pandas as pd
        frame = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("date").sort_values("date")
        frame.to_csv(out_dir / f"candles_{symbol}.csv", index=False)
        info.update(status="ok", rows=len(frame), first=str(frame["date"].iloc[0]), last=str(frame["date"].iloc[-1]))
        manifest["symbols"][symbol] = info
    shutil.rmtree(chunk_dir, ignore_errors=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ok = [s for s, v in manifest["symbols"].items() if v.get("status") == "ok"]
    print(f"Fetched {len(ok)}/{len(symbols)} symbols into {out_dir}. No orders were sent.")
    return 0 if ok else 2


# --------------------------------------------------------------------------- grid
def parse_grid(text):
    grid = {}
    for part in filter(None, (p.strip() for p in text.split(";"))):
        key, values = part.split("=", 1)
        grid[key.strip()] = [float(v) for v in values.split(",") if v.strip()]
    if not grid:
        raise ValueError("Empty parameter grid")
    return grid


def apply_params(base, params):
    """Returns a config copy with grid parameters applied (live config untouched)."""
    cfg = copy.deepcopy(base)
    quant_trend = cfg.get("strategy_mode") == "quant_trend"
    for key, value in params.items():
        if quant_trend and key in QUANT_PERIODS:
            if not math.isfinite(value) or value <= 0 or int(value) != value:
                raise ValueError(f"Quant Trend grid parameter {key} requires a positive integer")
            cfg.setdefault("quant_trend", {})[key] = int(value)
        elif quant_trend and key in QUANT_THRESHOLDS:
            if not math.isfinite(value):
                raise ValueError(f"Quant Trend grid parameter {key} must be finite")
            cfg.setdefault("quant_trend", {})[key] = float(value)
        elif quant_trend and key in {"confluence_threshold_pct", "max_trigger_candle_atr",
                                     "max_ema21_distance_atr", "htf_direction", "channel_period",
                                     "swing_sl_atr_mult"}:
            raise ValueError(f"Grid parameter {key} does not affect Quant Trend")
        elif key == "exit_r":
            # One knob for the whole exit ladder, as in the live config (all 0.7).
            cfg.setdefault("partial_take_profit", {})["trigger_r"] = value
            cfg.setdefault("trailing_stop", {})["activation_r"] = value
            cfg["bep_trigger_r"] = value
        elif key == "trail_distance_r":
            cfg.setdefault("trailing_stop", {})["trail_distance_r"] = value
        elif key == "partial_ratio":
            cfg.setdefault("partial_take_profit", {})["ratio"] = value
        elif key == "confluence_threshold_pct":
            cfg["confluence_threshold_pct"] = value
        elif key == "sl_atr_mult":
            cfg.setdefault("stop_loss", {})["atr_mult"] = value
        elif key in ("max_trigger_candle_atr", "max_ema21_distance_atr"):
            cfg.setdefault("entry_filters", {})[key] = value or None   # 0 = filter off
        elif key == "htf_direction":
            cfg.setdefault("entry_filters", {})["htf_direction_filter"] = HTF_MODES[int(value)]
        elif key == "channel_period":
            cfg.setdefault("swing_donchian", {})["channel_period"] = int(value)
        elif key == "swing_sl_atr_mult":
            cfg.setdefault("swing_donchian", {})["sl_atr_mult"] = float(value)
        elif key == "chandelier_atr_mult":
            cfg.setdefault("trailing_stop", {})["atr_mult"] = float(value)
        else:
            raise ValueError(f"Unsupported grid parameter: {key}")
    return cfg


def grid_combinations(grid):
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


# --------------------------------------------------------------------------- metrics
def metrics(trades):
    n = len(trades)
    if not n:
        return {"trades": 0, "expectancy_r": None, "win_rate_pct": None, "profit_factor": None,
                "net_usc": 0.0, "net_r": 0.0, "max_drawdown_r": 0.0, "t_stat": None,
                "avg_mfe_r": None, "avg_mae_r": None}
    # Sort chronologically by exit_time so portfolio max_drawdown_r is deterministic and valid.
    ordered = sorted(trades, key=lambda t: (str(t.get("exit_time") or ""), str(t.get("symbol") or "")))
    rs = [t["net_r"] for t in ordered]
    wins = sum(r > 0 for r in rs)
    gross_win_r = sum(r for r in rs if r > 0)
    gross_loss_r = -sum(r for r in rs if r < 0)
    equity = peak = drawdown = 0.0
    for r in rs:
        equity += r
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    mean = sum(rs) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rs) / (n - 1)) if n > 1 else 0.0
    return {"trades": n, "expectancy_r": mean, "win_rate_pct": 100 * wins / n,
            "profit_factor": gross_win_r / gross_loss_r if gross_loss_r else None,
            "net_usc": sum(t["net_pnl_usc"] for t in ordered), "net_r": sum(rs),
            "max_drawdown_r": drawdown,
            # t-stat of mean R: rough signal-vs-noise check (>2 is meaningful).
            "t_stat": mean / (std / math.sqrt(n)) if std > 0 else None,
            "avg_mfe_r": sum(t.get("mfe_r", 0) for t in ordered) / n,
            "avg_mae_r": sum(t.get("mae_r", 0) for t in ordered) / n}


def score(m, min_trades):
    """Train-window objective: expectancy (mean net R) with a minimum sample."""
    if m["trades"] < min_trades or m["expectancy_r"] is None:
        return None
    return m["expectancy_r"]


# --------------------------------------------------------------------------- run
def run_symbol(job):
    """Worker: all folds for one symbol. Shares one signal cache across the grid."""
    import pandas as pd
    from sal_trade.replay import ReplaySpec, replay, validate_candles

    symbol, data_dir, base_cfg, grid, train_days, test_days, warmup_days, min_trades, max_folds = job
    started = time.time()
    spec = ReplaySpec(**json.loads((Path(data_dir) / f"spec_{symbol}.json").read_text(encoding="utf-8")))
    candles = validate_candles(pd.read_csv(Path(data_dir) / f"candles_{symbol}.csv"), base_minutes=spec.base_minutes)
    caches = {}  # one signal cache per signal-shaping setting (stop width, entry filters)
    first = candles["date"].iloc[0] + pd.Timedelta(days=warmup_days)
    last = candles["date"].iloc[-1] + pd.Timedelta(minutes=spec.base_minutes)
    combos = grid_combinations(grid)

    def run(cfg, start, end):
        key = signal_key(cfg)
        return replay(candles, spec, cfg, start=start, end=end, monte_carlo_replays=1,
                      setup_cache=caches.setdefault(key, {}))["trades"]

    folds = []
    baseline_trades, selected_trades = [], []
    train_start = first
    while train_start + pd.Timedelta(days=train_days + test_days) <= last:
        if max_folds and len(folds) >= max_folds:
            break
        train_end = train_start + pd.Timedelta(days=train_days)
        test_end = train_end + pd.Timedelta(days=test_days)
        ranked = []
        for params in combos:
            m = metrics(run(apply_params(base_cfg, params), train_start, train_end))
            ranked.append((score(m, min_trades), params, m))
        eligible = [r for r in ranked if r[0] is not None]
        best = max(eligible, key=lambda r: (r[0], r[2]["trades"])) if eligible else None
        # Abstain on this symbol for the fold if no setting was profitable in-sample.
        trade_symbol = best is not None and best[0] > 0
        base_test = run(base_cfg, train_end, test_end)
        chosen_test = run(apply_params(base_cfg, best[1]), train_end, test_end) if trade_symbol else []
        for t in base_test:
            t["fold"] = len(folds)
        for t in chosen_test:
            t["fold"] = len(folds)
            t["params"] = json.dumps(best[1], sort_keys=True)
        baseline_trades += base_test
        selected_trades += chosen_test
        folds.append({"train_start": train_start.isoformat(), "train_end": train_end.isoformat(),
                      "test_end": test_end.isoformat(),
                      "chosen_params": best[1] if best else None,
                      "train_metrics": best[2] if best else None,
                      "traded_out_of_sample": trade_symbol,
                      "test_baseline": metrics(base_test), "test_selected": metrics(chosen_test)})
        best_text = f"{best[0]:+.3f}R" if best else f"none (<{min_trades} train trades)"
        print(f"  {symbol} fold {len(folds)}: train best {best_text} -> "
              f"{'TRADE ' + json.dumps(best[1]) if trade_symbol else 'ABSTAIN'} | "
              f"test baseline {len(base_test)} trades, selected {len(chosen_test)}", flush=True)
        train_start = train_start + pd.Timedelta(days=test_days)
    return {"symbol": symbol, "folds": folds, "baseline_trades": baseline_trades,
            "selected_trades": selected_trades,
            "signals_evaluated": sum(len(c) for c in caches.values()),
            "seconds": round(time.time() - started, 1),
            "data_first": candles["date"].iloc[0].isoformat(), "data_last": last.isoformat()}


def group_metrics(trades, key):
    groups = {}
    for t in trades:
        groups.setdefault(str(t.get(key) or "unknown"), []).append(t)
    return {name: metrics(items) for name, items in sorted(groups.items())}


def recommendations(baseline_by_setup, baseline_by_symbol, selected_by_symbol, min_n):
    notes = []
    for name, m in baseline_by_setup.items():
        if m["trades"] >= min_n and m["expectancy_r"] is not None and m["expectancy_r"] < 0:
            notes.append(f"Setup '{name}': expectancy {m['expectancy_r']:+.3f}R over {m['trades']} OOS trades -> "
                         f"candidate to disable (verify on more data first).")
    for name, m in baseline_by_symbol.items():
        sel = selected_by_symbol.get(name, {})
        if m["trades"] >= min_n and m["expectancy_r"] is not None and m["expectancy_r"] < 0 and not sel.get("trades"):
            notes.append(f"Symbol {name}: negative with current config and walk-forward abstained every fold -> "
                         f"candidate to remove from watched_symbols.")
    if not notes:
        notes.append(f"No setup/symbol reached {min_n} OOS trades with clearly negative expectancy; "
                     f"collect more data before changing the live config.")
    return notes


def fmt(value, spec="+.3f"):
    return "-" if value is None else format(value, spec)


def table(title, rows):
    lines = [f"### {title}", "", "| Name | Trades | Win % | Expectancy (R) | PF | Net R | Max DD (R) | t-stat |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in rows.items():
        lines.append(f"| {name} | {m['trades']} | {fmt(m['win_rate_pct'], '.1f')} | {fmt(m['expectancy_r'])} | "
                     f"{fmt(m['profit_factor'], '.2f')} | {fmt(m['net_r'], '+.2f')} | {fmt(m['max_drawdown_r'], '.2f')} | "
                     f"{fmt(m.get('t_stat'), '.2f')} |")
    return "\n".join(lines) + "\n"


def write_trades(path, trades):
    keys = ["symbol", "fold", "setup_name", "confluence_score_pct", "direction", "entry_time", "exit_time",
            "entry", "exit", "initial_sl", "final_sl", "tp", "exit_reason", "partial_tp_hit",
            "net_pnl_usc", "net_r", "mfe_r", "mae_r", "params"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trades)


def run(args):
    from sal_trade.credentials import load_config_file

    data_dir = Path(args.data_dir)
    symbols = args.symbols or sorted(p.stem[len("candles_"):] for p in data_dir.glob("candles_*.csv"))
    symbols = [s for s in symbols if (data_dir / f"spec_{s}.json").exists()]
    if not symbols:
        print("No candles_<SYMBOL>.csv + spec_<SYMBOL>.json pairs found. Run the fetch step first.")
        return 2
    base_cfg = load_config_file(args.config)   # read-only; includes costs.local.json
    default_grid = QUANT_DEFAULT_GRID if base_cfg.get("strategy_mode") == "quant_trend" else DEFAULT_GRID
    grid = parse_grid(args.grid or default_grid)
    for params in grid_combinations(grid):
        apply_params(base_cfg, params)
    out_dir = Path(args.output_dir or (ROOT / "research_reports" / datetime.now().strftime("wf_%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"Walk-forward: {len(symbols)} symbols, {len(grid_combinations(grid))} param sets, "
          f"train {args.train_days}d / test {args.test_days}d, warmup {args.warmup_days}d, jobs {args.jobs}", flush=True)
    jobs = [(s, str(data_dir), base_cfg, grid, args.train_days, args.test_days, args.warmup_days,
             args.min_trades, args.max_folds) for s in symbols]
    results, failures = [], {}

    def collect(symbol, compute):
        try:
            result = compute()
            results.append(result)
            print(f"[done] {symbol}: {len(result['folds'])} folds in {result['seconds']}s", flush=True)
        except Exception as error:
            failures[symbol] = f"{type(error).__name__}: {error}"
            print(f"[fail] {symbol}: {failures[symbol]}", flush=True)

    if args.jobs <= 1:
        for job in jobs:  # in-process: simpler to debug, no subprocess start cost
            collect(job[0], lambda job=job: run_symbol(job))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_symbol, job): job[0] for job in jobs}
            for future in as_completed(futures):
                collect(futures[future], future.result)

    baseline = [t for r in results for t in r["baseline_trades"]]
    selected = [t for r in results for t in r["selected_trades"]]
    by_setup = group_metrics(baseline, "setup_name")
    by_symbol = group_metrics(baseline, "symbol")
    sel_symbol = group_metrics(selected, "symbol")
    report = {
        "created": datetime.now(timezone.utc).isoformat(),
        "settings": {"data_dir": str(data_dir), "config": str(args.config), "grid": grid,
                     "train_days": args.train_days, "test_days": args.test_days,
                     "warmup_days": args.warmup_days, "min_trades": args.min_trades},
        "out_of_sample": {"baseline_current_config": metrics(baseline),
                          "walk_forward_selected": metrics(selected)},
        "baseline_by_setup": by_setup, "baseline_by_symbol": by_symbol,
        "baseline_by_exit_reason": group_metrics(baseline, "exit_reason"),
        "selected_by_symbol": sel_symbol, "selected_by_setup": group_metrics(selected, "setup_name"),
        "folds": {r["symbol"]: r["folds"] for r in results},
        "failures": failures,
        "recommendations": recommendations(by_setup, by_symbol, sel_symbol, args.min_trades),
        "limitations": [
            "Only out-of-sample (test window) trades are counted; train results pick parameters only.",
            "Replay uses constant current spread, candle-close stop management and linear USC conversion.",
            "Per-symbol replay: portfolio limits (max open trades, cluster guard, shared daily loss) are not simulated.",
            "Few trades per fold make any single number noisy; check t-stat and trade counts before acting.",
            "No setting is applied to the live bot automatically.",
        ],
    }
    (out_dir / "walkforward_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    write_trades(out_dir / "oos_trades_baseline.csv", baseline)
    write_trades(out_dir / "oos_trades_selected.csv", selected)

    b, s = report["out_of_sample"]["baseline_current_config"], report["out_of_sample"]["walk_forward_selected"]
    md = [f"# Walk-forward report ({datetime.now():%Y-%m-%d %H:%M})", "",
          f"Train {args.train_days}d -> test {args.test_days}d, rolling. Grid: `{args.grid}`. "
          f"Only out-of-sample trades are counted.", "",
          table("Out-of-sample: current config vs walk-forward selected",
                {"Current config": b, "Walk-forward selected": s}),
          table("Current config by setup (OOS)", by_setup),
          table("Current config by symbol (OOS)", by_symbol),
          table("Current config by exit reason (OOS)", report["baseline_by_exit_reason"]),
          table("Walk-forward selected by symbol (OOS)", sel_symbol),
          "### Recommendations (review before changing the live config)", "",
          *[f"- {n}" for n in report["recommendations"]], "",
          "### Parameter choices per fold", ""]
    for r in sorted(results, key=lambda x: x["symbol"]):
        choices = [("ABSTAIN" if not f["traded_out_of_sample"] else json.dumps(f["chosen_params"])) for f in r["folds"]]
        md.append(f"- **{r['symbol']}**: " + " | ".join(choices))
    if failures:
        md += ["", "### Failures", ""] + [f"- {k}: {v}" for k, v in failures.items()]
    md += ["", "### Limitations", ""] + [f"- {x}" for x in report["limitations"]]
    (out_dir / "walkforward_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + table("Out-of-sample summary", {"Current config": b, "Walk-forward selected": s}))
    print(f"Report folder: {out_dir}")
    return 0 if results else 2


# --------------------------------------------------------------------------- compare
# realistic costs = sal_trade.cost_settings.OBSERVED_COST_PROFILE (measured on live fills).
def _realistic_costs():
    from sal_trade.cost_settings import OBSERVED_COST_PROFILE
    return {"require_configured": True, **copy.deepcopy(OBSERVED_COST_PROFILE)}


ZERO_COSTS = {"require_configured": True,
              "default": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 0.0},
              "symbols": {}}
# Config sections that change which signals exist (one signal cache per distinct value).
SIGNAL_KEYS = ("strategy_mode", "swing_donchian", "quant_trend", "stop_loss", "take_profit",
               "entry_filters", "adversarial_debate", "volume_confirmation", "top_down_bounce",
               "crypto_macro_veto", "timeframe")
DEFAULT_SCENARIOS = {
    "baseline": {},
    "cooldown_off": {"loss_cooldown_sec": 0},
    "cooldown_5m": {"loss_cooldown_sec": 300},
    "bep_0.4": {"bep_trigger_r": 0.4},
    "bep_0.5": {"bep_trigger_r": 0.5},
    "breakout_vol_off": {"volume_confirmation": {"min_breakout_rvol": 0.0}},
    "no_divergence_veto": {"adversarial_debate": {"check_rsi_divergence": False}},
    "wick_veto_15m_only": {"adversarial_debate": {"htf_wick_timeframes": ["15m"]}},
}


def deep_merge(base, override):
    """Returns a copy of base with override applied recursively (dicts merged, rest replaced).

    'trade_costs' is replaced wholesale when overridden so per-symbol keys from another
    cost profile never leak into the overridden scenario.
    """
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key == "trade_costs":
            result[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def signal_key(cfg):
    return json.dumps({k: cfg.get(k) for k in SIGNAL_KEYS}, sort_keys=True, default=str)


def tier_label(trade, cfg):
    """Risk tier the live sizer would have assigned (risk_guardian.determine_risk_tier)."""
    dyn = cfg.get("dynamic_lot_sizing") or {}
    if not dyn.get("risk_tiering_enabled", True):
        return "Standard"
    raw_score = trade.get("confluence_score_pct")
    score = float(raw_score) if raw_score is not None else 70.0
    raw_rvol = trade.get("rvol")
    rvol = float(raw_rvol) if raw_rvol is not None else 1.0
    high_spread = (trade.get("spread_atr") or 0) > 1.0
    if high_spread or score < 65.0:
        return "Tier-3"
    if score >= float(dyn.get("tier1_min_confluence", 80.0)) and rvol >= 1.10:
        return "Tier-1"
    return "Tier-2"


def run_compare_symbol(job):
    """Worker: every scenario over the whole post-warmup period for one symbol."""
    import pandas as pd
    from sal_trade.replay import ReplaySpec, replay, validate_candles

    symbol, data_dir, base_cfg, scenarios, warmup_days = job
    started = time.time()
    spec = ReplaySpec(**json.loads((Path(data_dir) / f"spec_{symbol}.json").read_text(encoding="utf-8")))
    candles = validate_candles(pd.read_csv(Path(data_dir) / f"candles_{symbol}.csv"), base_minutes=spec.base_minutes)
    start = candles["date"].iloc[0] + pd.Timedelta(days=warmup_days)
    out = {}
    grouped = {}
    for name, overrides in scenarios.items():
        cfg = deep_merge(base_cfg, overrides)
        grouped.setdefault(signal_key(cfg), []).append((name, cfg))
    for items in grouped.values():
        setup_cache = {}
        for name, cfg in items:
            trades = replay(candles, spec, cfg, start=start, monte_carlo_replays=1,
                            setup_cache=setup_cache)["trades"]
            for trade in trades:
                trade["scenario"] = name
                trade["tier"] = tier_label(trade, cfg)
                trade["month"] = str(trade["exit_time"])[:7]
            out[name] = trades
            print(f"  {symbol} {name}: {len(trades)} trades, net {sum(t['net_r'] for t in trades):+.1f}R", flush=True)
        setup_cache.clear()
    return {"symbol": symbol, "scenarios": out, "seconds": round(time.time() - started, 1),
            "period_start": start.isoformat()}


def bucket(value, edges):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(value):
        return "unknown"
    if value < edges[0]:
        return f"< {edges[0]:g}"
    for low, high in zip(edges, edges[1:]):
        if low <= value < high:
            return f"[{low:g}, {high:g})"
    return f">= {edges[-1]:g}"


def compare(args):
    from sal_trade.credentials import load_config_file

    data_dir = Path(args.data_dir)
    symbols = args.symbols or sorted(p.stem[len("candles_"):] for p in data_dir.glob("candles_*.csv"))
    symbols = [s for s in symbols if (data_dir / f"spec_{s}.json").exists()]
    if not symbols:
        print("No candles_<SYMBOL>.csv + spec_<SYMBOL>.json pairs found. Run the fetch step first.")
        return 2
    base_cfg = load_config_file(args.config)
    live_costs = copy.deepcopy(base_cfg.get("trade_costs"))
    base_cfg["trade_costs"] = {"live": live_costs, "zero": ZERO_COSTS, "realistic": _realistic_costs()}[args.costs]
    scenarios = dict(DEFAULT_SCENARIOS)
    if args.scenarios:
        scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    if args.costs != "live":
        scenarios["baseline_live_cost_reserves"] = {"trade_costs": live_costs}
    if "baseline" not in scenarios:
        raise ValueError("Scenario set must contain 'baseline'")
    out_dir = Path(args.output_dir or (ROOT / "research_reports" / datetime.now().strftime("cmp_%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"Compare: {len(symbols)} symbols x {len(scenarios)} scenarios, costs={args.costs}, "
          f"warmup {args.warmup_days}d, jobs {args.jobs}", flush=True)
    jobs = [(s, str(data_dir), base_cfg, scenarios, args.warmup_days) for s in symbols]
    results, failures = [], {}

    def collect(symbol, compute):
        try:
            result = compute()
            results.append(result)
            print(f"[done] {symbol} in {result['seconds']}s", flush=True)
        except Exception as error:
            failures[symbol] = f"{type(error).__name__}: {error}"
            print(f"[fail] {symbol}: {failures[symbol]}", flush=True)

    if args.jobs <= 1:
        for job in jobs:
            collect(job[0], lambda job=job: run_compare_symbol(job))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_compare_symbol, job): job[0] for job in jobs}
            for future in as_completed(futures):
                collect(futures[future], future.result)

    by_scenario = {name: [t for r in results for t in r["scenarios"].get(name, [])] for name in scenarios}
    base = by_scenario["baseline"]
    overall = {name: metrics(trades) for name, trades in by_scenario.items()}
    sym_names = sorted({r["symbol"] for r in results})
    months = sorted({t["month"] for trades in by_scenario.values() for t in trades})

    def per(trades, key, name):
        return sum(t["net_r"] for t in trades if t.get(key) == name)

    consistency = {}
    for name, trades in by_scenario.items():
        if name == "baseline":
            continue
        sym_better = sum(per(trades, "symbol", s) > per(base, "symbol", s) + 1e-9 for s in sym_names)
        month_better = sum(per(trades, "month", m) > per(base, "month", m) + 1e-9 for m in months)
        consistency[name] = {"delta_net_r": overall[name]["net_r"] - overall["baseline"]["net_r"],
                             "symbols_better": f"{sym_better}/{len(sym_names)}",
                             "months_better": f"{month_better}/{len(months)}"}

    md = [f"# Scenario comparison ({datetime.now():%Y-%m-%d %H:%M})", "",
          f"Data: `{data_dir}` · costs: **{args.costs}** · warmup {args.warmup_days}d · "
          f"period from {min(r['period_start'] for r in results)[:10] if results else '-'}. "
          "Each scenario replays the same candles; only the listed overrides differ.", "",
          table("Overall", overall),
          "### Versus baseline (net R difference and consistency)", "",
          "| Scenario | Δ net R | Symbols better | Months better |", "|---|---:|---:|---:|"]
    md += [f"| {n} | {c['delta_net_r']:+.1f} | {c['symbols_better']} | {c['months_better']} |"
           for n, c in consistency.items()]
    md += ["", "### Expectancy (R) per symbol", "",
           "| Symbol | " + " | ".join(scenarios) + " |", "|---|" + "---:|" * len(scenarios)]
    for s in sym_names:
        cells = []
        for name in scenarios:
            m = metrics([t for t in by_scenario[name] if t["symbol"] == s])
            cells.append(f"{fmt(m['expectancy_r'])} ({m['trades']})")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md += ["", "### Net R per month", "", "| Month | " + " | ".join(scenarios) + " |",
           "|---|" + "---:|" * len(scenarios)]
    for month in months:
        md.append(f"| {month} | " + " | ".join(f"{per(by_scenario[n], 'month', month):+.1f}" for n in scenarios) + " |")
    md += ["", "## Baseline breakdowns (validate live-data hypotheses on history)", ""]
    for key, title, edges in (("rvol", "By RVOL at entry", [0, 0.8, 1.1, 1.5, 3.0]),
                              ("tier", "By risk tier the live sizer would assign", None),
                              ("direction", "By direction", None),
                              ("setup_name", "By setup", None),
                              ("confluence_score_pct", "By confluence score", [0, 65, 70, 75, 80, 90, 101]),
                              ("adx", "By ADX", [0, 15, 20, 25, 35, 100]),
                              ("entry_hour_utc", "By entry hour (UTC)", [0, 3, 6, 9, 12, 15, 18, 21, 24]),
                              ("exit_reason", "By exit reason", None)):
        groups = {}
        for trade in base:
            label = bucket(trade.get(key), edges) if edges else str(trade.get(key))
            groups.setdefault(label, []).append(trade)
        md.append(table(title, {k: metrics(v) for k, v in sorted(groups.items())}))
    if failures:
        md += ["### Failures", ""] + [f"- {k}: {v}" for k, v in failures.items()]
    md += ["", "### Limitations", "",
           "- Per-symbol replay: no portfolio limits (max open trades, cluster guard, shared daily loss).",
           "- Constant current spread, candle-close stop management, linear USC conversion.",
           "- Choosing the best of several scenarios on one period overfits; prefer changes that win "
           "on most symbols AND most months, and confirm with live shadow data."]
    (out_dir / "compare_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "compare_report.json").write_text(json.dumps(
        {"overall": overall, "consistency": consistency, "scenarios": scenarios, "costs": args.costs,
         "failures": failures}, indent=2, default=str), encoding="utf-8")
    all_trades = [t for trades in by_scenario.values() for t in trades]
    keys = ["scenario", "symbol", "direction", "setup_name", "confluence_score_pct", "rvol", "adx", "tier",
            "entry_hour_utc", "entry_time", "exit_time", "exit_reason", "net_pnl_usc", "net_r", "mfe_r",
            "mae_r", "partial_tp_hit", "month"]
    with open(out_dir / "compare_trades.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_trades)
    print("\n" + table("Overall", overall))
    print(f"Report folder: {out_dir}")
    return 0 if results else 2


def compare_portfolio(args):
    from scripts.shadow_portfolios import main as portfolio_main

    cli = ["--data-dir", str(args.data_dir), "--config", str(args.config), "--output-dir", str(args.output_dir)]
    if args.ai_decisions:
        cli.extend(["--ai-decisions", str(args.ai_decisions)])
    if args.start:
        cli.extend(["--start", args.start])
    if args.end:
        cli.extend(["--end", args.end])
    if args.portfolios:
        cli.extend(["--portfolios", *args.portfolios])
    return portfolio_main(cli)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="Read-only MT5 candle export for research")
    f.add_argument("--connect", action="store_true", help="Explicitly allow a read-only MT5 connection")
    f.add_argument("--symbols", nargs="*")
    f.add_argument("--days", type=int, default=120)
    f.add_argument("--out-dir", default=str(ROOT / "research_data" / datetime.now().strftime("%Y%m%d_%H%M%S")))
    r = sub.add_parser("run", help="Offline walk-forward over fetched data")
    r.add_argument("--data-dir", required=True)
    r.add_argument("--symbols", nargs="*")
    r.add_argument("--config", default=str(CONFIG_PATH))
    r.add_argument("--grid", help="e.g. 'min_volume_ratio=0.95,1.0,1.05' for Quant Trend")
    r.add_argument("--train-days", type=int, default=21)
    r.add_argument("--test-days", type=int, default=7)
    r.add_argument("--warmup-days", type=int, default=60,
                   help="History before the first fold (D1 EMA50 needs ~52+ days; 4h EMA200 needs ~37 days)")
    r.add_argument("--min-trades", type=int, default=8, help="Minimum train trades for a setting to qualify")
    r.add_argument("--max-folds", type=int, default=0)
    r.add_argument("--jobs", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    r.add_argument("--output-dir")
    c = sub.add_parser("compare", help="Replay fixed scenarios over the same history and compare them")
    c.add_argument("--data-dir", required=True)
    c.add_argument("--symbols", nargs="*")
    c.add_argument("--config", default=str(CONFIG_PATH))
    c.add_argument("--scenarios", help="JSON file {name: config overrides}; must include 'baseline'")
    c.add_argument("--costs", choices=("realistic", "live", "zero"), default="realistic",
                   help="realistic = OBSERVED_COST_PROFILE (cost_settings.py); live = costs.local.json")
    c.add_argument("--warmup-days", type=int, default=60)
    c.add_argument("--jobs", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    c.add_argument("--output-dir")
    cp = sub.add_parser("compare-portfolio", help="Shared multi-symbol portfolio comparison (offline, no orders)")
    cp.add_argument("--data-dir", required=True)
    cp.add_argument("--config", default=str(CONFIG_PATH))
    cp.add_argument("--output-dir", default=str(ROOT / "research_reports" / datetime.now().strftime("pf_%Y%m%d_%H%M%S")))
    cp.add_argument("--ai-decisions")
    cp.add_argument("--start")
    cp.add_argument("--end")
    cp.add_argument("--portfolios", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        return fetch(args.symbols, args.days, args.out_dir, connect=args.connect)
    if args.command == "compare":
        return compare(args)
    if args.command == "compare-portfolio":
        return compare_portfolio(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
