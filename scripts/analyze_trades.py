"""Explain why the bot wins/loses from trade_snapshots.csv (offline, read-only).

  python analyze_trades.py path\\to\\trade_snapshots.csv [--signals signal_decisions.csv]
  python analyze_trades.py --signals path\\to\\signal_decisions.csv [--since 2026-11-19]
                           [--features signal_features.csv --outcomes signal_outcomes.csv]
                           [--since 2026-11-15] [--output report.md]

With --features/--outcomes it also scores every signal the bot saw (taken or
rejected) by its 60-minute shadow outcome: the value of each filter/decision and
which features separate good from bad signals.

Works with old CSVs too: missing v3.2.1 columns (loss_diagnosis, stop_stage, ...)
are re-derived from MFE/MAE/duration. Never modifies the input files.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sal_trade.telemetry_logger import diagnose_loss
from sal_trade.decision_report import read_decision_report, summarize_decisions

DIAGNOSIS_HELP = {
    "NOISE_STOP": "SL hit <10 min, never +0.2R: stop inside 1m noise or entry on a spike",
    "REVERSAL_AFTER_PROFIT": "reached >= +0.3R then returned to SL: protection triggers too late",
    "NEVER_WORKED": "never above +0.1R: direction/context wrong at entry",
    "SLOW_BLEED": "drifted to a loss over > 60 min: no momentum after entry",
    "GAVE_BACK_PARTIAL": "TP1 banked, runner lost more than TP1 earned",
    "LATE_ENTRY": "peak < +0.3R then SL: entered at the end of the move",
}


def _parse_since(since):
    ts = pd.Timestamp(since)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def load(path, since=None):
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        empty = pd.DataFrame()
        return empty, empty.copy()
    entries = (df[df["event_type"].isin(["ENTRY", "RECOVERED_POSITION"])]
               .drop_duplicates("ticket").set_index("ticket"))
    if since:
        since_ts = _parse_since(since)
        df = df[pd.to_datetime(df["timestamp"].astype(str).str.replace(" UTC", "", regex=False), utc=True, errors="coerce") >= since_ts]
    exits = df[df["event_type"] == "EXIT"].copy()
    if exits.empty:
        return df, exits
    for column in ("setup_name", "confluence_score_pct", "adx", "rvol", "market_session", "htf_bias",
                   "spread_price", "atr", "strategy_version", "risk_tier", "sl_atr_mult", "tf_biases",
                   "entry_slippage", "rsi_entry"):
        if column in entries:
            mapped = exits["ticket"].map(entries[column])
            if column in exits:
                exits[column] = exits[column].where(
                    exits[column].notna() & (exits[column].astype(str).str.strip() != ""),
                    mapped,
                )
            else:
                exits[column] = mapped
        elif column not in exits:
            exits[column] = np.nan
    exits["win"] = exits["profit_usc"] > 0
    # Rows written before v3.2.1 have no diagnosis: derive it per row, keep logged labels.
    partial = (exits["partial_tp_hit"].astype(str).str.lower() == "true"
               if "partial_tp_hit" in exits else pd.Series(False, index=exits.index))
    derived = pd.Series([
        diagnose_loss(r, mfe, mae, minutes, reason, partial_hit=bool(hit) and profit <= 0)
        for r, mfe, mae, minutes, reason, hit, profit in zip(
            exits["r_multiple"], exits["mfe_r"], exits["mae_r"], exits["elapsed_minutes"],
            exits["exit_reason"], partial, exits["profit_usc"])], index=exits.index)
    logged = (exits["loss_diagnosis"].fillna("").astype(str) if "loss_diagnosis" in exits
              else pd.Series("", index=exits.index))
    exits["loss_diagnosis"] = logged.where(logged.str.strip() != "", derived).replace("", "-")
    open_col = exits["open_time_utc"].astype(str) if "open_time_utc" in exits else pd.Series("", index=exits.index)
    exits["open_hour_utc"] = pd.to_datetime(open_col.str.replace(" UTC", "", regex=False), errors="coerce").dt.hour
    atr_num = pd.to_numeric(exits["atr"], errors="coerce").replace(0, np.nan)
    exits["spread_atr"] = pd.to_numeric(exits["spread_price"], errors="coerce") / atr_num
    return df, exits


def summary_table(exits, key, bins=None, min_n=1):
    frame = exits.copy()
    if bins is not None:
        frame[key] = pd.cut(pd.to_numeric(frame[key], errors="coerce"), bins, right=False, include_lowest=True)
    grouped = frame.groupby(key, observed=True).agg(
        trades=("profit_usc", "size"), net_usc=("profit_usc", "sum"), win_pct=("win", "mean"),
        avg_r=("r_multiple", "mean"), avg_mfe=("mfe_r", "mean"), avg_mae=("mae_r", "mean"),
        median_min=("elapsed_minutes", "median"))
    grouped = grouped[grouped["trades"] >= min_n]
    grouped["win_pct"] *= 100
    return grouped.sort_values("net_usc").round(2)


def md(frame, title):
    if frame.empty:
        return f"### {title}\n\n(no data)\n"
    header = "| " + " | ".join([frame.index.name or "group", *frame.columns]) + " |"
    sep = "|" + "---|" * (len(frame.columns) + 1)
    rows = ["| " + " | ".join([str(index), *[f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row]]) + " |"
            for index, row in zip(frame.index, frame.itertuples(index=False))]
    return f"### {title}\n\n" + "\n".join([header, sep, *rows]) + "\n"


def what_if(exits):
    """Rough MFE-based counterfactuals (ignore path order; directional hints only)."""
    lines = []
    losers = exits[~exits["win"]]
    full_losses = losers[losers["r_multiple"] <= -0.8]
    for level in (0.3, 0.4, 0.5):
        saved = full_losses[full_losses["mfe_r"] >= level]
        lines.append(f"- BEP at +{level}R: {len(saved)} of {len(full_losses)} full losses had reached it first "
                     f"(~{saved['profit_usc'].sum():+.2f} USC that might be ~0 instead). Winners that "
                     f"dipped back to entry after reaching +{level}R would be cut too, so test this in replay.")
    quick = full_losses[full_losses["elapsed_minutes"] < 10]
    lines.append(f"- {len(quick)} of {len(full_losses)} full losses happened within 10 min "
                 f"({quick['profit_usc'].sum():+.2f} USC): stop distance vs 1m noise is the first suspect.")
    return "\n".join(lines)


def decision_report(summary):
    if not summary["recorded_candles"] and not summary["runner_events"]:
        return "## Signal decisions\n\nNo decisions in the selected period.\n"
    lines = [
        f"## Signal decisions ({summary['recorded_candles']} candles, {summary['pending']} pending)",
        "",
        "Counts use the latest logged decision per candle.",
    ]
    for key, title in (
        ("decisions", "By decision"),
        ("reasons", "Top reasons entry did not proceed"),
        ("runner_events", "Events without a candle"),
    ):
        if summary[key]:
            counts = pd.DataFrame(summary[key].most_common(10), columns=["code", "count"]).set_index("code")
            lines.append(md(counts, title))
    return "\n".join(lines) + "\n"


def build_report(df, exits, signals=None):
    if exits.empty:
        report = "# Trade analysis\n\nNo closed positions in the selected period.\n"
        return report + (decision_report(summarize_decisions(signals.to_dict("records")))
                         if signals is not None else "")
    wins, losses = exits[exits["win"]], exits[exits["profit_usc"] < 0]
    avg_win = wins["profit_usc"].mean() if len(wins) else 0.0
    avg_loss = -losses["profit_usc"].mean() if len(losses) else 0.0
    breakeven_wr = 100 * avg_loss / (avg_win + avg_loss) if (avg_win + avg_loss) else float("nan")
    pf = wins["profit_usc"].sum() / -losses["profit_usc"].sum() if len(losses) and losses["profit_usc"].sum() else float("nan")
    out = [f"# Trade analysis ({exits['timestamp'].min()} -> {exits['timestamp'].max()})", "",
           f"- Closed trades: **{len(exits)}** | Net: **{exits['profit_usc'].sum():+.2f} USC** | "
           f"Win rate: **{100 * exits['win'].mean():.1f}%** | Profit factor: **{pf:.2f}**",
           f"- Avg win **{avg_win:.2f}** vs avg loss **{avg_loss:.2f}** USC -> break-even win rate "
           f"**{breakeven_wr:.1f}%** (actual {100 * exits['win'].mean():.1f}%)",
           f"- Expectancy: **{exits['r_multiple'].mean():+.3f}R** per trade | avg MFE {exits['mfe_r'].mean():+.2f}R | "
           f"avg MAE {exits['mae_r'].mean():+.2f}R", ""]
    diag = summary_table(exits[exits["loss_diagnosis"] != "-"], "loss_diagnosis")
    out.append(md(diag, "Loss diagnosis (losing/flat trades)"))
    out += [f"- **{k}**: {v}" for k, v in DIAGNOSIS_HELP.items() if k in diag.index] + [""]
    out.append("### What-if hints (MFE based, verify with replay)\n\n" + what_if(exits) + "\n")
    for key, title, bins in (
            ("exit_reason", "By exit reason", None), ("setup_name", "By setup", None),
            ("symbol", "By symbol", None), ("direction", "By direction", None),
            ("market_session", "By session", None), ("htf_bias", "By HTF bias", None),
            ("confluence_score_pct", "By confluence score", [0, 65, 70, 75, 80, 90, 101]),
            ("adx", "By ADX at entry", [0, 15, 20, 25, 35, 100]),
            ("rvol", "By relative volume", [0, .5, .8, 1.1, 1.5, 100]),
            ("spread_atr", "By spread/ATR at entry", [0, .1, .25, .5, 1, 100]),
            ("sl_atr_mult", "By SL distance (x ATR)", [0, 2, 3, 5, 10, 1000]),
            ("open_hour_utc", "By entry hour (UTC)", None),
            ("stop_stage", "By stop stage at exit", None), ("risk_tier", "By risk tier", None),
            ("strategy_version", "By bot version", None)):
        if key in exits and exits[key].notna().any():
            out.append(md(summary_table(exits, key, bins), title))
    if signals is not None:
        out.append(decision_report(summarize_decisions(signals.to_dict("records"))))
    out.append("> Small groups (< 20 trades) are noise. Change the live config only after a walk-forward "
               "(`research_walkforward.py`) confirms the effect out-of-sample.")
    return "\n".join(out) + "\n"


FEATURE_SKIP = {"signal_id", "timestamp", "candle_time", "symbol", "direction", "setup_name", "decision",
                "reason", "ticket", "lot", "version", "entry_price", "stop_price", "target_price",
                "risk_price", "spread_price", "atr", "market_session", "htf_bias"}
OUTCOME_FIELDS = {"first_hit", "minutes_to_hit", "mfe_r", "mae_r", "close_r", "outcome_r", "target_first"}


def load_signals(features_path, outcomes_path, since=None):
    """Joins signal_features.csv with signal_outcomes.csv on signal_id."""
    features = pd.read_csv(features_path)
    outcomes = pd.read_csv(outcomes_path)
    keep_cols = [c for c in ("signal_id", "horizon_min", "first_hit", "minutes_to_hit", "mfe_r", "mae_r",
                             "close_r", "outcome_r", "checkpoint_min", "first_hit_cp", "outcome_r_cp",
                             "expected_bars", "coverage_pct", "outcome_status", "complete", "gap_hit")
                 if c in outcomes.columns]
    merged = features.merge(outcomes[keep_cols], on="signal_id", how="inner")
    if since and len(merged):
        stamps = pd.to_datetime(merged["timestamp"].astype(str).str.replace(" UTC", "", regex=False), utc=True, errors="coerce")
        merged = merged[stamps >= _parse_since(since)]
    merged["target_first"] = merged["first_hit"] == "TARGET"
    return merged


def signal_report(signals, min_n=15):
    """Shadow-outcome report: decision/filter value and most informative features."""
    incomplete_note = ""
    if "complete" in signals.columns:
        comp_mask = signals["complete"].astype(str).str.lower().isin(("true", "1", "yes"))
        incomplete_count = int((~comp_mask).sum())
        if incomplete_count:
            incomplete_note = f"Note: {incomplete_count} incomplete/session-truncated outcomes excluded from complete metrics.\n\n"
            signals = signals[comp_mask].copy()
    if "horizon_min" in signals.columns and signals["horizon_min"].notna().any():
        horizons = sorted({int(v) for v in pd.to_numeric(signals["horizon_min"], errors="coerce").dropna()})
        horizon_desc = "/".join(f"{h}-minute" for h in horizons)
    else:
        horizon_desc = "configured"
    out = [f"## Shadow analysis of all signals ({len(signals)} with outcomes)", "",
           incomplete_note + f"outcome_r = R of a hypothetical entry at the signal close: -1 if the stop is touched first, "
           f"+target R if the target is first, else R at the {horizon_desc} horizon. A filter whose rejected "
           "signals have negative mean outcome_r saved money; positive means it blocked good trades.", ""]

    def grouped(frame, key, title, top=None):
        g = frame.groupby(key).agg(signals=("outcome_r", "size"), mean_outcome_r=("outcome_r", "mean"),
                                   target_first_pct=("target_first", "mean"), avg_mfe_r=("mfe_r", "mean"),
                                   avg_mae_r=("mae_r", "mean"))
        g["target_first_pct"] *= 100
        g = g.sort_values("signals", ascending=False)
        out.append(md((g.head(top) if top else g).round(3), title))

    grouped(signals, "decision", "By decision")
    rejected = signals[signals["decision"] != "EXECUTED"].copy()
    if len(rejected):
        # Collapse numeric measurements while keeping timeframe labels (5M, 15M, 1H, 4H) intact.
        rejected["reason_group"] = (rejected["reason"].astype(str)
                                    .str.replace(r"(?<![A-Za-z])[0-9]+(?:\.[0-9]+)?(?![MmHh])", "#", regex=True).str[:80])
        table = rejected.groupby("reason_group").agg(signals=("outcome_r", "size"),
                                                     mean_outcome_r=("outcome_r", "mean"),
                                                     target_first_pct=("target_first", "mean"))
        table["target_first_pct"] *= 100
        table["verdict"] = np.where(
            table["signals"] < min_n, "low sample",
            np.where(table["mean_outcome_r"] < 0, "filter helps", "filter costs"),
        )
        out.append(md(table.sort_values("signals", ascending=False).head(20).round(3),
                      "Filter value (rejection reason -> what the signal would have done)"))
    grouped(signals, "setup_name", "By setup (all signals)")
    grouped(signals, "symbol", "By symbol (all signals)")
    rows = []
    for column in signals.columns:
        if column in FEATURE_SKIP or column in OUTCOME_FIELDS:
            continue
        values = pd.to_numeric(signals[column], errors="coerce")
        if values.notna().sum() < 5 * min_n or values.nunique() < 3:
            continue
        try:
            bins = pd.qcut(values, 5, duplicates="drop")
        except ValueError:
            continue
        table = signals.assign(_bin=bins).groupby("_bin", observed=True)["outcome_r"].agg(["mean", "size"])
        table = table[table["size"] >= min_n]
        if len(table) < 2:
            continue
        rows.append({"feature": column, "spread_r": table["mean"].max() - table["mean"].min(),
                     "best_bin": str(table["mean"].idxmax()), "best_mean_r": table["mean"].max(),
                     "worst_bin": str(table["mean"].idxmin()), "worst_mean_r": table["mean"].min()})
    if rows:
        ranking = pd.DataFrame(rows).sort_values("spread_r", ascending=False).set_index("feature").head(20)
        out.append(md(ranking.round(3), "Most informative features (quintiles of all signals, by shadow R)"))
        out.append("> A large spread means the feature separates good and bad signals. Treat it as a "
                   "hypothesis and confirm it with walk-forward before turning it into a filter.\n")
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", help="trade_snapshots.csv (optional with --signals)")
    parser.add_argument("--signals")
    parser.add_argument("--features", help="signal_features.csv (needs --outcomes)")
    parser.add_argument("--outcomes", help="signal_outcomes.csv (needs --features)")
    parser.add_argument("--since", help="Keep trades and decisions on/after this UTC date, e.g. 2026-11-19")
    parser.add_argument("--output", help="Write the markdown report here (must not exist)")
    args = parser.parse_args(argv)
    if not args.csv and not args.signals:
        parser.error("provide trade_snapshots.csv or --signals signal_decisions.csv")
    report = ""
    if args.csv:
        df, exits = load(args.csv, args.since)
        report = build_report(df, exits)
    if args.signals:
        since = _parse_since(args.since) if args.since else None
        report += "\n" + decision_report(read_decision_report(args.signals, since))
    if args.features and args.outcomes:
        merged = load_signals(args.features, args.outcomes, args.since)
        report += "\n" + (signal_report(merged) if len(merged) else "No signals with resolved outcomes yet.\n")
    if args.output:
        path = Path(args.output)
        try:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(report)
        except FileExistsError:
            print("Output already exists. Choose a new filename.")
            return 2
        print(f"Report written to {path}")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
