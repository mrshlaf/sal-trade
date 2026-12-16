"""Tests for signal feature logging, shadow outcomes and their analysis (v3.2.3)."""
import csv
import math
import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import engine, strategy
from sal_trade import signal_features as sf


def market(n=400, drift=0.02, seed=3, start="2026-11-19 00:00"):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(drift + rng.normal(0, 0.05, n))
    openp = np.r_[close[0], close[:-1]]
    high = np.maximum(openp, close) + 0.03
    low = np.minimum(openp, close) - 0.03
    return pd.DataFrame({"date": pd.date_range(start, periods=n, freq="1min"), "open": openp, "high": high,
                         "low": low, "close": close, "volume": rng.integers(50, 300, n).astype(float)})


def mtf_from(df):
    idx = df.set_index("date")
    out = {}
    for tf, rule in (("5m", "5min"), ("15m", "15min"), ("30m", "30min"), ("1h", "60min"), ("4h", "240min")):
        out[tf] = idx.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                          "volume": "sum"}).dropna().reset_index()
    return out


class FeatureExtractionTests(unittest.TestCase):
    def test_columns_complete_finite_and_direction_signed(self):
        df = market(6000)
        ind = strategy.populate_indicators(df.tail(250).reset_index(drop=True))
        plan = {"sl_distance": 0.2, "stop_price": 99.0, "target_price": 101.0, "target_rr": 1.25}
        buy = sf.extract_signal_features("TEST", "BUY", ind, mtf_from(df), 0.01, plan, {"confluence_score_pct": 80})
        sell = sf.extract_signal_features("TEST", "SELL", ind, mtf_from(df), 0.01, plan, {})
        expected = set(sf.PLAN_COLUMNS + sf.TRIGGER_COLUMNS + sf.TF_COLUMNS) | {
            "confluence_score_pct", "aligned_count", "opposing_count", "htf_bias", "hour_utc", "weekday"}
        self.assertTrue(expected <= set(buy), expected - set(buy))
        for key in sf.TRIGGER_COLUMNS:
            if buy[key] != "":
                self.assertTrue(math.isfinite(float(buy[key])), key)
        # Uptrending market: price above EMA50 is "extended" for BUY, opposite for SELL.
        self.assertGreater(buy["dist_ema50_atr"], 0)
        self.assertAlmostEqual(buy["dist_ema50_atr"], -sell["dist_ema50_atr"], places=3)
        self.assertEqual(buy["aligned_count"] + buy["opposing_count"] <= 5, True)
        self.assertEqual(buy["sl_atr_mult_plan"], round(0.2 / float(ind["atr"].iloc[-1]), 3))


class ShadowOutcomeTests(unittest.TestCase):
    item = {"signal_id": "x", "symbol": "TEST", "direction": "BUY", "candle_time": "2026-11-19 10:00:00",
            "entry": 100.0, "stop": 99.0, "target": 101.5, "spread": 0.1}

    def bars(self, highs, lows, closes=None):
        n = len(highs)
        return pd.DataFrame({"date": pd.date_range("2026-11-19 10:01", periods=n, freq="1min", tz="UTC"),
                             "open": 100.0, "high": highs, "low": lows,
                             "close": closes if closes is not None else [100.0] * n})

    def test_target_first_stop_first_tie_and_none(self):
        # BUY opens on ask = 100.0 + 0.1 spread -> risk 1.1, target R = 1.4 / 1.1.
        target = sf.shadow_outcome(self.item, self.bars([100.5, 101.6], [99.8, 100.2]), 60)
        self.assertEqual((target["first_hit"], target["minutes_to_hit"]), ("TARGET", 2.0))
        self.assertAlmostEqual(target["outcome_r"], round(1.4 / 1.1, 3))
        self.assertAlmostEqual(target["entry_quote"], 100.1)
        stop = sf.shadow_outcome(self.item, self.bars([100.4, 100.2], [99.5, 98.9]), 60)
        self.assertEqual((stop["first_hit"], stop["outcome_r"]), ("STOP", -1.0))
        tie = sf.shadow_outcome(self.item, self.bars([101.6], [98.9]), 60)
        self.assertEqual(tie["first_hit"], "STOP")
        none = sf.shadow_outcome(self.item, self.bars([100.5, 100.6], [99.6, 99.7], [100.2, 100.3]), 60)
        self.assertEqual(none["first_hit"], "NONE")
        self.assertAlmostEqual(none["outcome_r"], round(0.2 / 1.1, 3))
        self.assertAlmostEqual(none["mfe_r"], round(0.5 / 1.1, 3))
        self.assertIsNone(sf.shadow_outcome(self.item, None, 60))
        # A stop on the wrong side of the executable entry cannot be evaluated.
        self.assertIsNone(sf.shadow_outcome(dict(self.item, stop=100.2), self.bars([101], [99]), 60))

    def test_checkpoint_reports_early_window_separately(self):
        # Target only reached after the 2-candle checkpoint.
        result = sf.shadow_outcome(self.item, self.bars([100.5, 100.6, 101.6], [99.8, 99.9, 100.5],
                                                        [100.3, 100.4, 101.5]), 240, checkpoint_min=2)
        self.assertEqual((result["first_hit"], result["first_hit_cp"], result["checkpoint_min"]), ("TARGET", "NONE", 2))
        self.assertAlmostEqual(result["outcome_r_cp"], round(0.3 / 1.1, 3))

    def test_sell_uses_ask_side(self):
        sell = dict(self.item, direction="SELL", stop=101.0, target=98.5)
        # bid high 100.95 + spread 0.1 = ask 101.05 >= stop -> stopped.
        result = sf.shadow_outcome(sell, self.bars([100.95], [99.9]), 60)
        self.assertEqual(result["first_hit"], "STOP")


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        self.rec = sf.SignalRecorder(os.path.join(d, "f.csv"), os.path.join(d, "o.csv"), os.path.join(d, "p.json"))
        self.features = {"entry_price": 100.0, "stop_price": 99.0, "target_price": 101.5, "spread_price": 0.0,
                         "rsi": 55.0}

    def rows(self, name):
        with open(os.path.join(self.dir.name, name), encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_record_dedupes_queues_and_resolves(self):
        kwargs = dict(symbol="TEST", direction="BUY", setup_name="S", candle_time="2026-11-19 10:00:00",
                      features=self.features, version="3.2.3")
        first = self.rec.record(decision="REJECTED_STRATEGY", reason="Volume", **kwargs)
        self.assertIsNotNone(first)
        self.assertIsNone(self.rec.record(decision="REJECTED_STRATEGY", reason="Volume", **kwargs))
        self.assertIsNotNone(self.rec.record(decision="EXECUTED", ticket=42, **kwargs))
        rows = self.rows("f.csv")
        self.assertEqual([r["decision"] for r in rows], ["REJECTED_STRATEGY", "EXECUTED"])
        self.assertEqual(list(rows[0].keys()), sf.FEATURE_COLUMNS)
        self.assertEqual(rows[1]["ticket"], "42")

        fetch = MagicMock(return_value=pd.DataFrame({
            "date": pd.date_range("2026-11-19 10:01", periods=3, freq="1min", tz="UTC"),
            "open": 100.0, "high": [100.5, 101.6, 100.0], "low": [99.9, 100.1, 99.5], "close": 100.0}))
        horizon_end = pd.Timestamp("2026-11-19 10:01", tz="UTC").timestamp() + 60 * 60
        self.assertEqual(self.rec.process_due(fetch, 60, now=horizon_end - 10), 0)   # not yet
        fetch.assert_not_called()
        self.assertEqual(self.rec.process_due(fetch, 60, now=horizon_end + 120), 2)
        outcomes = self.rows("o.csv")
        self.assertEqual({o["first_hit"] for o in outcomes}, {"TARGET"})
        self.assertEqual(self.rec.process_due(fetch, 60, now=horizon_end + 300), 0)  # queue empty

    def test_stale_pending_dropped_and_missing_bars_kept(self):
        self.rec.record(symbol="TEST", direction="BUY", setup_name="S", candle_time="2026-11-10 10:00:00",
                        decision="FAILED", features=self.features)
        self.rec.record(symbol="TEST2", direction="BUY", setup_name="S", candle_time="2026-11-19 10:00:00",
                        decision="FAILED", features=self.features)
        now = pd.Timestamp("2026-11-19 12:00", tz="UTC").timestamp()
        self.assertEqual(self.rec.process_due(lambda *a: None, 60, now=now), 0)
        self.assertEqual([p["symbol"] for p in self.rec._load()], ["TEST2"])

    def test_no_features_or_bad_plan_is_ignored(self):
        self.assertIsNone(self.rec.record(symbol="T", direction="BUY", setup_name="S", candle_time="t",
                                          decision="X", features=None))
        self.rec.record(symbol="T", direction="BUY", setup_name="S", candle_time="t", decision="X",
                        features={"stop_price": "", "entry_price": 1.0, "target_price": 2.0})
        self.assertEqual(self.rec._load(), [])

    def test_older_outcome_schema_is_migrated_in_place(self):
        path = os.path.join(self.dir.name, "o.csv")
        old_columns = sf.OUTCOME_COLUMNS[:15]
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=old_columns)
            writer.writeheader()
            writer.writerow({c: "1" for c in old_columns})
        sf._append(path, sf.OUTCOME_COLUMNS, {"signal_id": "new", "outcome_r_cp": 0.5})
        rows = self.rows("o.csv")
        self.assertEqual(list(rows[0].keys()), sf.OUTCOME_COLUMNS)
        self.assertEqual([r["signal_id"] for r in rows], ["1", "new"])
        self.assertEqual(rows[0]["outcome_r_cp"], "")
        self.assertFalse(os.path.exists(path + ".oldschema"))

    def test_header_change_rotates_old_file(self):
        path = os.path.join(self.dir.name, "f.csv")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("old,header\n1,2\n")
        self.rec.record(symbol="T", direction="BUY", setup_name="S", candle_time="t", decision="X",
                        features=self.features)
        self.assertTrue(os.path.exists(path + ".oldschema"))
        self.assertEqual(list(self.rows("f.csv")[0].keys()), sf.FEATURE_COLUMNS)


class EngineCaptureTests(unittest.TestCase):
    setup = {"has_setup": True, "symbol": "EURUSDc", "direction": "BUY", "setup_name": "S",
             "entry_price": 1, "stop_price": .9, "target_price": 1.2}

    def scan(self, cfg, setups, execution=None, losses=None):
        bot = MagicMock()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value=losses or {}), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "LAST_FAILED", {}), patch.object(engine, "LAST_ALERTED", {}), \
             patch.object(engine, "LAST_CLUSTER_ENTRY", {}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0, "digits": 5}), \
             patch.object(engine, "get_ohlcv", return_value=MagicMock()), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(engine, "evaluate_market_setup", side_effect=setups), \
             patch.object(engine, "get_symbol_lot", return_value=0.01), \
             patch.object(engine, "register_execution"), patch.object(engine, "log_signal_decision"), \
             patch.object(engine, "format_executed_trade_card", return_value="card"), \
             patch.object(engine, "execute_order", return_value=execution or {"success": True, "ticket": 7,
                                                                             "volume": .01, "risk_info": {}}), \
             patch.object(engine, "capture_signal") as capture, \
             patch.object(engine, "shadow_skipped_symbol") as shadow:
            engine.scan_markets_and_execute(bot)
        return capture, shadow

    def test_disabled_by_default(self):
        capture, shadow = self.scan({"watched_symbols": ["EURUSDc"]}, [self.setup, self.setup])
        capture.assert_not_called()

    def test_executed_and_rejected_signals_are_captured(self):
        cfg = {"watched_symbols": ["EURUSDc"], "signal_logging": {"enabled": True}}
        capture, _ = self.scan(cfg, [self.setup, self.setup])
        self.assertEqual(capture.call_args.args[6], "EXECUTED")
        self.assertEqual(capture.call_args.kwargs["ticket"], 7)
        rejected = {"has_setup": False, "reason": "Volume Rejection: Market starved"}
        capture, _ = self.scan(cfg, [rejected])
        self.assertEqual(capture.call_args.args[6], "REJECTED_STRATEGY")
        capture, _ = self.scan(cfg, [{"has_setup": False, "reason": "No entry trigger fired"}])
        capture.assert_not_called()

    def test_cooldown_symbol_is_shadow_evaluated(self):
        cfg = {"watched_symbols": ["EURUSDc"], "signal_logging": {"enabled": True}, "loss_cooldown_sec": 900}
        _, shadow = self.scan(cfg, [], losses={"EURUSDc": 120.0})
        self.assertEqual(shadow.call_args.args[3], "SKIPPED_LOSS_COOLDOWN")

    def test_capture_signal_end_to_end_with_real_indicators(self):
        df = market(400)
        quote = {"spread_price": 0.01, "digits": 3}
        with patch.object(sf, "RECORDER") as recorder, \
             patch.object(strategy, "detect_entry_trigger", return_value=("BUY", "Unit Setup")):
            engine.capture_signal("TEST", df, mtf_from(df), quote, {"version": "3.2.3"},
                                  {"has_setup": False, "reason": "Volume"}, "REJECTED_STRATEGY", "Volume",
                                  context={"open_positions": 2})
        kwargs = recorder.record.call_args.kwargs
        self.assertEqual((kwargs["direction"], kwargs["setup_name"], kwargs["decision"]),
                         ("BUY", "Unit Setup", "REJECTED_STRATEGY"))
        self.assertGreater(kwargs["features"]["stop_price"], 0)
        self.assertEqual(kwargs["context"]["open_positions"], 2)

    def test_capture_never_raises(self):
        with patch("sal_trade.error_logger.log_warning"), \
             patch.object(sf, "RECORDER") as recorder, \
             patch.object(engine, "log_warning") as warn:
            engine.capture_signal("T", market(400), None, {"spread_price": 0, "digits": 2}, {},
                                  {"direction": "BUY", "setup_name": "S"}, "X")
            engine.capture_signal("T", "not a frame", None, {}, {}, {}, "X")
        self.assertLessEqual(warn.call_count, 2)
        self.assertLessEqual(recorder.record.call_count, 1)


class DecisionLogDedupeTests(unittest.TestCase):
    def test_same_candle_decision_logged_once(self):
        from sal_trade import telemetry_logger as tl
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "dec.csv")
            setup = {"symbol": "EURUSDc", "direction": "BUY", "time": "2026-11-20 10:00:00"}
            with patch.object(tl, "SIGNAL_LOG_PATH", path), patch.dict(tl._LAST_DECISION, clear=True):
                for _ in range(3):   # three 30-second scans on the same closed candle
                    tl.log_signal_decision(setup, "REJECTED_RISK", "budget")
                tl.log_signal_decision(dict(setup, time="2026-11-20 10:01:00"), "REJECTED_RISK", "budget")
                tl.log_signal_decision(setup, "EXECUTED", "ticket 1")
            with open(path, encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual([r["decision"] for r in rows], ["REJECTED_RISK", "REJECTED_RISK", "EXECUTED"])


class AnalyzerSignalTests(unittest.TestCase):
    def test_filter_value_and_feature_ranking(self):
        from scripts import analyze_trades
        rng = np.random.default_rng(1)
        n = 200
        rsi = rng.uniform(30, 70, n)
        outcome = np.where(rsi > 55, 1.25, -1.0)
        features = pd.DataFrame({"signal_id": [f"s{i}" for i in range(n)], "timestamp": "2026-11-19 10:00:00 UTC",
                                 "symbol": "EURUSDc", "setup_name": "S", "rsi": rsi,
                                 "decision": np.where(np.arange(n) % 2, "EXECUTED", "REJECTED_STRATEGY"),
                                 "reason": "Volume Rejection: RVOL 0.2 < 0.25"})
        outcomes = pd.DataFrame({"signal_id": features["signal_id"], "first_hit": np.where(outcome > 0, "TARGET", "STOP"),
                                 "minutes_to_hit": 10, "mfe_r": 0.5, "mae_r": -0.5, "close_r": 0.0,
                                 "outcome_r": outcome})
        with tempfile.TemporaryDirectory() as d:
            features.to_csv(os.path.join(d, "f.csv"), index=False)
            outcomes.to_csv(os.path.join(d, "o.csv"), index=False)
            merged = analyze_trades.load_signals(os.path.join(d, "f.csv"), os.path.join(d, "o.csv"))
        report = analyze_trades.signal_report(merged)
        self.assertEqual(len(merged), n)
        self.assertIn("Filter value", report)
        self.assertIn("Volume Rejection: RVOL # < #", report)
        self.assertIn("| rsi |", report)


if __name__ == "__main__":
    unittest.main()
