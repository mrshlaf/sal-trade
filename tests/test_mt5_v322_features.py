"""Tests for v3.2.2: entry filters, statistic protections, daily report."""
import csv
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import engine, protections, strategy
from sal_trade import telegram_bot as telegram
from sal_trade import telemetry_logger as tl
from scripts import research_walkforward as wf


def trend_frame(start, step, count=230):
    close = start + step * np.arange(count, dtype=float)
    return pd.DataFrame({"open": close, "high": close + abs(step), "low": close - abs(step), "close": close})


class EntryFilterTests(unittest.TestCase):
    last = pd.Series({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.9})

    def test_all_filters_off_by_default(self):
        self.assertIsNone(strategy.check_entry_filters("BUY", self.last, 0.5, 99.0, None, {}))
        self.assertIsNone(strategy.check_entry_filters("BUY", self.last, 0.5, 99.0, None,
                                                       {"entry_filters": {"max_trigger_candle_atr": None,
                                                                          "htf_direction_filter": "off"}}))

    def test_trigger_candle_and_ema_distance(self):
        cfg = {"entry_filters": {"max_trigger_candle_atr": 3.0}}
        self.assertIn("trigger candle", strategy.check_entry_filters("BUY", self.last, 0.5, 99.0, None, cfg))
        self.assertIsNone(strategy.check_entry_filters("BUY", self.last, 1.0, 99.0, None, cfg))
        cfg = {"entry_filters": {"max_ema21_distance_atr": 2.0}}
        self.assertIn("EMA21", strategy.check_entry_filters("BUY", self.last, 0.5, 99.0, None, cfg))
        # Same stretch is not "extended" for a SELL (price above EMA21 = against the move).
        self.assertIsNone(strategy.check_entry_filters("SELL", self.last, 0.5, 99.0, None, cfg))

    def test_htf_direction_modes(self):
        down = {"4h": trend_frame(200.0, -0.3)}
        up = {"4h": trend_frame(100.0, 0.3)}
        not_opp = {"entry_filters": {"htf_direction_filter": "not_opposing"}}
        aligned = {"entry_filters": {"htf_direction_filter": "aligned"}}
        self.assertIn("against 4h", strategy.check_entry_filters("BUY", self.last, 1, 99, down, not_opp))
        self.assertIsNone(strategy.check_entry_filters("SELL", self.last, 1, 99, down, not_opp))
        self.assertIsNone(strategy.check_entry_filters("BUY", self.last, 1, 99, up, aligned))
        self.assertIn("against 4h", strategy.check_entry_filters("SELL", self.last, 1, 99, up, aligned))
        self.assertIn("unavailable", strategy.check_entry_filters("BUY", self.last, 1, 99, {}, aligned))
        # Regression: the engine's quick pre-check has no multi-TF data and must not
        # be rejected by the direction filter (that blocked every entry).
        self.assertIsNone(strategy.check_entry_filters("BUY", self.last, 1, 99, None, aligned))


class ProtectionTests(unittest.TestCase):
    cfg = {"protections": {
        "stoploss_guard": {"enabled": True, "max_losses": 3, "window_minutes": 60, "pause_minutes": 30},
        "symbol_performance": {"enabled": True, "lookback_trades": 5, "min_trades": 4,
                               "min_expectancy_usc": 0.0, "pause_hours": 24}}}

    def test_stoploss_guard_pauses_then_expires(self):
        results = [{"symbol": s, "close_time": t, "net": -10} for s, t in (("A", 1000), ("B", 2000), ("C", 3000))]
        active = protections.evaluate(results, self.cfg, now=3000 + 600)
        self.assertIsNotNone(active["global_pause"])
        self.assertEqual(active["global_until"], 3000 + 1800)
        self.assertIsNone(protections.evaluate(results, self.cfg, now=3000 + 1801)["global_pause"])
        spread = [{"symbol": "A", "close_time": t, "net": -10} for t in (0, 3000, 7000)]
        self.assertIsNone(protections.evaluate(spread, self.cfg, now=7100)["global_pause"])

    def test_symbol_performance_pause_recovery_and_min_trades(self):
        bad = [{"symbol": "EURJPYc", "close_time": 1000 + i, "net": -5} for i in range(4)]
        good = [{"symbol": "XAUUSDc", "close_time": 1000 + i, "net": 8} for i in range(6)]
        status = protections.evaluate(bad + good, self.cfg, now=2000)
        self.assertIn("EURJPYc", status["paused_symbols"])
        self.assertNotIn("XAUUSDc", status["paused_symbols"])
        self.assertNotIn("EURJPYc", protections.evaluate(bad, self.cfg, now=1003 + 24 * 3600 + 1)["paused_symbols"])
        self.assertNotIn("EURJPYc", protections.evaluate(bad[:3], self.cfg, now=2000)["paused_symbols"])

    def test_disabled_protections_never_touch_mt5(self):
        with patch.object(protections, "closed_position_results", side_effect=AssertionError("history read")):
            status = protections.protection_status({"protections": {}}, [777888])
        self.assertIsNone(status["global_pause"])
        self.assertIsNone(status["global_until"])
        self.assertEqual(status["paused_symbols"], {})
        self.assertEqual(status["history_status"], "disabled")
        self.assertTrue(status["data_reliable"])
        self.assertFalse(status["history_unavailable"])


class EngineProtectionWiringTests(unittest.TestCase):
    def _scan(self, status, cfg):
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "protection_status", return_value=status), \
             patch.object(engine, "LAST_FAILED", {}), patch.object(engine, "LAST_ALERTED", {}), \
             patch.object(engine, "is_market_open", return_value=True) as market:
            engine.scan_markets_and_execute(MagicMock())
        return market

    def test_global_pause_blocks_scan(self):
        status = {"global_pause": "3 SL", "global_until": 1, "paused_symbols": {}}
        self._scan(status, {"watched_symbols": ["EURUSDc"]}).assert_not_called()

    def test_paused_symbol_skipped_others_scanned(self):
        status = {"global_pause": None, "global_until": None, "paused_symbols": {"EURJPYc": "bad"}}
        with patch.object(engine, "get_current_quote", return_value=None):
            market = self._scan(status, {"watched_symbols": ["EURJPYc", "XAUUSDc"]})
        self.assertEqual([c.args[0] for c in market.call_args_list], ["XAUUSDc"])


class DailyReportTests(unittest.TestCase):
    def _csv(self, directory, exits):
        path = os.path.join(directory, "trade_snapshots.csv")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tl.CSV_HEADERS)
            writer.writeheader()
            for i, (stamp, profit, r, symbol, label) in enumerate(exits):
                writer.writerow({"timestamp": stamp, "ticket": i, "symbol": symbol, "event_type": "EXIT",
                                 "profit_usc": profit, "r_multiple": r, "exit_time_utc": stamp,
                                 "loss_diagnosis": label, "setup_name": "S"})
        return path

    def test_summary_respects_local_day_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._csv(directory, [
                ("2026-11-19 16:59:00 UTC", 10.0, 0.8, "XAUUSDc", ""),        # 23:59 WIB on the 19th
                ("2026-11-19 17:01:00 UTC", -12.0, -1.0, "EURJPYc", "NOISE_STOP"),  # 00:01 WIB on the 20th
                ("2026-11-19 10:00:00 UTC", -6.0, -0.5, "EURJPYc", "LATE_ENTRY")])
            with patch.object(tl, "CSV_PATH", path):
                day19 = tl.daily_summary(date(2026, 11, 19), "Asia/Jakarta")
                day20 = tl.daily_summary(date(2026, 11, 20), "Asia/Jakarta")
        self.assertEqual((day19["trades"], day19["net_usc"], day19["wins"]), (2, 4.0, 1))
        self.assertEqual(day19["diagnosis"], {"LATE_ENTRY": {"count": 1, "net_usc": -6.0}})
        self.assertEqual(day20["trades"], 1)
        card = telegram.format_daily_report(day19, "LAPORAN HARIAN")
        self.assertIn("+4.00 USC", card)
        self.assertIn("Entry di ujung gerakan", card)
        self.assertIn("Tidak ada posisi", telegram.format_daily_report({"date": "x", "trades": 0}, "T"))

    def test_scheduler_sends_once_per_day(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(tl, "REPORT_STATE_PATH", os.path.join(directory, "report_state.json")), \
             patch.object(engine, "send_daily_report") as send:
            cfg = {"daily_timezone": "Asia/Jakarta", "daily_report": {"enabled": True, "hour": 0}}
            self.assertTrue(engine.maybe_send_daily_report(MagicMock(), cfg))
            self.assertFalse(engine.maybe_send_daily_report(MagicMock(), cfg))
            with open(os.path.join(directory, "report_state.json"), encoding="utf-8") as handle:
                self.assertIn("last_report_date", json.load(handle))
        send.assert_called_once()
        self.assertFalse(engine.cur_time_report_due({"daily_report": {"enabled": False}}))

    def test_report_command_routing(self):
        self.assertEqual(engine.normalize_command("📑 Laporan Hari Ini"), "report")
        self.assertEqual(engine.normalize_command("/report"), "report")
        bot = MagicMock()
        with patch.object(engine, "send_daily_report") as send, \
             patch.object(engine, "load_config", return_value={"daily_timezone": "UTC"}):
            engine.dispatch_command(bot, "report")
        send.assert_called_once()
        self.assertEqual(send.call_args.args[1], datetime.now(timezone.utc).date())


class WalkForwardFilterGridTests(unittest.TestCase):
    def test_filter_params_map_to_config(self):
        cfg = wf.apply_params({}, {"max_trigger_candle_atr": 3, "max_ema21_distance_atr": 0, "htf_direction": 1})
        self.assertEqual(cfg["entry_filters"], {"max_trigger_candle_atr": 3, "max_ema21_distance_atr": None,
                                                "htf_direction_filter": "not_opposing"})


if __name__ == "__main__":
    unittest.main()
