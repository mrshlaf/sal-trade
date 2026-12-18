"""Regression tests for the 2026-11-19 audit fixes."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

try:
    import MetaTrader5 as mt5
except ImportError as error:
    raise unittest.SkipTest("MT5 bridge tests require the Windows MetaTrader5 package") from error

from sal_trade import engine, mt5_client, risk_guardian
from sal_trade import telegram_bot as telegram
from tests import test_mt5_entry_execution as entry_fixtures


class TelegramControlTests(unittest.TestCase):
    def test_close_all_button_closes_positions(self):
        bot = MagicMock()
        bot.is_authorized.return_value = True
        cb = {"id": "q1", "data": "close_all_positions", "message": {"message_id": 5}}
        with patch.object(telegram, "emergency_lockdown",
                          return_value={"closed_count": 3, "errors": []}) as lockdown:
            telegram.handle_callback_query(bot, cb)
        lockdown.assert_called_once_with(manual=True)
        self.assertIn("3 posisi", bot.answer_callback.call_args.args[1])

    def test_resume_does_not_wipe_daily_loss(self):
        bot = MagicMock()
        with patch.object(telegram, "reset_daily_risk", return_value={}) as reset, \
             patch.object(telegram, "load_config", return_value={}):
            telegram.handle_reset_risk_command(bot)
        reset.assert_called_once_with(offset_loss=False)
        self.assertIn("tidak menghapus kerugian", bot.send_message.call_args.args[0])

    def test_reset_requires_confirmation_then_wipes(self):
        bot = MagicMock()
        bot.is_authorized.return_value = True
        with patch.object(telegram, "reset_daily_risk", return_value={}) as reset:
            telegram.request_full_risk_reset(bot)
            reset.assert_not_called()
            markup = bot.send_message.call_args.kwargs["reply_markup"]
            data = markup["inline_keyboard"][0][0]["callback_data"]
            self.assertTrue(data.startswith("risk_reset_confirm:"))
            with patch.object(telegram, "load_config", return_value={}):
                callback = {"id": "q", "data": data, "message": {"message_id": 1}}
                telegram.handle_callback_query(bot, callback)
                telegram.handle_callback_query(bot, callback)
        reset.assert_called_once_with(offset_loss=True)

    def test_reset_cancel_changes_nothing(self):
        bot = MagicMock()
        bot.is_authorized.return_value = True
        with patch.object(telegram, "reset_daily_risk") as reset:
            telegram.request_full_risk_reset(bot)
            buttons = bot.send_message.call_args.kwargs["reply_markup"]["inline_keyboard"][0]
            for button in reversed(buttons):
                telegram.handle_callback_query(bot, {"id": "q", "data": button["callback_data"],
                                                     "message": {"message_id": 1}})
        reset.assert_not_called()

    def test_expired_reset_button_cannot_change_risk(self):
        bot = MagicMock()
        bot.is_authorized.return_value = True
        with patch.object(telegram.time, "monotonic", side_effect=[10, 131]), \
             patch.object(telegram, "reset_daily_risk") as reset:
            telegram.request_full_risk_reset(bot)
            data = bot.send_message.call_args.kwargs["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
            telegram.handle_callback_query(bot, {"id": "q", "data": data})
        reset.assert_not_called()

    def test_stop_command_runs_lockdown(self):
        # Regression: a function-local import made `emergency_lockdown` an
        # unbound local in the daemon, so /stop raised UnboundLocalError.
        bot = MagicMock()
        with patch.object(engine, "emergency_lockdown",
                          return_value={"closed_count": 2, "errors": []}) as lockdown:
            engine.dispatch_command(bot, "stop")
            engine.dispatch_command(bot, "close_all")
        self.assertEqual(lockdown.call_count, 2)
        lockdown.assert_called_with(manual=True)

    def test_reset_and_resume_route_differently(self):
        bot = MagicMock()
        with patch.object(engine, "request_full_risk_reset") as full, \
             patch.object(engine, "handle_reset_risk_command") as unlock:
            engine.dispatch_command(bot, "reset")
            engine.dispatch_command(bot, "resume")
        full.assert_called_once_with(bot)
        unlock.assert_called_once_with(bot)


class RiskResetOffsetTests(unittest.TestCase):
    def _reset(self, realized):
        saved = {}
        with patch.object(risk_guardian, "load_risk_state", return_value={}), \
             patch.object(risk_guardian, "load_config", return_value={"strict_midnight_baseline": False}), \
             patch.object(risk_guardian, "get_today_deals_profit", return_value=realized), \
             patch.object(risk_guardian, "save_risk_state", side_effect=saved.update), \
             patch.object(risk_guardian, "sync_risk_status", return_value={}):
            risk_guardian.reset_daily_risk(offset_loss=True)
        return saved

    def test_full_reset_forgives_loss(self):
        self.assertEqual(self._reset(-60.0)["realized_pnl_offset"], -60.0)

    def test_full_reset_never_erases_profit_buffer(self):
        self.assertEqual(self._reset(40.0)["realized_pnl_offset"], 0.0)


class LotSizingFailureTests(unittest.TestCase):
    def test_sizing_failure_skips_instead_of_fixed_lot(self):
        cfg = {"dynamic_lot_sizing": {"enabled": True}, "fixed_lots": {"ETHUSDc": 3.0}}
        with patch.object(risk_guardian, "ensure_mt5_connected", return_value=True), \
             patch.object(risk_guardian, "get_account_summary", return_value={"connected": False}), \
             patch("sal_trade.error_logger.log_warning"):
            lot = risk_guardian.calculate_dynamic_lot("ETHUSDc", "BUY", 3000, 2980, config=cfg)
        self.assertEqual(lot, 0.0)


class PartialTakeProfitTests(unittest.TestCase):
    def _manage(self, memory, partial_result, tracking=None, has_exit=False):
        bot = MagicMock()
        position = {"ticket": 7, "symbol": "EURUSDc", "direction": "BUY", "price_open": 100,
                    "price_current": 101, "sl": 99, "tp": 103, "volume": 0.02, "profit": 5}
        cfg = {"partial_take_profit": {"enabled": True, "trigger_r": 0.7, "ratio": 0.5},
               "trailing_stop": {"enabled": False}, "bep_trigger_r": 5}
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[position]), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "get_position_tracking", return_value=tracking or {"initial_risk": 1}), \
             patch.object(engine, "position_has_exit_deals", return_value=has_exit), \
             patch.object(engine, "calculate_trailing_stop_level", return_value=None), \
             patch.object(engine, "modify_position_bep", return_value={"success": True}) as bep, \
             patch.object(engine, "partial_close_position", return_value=partial_result) as partial, \
             patch.object(engine, "POSITION_MEMORY", memory):
            engine.manage_active_positions_and_exits(bot)
        return partial, bep

    def test_transient_failure_is_retried_later(self):
        memory = {}
        partial, bep = self._manage(memory, {"success": False, "error": "Requote"})
        partial.assert_called_once()
        self.assertFalse(memory[7]["tp1_closed"])
        self.assertGreater(memory[7]["tp1_retry_at"], 0)
        bep.assert_not_called()

    def test_permanent_failure_stops_retrying_and_protects_bep(self):
        memory = {}
        partial, bep = self._manage(memory, {"success": False, "permanent": True, "error": "min lot"})
        self.assertTrue(memory[7]["tp1_closed"])
        bep.assert_called_once_with(7)

    def test_restart_does_not_repeat_partial_close(self):
        partial, _ = self._manage({}, {"success": True}, has_exit=True)
        partial.assert_not_called()
        partial, _ = self._manage({}, {"success": True},
                                  tracking={"initial_risk": 1, "partial_tp_hit": True})
        partial.assert_not_called()


class LossCooldownTests(unittest.TestCase):
    def _scan(self, losses, cfg):
        bot = MagicMock()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value=losses), \
             patch.object(engine, "LAST_FAILED", {}), \
             patch.object(engine, "LAST_ALERTED", {}), \
             patch.object(engine, "is_market_open", return_value=True) as market:
            engine.scan_markets_and_execute(bot)
        return market

    def test_symbol_skipped_inside_loss_cooldown(self):
        cfg = {"watched_symbols": ["EURUSDc"], "loss_cooldown_sec": 900}
        self._scan({"EURUSDc": 120.0}, cfg).assert_not_called()

    def test_symbol_scanned_after_loss_cooldown(self):
        cfg = {"watched_symbols": ["EURUSDc"], "loss_cooldown_sec": 900}
        with patch.object(engine, "get_current_quote", return_value=None):
            self._scan({"EURUSDc": 1200.0}, cfg).assert_called_once()

    def test_failed_order_backs_off_and_notifies_once(self):
        cfg = {"watched_symbols": ["EURUSDc"], "auto_execution": True}
        setup = {"has_setup": True, "symbol": "EURUSDc", "direction": "BUY",
                 "entry_price": 1, "stop_price": .9, "target_price": 1.2}
        bot = MagicMock()
        failed = {}
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "LAST_FAILED", failed), \
             patch.object(engine, "log_signal_decision") as decisions, \
             patch.object(engine, "LAST_ALERTED", {}), patch.object(engine, "LAST_CLUSTER_ENTRY", {}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0, "digits": 5}), \
             patch.object(engine, "get_ohlcv", return_value=MagicMock()), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(engine, "evaluate_market_setup", return_value=setup), \
             patch.object(engine, "get_symbol_lot", return_value=0.01), \
             patch.object(engine, "execute_order", return_value={"success": False, "error": "No money"}) as execute:
            engine.scan_markets_and_execute(bot)
            engine.scan_markets_and_execute(bot)
        execute.assert_called_once()
        bot.send_message.assert_called_once()
        self.assertIn("EURUSDc", failed)
        self.assertEqual(decisions.call_args.args[1], "FAILED")

    def test_zero_lot_never_reaches_broker(self):
        cfg = {"watched_symbols": ["EURUSDc"], "auto_execution": True}
        setup = {"has_setup": True, "symbol": "EURUSDc", "direction": "BUY",
                 "entry_price": 1, "stop_price": .9, "target_price": 1.2}
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "LAST_FAILED", {}), \
             patch.object(engine, "log_signal_decision"), \
             patch.object(engine, "LAST_ALERTED", {}), patch.object(engine, "LAST_CLUSTER_ENTRY", {}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0, "digits": 5}), \
             patch.object(engine, "get_ohlcv", return_value=MagicMock()), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(engine, "evaluate_market_setup", return_value=setup), \
             patch.object(engine, "get_symbol_lot", return_value=0.0), \
             patch.object(engine, "execute_order") as execute:
            engine.scan_markets_and_execute(MagicMock())
        execute.assert_not_called()


class RecentLossHistoryTests(unittest.TestCase):
    def test_losing_bot_close_reported_with_tick_relative_age(self):
        deals = [NS(entry=mt5.DEAL_ENTRY_OUT, magic=777888, position_id=1, symbol="EURUSDc",
                    time=1000, profit=-5.0, swap=0.0, commission=0.0, fee=0.0),
                 NS(entry=mt5.DEAL_ENTRY_OUT, magic=777888, position_id=2, symbol="XAUUSDc",
                    time=1000, profit=8.0, swap=0.0, commission=0.0, fee=0.0)]
        with patch.object(mt5, "history_deals_get", return_value=deals), \
             patch.object(mt5, "symbol_info_tick", return_value=NS(time=1300)):
            result = mt5_client.get_recent_loss_closes([777888])
        self.assertEqual(result, {"EURUSDc": 300.0})

    def test_history_failure_returns_empty(self):
        with patch.object(mt5, "history_deals_get", side_effect=RuntimeError("down")):
            self.assertEqual(mt5_client.get_recent_loss_closes([777888]), {})


class WidenedStopResizeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = entry_fixtures.EntryExecutionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_lot_shrinks_when_broker_cushion_widens_stop(self):
        f = self.fixture
        f.info.point = .01
        f.info.trade_stops_level = 100   # 1.00 price -> cushion 1.20
        # Strategy SL 0.5 away (fixture: 1000 USC per price unit per lot) sized at
        # 0.04 lot = 20 USC. Broker forces SL ~1.3 away: unscaled that is ~52 USC
        # (over the 25 USC cap); scaled the lot shrinks and risk stays <= 20 USC.
        result = f.execute(volume=0.04, sl=99.5, tp=101.5, setup_info={"risk_reward_ratio": 1.5})
        self.assertTrue(result["success"], result)
        sent = f.send.call_args.args[0]
        self.assertLess(sent["volume"], 0.04)
        sized_risk = 0.5 * 0.04 * 1000
        final_risk = (100.0 - sent["sl"]) * sent["volume"] * 1000
        self.assertLessEqual(final_risk, sized_risk + 1e-6)

    def test_manual_order_volume_untouched(self):
        f = self.fixture
        result = f.execute(volume=0.01, sl=99.0, tp=101.25)
        self.assertTrue(result["success"])
        self.assertEqual(f.send.call_args.args[0]["volume"], 0.01)


class TelemetryDiagnosisTests(unittest.TestCase):
    def test_loss_labels(self):
        from sal_trade.telemetry_logger import diagnose_loss
        self.assertEqual(diagnose_loss(1.2, 1.3, -.2, 30, "TAKE_PROFIT"), "")
        self.assertEqual(diagnose_loss(-1, .1, -1, 5, "STOP_LOSS"), "NOISE_STOP")
        self.assertEqual(diagnose_loss(-1, .5, -1, 25, "STOP_LOSS"), "REVERSAL_AFTER_PROFIT")
        self.assertEqual(diagnose_loss(-1, .05, -1, 30, "STOP_LOSS"), "NEVER_WORKED")
        self.assertEqual(diagnose_loss(-1, .05, -1, 120, "STOP_LOSS"), "SLOW_BLEED")
        self.assertEqual(diagnose_loss(-1, .2, -1, 30, "STOP_LOSS"), "LATE_ENTRY")
        self.assertEqual(diagnose_loss(-.2, .9, -1, 30, "STOP_LOSS", partial_hit=True), "GAVE_BACK_PARTIAL")

    def test_stop_stage(self):
        from sal_trade.telemetry_logger import stop_stage
        base = {"direction": "BUY", "open_price": 100, "initial_sl": 99, "initial_risk": 1}
        self.assertEqual(stop_stage({**base, "sl": 99}), "INITIAL")
        self.assertEqual(stop_stage({**base, "sl": 100.02}), "BEP")
        self.assertEqual(stop_stage({**base, "sl": 100.5}), "TRAIL")
        self.assertEqual(stop_stage({"direction": "SELL", "open_price": 100, "initial_sl": 101,
                                     "initial_risk": 1, "sl": 99.5}), "TRAIL")

    def test_legacy_50_column_csv_is_migrated_without_losing_rows(self):
        import csv, os, tempfile
        from sal_trade import telemetry_logger as tl
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "trade_snapshots.csv")
            old = tl.CSV_HEADERS[:50]
            with open(path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=old)
                writer.writeheader()
                writer.writerow({key: "1" for key in old})
            with patch.object(tl, "CSV_PATH", path):
                tl.ensure_csv_initialized()
                rows = tl._rows()
            with open(path, encoding="utf-8") as handle:
                header = next(csv.reader(handle))
        self.assertEqual(header, tl.CSV_HEADERS)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ticket"], "1")
        self.assertEqual(rows[0]["loss_diagnosis"], "")

    def test_signal_decision_log_appends_rows(self):
        import csv, os, tempfile
        from sal_trade import telemetry_logger as tl
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "signal_decisions.csv")
            with patch.object(tl, "SIGNAL_LOG_PATH", path):
                tl.log_signal_decision({"symbol": "EURUSDc", "direction": "BUY", "setup_name": "X",
                                        "confluence_score_pct": 80}, "EXECUTED", "ticket 1", lot=0.02)
                tl.log_signal_decision({"symbol": "EURUSDc", "direction": "SELL"}, "REJECTED_RISK", "budget")
            with open(path, encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual([r["decision"] for r in rows], ["EXECUTED", "REJECTED_RISK"])
        self.assertEqual(rows[0]["lot"], "0.02")


class StrategyMemoTests(unittest.TestCase):
    def test_memoized_rsi_and_bias_are_identical_to_uncached(self):
        import numpy as np
        import pandas as pd
        from sal_trade import strategy
        rng = np.random.default_rng(7)
        close = pd.Series(100 + rng.normal(0, .5, 300).cumsum(), index=range(1000, 1300))
        strategy._RSI_MEMO.clear()
        strategy._BIAS_MEMO.clear()
        fresh = strategy._calculate_rsi(close, 14)
        first, second = strategy.calculate_rsi(close, 14), strategy.calculate_rsi(close, 14)
        pd.testing.assert_series_equal(first, fresh)
        pd.testing.assert_series_equal(second, fresh)
        first.iloc[-1] = -1  # callers mutating the result must not poison the cache
        pd.testing.assert_series_equal(strategy.calculate_rsi(close, 14), fresh)
        frame = pd.DataFrame({"close": close.to_numpy()})
        expected = strategy._evaluate_single_tf_bias(frame)
        cached = strategy.evaluate_single_tf_bias(frame)
        self.assertEqual(cached, expected)
        cached["bias"] = "MUTATED"
        self.assertEqual(strategy.evaluate_single_tf_bias(frame), expected)
        changed = frame.copy()
        changed.loc[changed.index[-1], "close"] += 5  # different input -> recomputed
        self.assertEqual(strategy.evaluate_single_tf_bias(changed), strategy._evaluate_single_tf_bias(changed))


class TrailingRetryTests(unittest.TestCase):
    def test_rejected_stop_change_is_not_resent_every_cycle(self):
        position = {"ticket": 9, "symbol": "EURUSDc", "direction": "BUY", "price_open": 100,
                    "price_current": 102, "sl": 99, "tp": 105, "volume": 0.01, "profit": 5}
        memory = {9: {"initial_risk": 1, "best_price": 102, "last_sl": 99, "tp1_closed": True}}
        cfg = {"partial_take_profit": {"enabled": False}, "bep_trigger_r": 99}
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[position]), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "get_position_tracking", return_value={}), \
             patch.object(engine, "calculate_trailing_stop_level", return_value=101.5), \
             patch.object(engine, "modify_position_sl", return_value={"success": False, "error": "bad stops"}) as modify, \
             patch.object(engine, "POSITION_MEMORY", memory):
            engine.manage_active_positions_and_exits(MagicMock())
            engine.manage_active_positions_and_exits(MagicMock())
        modify.assert_called_once()


class PollingBackoffTests(unittest.TestCase):
    def test_poll_failures_back_off_and_honour_retry_after(self):
        bot = telegram.TelegramBot("1:x", "10", "10")
        waits = []
        calls = {"n": 0}

        def fake_request(method, data):
            calls["n"] += 1
            if calls["n"] >= 4:
                bot._stop_io.set()
            return {"ok": False, "error_code": 429, "parameters": {"retry_after": 7}} if calls["n"] == 3 \
                else {"ok": False, "error": "timeout"}

        with patch.object(bot, "api_request", side_effect=fake_request), \
             patch.object(bot._stop_io, "wait", side_effect=lambda s: waits.append(s)), \
             patch("sal_trade.error_logger.log_warning"):
            bot._poll_loop()
        self.assertEqual(waits[:3], [1.0, 2.0, 7.0])


if __name__ == "__main__":
    unittest.main()
