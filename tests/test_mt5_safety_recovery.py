import csv
import io
import json
import ssl
import tempfile
import unittest
import urllib.error
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

try:
    import MetaTrader5 as mt5
except ImportError as error:
    raise unittest.SkipTest("MT5 bridge tests require the Windows MetaTrader5 package") from error

from sal_trade import broker, engine, mt5_client as client, risk_guardian as risk
from sal_trade import telemetry_logger as telemetry
from sal_trade.runtime import MT5DataError, atomic_json, day_window, single_instance
from sal_trade.telegram_bot import TelegramBot


class SafetyRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(self.directory)
        self.cfg = {"max_daily_loss_usc": 100, "max_loss_per_trade_usc": 25,
                    "min_reward_risk": 1.25, "balance_currency": "USC",
                    "daily_timezone": "Asia/Jakarta", "mt5": {"magic": 777888}}
        for module in (risk, client, telemetry):
            self.stack.enter_context(patch.object(module, "load_config", return_value=self.cfg))
        self.stack.enter_context(patch.object(risk, "STATE_PATH", str(self.root / "risk.json")))
        self.stack.enter_context(patch.object(telemetry, "CSV_PATH", str(self.root / "trades.csv")))
        self.stack.enter_context(patch.object(telemetry, "TRACKER_STATE_PATH", str(self.root / "trackers.json")))
        self.stack.enter_context(patch.object(telemetry, "ACTIVE_TRACKERS", {}))
        self.stack.enter_context(patch.object(telemetry, "_LOADED_FROM", None))
        self.stack.enter_context(patch.object(telemetry, "log_warning"))
        for module in (broker, client):
            self.stack.enter_context(patch.object(module, "ensure_mt5_connected", return_value=True))
        self.positions = self.stack.enter_context(patch.object(risk, "get_open_positions", return_value=[]))
        self.pnl = self.stack.enter_context(patch.object(risk, "get_today_deals_profit", return_value=0))
        self.stack.enter_context(patch.object(risk, "get_day_start_position_ids", return_value=[]))
        self.stack.enter_context(patch.object(risk, "get_account_summary", return_value={
            "connected": True, "trade_allowed": True, "algo_trading": True,
            "currency": "USC", "balance": 1000, "equity": 1000, "free_margin": 1000}))
        for name in ("initialize", "terminal_info", "account_info", "positions_get",
                     "history_deals_get", "symbol_info", "symbol_info_tick", "order_send",
                     "order_check", "order_calc_profit"):
            self.stack.enter_context(patch.object(mt5, name,
                side_effect=AssertionError("Unmocked live MT5 call: " + name)))
        self.stack.enter_context(patch("urllib.request.urlopen",
                                     side_effect=AssertionError("Unmocked network call")))

    def _calculation(self, side, symbol, volume, entry, stop):
        return (stop - entry if side == mt5.ORDER_TYPE_BUY else entry - stop) * volume * 1000

    def _execution(self):
        return {"ticket": 123, "symbol": "EURUSDc", "direction": "BUY", "volume": 1,
                "price": 100, "sl": 99, "tp": 102, "time": 1000,
                "risk_info": {"risk_usc": 10}, "signal_price": 99.9,
                "requested_price": 100, "entry_slippage": 0}

    def _deal(self, entry, volume, price, profit, timestamp, commission=0):
        return NS(ticket=timestamp, position_id=123, magic=777888, type=mt5.DEAL_TYPE_BUY,
                  entry=entry, volume=volume, price=price, profit=profit, time=timestamp,
                  swap=0, fee=0, commission=commission, comment="[sl 101]")

    def _rows(self):
        with open(telemetry.CSV_PATH, encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_wib_day_starts_at_1700_utc(self):
        start, end, day = day_window(self.cfg, datetime(2026, 11, 11, 18, tzinfo=timezone.utc))
        self.assertEqual(day, "2026-11-12")
        self.assertEqual(start, datetime(2026, 11, 11, 17, tzinfo=timezone.utc))

    def test_corrupt_state_blocks_entry(self):
        Path(risk.STATE_PATH).write_text("{broken", encoding="utf-8")
        self.assertTrue(risk.load_risk_state()["halted"])

    def test_manual_lock_survives_midnight(self):
        atomic_json(risk.STATE_PATH, {"date": "2020-01-01", "halted": True,
                                     "halt_type": "manual", "halt_reason": "operator"})
        self.assertTrue(risk.load_risk_state()["halted"])

    def test_old_daily_lock_resets_on_new_day(self):
        atomic_json(risk.STATE_PATH, {"date": "2020-01-01", "halted": True,
                                     "halt_type": "daily_loss"})
        self.assertFalse(risk.load_risk_state()["halted"])

    def test_resume_cannot_erase_losses(self):
        self.pnl.return_value = -110
        state = risk.reset_daily_risk()
        self.assertTrue(state["halted"])
        self.assertEqual(state["total_pnl_usc"], -110)

    def test_reserved_risk_exhausts_entry_capacity(self):
        self.positions.return_value = [
            dict(ticket=i, symbol="OTHER" + str(i), direction="BUY", volume=0.025,
                 price_current=100, sl=99, profit=0, swap=0) for i in range(4)]
        with patch.object(mt5, "order_calc_profit", side_effect=self._calculation), \
             patch.object(mt5, "symbol_info", return_value=NS(point=0.01)):
            state = risk.sync_risk_status()
            self.assertEqual(state["reserved_risk_usc"], 100)
            self.assertEqual(state["available_entry_budget_usc"], 0)
            allowed, _, _ = risk.validate_order("EURUSDc", "BUY", 0.001, 100, 99, 102,
                                               require_broker_pricing=True)
            self.assertFalse(allowed)

    def test_missing_protective_stop_blocks_entries(self):
        self.positions.return_value = [dict(sl=0, price_current=100, volume=1)]
        self.assertFalse(risk.sync_risk_status()["data_available"])

    def test_failed_history_does_not_create_zero_pnl(self):
        with patch.object(mt5, "history_deals_get", return_value=None):
            with self.assertRaises(MT5DataError):
                client.get_today_deals_profit()

    def test_failed_positions_do_not_create_empty_portfolio(self):
        with patch.object(mt5, "positions_get", return_value=None):
            with self.assertRaises(MT5DataError):
                client.get_open_positions()

    def test_wrong_terminal_account_is_rejected(self):
        self.cfg["mt5"]["expected_login"] = 10
        with patch.object(mt5, "account_info", return_value=NS(login=11)):
            with self.assertRaises(MT5DataError):
                client.get_open_positions()

    def test_entry_and_exit_fees_are_booked(self):
        deals = [self._deal(mt5.DEAL_ENTRY_IN, 1, 100, 0, 1000, -2),
                 self._deal(mt5.DEAL_ENTRY_OUT, 1, 110, 10, 1010, -2)]
        with patch.object(mt5, "history_deals_get", return_value=deals):
            self.assertEqual(client.get_today_deals_profit([777888]), 6)

    def test_partial_close_is_not_a_completed_trade(self):
        entry = self._deal(mt5.DEAL_ENTRY_IN, 1, 100, 0, 1000)
        close = self._deal(mt5.DEAL_ENTRY_OUT, 0.4, 102, 8, 1010)
        with patch.object(mt5, "history_deals_get", return_value=[entry, close]):
            summary = client.get_today_deals_summary([777888])
            self.assertEqual(summary["total_trades"], 0)
            self.assertEqual(summary["realized_pnl"], 8)

    def test_one_position_with_two_closes_counts_once(self):
        deals = [self._deal(mt5.DEAL_ENTRY_IN, 1, 100, 0, 1000, -1),
                 self._deal(mt5.DEAL_ENTRY_OUT, 0.4, 102, 8, 1010),
                 self._deal(mt5.DEAL_ENTRY_OUT, 0.6, 104, 24, 1020)]
        with patch.object(mt5, "history_deals_get", return_value=deals):
            summary = client.get_today_deals_summary([777888])
            self.assertEqual(summary["total_trades"], 1)
            self.assertEqual(summary["closed_trade_pnl"], 31)
            self.assertIsNone(summary["profit_factor"])

    def test_state_write_failure_is_not_silenced(self):
        with patch.object(risk, "atomic_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                risk.save_risk_state({"halted": True})

    def test_bep_never_loosens_a_buy_or_sell_stop(self):
        for side, current, stop in [(mt5.ORDER_TYPE_BUY, 120, 115),
                                    (mt5.ORDER_TYPE_SELL, 80, 85)]:
            with self.subTest(side=side):
                position = NS(ticket=123, symbol="EURUSDc", type=side, price_open=100,
                              price_current=current, sl=stop, tp=130, volume=1, swap=0)
                costs_cfg = {"trade_costs": {"default": {"commission_per_lot_usc": 0,
                             "expected_swap_per_lot_usc": 0, "slippage_points": 0}}}
                with patch.object(mt5, "positions_get", return_value=[position]), \
                     patch.object(broker, "load_config", return_value=costs_cfg), \
                     patch.object(mt5, "history_deals_get", return_value=[]), \
                     patch.object(mt5, "order_calc_profit", side_effect=self._calculation), \
                     patch.object(mt5, "symbol_info", return_value=NS(spread=2, point=0.1, digits=2)), \
                     patch.object(mt5, "order_send") as send:
                    result = broker.modify_position_bep(123)
                    self.assertTrue(result["already_set"])
                    self.assertEqual(result["new_sl"], stop)
                    send.assert_not_called()

    def test_commands_match_exactly(self):
        for text, expected in [("/resume", "resume"), ("🟢 Buka Kunci", "resume"),
                               ("/reset_error", "clear_error"), ("do not stop", "unknown"),
                               ("/status@my_bot", "status"), ("reset risk", "reset")]:
            with self.subTest(text=text):
                self.assertEqual(engine.normalize_command(text), expected)

    def test_telegram_requires_owner_and_chat(self):
        bot = TelegramBot("test", "10", "11")
        self.assertTrue(bot.is_authorized({"chat": {"id": 10}, "from": {"id": 11}}))
        self.assertFalse(bot.is_authorized({"chat": {"id": 10}, "from": {"id": 12}}))
        self.assertFalse(bot.is_authorized({"chat": {"id": 10}}))
        self.assertTrue(bot.is_authorized({"message": {"chat": {"id": 10}}, "from": {"id": 11}}))
        self.assertEqual(bot.ssl_context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(bot.ssl_context.check_hostname)

    def test_telegram_parse_error_is_returned_and_redacted(self):
        bot = TelegramBot("secret-token", "10")
        error = urllib.error.HTTPError("https://example.invalid", 400, "bad", None,
                    io.BytesIO(json.dumps({"description": "can't parse secret-token"}).encode()))
        with patch("urllib.request.urlopen", side_effect=error):
            response = bot.api_request("sendMessage")
            self.assertEqual(response["error_code"], 400)
            self.assertIn("can't parse", response["error"])
            self.assertNotIn("secret-token", response["error"])

    def test_background_delivery_does_not_wait_for_network(self):
        bot = TelegramBot("test", "10")
        bot._background = True
        response = bot.send_message("queued")
        self.assertTrue(response["queued"])
        self.assertEqual(bot._outgoing.qsize(), 1)

    def test_missing_history_keeps_tracker_pending(self):
        telemetry.register_execution(self._execution(), {})
        with patch.object(mt5, "history_deals_get", return_value=None):
            telemetry.record_closed_positions_telemetry([])
        self.assertIn(123, telemetry.ACTIVE_TRACKERS)
        self.assertFalse(any(row["event_type"] == "EXIT" for row in self._rows()))

    def test_recovery_restores_original_risk_and_latest_stop(self):
        telemetry.register_execution(self._execution(), {})
        telemetry.record_stop_change(123, 101)
        telemetry.ACTIVE_TRACKERS.clear()
        telemetry._LOADED_FROM = None
        tracker = telemetry.get_position_tracking(123)
        self.assertEqual(tracker["initial_risk"], 1)
        self.assertEqual(tracker["sl"], 101)

    def test_exit_aggregates_partial_fills_costs_and_final_excursions(self):
        telemetry.register_execution(self._execution(), {})
        telemetry.record_stop_change(123, 101)
        deals = [self._deal(mt5.DEAL_ENTRY_IN, 1, 100, 0, 1000, -2),
                 self._deal(mt5.DEAL_ENTRY_OUT, 0.4, 102, 8, 1010, -0.4),
                 self._deal(mt5.DEAL_ENTRY_OUT, 0.6, 104, 24, 1020, -0.6)]
        with patch.object(mt5, "history_deals_get", return_value=deals):
            telemetry.record_closed_positions_telemetry([])
            telemetry.record_closed_positions_telemetry([])
        exits = [row for row in self._rows() if row["event_type"] == "EXIT"]
        self.assertEqual(len(exits), 1)
        row = exits[0]
        self.assertAlmostEqual(float(row["price"]), 103.2)
        self.assertEqual(float(row["profit_usc"]), 29)
        self.assertEqual(float(row["sl_level"]), 101)
        self.assertEqual(float(row["initial_sl"]), 99)
        self.assertGreaterEqual(float(row["mfe_r"]), float(row["r_multiple"]))
        self.assertEqual(row["exit_time_utc"], "1970-01-01 00:17:00 UTC")

    def test_partial_history_does_not_emit_exit(self):
        telemetry.register_execution(self._execution(), {})
        deals = [self._deal(mt5.DEAL_ENTRY_IN, 1, 100, 0, 1000),
                 self._deal(mt5.DEAL_ENTRY_OUT, 0.4, 102, 8, 1010)]
        with patch.object(mt5, "history_deals_get", return_value=deals):
            telemetry.record_closed_positions_telemetry([])
        self.assertIn(123, telemetry.ACTIVE_TRACKERS)

    def test_first_observation_is_recovered_with_real_age(self):
        position = dict(ticket=123, symbol="EURUSDc", direction="BUY", volume=1,
                        price_open=100, price_current=100.2, sl=99, tp=102,
                        profit=2, open_time_ts=1000)
        with patch.object(telemetry.time, "time", return_value=1600):
            telemetry.update_position_telemetry(position)
        row = self._rows()[0]
        self.assertEqual(row["event_type"], "RECOVERED_POSITION")
        self.assertEqual(float(row["elapsed_minutes"]), 10)
        self.assertEqual(float(row["entry_price"]), 100)

    def test_entry_rows_are_idempotent(self):
        telemetry.register_execution(self._execution(), {})
        telemetry.register_execution(self._execution(), {})
        self.assertEqual(sum(r["event_type"] == "ENTRY" for r in self._rows()), 1)

    def test_legacy_csv_rows_survive_schema_upgrade(self):
        values = ["2026-11-07 18:23:07 UTC", 1, "BTCUSDc", "BUY", 0.2, "ENTRY",
                  0, 100, 0, 0, 99, 102, 0, 0, "", "", "legacy"]
        with open(telemetry.CSV_PATH, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(telemetry.CSV_HEADERS[:17])
            writer.writerow(values)
        telemetry.ensure_csv_initialized()
        row = self._rows()[0]
        self.assertEqual(row["notes"], "legacy")
        self.assertEqual(len(row), len(telemetry.CSV_HEADERS))

    def test_environment_token_takes_precedence(self):
        config = self.root / "config.json"
        config.write_text('{"telegram": {}}', encoding="utf-8")
        (self.root / "secrets.json").write_text('{"telegram_bot_token":"local"}', encoding="utf-8")
        from sal_trade.credentials import load_config_file
        with patch.dict("os.environ", {"FREQTRADE_MT5_TELEGRAM_TOKEN": "environment"}):
            self.assertEqual(load_config_file(config)["telegram"]["bot_token"], "environment")

    def test_second_engine_cannot_acquire_lock(self):
        path = self.root / "engine.lock"
        with single_instance(path):
            with self.assertRaises(RuntimeError):
                with single_instance(path):
                    pass


    def test_manual_close_with_zero_magic_is_still_booked(self):
        entry = self._deal(mt5.DEAL_ENTRY_IN, 1, 100, 0, 1000, -1)
        close = self._deal(mt5.DEAL_ENTRY_OUT, 1, 99, -10, 1010)
        close.magic = 0
        with patch.object(mt5, "history_deals_get", return_value=[entry, close]):
            self.assertEqual(client.get_today_deals_profit([777888]), -11)

    def test_valid_json_with_wrong_state_shape_stays_halted(self):
        Path(risk.STATE_PATH).write_text("[]", encoding="utf-8")
        self.assertTrue(risk.load_risk_state()["halted"])

    def test_crossed_stop_blocks_new_entries(self):
        self.positions.return_value = [
            dict(ticket=1, symbol="EURUSDc", direction="BUY", volume=1,
                 price_current=100, sl=101, profit=0)]
        self.assertFalse(risk.sync_risk_status()["data_available"])

    def test_daily_lock_attempts_to_close_existing_positions(self):
        with patch.object(engine, "load_config", return_value=self.cfg), \
             patch.object(engine, "sync_risk_status",
                          return_value={"halted": True, "halt_type": "daily_loss"}), \
             patch.object(engine, "emergency_lockdown",
                          return_value={"closed_count": 1, "errors": []}) as close, \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "POSITION_MEMORY", {}):
            from unittest.mock import MagicMock
            engine.manage_active_positions_and_exits(MagicMock())
            close.assert_called_once_with(manual=False)

    def test_invalid_callback_never_changes_a_position(self):
        from sal_trade.telegram_bot import handle_callback_query
        bot = TelegramBot("test", "10", "11")
        with patch("sal_trade.telegram_bot.modify_position_bep") as modify:
            handle_callback_query(bot, {
                "id": "1", "data": "bep_123", "from": {"id": 12},
                "message": {"chat": {"id": 10}}})
            modify.assert_not_called()


    def test_management_logs_once_with_rsi_available(self):
        from unittest.mock import MagicMock
        import pandas as pd
        position = dict(ticket=123, symbol="EURUSDc", direction="BUY",
                        price_open=100, price_current=100.1, sl=99, tp=102,
                        volume=1, profit=1, open_time_ts=1000)
        with patch.object(engine, "load_config", return_value=self.cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[position]), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=pd.DataFrame({"close": range(60)})), \
             patch("sal_trade.strategy.populate_indicators", return_value=pd.DataFrame({"rsi": [52]})), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 1, "mfe_r": 0}), \
             patch.object(engine, "update_position_telemetry") as observe, \
             patch.object(engine, "check_custom_exit", return_value=(False, None, 0.1)), \
             patch.object(engine, "calculate_trailing_stop_level", return_value=None), \
             patch.object(engine, "POSITION_MEMORY", {}):
            engine.manage_active_positions_and_exits(MagicMock())
            observe.assert_called_once()
            self.assertEqual(observe.call_args.args, (position,))
            # RSI is computed lazily, only when telemetry writes a row.
            self.assertEqual(observe.call_args.kwargs["rsi_provider"](), 52.0)


    def test_delivery_error_logs_code_and_reason_without_token_or_message(self):
        bot = TelegramBot("secret-token", "10")
        bot._outgoing.put(("send_message", ("private message body",), {}))
        def failed(*args, **kwargs):
            bot._stop_io.set()
            return {"ok": False, "error_code": 401, "error": "Unauthorized secret-token"}
        with patch.object(bot, "send_message", side_effect=failed), \
             patch("sal_trade.error_logger.log_warning") as warning:
            bot._send_loop()
        context, reason = warning.call_args.args
        self.assertEqual(context, "telegram.delivery")
        self.assertIn("401", reason)
        self.assertIn("Unauthorized", reason)
        self.assertNotIn("secret-token", reason)
        self.assertNotIn("private message body", reason)

    def test_polling_failure_is_visible_without_token(self):
        bot = TelegramBot("secret-token", "10")
        def failed(*args, **kwargs):
            bot._stop_io.set()
            return {"ok": False, "error": "certificate verify failed secret-token"}
        with patch.object(bot, "api_request", side_effect=failed), \
             patch("sal_trade.error_logger.log_warning") as warning:
            bot._poll_loop()
        self.assertEqual(warning.call_args.args[0], "telegram.polling")
        self.assertIn("certificate verify failed", warning.call_args.args[1])
        self.assertNotIn("secret-token", warning.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
