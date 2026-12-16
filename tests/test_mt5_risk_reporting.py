import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from sal_trade import telegram_bot as telegram
from sal_trade import engine


class RiskReportingTests(unittest.TestCase):
    def test_unknown_daily_baseline_is_not_displayed_as_known_pnl(self):
        text = telegram.format_daily_risk_basis({"daily_pnl_usc": None, "total_pnl_usc": 0})
        self.assertIn("Tidak terverifikasi", text)
        self.assertIn("entry diblokir", text)
        self.assertNotIn("0.00", text)

    def test_verified_daily_basis_uses_adjusted_value(self):
        text = telegram.format_daily_risk_basis({"daily_pnl_usc": -70, "total_pnl_usc": 10})
        self.assertEqual(text, "-70.00 USC")

    def test_recovery_displays_control_pnl_without_claiming_midnight_equity(self):
        state = {"risk_accounting_basis": "flat_cash_recovery", "risk_basis_available": True,
                 "risk_pnl_usc": -33.44, "daily_pnl_usc": None, "daily_baseline_available": False}
        self.assertEqual(telegram.format_daily_risk_basis(state), "-33.44 USC")
        self.assertEqual(telegram.format_midnight_baseline(state), "Belum terverifikasi")
        self.assertEqual(telegram.format_control_basis(state), "Jendela baru saat akun flat")

    def test_reset_does_not_report_active_while_entry_data_is_blocked(self):
        bot = MagicMock()
        state = {"halted": False, "data_available": False, "daily_pnl_usc": None,
                 "remaining_budget_usc": 66.56}
        with patch.object(telegram, "reset_daily_risk", return_value=state), \
             patch.object(telegram, "load_config", return_value={}):
            telegram.handle_reset_risk_command(bot)
        card = bot.send_message.call_args.args[0]
        self.assertIn("Status risiko: ENTRY DIBLOKIR", card)
        self.assertNotIn("Status risiko: ACTIVE", card)

    def test_recovered_flat_account_can_show_active_with_remaining_debited_budget(self):
        bot = MagicMock()
        state = {"risk_accounting_basis": "flat_cash_recovery", "risk_basis_available": True,
                 "risk_pnl_usc": -33.44, "daily_pnl_usc": None, "daily_baseline_available": False,
                 "total_pnl_usc": -33.44, "realized_pnl_usc": -33.44, "floating_pnl_usc": 0,
                 "remaining_budget_usc": 66.56, "available_entry_budget_usc": 66.56,
                 "data_available": True, "halted": False}
        with patch.object(telegram, "load_config", return_value={}), \
             patch.object(telegram, "get_account_summary", return_value={}), \
             patch.object(telegram, "sync_risk_status", return_value=state), \
             patch.object(telegram, "get_open_positions", return_value=[]), \
             patch.object(telegram, "get_runner_environment", return_value="VPS"):
            telegram.handle_status_command(bot)
        card = bot.send_message.call_args.args[0]
        self.assertIn("ACTIVE", card)
        self.assertIn("-33.44 USC", card)
        self.assertIn("66.56 USC", card)
        self.assertIn("Jendela baru saat akun flat", card)

    def test_statement_baseline_is_distinguished_from_cash_pnl(self):
        state = {"daily_baseline_available": True, "daily_baseline_status": "imported_midnight",
                 "day_start_floating_usc": 80}
        self.assertEqual(telegram.format_midnight_baseline(state), "+80.00 USC (statement)")
        self.assertEqual(telegram.format_midnight_baseline({}), "Belum terverifikasi")

    def test_unavailable_current_pnl_does_not_show_previous_snapshot(self):
        text = telegram.format_daily_risk_basis({"daily_pnl_usc": 20, "pnl_data_available": False})
        self.assertIn("Tidak terverifikasi", text)

    def test_status_handles_unavailable_stop_reserve(self):
        bot = MagicMock()
        state = {"data_available": False, "pnl_data_available": True,
                 "daily_pnl_usc": -125, "total_pnl_usc": -125,
                 "realized_pnl_usc": -125, "floating_pnl_usc": 0,
                 "reserved_risk_usc": None, "available_entry_budget_usc": 0,
                 "halted": True}
        with patch.object(telegram, "load_config", return_value={}), \
             patch.object(telegram, "get_account_summary", return_value={}), \
             patch.object(telegram, "sync_risk_status", return_value=state), \
             patch.object(telegram, "get_open_positions", return_value=[]), \
             patch.object(telegram, "get_runner_environment", return_value="VPS"):
            telegram.handle_status_command(bot)
        card = bot.send_message.call_args.args[0]
        self.assertIn("Tidak tersedia", card)
        self.assertIn("-125.00 USC", card)

    def test_status_does_not_claim_active_entries_when_all_costs_missing(self):
        bot = MagicMock()
        state = {"total_pnl_usc": 0, "realized_pnl_usc": 0, "floating_pnl_usc": 0,
                 "data_available": True, "halted": False}
        with patch.object(telegram, "load_config", return_value={"watched_symbols": ["TEST"]}), \
             patch.object(telegram, "get_account_summary", return_value={}), \
             patch.object(telegram, "sync_risk_status", return_value=state), \
             patch.object(telegram, "get_open_positions", return_value=[]), \
             patch.object(telegram, "get_runner_environment", return_value="VPS"):
            telegram.handle_status_command(bot)
        card = bot.send_message.call_args.args[0]
        self.assertIn("ENTRY DIBLOKIR", card)
        self.assertIn("0/1 simbol lengkap", card)

    def test_incomplete_high_score_matrix_is_wait(self):
        bot = MagicMock()
        matrix = {"confluence_score_pct": 85, "passes_threshold": False,
                  "data_complete": False, "invalid_tfs": ["4h"],
                  "aligned_tfs": ["5m", "15m", "30m", "1h"], "opposing_tfs": []}
        with patch.object(telegram, "load_config", return_value={"watched_symbols": ["TEST"]}), \
             patch.object(telegram, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(telegram, "calculate_multi_tf_matrix", return_value=matrix):
            telegram.handle_matrix_command(bot)
        card = bot.send_message.call_args.args[0]
        self.assertIn("WAIT", card)
        self.assertIn("4h", card)
        self.assertNotIn("BUY  85", card)

    def test_execution_card_distinguishes_price_rr_and_net_rr(self):
        setup = {"symbol": "TEST", "direction": "BUY", "stop_price": 99.1,
                 "target_price": 102.1}
        execution = {"ticket": 12, "price": 100, "volume": 1, "sl": 99,
                     "tp": 102, "risk_reward_ratio": 2, "net_risk_reward_ratio": 1.7}
        card = telegram.format_executed_trade_card(setup, execution, {}, 1)
        self.assertIn("2.000R harga fill", card)
        self.assertIn("bersih 1.700R", card)
        self.assertIn("`99`", card)
        self.assertNotIn("`99.1`", card)

    def test_trailing_records_actual_normalized_stop_for_both_sides(self):
        for direction, sign in (("BUY", 1), ("SELL", -1)):
            with self.subTest(direction=direction), ExitStack() as stack:
                bot = MagicMock()
                requested, actual = 100 + sign * .1, 100 + sign * .25
                position = {"ticket": 1, "symbol": "TEST", "direction": direction,
                            "price_open": 100, "price_current": 100 + sign * 2,
                            "sl": 100 - sign, "profit": 2}
                memory = {1: {"initial_risk": 1, "best_price": 100, "last_sl": position["sl"]}}
                for name, value in {"load_config": {}, "sync_risk_status": {"data_available": False},
                                    "get_open_positions": [position], "get_current_quote": {"digits": 2},
                                    "get_ohlcv": None, "get_position_tracking": {},
                                    "calculate_trailing_stop_level": requested,
                                    "modify_position_sl": {"success": True, "new_sl": actual}}.items():
                    stack.enter_context(patch.object(engine, name, return_value=value))
                for name in ("record_closed_positions_telemetry", "update_position_telemetry"):
                    stack.enter_context(patch.object(engine, name))
                stack.enter_context(patch.object(engine, "POSITION_MEMORY", memory))
                record = stack.enter_context(patch.object(engine, "record_stop_change"))
                errors = stack.enter_context(patch.object(engine, "log_error"))
                engine.manage_active_positions_and_exits(bot)
                errors.assert_not_called()
                record.assert_called_once_with(1, actual)
                self.assertEqual(memory[1]["last_sl"], actual)
                self.assertIn(f"`{actual}`", bot.send_message.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
