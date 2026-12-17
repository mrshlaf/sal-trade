"""
test_telegram_remote_audit.py - Deep Audit & Verification Suite for Telegram Interface & Remote Control.
Validates:
1. 10-Button Keyboard Layout & Dimensions.
2. Command Dispatching and Collision Analysis in engine.py.
3. Handler Implementations (Status, Matrix, Recap, Reset, Error, Audit, Callback Query).
4. Markdown Formatting & Parsing Safety.
5. Account Info & Network Resilience.
"""

import sys
import os
import unittest
from unittest.mock import MagicMock, patch
try:
    import MetaTrader5
except ImportError as error:
    raise unittest.SkipTest("MT5 bridge tests require the Windows MetaTrader5 package") from error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sal_trade.telegram_bot import (
    TelegramBot, handle_status_command, handle_positions_command,
    handle_matrix_command, handle_recap_command, handle_reset_risk_command,
    handle_audit_command, handle_callback_query, format_executed_trade_card,
    format_closed_trade_card, SEPARATOR
)
from sal_trade.engine import (
    handle_scan_command, handle_error_log_command
)

class TestTelegramRemoteAudit(unittest.TestCase):
    def setUp(self):
        self.bot = TelegramBot("123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11", "987654321")

    def test_01_keyboard_layout_and_buttons(self):
        """Verifies exact 15-button keyboard layout across 8 rows."""
        kb = self.bot.get_main_keyboard()
        self.assertIn("keyboard", kb)
        self.assertEqual(len(kb["keyboard"]), 8, "Keyboard must have exactly 8 rows")
        
        expected_rows = [
            ["📊 Status Akun", "🔍 Scan Pasar"],
            ["📋 Posisi Aktif", "🎯 Matriks Multi-TF"],
            ["💰 Rekap Hari Ini", "📈 Audit CSV"],
            ["🔄 Reset Risk", "⚠️ Log Error"],
            ["🟢 Buka Kunci", "🛑 Kunci Darurat"],
            ["🔎 Cek Kenapa Ga Entry", "🧹 Bersihkan Log"],
            ["🧠 Cek Posisi AI", "💵 Daily Profit"],
            ["📑 Laporan Hari Ini"]
        ]
        
        for idx, expected_row in enumerate(expected_rows):
            actual_row = [btn["text"] for btn in kb["keyboard"][idx]]
            self.assertEqual(actual_row, expected_row, f"Row {idx+1} mismatch: got {actual_row}, expected {expected_row}")
        
        all_buttons = [btn["text"] for row in kb["keyboard"] for btn in row]
        self.assertEqual(len(all_buttons), 15, "Total buttons must be exactly 15")
        self.assertTrue(kb.get("resize_keyboard"), "Keyboard must have resize_keyboard=True")
        self.assertTrue(kb.get("persistent"), "Keyboard must have persistent=True")
        print(" [PASS] 15-button keyboard layout matches exact specification.")

    def test_02_button_and_command_dispatching_trace(self):
        """Traces every command and button press against the dispatch logic in engine.py."""
        from sal_trade.engine import normalize_command
        def dispatch_engine_message(clean):
            result = normalize_command(clean)
            return {"error": "ERROR_LOG", "stop": "LOCKDOWN",
                    "unknown": "DEFAULT_STATUS"}.get(result, result.upper())

        # Test commands
        self.assertEqual(dispatch_engine_message("/status"), "STATUS")
        self.assertEqual(dispatch_engine_message("/scan"), "SCAN")
        self.assertEqual(dispatch_engine_message("/matrix"), "MATRIX")
        self.assertEqual(dispatch_engine_message("/matriks"), "MATRIX")
        self.assertEqual(dispatch_engine_message("/recap"), "RECAP")
        self.assertEqual(dispatch_engine_message("/rekap"), "RECAP")
        self.assertEqual(dispatch_engine_message("/reset"), "RESET")
        self.assertEqual(dispatch_engine_message("/positions"), "POSITIONS")
        self.assertEqual(dispatch_engine_message("/posisi"), "POSITIONS")
        self.assertEqual(dispatch_engine_message("/audit"), "AUDIT")
        self.assertEqual(dispatch_engine_message("/csv"), "AUDIT")
        self.assertEqual(dispatch_engine_message("/error"), "ERROR_LOG")
        self.assertEqual(dispatch_engine_message("/log"), "ERROR_LOG")
        self.assertEqual(dispatch_engine_message("/stop"), "LOCKDOWN")
        self.assertEqual(dispatch_engine_message("/resume"), "RESUME")
        self.assertEqual(dispatch_engine_message("/buka"), "RESUME")

        # Test 10 Buttons
        self.assertEqual(dispatch_engine_message("📊 status akun"), "STATUS")
        self.assertEqual(dispatch_engine_message("🔍 scan pasar"), "SCAN")
        self.assertEqual(dispatch_engine_message("📋 posisi aktif"), "POSITIONS")
        self.assertEqual(dispatch_engine_message("🎯 matriks multi-tf"), "MATRIX")
        self.assertEqual(dispatch_engine_message("💰 rekap hari ini"), "RECAP")
        self.assertEqual(dispatch_engine_message("📈 audit csv"), "AUDIT")
        self.assertEqual(dispatch_engine_message("🔄 reset risk"), "RESET")
        self.assertEqual(dispatch_engine_message("⚠️ log error"), "ERROR_LOG")
        self.assertEqual(dispatch_engine_message("🛑 kunci darurat"), "LOCKDOWN")

        self.assertEqual(dispatch_engine_message("🟢 buka kunci"), "RESUME")
        self.assertEqual(dispatch_engine_message("🧠 cek posisi ai"), "AI_POSITIONS")
        self.assertEqual(dispatch_engine_message("/cek_ai"), "AI_POSITIONS")
        self.assertEqual(dispatch_engine_message("💵 daily profit"), "DAILY_PROFIT")
        self.assertEqual(dispatch_engine_message("/daily_profit"), "DAILY_PROFIT")
        self.assertEqual(dispatch_engine_message("/reset_error"), "CLEAR_ERROR")
        self.assertEqual(dispatch_engine_message("do not stop"), "DEFAULT_STATUS")


    def test_03_status_command_dynamic_risk_elements(self):
        """Verifies handle_status_command displays all required dynamic risk parameters."""
        mock_acc = {
            "login": 1234567, "server": "Exness-Cent", "balance": 10500.50,
            "equity": 10520.00, "free_margin": 10400.00
        }
        mock_risk = {
            "halted": False, "base_daily_loss_usc": 100.0, "profit_buffer_usc": 35.50,
            "effective_daily_loss_limit_usc": 135.50, "total_pnl_usc": 25.00,
            "realized_pnl_usc": 35.50, "floating_pnl_usc": -10.50,
            "remaining_budget_usc": 125.00
        }
        mock_bot = MagicMock()

        with patch("sal_trade.telegram_bot.get_account_summary", return_value=mock_acc), \
             patch("sal_trade.telegram_bot.sync_risk_status", return_value=mock_risk), \
             patch("sal_trade.telegram_bot.get_open_positions", return_value=[]), \
             patch("sal_trade.telegram_bot.get_runner_environment", return_value="☁️ WINDOWS VPS"):
            handle_status_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            msg = mock_bot.send_message.call_args[0][0]

            self.assertIn("100.00 USC", msg, "Batas Dasar missing")
            self.assertIn("+35.50 USC", msg, "Buffer Profit missing")
            self.assertIn("135.50 USC", msg, "Kapasitas Total missing")
            self.assertIn("+25.00 USC", msg, "PnL Hari Ini missing")
            self.assertIn("125.00 USC", msg, "Sisa Kuota missing")
            print(" [PASS] handle_status_command properly displays all 5 dynamic risk telemetry fields.")

    def test_04_matrix_command_formatting(self):
        """Verifies handle_matrix_command formats multi-timeframe table cleanly."""
        mock_bot = MagicMock()
        mock_tf_data = {}
        mock_buy = {"confluence_score_pct": 78.5, "aligned_tfs": ["M5", "M15", "H1"], "opposing_tfs": ["H4"]}
        mock_sell = {"confluence_score_pct": 21.5, "aligned_tfs": ["H4"], "opposing_tfs": ["M5", "M15", "H1"]}

        with patch("sal_trade.telegram_bot.load_config", return_value={"watched_symbols": ["BTCUSDc"]}), \
             patch("sal_trade.telegram_bot.get_multi_timeframe_ohlcv", return_value=mock_tf_data), \
             patch("sal_trade.telegram_bot.calculate_multi_tf_matrix", side_effect=[mock_buy, mock_sell]):
            handle_matrix_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            msg = mock_bot.send_message.call_args[0][0]

            self.assertIn("MATRIKS KONFLUENSI MULTI-TIMEFRAME", msg)
            self.assertIn("BTCUSDc", msg)
            self.assertIn("BUY  78%", msg)
            self.assertIn("M5, M15, H1", msg)
            self.assertIn("Bobot 5 TF", msg)
            print(" [PASS] handle_matrix_command outputs clean confluence table with scores & aligned TFs.")

    def test_05_recap_command_elements(self):
        """Verifies handle_recap_command aggregates deals and displays win rate, net PnL, profit factor."""
        mock_bot = MagicMock()
        mock_summary = {
            "total_trades": 8, "wins": 6, "losses": 2, "breakeven": 0,
            "win_rate_pct": 75.0, "realized_pnl": 58.40,
            "gross_profit": 74.40, "gross_loss": 16.00,
            "profit_factor": 4.65
        }
        mock_risk = {
            "base_daily_loss_usc": 100.0, "profit_buffer_usc": 58.40,
            "effective_daily_loss_limit_usc": 158.40, "remaining_budget_usc": 158.40
        }
        with patch("sal_trade.telegram_bot.get_today_deals_summary", return_value=mock_summary), \
             patch("sal_trade.telegram_bot.sync_risk_status", return_value=mock_risk), \
             patch("sal_trade.telegram_bot.get_runner_environment", return_value="☁️ WINDOWS VPS"):
            handle_recap_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            msg = mock_bot.send_message.call_args[0][0]

            self.assertIn("75.0%", msg)
            self.assertIn("+58.40 USC", msg)
            self.assertIn("+74.40 USC", msg)
            self.assertIn("-16.00 USC", msg)
            self.assertIn("4.65", msg)
            self.assertIn("100.00 USC", msg)
            self.assertIn("+58.40 USC", msg)
            self.assertIn("158.40 USC", msg)
            print(" [PASS] handle_recap_command displays all performance and profit factor metrics.")

    def test_06_reset_risk_command(self):
        """Verifies handle_reset_risk_command calls reset_daily_risk and confirms."""
        mock_bot = MagicMock()
        with patch("sal_trade.telegram_bot.reset_daily_risk", return_value={"base_daily_loss_usc": 100.0, "remaining_budget_usc": 100.0}):
            handle_reset_risk_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            msg = mock_bot.send_message.call_args[0][0]
            self.assertIn("Status risiko:", msg)
            self.assertIn("tidak menghapus kerugian harian", msg)
            self.assertIn("100.00 USC", msg)
            print(" [PASS] handle_reset_risk_command cleanly resets risk state.")

    def test_07_callback_query_handling(self):
        """Verifies callback query handles bep_ and close_ tickets with answer_callback."""
        mock_bot = MagicMock()
        mock_bot.is_authorized.return_value = True
        cb_bep = {"id": "query_123", "data": "bep_789456", "message": {"message_id": 999}}
        with patch("sal_trade.telegram_bot.get_open_positions", return_value=[{"ticket": 789456}]), patch("sal_trade.telegram_bot.modify_position_bep", return_value={"success": True, "new_sl": 2350.50, "symbol": "XAUUSDc"}):
            handle_callback_query(mock_bot, cb_bep)
            mock_bot.answer_callback.assert_called_with("query_123", "✅ Stop Loss #789456 berhasil digeser ke BEP (2350.5)!", show_alert=True)
            mock_bot.edit_message.assert_called_once()

        mock_bot.reset_mock()
        cb_close = {"id": "query_124", "data": "close_789456", "message": {"message_id": 999}}
        with patch("sal_trade.telegram_bot.get_open_positions", return_value=[{"ticket": 789456}]), patch("sal_trade.telegram_bot.close_position_by_ticket", return_value={"success": True, "price": 2352.10, "symbol": "XAUUSDc"}):
            handle_callback_query(mock_bot, cb_close)
            mock_bot.answer_callback.assert_called_with("query_124", "✅ Posisi #789456 berhasil ditutup pada 2352.10000!", show_alert=True)
            mock_bot.edit_message.assert_called_once()

        mock_bot.reset_mock()
        partial = {"success": True, "partial_fill": True, "remaining_volume": 0.02}
        with patch("sal_trade.telegram_bot.get_open_positions", return_value=[{"ticket": 789456}]), \
             patch("sal_trade.telegram_bot.close_position_by_ticket", return_value=partial):
            handle_callback_query(mock_bot, cb_close)
        self.assertIn("Sisa 0.02 lot", mock_bot.answer_callback.call_args.args[1])
        mock_bot.edit_message.assert_not_called()
        print(" [PASS] handle_callback_query properly executes BEP and Close operations with alerts.")

    def test_08_error_log_and_audit_handlers(self):
        """Verifies handle_error_log_command and handle_audit_command send summaries and files."""
        mock_bot = MagicMock()
        # Test error log with mock errors
        with patch("sal_trade.engine.get_recent_errors", return_value=["[2026-11-10] [ERROR] Test error"]), \
             patch("sal_trade.engine.get_error_log_path", return_value="C:\\dummy\\error.log"), \
             patch("os.path.exists", return_value=True), \
             patch("os.path.getsize", return_value=123):
            handle_error_log_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            mock_bot.send_document.assert_called_once()
            self.assertIn("error.log", mock_bot.send_document.call_args[0][0])

        mock_bot.reset_mock()
        # Test audit command
        import pandas as pd
        dummy_df = pd.DataFrame([{
            "timestamp": "2026-11-10 10:00:00", "ticket": 123456, "symbol": "BTCUSDc",
            "direction": "BUY", "volume": 0.01, "event_type": "ENTRY", "elapsed_minutes": 0.0,
            "price": 85000.0, "profit_usc": 0.0, "r_multiple": 0.0, "sl_level": 84000.0,
            "tp_level": 86500.0, "mfe_r": 0.0, "mae_r": 0.0, "rsi_1m": 50.0, "exit_reason": "",
            "notes": ""
        }])
        # Point the extra logs at missing files so the result does not depend on
        # whether this host's bot has already written them (e.g. on the VPS).
        with patch("os.path.exists", return_value=True), \
             patch("pandas.read_csv", return_value=dummy_df), \
             patch("sal_trade.telemetry_logger.SIGNAL_LOG_PATH", "Z:\\missing\\signal_decisions.csv"), \
             patch("sal_trade.signal_features.FEATURES_PATH", "Z:\\missing\\signal_features.csv"), \
             patch("sal_trade.signal_features.OUTCOMES_PATH", "Z:\\missing\\signal_outcomes.csv"):
            handle_audit_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            mock_bot.send_document.assert_called_once()
            self.assertIn("trade_snapshots.csv", mock_bot.send_document.call_args[0][0])
        print(" [PASS] handle_error_log_command and handle_audit_command summary & document uploads verified.")

    def test_09_markdown_syntax_and_special_character_audit(self):
        """Audits generated Telegram Markdown strings for syntax validity and unescaped entity risks."""
        import re

        def validate_markdown_v1(text: str) -> None:
            # Mask out code blocks and inline code
            text_no_code = re.sub(r"`[^`]*`", "", text)
            # Check for unmatched backticks in raw text
            self.assertEqual(text.count("`") % 2, 0, f"Unmatched backtick in text:\n{text}")
            
            # Count asterisks in text outside code blocks
            # Double asterisks are not valid Markdown V1, only single *bold*
            self.assertEqual(text_no_code.count("*") % 2, 0, f"Unmatched asterisk (*) in text:\n{text_no_code}")
            
            # Count underscores in text outside code blocks
            self.assertEqual(text_no_code.count("_") % 2, 0, f"Unmatched underscore (_) in text:\n{text_no_code}")

        # 1. Test executed trade card
        dummy_setup = {
            "symbol": "BTCUSDc", "direction": "BUY", "setup_name": "Trend Breakout",
            "confluence_score_pct": 82.5, "multi_tf_matrix": {"aligned_tfs": ["M5", "M15", "H1"]},
            "stop_price": 84500.0, "target_price": 87000.0, "risk_reward_ratio": 1.5
        }
        dummy_exec = {"ticket": 987654, "price": 85500.0}
        dummy_risk = {"risk_usc": 35.0, "risk_idr": 577500, "remaining_budget_usc": 65.0, "profit_buffer_usc": 20.0}
        card_exec = format_executed_trade_card(dummy_setup, dummy_exec, dummy_risk, 0.01)
        validate_markdown_v1(card_exec)

        # 2. Test closed trade cards across all exit reasons
        for reason in ["TAKE_PROFIT", "TRAILING_STOP_PROFIT", "BREAKEVEN", "CUSTOM_EXIT_EMA", "STOP_LOSS"]:
            dummy_closed = {
                "symbol": "ETHUSDc", "direction": "SELL", "ticket": 123456, "volume": 0.02,
                "open_price": 3100.0, "exit_price": 3050.0, "final_profit": 15.5,
                "final_r": 1.5, "duration_min": 24.5, "exit_reason": reason, "exit_comment": "Automated TP"
            }
            card_closed = format_closed_trade_card(dummy_closed)
            validate_markdown_v1(card_closed)

        print(" [PASS] Markdown syntax verification passed across all standard message cards.")

    def test_10_card_color_conventions(self):
        """Verifies green=profit, red=loss, blue=BUY, and yellow=SELL color rules."""
        from sal_trade.telegram_bot import handle_positions_command

        mock_bot = MagicMock()
        mock_positions = [
            {
                "ticket": 4932296793,
                "symbol": "BTCUSDc",
                "direction": "SELL",
                "volume": 0.02,
                "price_open": 43540.31,
                "price_current": 43536.79,
                "sl": 43983.91,
                "tp": 42655.96,
                "profit": 0.07,
                "swap": 0.0,
            },
            {
                "ticket": 4932296913,
                "symbol": "USOILc",
                "direction": "BUY",
                "volume": 0.01,
                "price_open": 77.637,
                "price_current": 77.549,
                "sl": 77.194,
                "tp": 78.435,
                "profit": -0.88,
                "swap": 0.0,
            },
        ]
        with patch("sal_trade.telegram_bot.get_open_positions", return_value=mock_positions), \
             patch("sal_trade.telegram_bot.load_config", return_value={"max_open_trades": 4}):
            handle_positions_command(mock_bot)

        sent_texts = [call.args[0] for call in mock_bot.send_message.call_args_list]
        self.assertEqual(len(sent_texts), 3)
        self.assertIn("• *Total Floating*: 🔴 `-0.81 USC`", sent_texts[0])
        # Profitable SELL trade: green PnL icon, yellow SELL icon
        self.assertIn("🟢 *POSISI AKTIF #4932296793*", sent_texts[1])
        self.assertIn("`BTCUSDc` (🟡 SELL)", sent_texts[1])
        self.assertIn("*🟢 +0.07 USC", sent_texts[1])
        # Losing BUY trade: red PnL icon, blue BUY icon
        self.assertIn("🔴 *POSISI AKTIF #4932296913*", sent_texts[2])
        self.assertIn("`USOILc` (🔵 BUY)", sent_texts[2])
        self.assertIn("*🔴 -0.88 USC", sent_texts[2])

        # Executed trade card direction colors (quant_trend & standard)
        buy_card = format_executed_trade_card(
            {"symbol": "USOILc", "direction": "BUY", "strategy_mode": "quant_trend", "setup_name": "Quant Trend", "confluence_score_pct": 80.0, "stop_price": 77.194, "target_price": 78.435, "risk_reward_ratio": 1.8},
            {"ticket": 101, "price": 77.637},
            {"risk_usc": 4.43, "risk_idr": 73095, "remaining_budget_usc": 56.0, "profit_buffer_usc": 0.0},
            0.01,
        )
        sell_card = format_executed_trade_card(
            {"symbol": "BTCUSDc", "direction": "SELL", "strategy_mode": "quant_trend", "setup_name": "Quant Trend", "confluence_score_pct": 80.0, "stop_price": 43983.91, "target_price": 42655.96, "risk_reward_ratio": 2.0},
            {"ticket": 102, "price": 43540.31},
            {"risk_usc": 8.87, "risk_idr": 146355, "remaining_budget_usc": 47.0, "profit_buffer_usc": 0.0},
            0.02,
        )
        self.assertIn("🔵 *BUY/LONG*", buy_card)
        self.assertIn("🟡 *SELL/SHORT*", sell_card)

if __name__ == "__main__":
    unittest.main(verbosity=2)
