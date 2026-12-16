"""Unit and quantitative tests for Symbol Probation & Trade Reflection (TauricResearch/TradingAgents inspired)."""
import os
import unittest
import tempfile
from unittest.mock import MagicMock, patch

from sal_trade import probation


class SymbolProbationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        self.tmp.close()
        self.cfg = {
            "symbol_probation": {
                "enabled": True,
                "max_consecutive_losses": 2,
                "probation_duration_minutes": 30.0,
            }
        }
        self.path_patcher = patch.object(probation, "PROBATION_STATE_PATH", self.tmp.name)
        self.path_patcher.start()
        probation._PROBATION_MEMORY.clear()
        probation._LOADED = False

    def tearDown(self):
        self.path_patcher.stop()
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_first_loss_does_not_quarantine(self):
        entered, msg = probation.record_trade_result("BTCUSDc", -15.0, "STOP_LOSS", now=1000.0, config=self.cfg)
        self.assertFalse(entered)
        self.assertIsNone(msg)

        in_prob, rem, streak = probation.check_symbol_probation("BTCUSDc", now=1001.0, config=self.cfg)
        self.assertFalse(in_prob)
        self.assertEqual(streak, 1)

    def test_second_consecutive_loss_triggers_probation(self):
        probation.record_trade_result("BTCUSDc", -15.0, "STOP_LOSS", now=1000.0, config=self.cfg)
        mock_bot = MagicMock()
        entered, msg = probation.record_trade_result("BTCUSDc", -12.0, "STOP_LOSS", bot=mock_bot, now=1050.0, config=self.cfg)
        self.assertTrue(entered)
        self.assertIn("KARANTINA SIMBOL AKTIF", msg)
        mock_bot.send_message.assert_called_once()

        # Check inside probation window (1050 + 1800 = 2850)
        in_prob, rem, streak = probation.check_symbol_probation("BTCUSDc", now=1100.0, config=self.cfg)
        self.assertTrue(in_prob)
        self.assertEqual(streak, 2)
        self.assertAlmostEqual(rem, 1750.0, delta=1.0)

    def test_winning_trade_resets_loss_streak(self):
        probation.record_trade_result("ETHUSDc", -10.0, "STOP_LOSS", now=1000.0, config=self.cfg)
        self.assertEqual(probation.check_symbol_probation("ETHUSDc", now=1001.0, config=self.cfg)[2], 1)

        # Winning trade
        probation.record_trade_result("ETHUSDc", 25.0, "TAKE_PROFIT", now=1050.0, config=self.cfg)
        in_prob, rem, streak = probation.check_symbol_probation("ETHUSDc", now=1051.0, config=self.cfg)
        self.assertFalse(in_prob)
        self.assertEqual(streak, 0)

    def test_expired_probation_clears_automatically(self):
        probation.record_trade_result("XAUUSDc", -10.0, "STOP_LOSS", now=1000.0, config=self.cfg)
        probation.record_trade_result("XAUUSDc", -10.0, "STOP_LOSS", now=1010.0, config=self.cfg)
        # Expiry is 1010 + 1800 = 2810. Check at 2815
        in_prob, rem, streak = probation.check_symbol_probation("XAUUSDc", now=2815.0, config=self.cfg)
        self.assertFalse(in_prob)
        self.assertEqual(streak, 0)

    def test_clear_symbol_probation_lifts_all_quarantines(self):
        probation.record_trade_result("EURUSDc", -10.0, "STOP_LOSS", now=1000.0, config=self.cfg)
        probation.record_trade_result("EURUSDc", -10.0, "STOP_LOSS", now=1010.0, config=self.cfg)
        self.assertTrue(probation.check_symbol_probation("EURUSDc", now=1020.0, config=self.cfg)[0])

        probation.clear_symbol_probation()
        self.assertFalse(probation.check_symbol_probation("EURUSDc", now=1020.0, config=self.cfg)[0])

    def test_probation_survives_memory_reload(self):
        probation.record_trade_result("USOILc", -10.0, "STOP_LOSS", now=1000.0, config=self.cfg)
        probation.record_trade_result("USOILc", -10.0, "STOP_LOSS", now=1010.0, config=self.cfg)

        # Simulate daemon restart (clear in-memory cache)
        probation._PROBATION_MEMORY.clear()
        probation._LOADED = False

        in_prob, rem, streak = probation.check_symbol_probation("USOILc", now=1020.0, config=self.cfg)
        self.assertTrue(in_prob)
        self.assertEqual(streak, 2)


if __name__ == "__main__":
    unittest.main()
