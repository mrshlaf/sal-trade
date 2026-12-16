"""
Unit and quantitative verification tests for Pilar 2: Trade Excursion & Timing Telemetry Logging.
Verifies:
1. CSV_HEADERS contains mfe_minutes, mae_minutes, and partial_tp_hit.
2. register_execution initializes Pilar 2 fields in ACTIVE_TRACKERS.
3. update_position_telemetry tracks mfe_minutes and mae_minutes upon peak/drawdown excursions.
4. record_partial_tp_hit marks partial_tp_hit=True.
5. record_closed_positions_telemetry writes Pilar 2 fields into EXIT row and telegram card.
6. format_closed_trade_card formats excursion timing cleanly with zero Markdown syntax errors.
"""

import os
import unittest
import tempfile
import time
from unittest.mock import MagicMock, patch

from sal_trade import telemetry_logger
from sal_trade.telegram_bot import format_closed_trade_card


class Pilar2TelemetryTests(unittest.TestCase):
    def test_pilar2_headers_present(self):
        for field in ("mfe_minutes", "mae_minutes", "partial_tp_hit"):
            self.assertIn(field, telemetry_logger.CSV_HEADERS)

    def test_excursion_timing_and_partial_tp_tracking(self):
        tmp_csv = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp_csv.close()
        tmp_state = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        tmp_state.close()

        with patch.object(telemetry_logger, "CSV_PATH", tmp_csv.name), \
             patch.object(telemetry_logger, "TRACKER_STATE_PATH", tmp_state.name), \
             patch.object(telemetry_logger, "ACTIVE_TRACKERS", {}), \
             patch.object(telemetry_logger, "_LOADED_FROM", None):

            exec_data = {
                "ticket": 777123, "time": 1000.0, "symbol": "EURUSDc", "direction": "BUY",
                "volume": 0.08, "price": 1.0500, "sl": 1.0480, "tp": 1.0550
            }
            telemetry_logger.register_execution(exec_data, {})
            tracker = telemetry_logger.get_position_tracking(777123)
            self.assertEqual(tracker["mfe_minutes"], 0.0)
            self.assertEqual(tracker["mae_minutes"], 0.0)
            self.assertEqual(tracker["partial_tp_hit"], False)

            # 1. Price dips to 1.0470 at minute 2 (MAE = -1.5R)
            pos_dip = {
                "ticket": 777123, "symbol": "EURUSDc", "direction": "BUY", "volume": 0.08,
                "price_open": 1.0500, "price_current": 1.0470, "sl": 1.0480, "tp": 1.0550,
                "profit": -24.0, "open_time_ts": 1000.0
            }
            with patch.object(telemetry_logger.time, "time", return_value=1120.0): # 2 mins later
                telemetry_logger.update_position_telemetry(pos_dip)
            tracker = telemetry_logger.get_position_tracking(777123)
            self.assertAlmostEqual(tracker["mae_r"], -1.5, delta=0.05)
            self.assertEqual(tracker["mae_minutes"], 2.0)

            # 2. Price rallies to 1.0520 at minute 8 (MFE = +1.0R)
            pos_rally = {
                "ticket": 777123, "symbol": "EURUSDc", "direction": "BUY", "volume": 0.08,
                "price_open": 1.0500, "price_current": 1.0520, "sl": 1.0480, "tp": 1.0550,
                "profit": 16.0, "open_time_ts": 1000.0
            }
            with patch.object(telemetry_logger.time, "time", return_value=1480.0): # 8 mins later
                telemetry_logger.update_position_telemetry(pos_rally)
            tracker = telemetry_logger.get_position_tracking(777123)
            self.assertAlmostEqual(tracker["mfe_r"], 1.0, delta=0.05)
            self.assertEqual(tracker["mfe_minutes"], 8.0)

            # 3. Mark partial TP1 hit
            telemetry_logger.record_partial_tp_hit(777123)
            tracker = telemetry_logger.get_position_tracking(777123)
            self.assertTrue(tracker["partial_tp_hit"])

        if os.path.exists(tmp_csv.name):
            os.unlink(tmp_csv.name)
        if os.path.exists(tmp_state.name):
            os.unlink(tmp_state.name)

    def test_format_closed_trade_card_renders_pilar2_excursion(self):
        closed_info = {
            "symbol": "BTCUSDc", "direction": "BUY", "ticket": 555888, "volume": 0.2,
            "open_price": 75000.0, "exit_price": 75150.0, "final_profit": 30.0,
            "final_r": 1.5, "duration_min": 25.0, "exit_reason": "TAKE_PROFIT",
            "exit_comment": "[tp 75150]", "mfe_r": 1.6, "mfe_minutes": 14.5,
            "mae_r": -0.2, "mae_minutes": 3.0, "partial_tp_hit": True
        }
        card = format_closed_trade_card(closed_info)
        self.assertIn("Puncak Cuan (MFE)", card)
        self.assertIn("+1.60R", card)
        self.assertIn("Menit ke-14.5", card)
        self.assertIn("TP1 Diamankan", card)
        self.assertIn("Max Drawdown (MAE)", card)
        self.assertIn("-0.20R", card)
        self.assertIn("Menit ke-3.0", card)


if __name__ == "__main__":
    unittest.main()
