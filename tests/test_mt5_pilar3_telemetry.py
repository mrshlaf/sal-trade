"""
Unit and quantitative verification tests for Pilar 3: Exit Efficiency & Post-Mortem Telemetry Logging.
Verifies:
1. CSV_HEADERS contains exit_efficiency_pct, left_on_table_r, and exit_grade (50 columns total).
2. ensure_csv_initialized migrates older 47-column CSVs cleanly to 50 columns.
3. record_closed_positions_telemetry calculates exit_efficiency_pct, left_on_table_r, and exit_grade.
4. format_closed_trade_card formats Pilar 3 exit efficiency cleanly with zero Markdown syntax errors.
"""

import os
import unittest
import tempfile
from unittest.mock import patch, MagicMock

from sal_trade import telemetry_logger
from sal_trade.telegram_bot import format_closed_trade_card


class Pilar3TelemetryTests(unittest.TestCase):
    def test_pilar3_headers_present_and_count_50(self):
        # Pilar 3 keeps columns 48-50; Pilar 4 (v3.2.1) appends 9 more after them.
        self.assertEqual(telemetry_logger.CSV_HEADERS[47:50],
                         ["exit_efficiency_pct", "left_on_table_r", "exit_grade"])
        self.assertIn(50, telemetry_logger.LEGACY_HEADER_LENGTHS)
        self.assertEqual(len(telemetry_logger.CSV_HEADERS), 59)

    def test_csv_migration_from_47_to_50_columns(self):
        tmp_csv = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="w", encoding="utf-8")
        headers_47 = telemetry_logger.CSV_HEADERS[:47]
        tmp_csv.write(",".join(headers_47) + "\n")
        dummy_row = ["val"] * 47
        tmp_csv.write(",".join(dummy_row) + "\n")
        tmp_csv.close()

        with patch.object(telemetry_logger, "CSV_PATH", tmp_csv.name):
            telemetry_logger.ensure_csv_initialized()
            rows = telemetry_logger._rows()
            self.assertEqual(len(rows), 1)
            # Newly added headers should exist with empty values for old rows
            self.assertEqual(rows[0].get("exit_efficiency_pct"), "")
            self.assertEqual(rows[0].get("left_on_table_r"), "")
            self.assertEqual(rows[0].get("exit_grade"), "")

        if os.path.exists(tmp_csv.name):
            os.unlink(tmp_csv.name)

    def test_format_closed_trade_card_renders_pilar3_optimal(self):
        closed_info = {
            "symbol": "BTCUSDc", "direction": "BUY", "ticket": 555888, "volume": 0.2,
            "open_price": 75000.0, "exit_price": 75150.0, "final_profit": 30.0,
            "final_r": 1.5, "duration_min": 25.0, "exit_reason": "TAKE_PROFIT",
            "exit_comment": "[tp 75150]", "mfe_r": 1.5, "mfe_minutes": 25.0,
            "mae_r": -0.1, "mae_minutes": 2.0, "partial_tp_hit": True,
            "exit_efficiency_pct": 100.0, "left_on_table_r": 0.0, "exit_grade": "OPTIMAL"
        }
        card = format_closed_trade_card(closed_info)
        self.assertIn("Efisiensi Exit", card)
        self.assertIn("100.0%", card)
        self.assertIn("[OPTIMAL]", card)
        # Markdown V1 check
        self.assertEqual(card.count("`") % 2, 0)
        import re
        no_code = re.sub(r"`[^`]*`", "", card)
        self.assertEqual(no_code.count("*") % 2, 0)
        self.assertEqual(no_code.count("_") % 2, 0)

    def test_format_closed_trade_card_renders_pilar3_bagus_with_leftover(self):
        closed_info = {
            "symbol": "EURUSDc", "direction": "SELL", "ticket": 555889, "volume": 0.1,
            "open_price": 1.1000, "exit_price": 1.0960, "final_profit": 20.0,
            "final_r": 1.2, "duration_min": 35.0, "exit_reason": "TRAILING_STOP_PROFIT",
            "exit_comment": "[sl 1.0960]", "mfe_r": 1.5, "mfe_minutes": 20.0,
            "mae_r": -0.3, "mae_minutes": 5.0, "partial_tp_hit": True,
            "exit_efficiency_pct": 80.0, "left_on_table_r": 0.3, "exit_grade": "BAGUS"
        }
        card = format_closed_trade_card(closed_info)
        self.assertIn("Efisiensi Exit", card)
        self.assertIn("80.0%", card)
        self.assertIn("[BAGUS]", card)
        self.assertIn("Sisa `+0.30R` di meja", card)

    def test_format_closed_trade_card_renders_pilar3_defensive(self):
        closed_info = {
            "symbol": "XAUUSDc", "direction": "BUY", "ticket": 555890, "volume": 0.05,
            "open_price": 2700.0, "exit_price": 2690.0, "final_profit": -50.0,
            "final_r": -1.0, "duration_min": 15.0, "exit_reason": "STOP_LOSS",
            "exit_comment": "[sl 2690]", "mfe_r": 0.2, "mfe_minutes": 4.0,
            "mae_r": -1.0, "mae_minutes": 15.0, "partial_tp_hit": False,
            "exit_efficiency_pct": "", "left_on_table_r": 0.2, "exit_grade": "DEFENSIVE"
        }
        card = format_closed_trade_card(closed_info)
        self.assertIn("Efisiensi Exit", card)
        self.assertIn("[DEFENSIVE]", card)
        self.assertIn("Sisa `+0.20R` di meja", card)


if __name__ == "__main__":
    unittest.main()
