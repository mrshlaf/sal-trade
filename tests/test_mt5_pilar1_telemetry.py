"""
Unit and quantitative verification tests for Pilar 1: Market Regime Telemetry Logging.
Verifies:
1. calculate_adx and calculate_macd causal arithmetic.
2. get_market_session UTC global session classification.
3. populate_indicators populates all Pilar 1 technical metrics (adx, macd_hist, bb_width_pct, rvol).
4. evaluate_market_setup returns adx, rvol, macd_hist, bb_width_pct, market_session, and htf_bias.
5. telemetry_logger CSV_HEADERS contains all Pilar 1 fields and records them on trade execution.
"""

import os
import unittest
import tempfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from unittest.mock import patch

from sal_trade.strategy import (
    calculate_adx, calculate_macd, get_market_session,
    populate_indicators, evaluate_market_setup
)
from sal_trade import telemetry_logger


class Pilar1TelemetryTests(unittest.TestCase):
    def test_adx_and_macd_calculations(self):
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        prices = np.linspace(100.0, 115.0, 60)
        df = pd.DataFrame({
            "date": dates, "open": prices - 0.2, "high": prices + 0.5,
            "low": prices - 0.5, "close": prices, "volume": [100.0] * 60
        })
        adx_series = calculate_adx(df, 14)
        self.assertEqual(len(adx_series), 60)
        self.assertTrue(np.isfinite(adx_series.to_numpy()).all())

        m, s, h = calculate_macd(df["close"], 12, 26, 9)
        self.assertEqual(len(h), 60)
        self.assertTrue(np.isfinite(h.to_numpy()).all())

    def test_market_session_classification_utc_hours(self):
        # 03:00 UTC -> ASIAN
        t_asian = datetime(2026, 1, 1, 3, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(get_market_session(t_asian), "ASIAN")

        # 09:00 UTC -> LONDON
        t_london = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(get_market_session(t_london), "LONDON")

        # 14:00 UTC -> LONDON_NY_OVERLAP
        t_overlap = datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(get_market_session(t_overlap), "LONDON_NY_OVERLAP")

        # 18:00 UTC -> NEW_YORK
        t_ny = datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(get_market_session(t_ny), "NEW_YORK")

        # 22:00 UTC -> PACIFIC_TRANSITION
        t_pac = datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(get_market_session(t_pac), "PACIFIC_TRANSITION")

    def test_populate_indicators_includes_pilar1_columns(self):
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        prices = np.linspace(100.0, 110.0, 60)
        df = pd.DataFrame({
            "date": dates, "open": prices - 0.2, "high": prices + 0.5,
            "low": prices - 0.5, "close": prices, "volume": [100.0] * 60
        })
        df_ind = populate_indicators(df)
        self.assertIn("adx", df_ind.columns)
        self.assertIn("macd_hist", df_ind.columns)
        self.assertIn("bb_width_pct", df_ind.columns)
        self.assertIn("rvol", df_ind.columns)

    def test_evaluate_market_setup_includes_pilar1_fields(self):
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        prices = np.linspace(100.0, 110.0, 60)
        df = pd.DataFrame({
            "date": dates, "open": prices - 0.2, "high": prices + 0.5,
            "low": prices - 0.5, "close": prices, "volume": [100.0] * 60
        })
        setup = evaluate_market_setup("EURUSDc", df, spread_price=0.0001, digits=5)
        for key in ("adx", "rvol", "macd_hist", "bb_width_pct", "market_session", "htf_bias"):
            self.assertIn(key, setup, f"Key {key} must be in setup output")

    def test_telemetry_csv_headers_contain_pilar1_regime_metrics(self):
        pilar1_fields = ["adx", "rvol", "macd_hist", "bb_width_pct", "market_session", "htf_bias"]
        for field in pilar1_fields:
            self.assertIn(field, telemetry_logger.CSV_HEADERS, f"Field {field} must be in CSV_HEADERS")

    def test_register_execution_records_pilar1_fields_in_csv(self):
        tmp_csv = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp_csv.close()
        tmp_state = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        tmp_state.close()

        with patch.object(telemetry_logger, "CSV_PATH", tmp_csv.name), \
             patch.object(telemetry_logger, "TRACKER_STATE_PATH", tmp_state.name), \
             patch.object(telemetry_logger, "ACTIVE_TRACKERS", {}), \
             patch.object(telemetry_logger, "_LOADED_FROM", None):

            exec_data = {
                "ticket": 999123, "time": 1000.0, "symbol": "XAUUSDc", "direction": "BUY",
                "volume": 0.04, "price": 3910.50, "sl": 3905.00, "tp": 3925.00
            }
            setup_data = {
                "spread_price": 0.35, "atr": 2.40, "confluence_score_pct": 85.0,
                "setup_name": "Top-Down Value Bounce", "htf_bias": "BULLISH",
                "adx": 38.5, "rvol": 1.45, "macd_hist": 0.420, "bb_width_pct": 0.035,
                "market_session": "LONDON_NY_OVERLAP"
            }
            telemetry_logger.register_execution(exec_data, setup_data)

            rows = telemetry_logger._rows()
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(str(row["ticket"]), "999123")
            self.assertEqual(str(row["adx"]), "38.5")
            self.assertEqual(str(row["rvol"]), "1.45")
            self.assertEqual(str(row["macd_hist"]), "0.42")
            self.assertEqual(str(row["bb_width_pct"]), "0.035")
            self.assertEqual(row["market_session"], "LONDON_NY_OVERLAP")
            self.assertEqual(row["htf_bias"], "BULLISH")

        if os.path.exists(tmp_csv.name):
            os.unlink(tmp_csv.name)
        if os.path.exists(tmp_state.name):
            os.unlink(tmp_state.name)


if __name__ == "__main__":
    unittest.main()
