"""Unit and quantitative tests for Volume Expansion & Institutional Confirmation (TauricResearch/TradingAgents inspired)."""
import unittest
import numpy as np
import pandas as pd

from sal_trade.strategy import (
    calculate_obv, validate_volume_confirmation, populate_indicators
)


def _make_df(prices, vols):
    p = np.asarray(prices, dtype=float)
    v = np.asarray(vols, dtype=float)
    return pd.DataFrame({
        "open": p - 0.1,
        "high": p + 0.5,
        "low": p - 0.5,
        "close": p,
        "volume": v
    })


class VolumeConfirmationTests(unittest.TestCase):
    def test_low_volume_breakout_is_rejected(self):
        # 24 bars of volume=30, breakout bar has volume=15 (RVOL=0.50 < 1.10)
        vols = [30.0] * 24 + [15.0]
        df = _make_df(range(25), vols)
        df = populate_indicators(df)
        passed, reason, details = validate_volume_confirmation(df, "BUY", "Bullish Trend Breakout")
        self.assertFalse(passed)
        self.assertIn("Breakout lacks volume surge", reason)

    def test_high_volume_institutional_breakout_is_approved(self):
        # 24 bars of volume=25, breakout bar surges to volume=50 (RVOL=2.00 >= 1.10)
        vols = [25.0] * 24 + [50.0]
        df = _make_df(range(25), vols)
        df = populate_indicators(df)
        passed, reason, details = validate_volume_confirmation(df, "BUY", "Bullish Trend Breakout")
        self.assertTrue(passed)
        self.assertEqual(details.get("volume_confirmed"), True)
        self.assertGreaterEqual(details.get("rvol"), 1.10)

    def test_starved_dead_market_is_rejected(self):
        # 24 bars of volume=100, current bar starved to volume=10 (RVOL=0.10 < 0.25)
        vols = [100.0] * 24 + [10.0]
        df = _make_df(range(25), vols)
        df = populate_indicators(df)
        passed, reason, details = validate_volume_confirmation(df, "BUY", "EMA Pullback Continuation")
        self.assertFalse(passed)
        self.assertIn("Market starved", reason)

    def test_pullback_entry_with_normal_volume_is_approved(self):
        # Pullback entry does not require a breakout spike, normal participation (RVOL=1.0) is sufficient
        vols = [30.0] * 20 + [25.0, 24.0, 26.0, 28.0, 30.0]
        df = _make_df(range(25), vols)
        df = populate_indicators(df)
        passed, reason, details = validate_volume_confirmation(df, "BUY", "EMA Pullback Continuation")
        self.assertTrue(passed)
        self.assertEqual(details.get("volume_confirmed"), True)

    def test_obv_calculation_causality_and_direction(self):
        # 5 rising bars (+100 volume each) followed by 5 falling bars (-50 volume each)
        prices = [100, 101, 102, 103, 104, 103, 102, 101, 100, 99]
        vols = [100, 100, 100, 100, 100, 50, 50, 50, 50, 50]
        df = pd.DataFrame({"close": prices, "volume": vols})
        obv = calculate_obv(df)
        # Bar 0 diff is NaN (0) -> OBV=0
        # Bars 1..4: +100 each -> OBV reaches +400
        # Bars 5..9: -50 each -> OBV decreases by 250 -> finishes at +150
        self.assertEqual(obv.iloc[4], 400.0)
        self.assertEqual(obv.iloc[-1], 150.0)

    def test_uniform_mock_volume_is_gracefully_approved(self):
        # Unit tests with synthetic constant volume (e.g. 100 in every bar)
        df = _make_df(range(60), [100.0] * 60)
        df = populate_indicators(df)
        passed, reason, details = validate_volume_confirmation(df, "BUY", "Bullish Trend Breakout")
        self.assertTrue(passed)
        self.assertEqual(details.get("status"), "uniform_mock_volume")


if __name__ == "__main__":
    unittest.main()
