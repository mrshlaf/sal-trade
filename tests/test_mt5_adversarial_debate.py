"""Unit and quantitative tests for Adversarial Bull vs Bear Debate (TauricResearch/TradingAgents inspired)."""
import unittest
import numpy as np
import pandas as pd

from sal_trade.strategy import (
    check_wick_rejection, detect_rsi_divergence, evaluate_adversarial_debate,
    evaluate_market_setup, populate_indicators
)


class AdversarialDebateTests(unittest.TestCase):
    def test_shooting_star_htf_wick_vetoes_buy(self):
        # Shooting star on 15m: open=100, high=105, low=99.8, close=100.5
        # Range=5.2, upper_wick=4.5 (>86% of range, >2x body)
        df_star = pd.DataFrame([{"open": 100.0, "high": 105.0, "low": 99.8, "close": 100.5}] * 10)
        veto, reason = check_wick_rejection(df_star, "BUY")
        self.assertTrue(veto)
        self.assertIn("upper rejection wick", reason)

        # Conversely, a shooting star is not a SELL rejection
        veto_sell, _ = check_wick_rejection(df_star, "SELL")
        self.assertFalse(veto_sell)

    def test_hammer_htf_wick_vetoes_sell(self):
        # Hammer on 15m: open=100, high=100.2, low=95.0, close=99.8
        # Range=5.2, lower_wick=4.8 (>92% of range, >2x body)
        df_hammer = pd.DataFrame([{"open": 100.0, "high": 100.2, "low": 95.0, "close": 99.8}] * 10)
        veto, reason = check_wick_rejection(df_hammer, "SELL")
        self.assertTrue(veto)
        self.assertIn("lower rejection wick", reason)

        veto_buy, _ = check_wick_rejection(df_hammer, "BUY")
        self.assertFalse(veto_buy)

    def test_bearish_rsi_divergence_vetoes_buy(self):
        # Higher price peak, lower RSI peak
        close = [100.0] * 5 + [105.0] + [102.0] * 6 + [106.0] + [104.0] * 12
        rsi = [50.0] * 5 + [72.0] + [58.0] * 6 + [64.0] + [55.0] * 12
        df_div = pd.DataFrame({"close": close, "rsi": rsi})
        veto, reason = detect_rsi_divergence(df_div, "BUY", lookback=25)
        self.assertTrue(veto)
        self.assertIn("Bearish RSI Divergence", reason)

    def test_bullish_rsi_divergence_vetoes_sell(self):
        # Lower price valley, higher RSI valley
        close = [100.0] * 5 + [95.0] + [98.0] * 6 + [94.0] + [96.0] * 12
        rsi = [50.0] * 5 + [28.0] + [42.0] * 6 + [36.0] + [45.0] * 12
        df_div = pd.DataFrame({"close": close, "rsi": rsi})
        veto, reason = detect_rsi_divergence(df_div, "SELL", lookback=25)
        self.assertTrue(veto)
        self.assertIn("Bullish RSI Divergence", reason)

    def test_parabolic_overextension_vetoes_candidate(self):
        # Extreme stretch away from EMA50 (> 3.8x ATR)
        prices = [100.0] * 60 + [150.0]
        df_m1 = pd.DataFrame({
            "open": prices, "high": [p + 0.1 for p in prices],
            "low": [p - 0.1 for p in prices], "close": prices, "volume": 100
        })
        df_m1 = populate_indicators(df_m1)
        veto, reason, details = evaluate_adversarial_debate(
            "EURUSDc", "BUY", df_m1, config={"adversarial_debate": {"enabled": True}}
        )
        self.assertTrue(veto)
        self.assertIn("Parabolic overextension", reason)

    def test_clean_consensus_approves_trade(self):
        # Normal steady trend without wick traps or divergence
        dates = pd.date_range("2026-01-01", periods=60, freq="15min")
        prices = np.linspace(100.0, 105.0, 60)
        df_clean = pd.DataFrame({
            "date": dates, "open": [p - 0.1 for p in prices], "high": [p + 0.2 for p in prices],
            "low": [p - 0.2 for p in prices], "close": prices, "volume": 100
        })
        df_clean = populate_indicators(df_clean)
        veto, reason, details = evaluate_adversarial_debate(
            "EURUSDc", "BUY", df_clean, multi_tf_dfs={"15m": df_clean, "1h": df_clean}
        )
        self.assertFalse(veto)
        self.assertEqual(details.get("status"), "approved")


if __name__ == "__main__":
    unittest.main()
