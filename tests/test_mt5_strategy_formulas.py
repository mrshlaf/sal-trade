"""Regression tests for causal indicators and fail-closed strategy diagnostics."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sal_trade.strategy import (
    MULTI_TF_WEIGHTS, calculate_atr, calculate_multi_tf_matrix, check_custom_exit,
    evaluate_market_setup, evaluate_single_tf_bias, simulate_monte_carlo,
)


def candles(close, minutes=1):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=len(close), freq=f"{minutes}min"),
        "open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
    })


class StrategyFormulaTests(unittest.TestCase):
    def test_atr_prefix_does_not_depend_on_future_candles(self):
        base = candles(np.full(40, 100.0))
        changed = base.copy()
        changed.loc[13, "high"] = 200.0
        pd.testing.assert_series_equal(calculate_atr(base).iloc[:13], calculate_atr(changed).iloc[:13])
        self.assertTrue(calculate_atr(base).iloc[:13].isna().all())
        for length in range(14, len(base)):
            pd.testing.assert_series_equal(calculate_atr(changed.iloc[:length]), calculate_atr(changed).iloc[:length])
        self.assertAlmostEqual(calculate_atr(base).iloc[13], 0.2)

    def test_absent_data_never_earns_directional_credit(self):
        for bad in (None, pd.DataFrame(), pd.DataFrame({"x": range(250)}),
                    candles(np.full(19, 100.0)), candles([100.0] * 249 + [np.nan]),
                    candles([100.0] * 249 + [np.inf]), candles([100.0] * 249 + [0])):
            with self.subTest(data=type(bad).__name__):
                result = evaluate_single_tf_bias(bad)
                self.assertFalse(result["valid"])
                self.assertEqual(result["bullish_score"], 0)
                self.assertEqual(result["bearish_score"], 0)

    def test_flat_prices_are_symmetric_and_cannot_confirm_entry(self):
        flat = candles(np.full(250, 100.0))
        result = evaluate_single_tf_bias(flat)
        self.assertTrue(result["valid"])
        self.assertEqual(result["bias"], "NEUTRAL")
        self.assertEqual(result["bullish_score"], result["bearish_score"])
        for direction in ("BUY", "SELL"):
            self.assertFalse(calculate_multi_tf_matrix({tf: flat for tf in MULTI_TF_WEIGHTS}, direction)["passes_threshold"])

    def test_missing_macro_timeframes_cannot_pass(self):
        for direction, prices in (("BUY", np.linspace(100, 200, 250)), ("SELL", np.linspace(200, 100, 250))):
            df = candles(prices)
            partial = {tf: df for tf in ("5m", "15m", "30m")}
            result = calculate_multi_tf_matrix(partial, direction)
            self.assertFalse(result["passes_threshold"])
            self.assertFalse(result["data_complete"])
            self.assertEqual(result["invalid_tfs"], ["1h", "4h"])
            self.assertLessEqual(result["confluence_score_pct"], 60)
            complete = {tf: df for tf in MULTI_TF_WEIGHTS}
            self.assertTrue(calculate_multi_tf_matrix(complete, direction)["passes_threshold"])
            for tf in complete:
                invalid = dict(complete, **{tf: None})
                self.assertFalse(calculate_multi_tf_matrix(invalid, direction)["passes_threshold"])

    def test_tf_aliases_preserve_coverage(self):
        df = candles(np.linspace(100, 200, 250))
        result = calculate_multi_tf_matrix({tf: df for tf in ("M5", "M15", "M30", "H1", "H4")}, "BUY")
        self.assertTrue(result["data_complete"])
        self.assertTrue(result["passes_threshold"])

    def test_entry_with_trigger_still_rejects_incomplete_macro_data(self):
        df = candles(np.full(100, 100.0))
        for direction in ("BUY", "SELL"):
            ind = df.copy()
            sign = 1 if direction == "BUY" else -1
            ind["ema_9"] = 100 - sign * 0.1
            ind["ema_21"] = 100 - sign * 0.2
            ind["ema_50"] = 100 - sign * 0.3
            ind["ema_200"] = 100 - sign * 0.4
            ind["atr"] = 0.2
            ind["rsi"] = 50
            ind["high_20"] = 99
            ind["low_20"] = 101
            with patch("sal_trade.strategy.populate_indicators", return_value=ind):
                result = evaluate_market_setup("BTCUSDc", df, multi_tf_dfs={})
            self.assertFalse(result["has_setup"])
            self.assertIn("Missing or invalid timeframe", result["reason"])

    def test_entry_rejects_invalid_ohlc_without_computing_indicators(self):
        base = candles(np.full(100, 100.0))
        for column, value in (("high", 99), ("low", 101), ("close", np.nan), ("open", -1)):
            df = base.copy()
            df.loc[99, column] = value
            with patch("sal_trade.strategy.populate_indicators") as populate:
                result = evaluate_market_setup("TEST", df)
                self.assertFalse(result["has_setup"])
                populate.assert_not_called()

    def test_unresolved_profitable_paths_do_not_count_as_target_hits(self):
        df = candles(np.full(100, 100.01))
        df["open"] = 100.0
        result = simulate_monte_carlo(df, "BUY", 100, 1, 1000, replays=100)
        self.assertTrue(result["available"])
        self.assertEqual(result["target_prob_pct"], 0)
        self.assertEqual(result["stop_prob_pct"], 0)
        self.assertEqual(result["unresolved_pct"], 100)
        self.assertEqual(result["horizon_minutes"], 48)
        df["date"] = pd.date_range("2026-01-01", periods=100, freq="5min")
        self.assertEqual(simulate_monte_carlo(df, "BUY", 100, 1, 1000, replays=100)["horizon_minutes"], 240)

    def test_monte_carlo_hits_are_actual_barrier_events(self):
        for direction, close, sl, tp in (("BUY", 101, 90, 100.5), ("SELL", 99, 110, 99.5)):
            df = candles(np.full(100, close))
            df["open"] = 100
            result = simulate_monte_carlo(df, direction, 100, sl, tp, replays=40)
            self.assertEqual(result["target_prob_pct"], 100)
            self.assertEqual(result["stop_prob_pct"], 0)
            self.assertEqual(result["unresolved_pct"], 0)
            result = simulate_monte_carlo(df, "SELL" if direction == "BUY" else "BUY", 100, tp, sl, replays=40)
            self.assertEqual(result["target_prob_pct"], 0)
            self.assertEqual(result["stop_prob_pct"], 100)

    def test_monte_carlo_invalid_data_is_unavailable(self):
        for bad in (candles([100] * 10), candles([100] * 99 + [np.inf])):
            result = simulate_monte_carlo(bad, "BUY", 100, 90, 110)
            self.assertFalse(result["available"])
            self.assertEqual(result["target_prob_pct"], 0)
        result = simulate_monte_carlo(candles([100] * 100), "BUY", 100, 110, 90)
        self.assertFalse(result["available"])
        self.assertFalse(simulate_monte_carlo(candles([100] * 100), "BUY", 100, 90, 110, replays=0)["available"])
        for entry in (None, "invalid", np.nan, np.inf):
            self.assertFalse(simulate_monte_carlo(candles([100] * 100), "BUY", entry, 90, 110)["available"])

    def test_monte_carlo_does_not_reset_global_random_stream(self):
        np.random.seed(7)
        expected = np.random.random(3)
        np.random.seed(7)
        simulate_monte_carlo(candles(np.linspace(100, 101, 100)), "BUY", 100, 90, 110, replays=5)
        np.testing.assert_array_equal(np.random.random(3), expected)

    def test_exit_decisions_use_raw_r_for_both_directions(self):
        df = candles(np.full(100, 100.0))
        with patch("sal_trade.strategy.time.time", return_value=10000):
            for direction in ("BUY", "SELL"):
                sign = 1 if direction == "BUY" else -1
                for raw_r, age, expected_reason in ((-0.246, 45, None), (-0.251, 45, "stagnant_decay_45m"), (0.196, 60, "time_based_stale_exit"), (0.201, 60, None)):
                    with self.subTest(direction=direction, raw_r=raw_r):
                        should_exit, reason, actual_r = check_custom_exit("TEST", direction, 100, 100 + sign * raw_r, 99 if direction == "BUY" else 101, 10000 - age * 60, df, initial_risk=1)
                        self.assertEqual(reason, expected_reason)
                        self.assertEqual(should_exit, expected_reason is not None)
                        self.assertAlmostEqual(actual_r, raw_r)


if __name__ == "__main__":
    unittest.main()
