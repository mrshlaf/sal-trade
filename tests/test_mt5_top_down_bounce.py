"""
Unit and quantitative tests for Top-Down Value Bounce Strategy & Pullback Paradox Resolution.
Tests:
1. is_value_zone_retest for BUY and SELL.
2. Pullback Paradox resolution in calculate_multi_tf_matrix (retest credited, not opposing).
3. Top-Down Value Bounce setup triggers on candle bounce off dynamic EMA lines.
4. Dynamic swing Take Profit calculation based on higher-timeframe structural levels.
5. Zero variance and flat price guard preservation.
"""

import unittest
import numpy as np
import pandas as pd

from sal_trade.strategy import (
    is_value_zone_retest, calculate_multi_tf_matrix, evaluate_market_setup,
    populate_indicators, MULTI_TF_WEIGHTS
)


def _make_ohlcv(prices, vols=None, freq="15min"):
    p = np.asarray(prices, dtype=float)
    dates = pd.date_range("2026-01-01", periods=len(p), freq=freq)
    v = np.asarray(vols, dtype=float) if vols is not None else np.full(len(p), 100.0)
    return pd.DataFrame({
        "date": dates,
        "open": p - 0.2,
        "high": p + 0.5,
        "low": p - 0.5,
        "close": p,
        "volume": v
    })


def _make_zigzag_uptrend(count=80):
    return [100.0 + i * 0.15 + (0.2 if i % 3 == 0 else -0.2) for i in range(count)]


class TopDownValueBounceTests(unittest.TestCase):
    def test_value_zone_retest_buy_detected_on_healthy_pullback(self):
        # 80 bars uptrend, followed by 5 bars pulling back to EMA21
        prices = list(np.linspace(100.0, 140.0, 80)) + [139.0, 138.0, 137.0, 136.5, 136.0]
        df = _make_ohlcv(prices)
        self.assertTrue(is_value_zone_retest(df, "BUY"))
        # In a buy pullback, it should not be a sell retest
        self.assertFalse(is_value_zone_retest(df, "SELL"))

    def test_value_zone_retest_sell_detected_on_healthy_rally(self):
        # 80 bars downtrend, followed by 5 bars rallying to EMA21
        prices = list(np.linspace(140.0, 100.0, 80)) + [101.0, 102.0, 103.0, 103.5, 104.0]
        df = _make_ohlcv(prices)
        self.assertTrue(is_value_zone_retest(df, "SELL"))
        self.assertFalse(is_value_zone_retest(df, "BUY"))

    def test_pullback_paradox_resolved_in_multi_tf_matrix(self):
        # 4H and 1H are strongly bullish
        df_macro = _make_ohlcv(np.linspace(100.0, 150.0, 100), freq="1h")
        # 15M is pulling back into the value zone
        prices_15m = list(np.linspace(100.0, 150.0, 95)) + [149.0, 148.0, 147.0, 146.5, 146.0]
        df_15m = _make_ohlcv(prices_15m, freq="15min")
        # 5M is forming the bounce
        df_5m = _make_ohlcv(np.linspace(145.0, 147.0, 50), freq="5min")

        multi_tf = {
            "5m": df_5m,
            "15m": df_15m,
            "30m": df_15m,
            "1h": df_macro,
            "4h": df_macro
        }

        # Multi-TF matrix must resolve the paradox: 15m is NOT flagged as opposing
        matrix = calculate_multi_tf_matrix(multi_tf, "BUY", threshold_pct=65.0)
        self.assertNotIn("15m", matrix["opposing_tfs"], "15M value retest must not be marked opposing")
        self.assertNotIn("30m", matrix["opposing_tfs"], "30M value retest must not be marked opposing")
        self.assertTrue(matrix["passes_threshold"], "Confluence score should pass threshold during value retest")
        self.assertGreaterEqual(matrix["confluence_score_pct"], 65.0)

    def test_top_down_value_bounce_setup_buy_trigger(self):
        # Create a trigger dataframe where price tests EMA21 and bounces with bullish close
        prices = _make_zigzag_uptrend(80) + [112.5, 112.0, 111.4, 111.0]
        df = _make_ohlcv(prices, freq="15min")
        df_ind = populate_indicators(df)
        last_ema21 = float(df_ind["ema_21"].iloc[-1])
        last_ema9 = float(df_ind["ema_9"].iloc[-1])

        # Craft candle that dips below EMA21 and closes above EMA9
        bounce_candle = {
            "date": pd.Timestamp("2026-01-02 12:00:00"),
            "open": last_ema21 - 0.1,
            "low": last_ema21 - 0.4,       # dipped below line
            "high": last_ema9 + 0.3,
            "close": last_ema9 + 0.1,      # closed green above EMA9
            "volume": 200.0
        }
        df_test = pd.concat([df, pd.DataFrame([bounce_candle])], ignore_index=True)

        setup = evaluate_market_setup("EURUSDc", df_test, spread_price=0.0001, digits=5)
        self.assertTrue(setup.get("has_setup"), "Top-down value bounce must trigger")
        self.assertEqual(setup["direction"], "BUY")
        self.assertEqual(setup["setup_name"], "Top-Down Value Bounce")

    def test_zero_variance_flat_data_never_triggers_value_retest(self):
        flat_df = _make_ohlcv([100.0] * 50)
        self.assertFalse(is_value_zone_retest(flat_df, "BUY"))
        self.assertFalse(is_value_zone_retest(flat_df, "SELL"))

    def test_dynamic_swing_tp_targets_htf_structural_level(self):
        # HTF has a swing high at 116.0 while current price is around 112.0
        df_htf = _make_ohlcv(list(np.linspace(100.0, 116.0, 50)) + list(np.linspace(115.5, 112.0, 20)), freq="1h")
        prices = _make_zigzag_uptrend(80) + [112.5, 112.0, 111.4, 111.0]
        df = _make_ohlcv(prices, freq="15min")
        df_ind = populate_indicators(df)
        last_ema21 = float(df_ind["ema_21"].iloc[-1])
        last_ema9 = float(df_ind["ema_9"].iloc[-1])

        bounce_candle = {
            "date": pd.Timestamp("2026-01-02 12:00:00"),
            "open": last_ema21 - 0.1,
            "low": last_ema21 - 0.4,
            "high": last_ema9 + 0.3,
            "close": last_ema9 + 0.1,
            "volume": 200.0
        }
        df_trigger = pd.concat([df, pd.DataFrame([bounce_candle])], ignore_index=True)

        config = {
            "top_down_bounce": {
                "enabled": True,
                "use_swing_tp": True,
                "min_swing_rr": 1.25,
                "max_swing_rr": 3.0
            }
        }
        multi_tf = {tf: df_htf for tf in ("5m", "15m", "30m", "1h", "4h")}
        setup = evaluate_market_setup(
            "EURUSDc", df_trigger, spread_price=0.0001, digits=5,
            df_htf=df_htf, multi_tf_dfs=multi_tf,
            config=config
        )
        self.assertTrue(setup.get("has_setup"), "Setup must trigger")
        self.assertEqual(setup["setup_name"], "Top-Down Value Bounce")
        self.assertIn("target_price", setup)
        self.assertGreater(setup["target_price"], setup["entry_price"])
        self.assertGreaterEqual(setup["risk_reward_ratio"], 1.25)


if __name__ == "__main__":
    unittest.main()
