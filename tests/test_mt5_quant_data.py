"""Offline tests for Quant Trend input validation and replay clocks."""
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from sal_trade import ft_strategy, replay, strategy
from scripts.research_walkforward import apply_params, source_timeframe
from tests.test_mt5_v500_quant_trend import _make_bars, _make_trending_long_bars, _quant_cfg


class QuantTrendDataTests(unittest.TestCase):
    def evaluate(self, candles, config=None, **kwargs):
        ai = Mock(return_value={"approved": True, "confidence": 85})
        result = strategy.evaluate_quant_trend_setup(
            "BTCUSDc", candles, config=config or _quant_cfg(), query_broker=False,
            ai_evaluator=ai, **kwargs,
        )
        return result, ai

    def test_invalid_tick_volume_never_reaches_ai(self):
        candles = _make_trending_long_bars()
        invalid = [
            candles.drop(columns="volume"),
            candles.assign(volume=0),
            candles.assign(volume=candles["volume"].mask(candles.index == len(candles) - 2)),
            candles.assign(volume=candles["volume"].mask(candles.index == len(candles) - 1, -10)),
        ]
        for frame in invalid:
            with self.subTest(columns=list(frame.columns), last_volume=frame.iloc[-1].get("volume")):
                result, ai = self.evaluate(frame)
                self.assertFalse(result["has_setup"])
                self.assertEqual(result["reason_code"], "INVALID_VOLUME")
                self.assertIsNone(result["rvol_raw"])
                ai.assert_not_called()

    def test_rvol_compares_unrounded_ratio_and_preserves_real_zero(self):
        candles = _make_trending_long_bars()
        for volume in (0, 99.96, 100):
            with self.subTest(volume=volume):
                candles.loc[candles.index[-1], "volume"] = volume
                result, ai = self.evaluate(candles)
                self.assertAlmostEqual(result["rvol_raw"], volume / 100)
                if volume < 100:
                    self.assertFalse(result["has_setup"])
                    self.assertEqual(result["reason_code"], "RVOL_BELOW_MIN")
                    ai.assert_not_called()
                else:
                    self.assertTrue(result["has_setup"])
                    ai.assert_called_once()

    def test_configured_periods_match_reference_series(self):
        candles = _make_trending_long_bars()
        tuned = apply_params(_quant_cfg(), {"ema_fast": 5, "ema_slow": 30, "rsi_period": 3, "atr_period": 3})
        result, _ = self.evaluate(candles, tuned)
        self.assertEqual(result["ema_fast_period"], 5)
        self.assertEqual(result["ema_slow_period"], 30)
        self.assertAlmostEqual(result["ema_fast"], strategy.calculate_ema(candles["close"], 5).iloc[-1])
        self.assertAlmostEqual(result["ema_slow"], strategy.calculate_ema(candles["close"], 30).iloc[-1])
        self.assertAlmostEqual(result["rsi_raw"], strategy.calculate_rsi(candles["close"], 3).iloc[-1])
        self.assertAlmostEqual(result["atr_raw"], strategy.calculate_atr(candles, 3).iloc[-1])
        invalid = apply_params(_quant_cfg(), {"ema_fast": 50, "ema_slow": 50})
        result, ai = self.evaluate(candles, invalid)
        self.assertEqual(result["reason_code"], "INVALID_CONFIG")
        ai.assert_not_called()

    def test_duplicate_and_misaligned_timestamps_rejected(self):
        candles = _make_trending_long_bars()
        for last_date in (candles["date"].iloc[-2], candles["date"].iloc[-1] + pd.Timedelta(minutes=1)):
            candles.loc[candles.index[-1], "date"] = last_date
            result, ai = self.evaluate(candles)
            self.assertEqual(result["reason_code"], "INVALID_CANDLES")
            ai.assert_not_called()

    def test_multi_timeframe_availability_and_lookahead(self):
        candles = _make_trending_long_bars()
        result, ai = self.evaluate(candles)
        self.assertTrue(result["has_setup"])
        self.assertFalse(result["multi_tf_matrix"]["data_complete"])
        self.assertIsNone(result["confluence_score_pct"])
        self.assertEqual(ai.call_args.args[0]["htf_missing"], ["5m", "1h"])
        context = _make_trending_long_bars(70, freq="5min")
        cutoff = candles["date"].iloc[-1] + pd.Timedelta(minutes=15)
        context["date"] = pd.date_range(end=cutoff, periods=len(context), freq="5min")
        context.loc[context.index[-1], "close"] += 999999
        result, _ = self.evaluate(candles, multi_tf_dfs={"5m": context})
        self.assertEqual(result["htf_regimes"]["5m"]["close"], context["close"].iloc[-2])
        self.assertEqual(result["htf_missing"], ["1h"])

    def test_spread_failure_records_actual_ratio_and_keeps_approval(self):
        result, ai = self.evaluate(_make_trending_long_bars(), spread_price=10000)
        ai.assert_called_once()
        self.assertTrue(result["ai_filter"]["approved"])
        self.assertFalse(result["has_setup"])
        self.assertEqual(result["reason_code"], "SPREAD_TOO_WIDE")
        self.assertGreater(result["actual"], result["limit"])


class QuantReplayDataTests(unittest.TestCase):
    def test_aggregation_retains_volume_and_rejects_unknown_source_values(self):
        candles = _make_bars([100] * 16, volumes=range(1, 17), freq="1min")
        cutoff = candles["date"].iloc[-1]
        frames = replay.closed_timeframes(candles, cutoff)
        self.assertEqual(frames["5m"]["volume"].tolist(), [15, 40, 65])
        self.assertEqual(frames["15m"]["volume"].tolist(), [120])
        self.assertTrue(frames["1h"].empty)
        candles.loc[2, "volume"] = float("nan")
        frames = replay.closed_timeframes(candles, cutoff)
        self.assertTrue(pd.isna(frames["15m"].iloc[0]["volume"]))
        self.assertEqual(frames["15m"].iloc[0]["close"], 100)

    def test_one_minute_source_evaluates_each_distinct_closed_signal_candle_once(self):
        candles = _make_bars([100] * (57 * 15), freq="1min")
        config = _quant_cfg(trade_costs={"default": {"commission_per_lot_usc": 0, "slippage_points": 0,
                                                   "expected_swap_per_lot_usc": 0}})
        spec = replay.ReplaySpec("BTCUSDc", 0.01, 1.0, 0.5, 0.01, 0.01, 2)
        with patch.object(strategy, "evaluate_quant_trend_setup", return_value={"has_setup": False}) as evaluate:
            replay.replay(candles, spec, config, monte_carlo_replays=1)
        self.assertEqual(evaluate.call_count, 2)
        for i, call in enumerate(evaluate.call_args_list):
            history = call.args[1]
            signal_cutoff = candles["date"].iloc[(55 + i) * 15]
            self.assertEqual(history["date"].iloc[-1] + pd.Timedelta(minutes=15), signal_cutoff)
            self.assertEqual(history["volume"].iloc[-1], 1500)
            self.assertEqual(call.kwargs["multi_tf_dfs"]["5m"]["date"].iloc[-1] + pd.Timedelta(minutes=5),
                             signal_cutoff)
            self.assertFalse(call.kwargs["run_ai_filter"])

    def test_walkforward_research_settings_reach_active_strategy(self):
        base = _quant_cfg()
        tuned = apply_params(base, {"sl_atr_mult": 3, "min_volume_ratio": 1.25, "ema_fast": 9})
        self.assertEqual(source_timeframe(base), "1m")
        self.assertEqual(tuned["quant_trend"]["sl_atr_mult"], 3)
        self.assertEqual(tuned["quant_trend"]["min_volume_ratio"], 1.25)
        self.assertEqual(ft_strategy.QuantTrendStrategy(tuned).indicator_periods()["ema_fast"], 9)
        self.assertEqual(base["quant_trend"]["ema_fast"], 20)
        with self.assertRaisesRegex(ValueError, "does not affect Quant Trend"):
            apply_params(base, {"htf_direction": 1})

    def test_replay_protections_stoploss_guard_pauses_after_loss_burst(self):
        candles = _make_bars([100.0] * 120, spread_hl=4.0, freq="15min")
        # Force every entry to stop out immediately on its entry candle.
        candles.loc[60:, "low"] = 90.0
        setup = {
            "has_setup": True, "symbol": "BTCUSDc", "direction": "BUY",
            "setup_name": "Quant Trend 15m (EMA20/50)",
            "entry_price": 100.0, "stop_price": 90.0, "target_price": 130.0,
            "atr": 1.0, "rvol": 1.2, "adx": 25.0, "confluence_score_pct": 100.0,
        }
        cfg = _quant_cfg(
            budget=2000.0,
            max_daily_loss_usc=500.0,
            max_loss_per_trade_usc=50.0,
            symbol_cooldown_sec=0,
            loss_cooldown_sec=0,
            dynamic_lot_sizing={"enabled": False},
            trade_costs={"require_configured": True, "default": {
                "commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 0.0,
            }},
            protections={"stoploss_guard": {
                "enabled": True, "max_losses": 2, "window_minutes": 180, "pause_minutes": 1440,
            }},
        )
        spec = replay.ReplaySpec("BTCUSDc", 0.01, 1.0, 0.0, 0.01, 0.01, 2, base_minutes=15)
        with patch.object(strategy, "evaluate_quant_trend_setup", return_value=setup):
            unprotected = replay.replay(
                candles, spec, {**cfg, "protections": {}}, start=candles["date"].iloc[60], monte_carlo_replays=1,
            )
            guarded = replay.replay(
                candles, spec, cfg, start=candles["date"].iloc[60], monte_carlo_replays=1,
            )
        self.assertGreater(len(unprotected["trades"]), len(guarded["trades"]))
        self.assertEqual(len(guarded["trades"]), 2)


if __name__ == "__main__":
    unittest.main()
