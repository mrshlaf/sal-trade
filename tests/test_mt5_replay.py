import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sal_trade import replay as module
from scripts.replay_mt5 import checked_report_path, main


def candles(count=120, start="2026-01-01T00:00:00Z"):
    return pd.DataFrame({"date": pd.date_range(start, periods=count, freq="1min"),
                         "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0})


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.spec = module.ReplaySpec("TEST", 1, 1, 0, .01, .01, 2)
        self.cfg = {"trade_costs": {"require_configured": True, "default": {
            "commission_per_lot_usc": .2, "expected_swap_per_lot_usc": .1,
            "slippage_points": 0}}, "daily_timezone": "UTC",
            "trailing_stop": {"enabled": False}, "bep_trigger_r": 999,
            "symbol_cooldown_sec": 180}
        self.setup = {"has_setup": True, "direction": "BUY", "stop_price": 99, "target_price": 103}

    def run_one_signal(self, frame, **kwargs):
        with patch.object(module.strategy, "evaluate_market_setup", side_effect=[self.setup] + [{"has_setup": False}] * len(frame)):
            return module.replay(frame, self.spec, self.cfg, start=frame.date.iloc[55], monte_carlo_replays=5, **kwargs)

    def test_snapshot_csv_is_rejected_with_actionable_message(self):
        with self.assertRaisesRegex(ValueError, "trade snapshots cannot replay"):
            module.validate_candles(pd.DataFrame({"ticket": [1], "profit_usc": [1]}))

    def test_invalid_candles_and_duplicates_are_rejected(self):
        for field, value in (("high", 99), ("low", 101), ("close", float("nan")), ("open", -1)):
            frame = candles()
            frame.loc[2, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.validate_candles(frame)
        frame = candles()
        frame.loc[1, "date"] = frame.loc[0, "date"]
        with self.assertRaises(ValueError):
            module.validate_candles(frame)

    def test_timeframes_include_only_fully_closed_complete_bins(self):
        frame = candles(30)
        cutoff = frame.date.iloc[7]
        result = module.closed_timeframes(frame, cutoff)
        self.assertEqual(list(result["5m"].date), [frame.date.iloc[0]])
        self.assertTrue(result["15m"].empty)
        frame.loc[7:, "high"] = 1000
        pd.testing.assert_frame_equal(result["5m"], module.closed_timeframes(frame, cutoff)["5m"])
        # Closed bins with tickless/rollover gaps are retained (matches MT5 live HTF bars),
        # while unclosed future bins remain strictly excluded.
        gapped = candles(30).drop(index=2)
        self.assertEqual(list(module.closed_timeframes(gapped, cutoff)["5m"].date), [frame.date.iloc[0]])
        self.assertTrue(module.closed_timeframes(gapped, cutoff)["15m"].empty)

    def test_stop_wins_intrabar_ties_for_buy_and_sell(self):
        row = {"open": 100, "high": 104, "low": 96}
        for direction, sl, tp, expected in (("BUY", 99, 103, 98.9), ("SELL", 101, 97, 101.1)):
            position = {"direction": direction, "sl": sl, "tp": tp, "slippage_price": .1}
            with self.subTest(direction=direction):
                price, reason = module.barrier_exit(position, row, self.spec)
                self.assertAlmostEqual(price, expected)
                self.assertEqual(reason, "STOP_TIE")

    def test_adverse_gap_uses_gap_quote_not_old_stop(self):
        position = {"direction": "BUY", "sl": 99, "tp": 103, "slippage_price": .1}
        self.assertEqual(module.barrier_exit(position, {"open": 97, "high": 98, "low": 96}, self.spec), (96.9, "STOP_GAP"))

    def test_next_open_entry_and_fee_accounting(self):
        frame = candles()
        frame.loc[55, "high"] = 104
        result = self.run_one_signal(frame)
        trade = result["trades"][0]
        self.assertEqual(trade["entry_time"], frame.date.iloc[55].isoformat())
        self.assertAlmostEqual(trade["gross_pnl_usc"], 3)
        self.assertAlmostEqual(trade["net_pnl_usc"], 2.7)
        self.assertAlmostEqual(trade["net_r"], 2.7 / 1.3)
        self.assertEqual(result["signals"][0]["signal_candle"], frame.date.iloc[54].isoformat())

    def test_current_and_future_candles_never_enter_signal_inputs(self):
        frame = candles(80)
        seen = []

        def signal(symbol, history, **kwargs):
            now = history.date.iloc[-1] + pd.Timedelta(minutes=1)
            self.assertTrue((history.date < now).all())
            for tf, data in kwargs["multi_tf_dfs"].items():
                self.assertTrue((data.date + pd.Timedelta(minutes=module.TF_MINUTES[tf]) <= now).all())
            seen.append(history.date.iloc[-1])
            return {"has_setup": False}

        with patch.object(module.strategy, "evaluate_market_setup", side_effect=signal):
            module.replay(frame, self.spec, self.cfg, start=frame.date.iloc[55])
        self.assertEqual(seen[0], frame.date.iloc[54])

    def test_future_append_cannot_change_trades_inside_fixed_window(self):
        frame = candles(120)
        frame.loc[55, "high"] = 104
        boundary = frame.date.iloc[70]
        first = self.run_one_signal(frame.iloc[:70], end=boundary)
        frame.loc[70:, "high"] = 10000
        second = self.run_one_signal(frame, end=boundary)
        self.assertEqual(first["trades"], second["trades"])
        self.assertEqual(first["signals"], second["signals"])
        self.assertEqual(first["monte_carlo_evaluation"], second["monte_carlo_evaluation"])

    def test_missing_costs_or_nonlinear_specs_are_not_assumed(self):
        with self.assertRaisesRegex(ValueError, "explicit"):
            module.replay(candles(), self.spec, {})
        with self.assertRaises(ValueError):
            module.ReplaySpec("TEST", 1, 0, 0, .01, .01, 2).validate()

    def test_strategy_timeframe_must_match_replayed_base_candles(self):
        with self.assertRaisesRegex(ValueError, "match"):
            module.replay(candles(), self.spec, {**self.cfg, "timeframe": "5m"})

    def test_report_cannot_overwrite_inputs_or_host_runtime_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "source.csv"
            original.write_text("unchanged", encoding="utf-8")
            for destination in (original, root / "secrets.json", root / "risk_state.json", root / "daily_baselines.json", root / "costs.local.json"):
                with self.subTest(destination=destination), self.assertRaises(ValueError):
                    checked_report_path(destination, [original])
            self.assertEqual(original.read_text(), "unchanged")
            self.assertEqual(checked_report_path(root / "reports" / "audit.json", [original]), (root / "reports" / "audit.json").resolve())

    def test_any_existing_output_is_preserved_even_without_a_protected_name(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "arbitrary_script.py"
            output.write_text("existing user content", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already exists"):
                checked_report_path(output, [])
            self.assertEqual(output.read_text(), "existing user content")

    def test_exclusive_creation_protects_a_report_path_created_during_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candles(1).to_csv(root / "candles.csv", index=False)
            (root / "spec.json").write_text(json.dumps(self.spec.__dict__), encoding="utf-8")
            (root / "config.json").write_text(json.dumps(self.cfg), encoding="utf-8")
            destination = root / "report.json"

            def concurrent_writer(*args, **kwargs):
                destination.write_text("concurrently created", encoding="utf-8")
                return {"example": "report"}

            with patch("scripts.replay_mt5.replay", side_effect=concurrent_writer):
                self.assertEqual(main(["--candles", str(root / "candles.csv"), "--spec", str(root / "spec.json"),
                                       "--config", str(root / "config.json"), "--output", str(destination)]), 2)
            self.assertEqual(destination.read_text(), "concurrently created")

    def test_daily_risk_budget_prevents_repeated_full_loss_entries(self):
        frame = candles(65)
        frame.loc[55:, "low"] = 98
        cfg = {**self.cfg, "max_daily_loss_usc": 2, "symbol_cooldown_sec": 0}
        with patch.object(module.strategy, "evaluate_market_setup", return_value=self.setup):
            result = module.replay(frame, self.spec, cfg, start=frame.date.iloc[55], monte_carlo_replays=5)
        self.assertEqual(len(result["trades"]), 1)
        self.assertGreater(result["summary"]["rejected"]["risk_budget"], 0)

    def test_trade_can_cross_midnight_without_lifetime_profit_reset(self):
        frame = candles(70, start="2026-01-01T23:00:00Z")
        frame.loc[61, "high"] = 104
        result = self.run_one_signal(frame)
        self.assertEqual(len(result["trades"]), 1)
        trade = result["trades"][0]
        self.assertTrue(trade["entry_time"].startswith("2026-01-01"))
        self.assertTrue(trade["exit_time"].startswith("2026-01-02"))
        self.assertAlmostEqual(result["daily_closed_trade_results"]["2026-01-02"]["net_closed_pnl_usc"], 2.7)

    def test_actual_strategy_flat_market_requires_no_mock(self):
        frame = candles(4805)
        result = module.replay(frame, self.spec, self.cfg, start=frame.date.iloc[4800])
        self.assertEqual(result["summary"]["closed_trades"], 0)
        self.assertIsNone(result["summary"]["win_rate_pct"])
        self.assertEqual(result["monte_carlo_evaluation"]["evaluated_count"], 0)

    def test_evaluation_counts_unresolved_and_censors_incomplete_horizons(self):
        predictions = [{"signal_time": "2026-01-01T00:00:00Z", "start_index": start,
                        "direction": "BUY", "sl": 90, "tp": 110,
                        "target_pct": 0, "stop_pct": 0, "unresolved_pct": 100} for start in (0, 90)]
        result = module.evaluate_predictions(predictions, candles(), self.spec)
        self.assertEqual(result["evaluated_count"], 1)
        self.assertEqual(result["censored_count"], 1)
        self.assertEqual(result["outcome_counts"]["unresolved"], 1)
        self.assertEqual(result["brier_multiclass"], 0)
        self.assertFalse(result["automatic_filter_enabled"])

    def test_brier_score_uses_observed_future_target_event(self):
        frame = candles(60)
        frame.loc[2, ["close", "high"]] = 120
        prediction = {"signal_time": "2026-01-01T00:00:00Z", "start_index": 0,
                      "direction": "BUY", "sl": 90, "tp": 110,
                      "target_pct": 50, "stop_pct": 25, "unresolved_pct": 25}
        result = module.evaluate_predictions([prediction], frame, self.spec)
        self.assertAlmostEqual(result["brier_multiclass"], .375)
        self.assertEqual(result["bins"][0]["observed_target_pct"], 100)

    def test_cli_is_offline_and_reports_actionable_bad_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = candles(65)
            frame.to_csv(root / "candles.csv", index=False)
            (root / "spec.json").write_text(json.dumps(self.spec.__dict__), encoding="utf-8")
            (root / "config.json").write_text(json.dumps(self.cfg), encoding="utf-8")
            with patch("urllib.request.urlopen", side_effect=AssertionError("Network call")):
                self.assertEqual(main(["--candles", str(root / "candles.csv"), "--spec", str(root / "spec.json"),
                                       "--config", str(root / "config.json"), "--output", str(root / "reports" / "report.json"), "--calibrate"]), 0)
            report = json.loads((root / "reports" / "report.json").read_text())
            self.assertEqual(report["summary"]["closed_trades"], 0)
            self.assertEqual(report["assumptions"]["money_per_price_unit_per_lot"], 1)
            self.assertIn("start_inclusive", report["evaluation_window"])
            self.assertFalse(report["monte_carlo_calibration"]["available"])


class OfflineCalibrationTests(unittest.TestCase):
    def observations(self, count=200):
        times = pd.date_range("2026-01-01T00:00:00Z", periods=count, freq="1min")
        return [{"signal_time": timestamp.isoformat(), "target_probability": (.1, .2, .8, .9)[i % 4],
                 "observed": "target" if i % 4 in (2, 3) else ("stop" if i % 4 == 0 else "unresolved")}
                for i, timestamp in enumerate(times)]

    def test_insufficient_samples_do_not_create_a_fake_fit(self):
        result = module.calibrate_observations(self.observations(20), 48)
        self.assertFalse(result["available"])
        self.assertFalse(result["fitted_offline"])
        self.assertEqual(result["mapping"], [])
        self.assertNotIn("calibrated_binary_brier_holdout", result)

    def test_chronological_training_purges_entire_outcome_horizon(self):
        result = module.calibrate_observations(self.observations(), 48)
        self.assertTrue(result["available"])
        self.assertEqual(result["training_count"], 103)
        self.assertEqual(result["purged_count"], 47)
        self.assertEqual(result["holdout_count"], 50)
        self.assertLessEqual(pd.Timestamp(result["latest_training_outcome_end"]), pd.Timestamp(result["holdout_start"]))
        self.assertFalse(result["automatic_filter_enabled"])
        self.assertFalse(result["live_calibrated"])

    def test_future_or_purged_labels_cannot_change_fitted_mapping(self):
        rows = self.observations()
        original = module.calibrate_observations(rows, 48)
        for row in rows[103:]:
            row["observed"] = "stop" if row["observed"] == "target" else "target"
        changed = module.calibrate_observations(rows, 48)
        self.assertEqual(original["mapping"], changed["mapping"])
        self.assertEqual(original["mapping_cutpoints"], changed["mapping_cutpoints"])
        self.assertNotEqual(original["calibrated_binary_brier_holdout"], changed["calibrated_binary_brier_holdout"])

    def test_fitted_probabilities_are_monotone_and_binary_mass_sums_to_one(self):
        rows = self.observations()
        for i, row in enumerate(rows[:103]):
            if i % 4 in (1, 2):
                row["observed"] = "target" if i % 4 == 1 else "stop"
        result = module.calibrate_observations(rows, 48)
        self.assertTrue(result["available"])
        rates = [row["target_probability"] for row in result["mapping"]]
        self.assertEqual(rates, sorted(rates))
        for prediction in result["holdout_predictions"]:
            self.assertGreaterEqual(prediction["calibrated_target_probability"], 0)
            self.assertLessEqual(prediction["calibrated_target_probability"], 1)
            self.assertAlmostEqual(prediction["calibrated_target_probability"] + prediction["calibrated_non_target_probability"], 1)

    def test_purge_can_make_otherwise_large_dataset_insufficient(self):
        result = module.calibrate_observations(self.observations(200), 100)
        self.assertFalse(result["available"])
        self.assertEqual(result["training_count"], 51)
        self.assertIn("purge", result["reason"])

    def test_single_class_training_or_invalid_input_is_not_calibrated(self):
        rows = self.observations()
        for row in rows:
            row["observed"] = "unresolved"
        self.assertFalse(module.calibrate_observations(rows, 48)["available"])
        rows[0]["target_probability"] = float("nan")
        with self.assertRaises(ValueError):
            module.calibrate_observations(rows, 48)
        with self.assertRaises(ValueError):
            module.calibrate_observations(self.observations(), -1)


if __name__ == "__main__":
    unittest.main()
