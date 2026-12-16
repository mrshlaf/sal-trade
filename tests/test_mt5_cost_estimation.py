import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from scripts import estimate_mt5_costs as estimator
from scripts.configure_mt5_costs import configure
from sal_trade.cost_estimation import closed_atr_slippage, position_cost_sample, rates_from_samples
from sal_trade.cost_settings import account_binding


CONSTANTS = NS(DEAL_ENTRY_IN=0, DEAL_ENTRY_OUT=1, DEAL_ENTRY_OUT_BY=3,
               DEAL_TYPE_BUY=0, DEAL_TYPE_SELL=1)


def deal(ticket, entry, volume, when, *, commission=0, fee=0, swap=0, position_id=1):
    return NS(ticket=ticket, entry=entry, volume=volume, time=when, symbol="ONE",
              position_id=position_id, magic=777888 if entry == 0 else 0,
              type=0 if entry == 0 else 1, commission=commission, fee=fee, swap=swap)


def history(position_id=1, *, commission=-2, fee=-.5, swap=-1, hold=3600):
    return [deal(position_id * 10, 0, .5, 1000, commission=commission, fee=fee, position_id=position_id),
            deal(position_id * 10 + 1, 1, .2, 1100, swap=swap * .4, position_id=position_id),
            deal(position_id * 10 + 2, 1, .3, 1000 + hold, commission=commission, fee=fee,
                 swap=swap * .6, position_id=position_id)]


def bars(now=10000, price_range=2):
    return [{"time": now - (15 - index) * 60, "high": 100 + price_range / 2,
             "low": 100 - price_range / 2, "close": 100} for index in range(15)]


class ObservedCostFormulaTests(unittest.TestCase):
    def test_complete_partial_fills_aggregate_costs_per_opened_lot(self):
        sample = position_cost_sample(history(), CONSTANTS, [777888])
        self.assertEqual(sample["commission_per_lot_usc"], 10)
        self.assertEqual(sample["swap_per_lot_usc"], 2)
        self.assertEqual(sample["hold_minutes"], 60)

    def test_positive_credits_do_not_hide_adverse_charges(self):
        trades = history(commission=-2, fee=1, swap=-1)
        sample = position_cost_sample(trades, CONSTANTS, [777888])
        self.assertEqual(sample["commission_per_lot_usc"], 8)
        self.assertEqual(sample["swap_per_lot_usc"], 2)

    def test_open_reversed_duplicate_or_unowned_histories_are_excluded(self):
        for case in (history()[:-1], history() + [history()[0]], history()):
            if len(case) == 3:
                case[0].magic = 1
            self.assertIsNone(position_cost_sample(case, CONSTANTS, [777888]))
        reversed_trade = history()
        reversed_trade[1].entry = 2
        self.assertIsNone(position_cost_sample(reversed_trade, CONSTANTS, [777888]))

    def test_malformed_or_missing_cost_fields_are_not_zero_filled(self):
        trades = history()
        del trades[0].fee
        with self.assertRaises(AttributeError):
            position_cost_sample(trades, CONSTANTS, [777888])
        for bad in (math.nan, math.inf):
            trades = history(commission=bad)
            self.assertIsNone(position_cost_sample(trades, CONSTANTS, [777888]))

    def test_atr_is_causal_closed_bar_average_and_deviation_floor(self):
        low = closed_atr_slippage(bars(), .01, 30, now=10000)
        self.assertEqual(low["slippage_points"], 30)
        high = closed_atr_slippage(bars(price_range=10), .01, 20, now=10000)
        self.assertEqual(high["slippage_points"], 100)
        self.assertEqual(high["atr_m1"], 10)

    def test_stale_forming_or_invalid_closed_bars_are_rejected(self):
        for source in (bars(now=9000), bars(now=10060), bars()[:14]):
            with self.assertRaises(ValueError):
                closed_atr_slippage(source, .01, 20, now=10000)
        malformed = bars()
        malformed[-1]["high"] = 90
        with self.assertRaises(ValueError):
            closed_atr_slippage(malformed, .01, 20, now=10000)

    def test_max_observed_rates_apply_safety_factor(self):
        samples = [position_cost_sample(history(commission=-value), CONSTANTS, [777888]) for value in (1, 2, 3)]
        result = rates_from_samples(samples, {"slippage_points": 20})
        self.assertTrue(result["ready"])
        self.assertEqual(result["rates"]["commission_per_lot_usc"], 17.5)
        self.assertEqual(result["rates"]["expected_swap_per_lot_usc"], 2.5)
        self.assertEqual(result["samples"], 3)

    def test_short_history_or_unsafe_factor_cannot_make_rates_ready(self):
        sample = position_cost_sample(history(), CONSTANTS, [777888])
        self.assertFalse(rates_from_samples([sample] * 2, {"slippage_points": 20})["ready"])
        for factor in (math.nan, math.inf, .9):
            with self.assertRaises(ValueError):
                rates_from_samples([sample] * 3, {"slippage_points": 20}, safety_factor=factor)

    def test_intraday_zero_swap_cannot_establish_overnight_free_costs(self):
        sample = position_cost_sample(history(commission=0, fee=0, swap=0), CONSTANTS, [777888])
        result = rates_from_samples([sample] * 3, {"slippage_points": 20})
        self.assertFalse(result["ready"])
        self.assertIn("rollover", result["reason"])
        disabled = rates_from_samples([sample] * 3, {"slippage_points": 20}, swap_disabled=True)
        self.assertTrue(disabled["ready"])
        self.assertTrue(disabled["observed_zero_swap"])

    def test_complete_full_day_hold_can_supply_observed_zero_swap_evidence(self):
        sample = position_cost_sample(history(commission=0, fee=0, swap=0, hold=90000), CONSTANTS, [777888])
        result = rates_from_samples([sample] * 3, {"slippage_points": 20})
        self.assertTrue(result["ready"])
        self.assertEqual(result["full_day_hold_samples"], 3)
        self.assertIn("not a zero-fee guarantee", result["limitation"])


class CostEstimatorDeploymentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "config.json"
        self.raw = {"balance_currency": "USC", "mt5": {"expected_login": 123,
                    "expected_server": "Demo", "magic": 777888, "deviation": 20},
                    "watched_symbols": ["ONE", "TWO"],
                    "trade_costs": {"require_configured": True, "default": {}, "symbols": {}},
                    "telegram": {"bot_token": "secret-do-not-print"}}
        self.path.write_text(json.dumps(self.raw))

    def terminal(self):
        module = MagicMock(**vars(CONSTANTS))
        module.SYMBOL_SWAP_MODE_DISABLED = 0
        module.TIMEFRAME_M1 = 1
        module.initialize.return_value = True
        module.account_info.return_value = NS(login=123, server="Demo", currency="USC")
        module.terminal_info.return_value = NS(connected=True)
        histories = {key: history(key) for key in (1, 2, 3)}
        module.history_deals_get.side_effect = lambda *args, **kwargs: histories[kwargs["position"]] if kwargs else [value[-1] for value in histories.values()]
        module.symbol_info.return_value = NS(point=.01, swap_mode=1)
        now = datetime.now(timezone.utc).timestamp()
        module.copy_rates_from_pos.return_value = bars(now=now)
        return module

    def test_default_offline_mode_does_not_load_terminal_or_write(self):
        loader = MagicMock(side_effect=AssertionError("Live call"))
        report = estimator.estimate(self.path, loader=loader)
        self.assertFalse(report["connected"])
        self.assertFalse(self.path.with_name("costs.local.json").exists())
        loader.assert_not_called()
        self.assertNotIn("secret-do-not-print", json.dumps(report))

    def test_connected_reads_complete_histories_without_orders(self):
        module = self.terminal()
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        self.assertEqual(report["ready_symbols"], ["ONE"])
        self.assertEqual(report["symbols"]["ONE"]["samples"], 3)
        self.assertFalse(report["symbols"]["TWO"]["ready"])
        module.shutdown.assert_called_once()
        module.copy_rates_from_pos.assert_called_once_with("ONE", module.TIMEFRAME_M1, 1, 15)
        for name in ("order_send", "order_check", "symbol_select"):
            getattr(module, name).assert_not_called()
        self.assertFalse(self.path.with_name("costs.local.json").exists())

    def test_mismatched_account_stops_before_history(self):
        module = self.terminal()
        module.account_info.return_value.login = 999
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        self.assertFalse(report["connected"])
        module.history_deals_get.assert_not_called()
        module.shutdown.assert_called_once()

    def test_unknown_or_enabled_swap_without_rollover_evidence_is_not_applied(self):
        module = self.terminal()
        histories = {key: history(key, commission=0, fee=0, swap=0) for key in (1, 2, 3)}
        module.history_deals_get.side_effect = lambda *args, **kwargs: histories[kwargs["position"]] if kwargs else [value[-1] for value in histories.values()]
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        self.assertFalse(report["symbols"]["ONE"]["ready"])
        with self.assertRaises(ValueError):
            estimator.apply_estimates(self.path, report)
        self.assertFalse(self.path.with_name("costs.local.json").exists())

    def test_apply_only_supported_symbols_and_preserve_existing_higher_reserves(self):
        configure(self.path, {"commission_per_lot_usc": 100, "expected_swap_per_lot_usc": 5, "slippage_points": 50}, "ONE")
        configure(self.path, {"commission_per_lot_usc": 1, "expected_swap_per_lot_usc": 2, "slippage_points": 3}, "TWO")
        before = json.loads(self.path.with_name("costs.local.json").read_text())
        module = self.terminal()
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        applied = estimator.apply_estimates(self.path, report)
        after = json.loads(self.path.with_name("costs.local.json").read_text())
        self.assertEqual(applied["untouched_symbols"], ["TWO"])
        self.assertEqual(after, before)
        self.assertEqual(applied["applied"]["ONE"]["commission_per_lot_usc"], 100)

    def test_application_rejects_mismatched_local_file_without_overwrite(self):
        configure(self.path, {"commission_per_lot_usc": 1, "expected_swap_per_lot_usc": 2, "slippage_points": 3})
        document = json.loads(self.path.with_name("costs.local.json").read_text())
        document["account"]["login"] = "999"
        self.path.with_name("costs.local.json").write_text(json.dumps(document))
        before = self.path.with_name("costs.local.json").read_bytes()
        module = self.terminal()
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        with self.assertRaises(ValueError):
            estimator.apply_estimates(self.path, report)
        self.assertEqual(self.path.with_name("costs.local.json").read_bytes(), before)

    def test_apply_without_connect_is_rejected_before_reading_account(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(estimator.main(["--config", str(self.path), "--apply"]), 2)
        self.assertIn("requires --connect", output.getvalue())

    def test_observation_errors_do_not_leak_token_or_produce_rates(self):
        module = self.terminal()
        module.history_deals_get.side_effect = ValueError("secret-do-not-print")
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        self.assertIn("error", report)
        self.assertNotIn("secret-do-not-print", json.dumps(report))
        with self.assertRaises(ValueError):
            estimator.apply_estimates(self.path, report)

    def test_cli_report_creates_directory_and_removes_account_identifiers(self):
        module = self.terminal()
        report = estimator.estimate(self.path, connect=True, loader=lambda name: module)
        destination = self.path.parent / "reports" / "cost-estimate.json"
        with patch.object(estimator, "estimate", return_value=report), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(estimator.main(["--config", str(self.path), "--connect", "--apply",
                                            "--output", str(destination)]), 0)
        exported = json.loads(destination.read_text())
        self.assertNotIn("account", exported)
        self.assertNotIn("Demo", output.getvalue())
        self.assertTrue(exported["account_identity_verified"])
        self.assertIn("ONE", exported["application"]["applied"])

    def test_report_cannot_replace_baseline_or_cost_state(self):
        for name in ("daily_baselines.json", "costs.local.json", "config.json"):
            with self.subTest(name=name), patch.object(estimator, "estimate") as estimate, redirect_stdout(io.StringIO()):
                self.assertEqual(estimator.main(["--config", str(self.path), "--connect", "--apply",
                                                "--output", str(self.path.with_name(name))]), 2)
                estimate.assert_not_called()

    def test_nonfinite_cli_factor_produces_safe_json_and_no_connection(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(estimator.main(["--config", str(self.path), "--safety-factor", "nan"]), 2)
        self.assertIsNone(json.loads(output.getvalue())["safety_factor"])

    def test_estimator_report_never_replaces_existing_csv_or_report(self):
        for name in ("trade_snapshots.csv", "existing-report.json", "engine.lock"):
            destination = self.path.with_name(name)
            destination.write_text("preserve-me", encoding="utf-8")
            with self.subTest(name=name), patch.object(estimator, "estimate") as inspect, redirect_stdout(io.StringIO()):
                self.assertEqual(estimator.main(["--config", str(self.path), "--connect", "--apply", "--output", str(destination)]), 2)
                inspect.assert_not_called()
                self.assertEqual(destination.read_text(), "preserve-me")


if __name__ == "__main__":
    unittest.main()
