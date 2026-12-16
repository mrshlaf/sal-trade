import builtins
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

from scripts import configure_mt5_costs as setup
from scripts import diagnose_mt5_runtime as diagnostic
from sal_trade.cost_settings import account_binding, cost_readiness, merge_local_costs
from sal_trade.credentials import load_config_file


class CostSetupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "config.json"
        self.raw = {"balance_currency": "USC", "daily_timezone": "Asia/Jakarta",
                    "mt5": {"expected_login": 123, "expected_server": "Demo"},
                    "watched_symbols": ["ONE", "TWO"],
                    "trade_costs": {"require_configured": True, "default": {}, "symbols": {}},
                    "telegram": {"bot_token": "test:secret-never-output"}}
        self.path.write_text(json.dumps(self.raw), encoding="utf-8")
        self.rates = {"commission_per_lot_usc": 2, "expected_swap_per_lot_usc": 1, "slippage_points": 3}

    def test_local_rates_load_without_editing_tracked_config(self):
        original = self.path.read_bytes()
        destination = setup.configure(self.path, self.rates)
        config = load_config_file(self.path)
        self.assertEqual(config["trade_costs"]["default"], self.rates)
        self.assertEqual(destination.name, "costs.local.json")
        self.assertEqual(self.path.read_bytes(), original)
        self.assertTrue(all(value["ready"] for value in cost_readiness(config).values()))

    def test_symbol_override_preserves_other_defaults_and_rates(self):
        setup.configure(self.path, self.rates)
        one = dict(self.rates, commission_per_lot_usc=4)
        setup.configure(self.path, one, "ONE")
        config = load_config_file(self.path)
        self.assertEqual(config["trade_costs"]["default"], self.rates)
        self.assertEqual(config["trade_costs"]["symbols"]["ONE"], one)

    def test_symbol_only_configuration_reports_other_symbols_missing(self):
        setup.configure(self.path, self.rates, "ONE")
        statuses = cost_readiness(load_config_file(self.path))
        self.assertTrue(statuses["ONE"]["ready"])
        self.assertFalse(statuses["TWO"]["ready"])

    def test_wrong_account_server_or_currency_rejects_local_rates(self):
        setup.configure(self.path, self.rates)
        local_path = self.path.with_name("costs.local.json")
        original = json.loads(local_path.read_text())
        for key, wrong in (("login", "999"), ("server", "Other"), ("currency", "USD")):
            with self.subTest(key=key):
                modified = {**original, "account": {**original["account"], key: wrong}}
                local_path.write_text(json.dumps(modified), encoding="utf-8")
                config = load_config_file(self.path)
                self.assertIn("cost_settings_error", config)
                self.assertFalse(any(value["ready"] for value in cost_readiness(config).values()))
                self.assertEqual(config["mt5"], self.raw["mt5"])

    def test_configurator_does_not_overwrite_wrong_account_file(self):
        setup.configure(self.path, self.rates)
        self.raw["mt5"]["expected_login"] = 999
        self.path.write_text(json.dumps(self.raw), encoding="utf-8")
        before = self.path.with_name("costs.local.json").read_bytes()
        with self.assertRaises(ValueError):
            setup.configure(self.path, self.rates)
        self.assertEqual(self.path.with_name("costs.local.json").read_bytes(), before)

    def test_invalid_rates_never_create_local_file(self):
        for bad in (math.nan, math.inf, -1, True, "bad"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                setup.configure(self.path, dict(self.rates, slippage_points=bad))
        self.assertFalse(self.path.with_name("costs.local.json").exists())

    def test_no_invented_missing_or_typo_fields(self):
        for rates in ({"commission_per_lot_usc": 2}, dict(self.rates, comission=2)):
            with self.subTest(rates=rates), self.assertRaises(ValueError):
                setup.configure(self.path, rates)

    def test_explicit_zero_is_allowed(self):
        setup.configure(self.path, dict.fromkeys(self.rates, 0))
        self.assertTrue(all(value["ready"] for value in cost_readiness(load_config_file(self.path)).values()))

    def test_local_policy_cannot_weaken_configured_rates_requirement(self):
        document = {"version": 1, "account": account_binding(self.raw),
                    "trade_costs": {"require_configured": False, "default": self.rates}}
        with self.assertRaisesRegex(ValueError, "require_configured"):
            merge_local_costs(dict(self.raw), document)

    def test_unknown_symbol_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exact broker symbol"):
            setup.configure(self.path, self.rates, "TYPO")

    def test_cli_offline_check_is_missing_then_ready_without_token_output(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(setup.main(["--config", str(self.path), "--check"]), 2)
            self.assertEqual(setup.main(["--config", str(self.path), "--commission", "2", "--swap", "1", "--slippage", "3"]), 0)
            self.assertEqual(setup.main(["--config", str(self.path), "--check"]), 0)
        self.assertNotIn("test:secret-never-output", out.getvalue())

    def test_cli_partial_rates_do_not_prompt_or_write(self):
        with patch("builtins.input", side_effect=AssertionError("Unexpected prompt")), redirect_stdout(io.StringIO()):
            self.assertEqual(setup.main(["--config", str(self.path), "--commission", "2"]), 2)
        self.assertFalse(self.path.with_name("costs.local.json").exists())

    def test_offline_diagnostic_never_imports_mt5_or_trading_engine(self):
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name == "MetaTrader5" or name.startswith("sal_trade.engine"):
                raise AssertionError("Live dependency must not load")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded):
            report = diagnostic.diagnose(self.path, loader=MagicMock(side_effect=AssertionError("Live import")))
        text = json.dumps(report, allow_nan=False)
        self.assertFalse(report["checks_passed"])
        self.assertEqual(report["mode"], "offline")
        self.assertNotIn("test:secret-never-output", text)
        self.assertNotIn("terminal", report)

    def _terminal(self):
        module = MagicMock()
        module.initialize.return_value = True
        module.terminal_info.return_value = NS(connected=True, trade_allowed=True, tradeapi_disabled=False)
        module.account_info.return_value = NS(login=123, server="Demo", currency="USC", trade_allowed=True, trade_expert=True)
        module.symbol_info.return_value = NS(point=.01, trade_tick_size=.01,
            volume_min=.01, volume_max=10, volume_step=.01, trade_mode=4,
            trade_stops_level=10, trade_freeze_level=5)
        module.symbol_info_tick.return_value = NS(bid=100, ask=100.1,
            time=datetime.now(timezone.utc).timestamp())
        return module

    def test_connected_diagnostic_is_read_only_and_shuts_down(self):
        setup.configure(self.path, self.rates)
        module = self._terminal()
        report = diagnostic.diagnose(self.path, connect=True, loader=lambda name: module)
        self.assertTrue(report["checks_passed"])
        module.shutdown.assert_called_once()
        for forbidden in ("order_send", "order_check", "symbol_select", "copy_rates_from_pos", "history_deals_get"):
            getattr(module, forbidden).assert_not_called()
        self.assertFalse(report["orders_sent"])
        self.assertFalse(report["messages_sent"])

    def test_wrong_connected_account_is_rejected_before_symbol_inspection(self):
        module = self._terminal()
        module.account_info.return_value.login = 999
        report = diagnostic._read_terminal(self.raw, lambda name: module)
        self.assertFalse(report["ready"])
        module.symbol_info.assert_not_called()
        module.shutdown.assert_called_once()

    def test_failed_initialization_still_shuts_down(self):
        module = self._terminal()
        module.initialize.return_value = False
        report = diagnostic._read_terminal(self.raw, lambda name: module)
        self.assertFalse(report["ready"])
        module.shutdown.assert_called_once()

    def test_terminal_exception_does_not_print_untrusted_details(self):
        module = self._terminal()
        module.account_info.side_effect = RuntimeError("test:secret-never-output")
        report = diagnostic._read_terminal(self.raw, lambda name: module)
        self.assertNotIn("test:secret-never-output", json.dumps(report))
        module.shutdown.assert_called_once()

    def test_stale_ticks_and_invalid_specs_do_not_pass(self):
        for invalid_spec in (False, True):
            with self.subTest(invalid_spec=invalid_spec):
                module = self._terminal()
                module.symbol_info_tick.return_value.time = 1
                if invalid_spec:
                    module.symbol_info.return_value.trade_tick_size = math.nan
                report = diagnostic._read_terminal(self.raw, lambda name: module)
                self.assertFalse(report["ready"])
                json.dumps(report, allow_nan=False)

    def test_diagnostic_json_output_contains_only_redacted_report(self):
        setup.configure(self.path, self.rates)
        destination = self.path.parent / "reports" / "runtime.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(diagnostic.main(["--config", str(self.path), "--output", str(destination)]), 0)
        self.assertNotIn("test:secret-never-output", destination.read_text())
        self.assertTrue(json.loads(destination.read_text())["checks_passed"])

    def test_previous_day_baseline_is_not_reported_available(self):
        self.path.with_name("risk_state.json").write_text(json.dumps({"date": "2020-01-01",
            "daily_baseline_available": True, "daily_baseline_status": "flat_midnight"}))
        snapshot = diagnostic._baseline_snapshot(self.raw, self.path)
        self.assertFalse(snapshot["available_in_snapshot"])
        self.assertFalse(snapshot["verified_now"])

    def test_report_cannot_overwrite_configuration_or_state(self):
        setup.configure(self.path, self.rates)
        before = self.path.read_bytes()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(diagnostic.main(["--config", str(self.path), "--output", str(self.path)]), 2)
        self.assertEqual(self.path.read_bytes(), before)

    def test_corrupt_local_file_blocks_entries_without_breaking_config_load(self):
        self.path.with_name("costs.local.json").write_text("{broken", encoding="utf-8")
        config = load_config_file(self.path)
        self.assertIn("cost_settings_error", config)
        self.assertFalse(any(value["ready"] for value in cost_readiness(config).values()))
        self.assertEqual(config["mt5"], self.raw["mt5"])

    def test_report_refuses_existing_csv_and_report_without_replacing_contents(self):
        for name in ("trade_snapshots.csv", "existing-report.json", "engine.lock"):
            destination = self.path.with_name(name)
            destination.write_text("preserve-me", encoding="utf-8")
            with self.subTest(name=name), patch.object(diagnostic, "diagnose") as inspect, redirect_stdout(io.StringIO()):
                self.assertEqual(diagnostic.main(["--config", str(self.path), "--connect", "--output", str(destination)]), 2)
                inspect.assert_not_called()
                self.assertEqual(destination.read_text(), "preserve-me")


if __name__ == "__main__":
    unittest.main()
