import copy
import json
import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import MetaTrader5 as mt5

from sal_trade import daily_baseline as baseline, risk_guardian as risk
from sal_trade import mt5_client as client
from sal_trade.runtime import MT5DataError, day_window


class MidnightBaselineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.path = self.root / "daily_baselines.json"
        self.now = datetime(2026, 11, 12, 5, tzinfo=timezone.utc)
        self.cfg = {"balance_currency": "USC", "daily_timezone": "Asia/Jakarta",
                    "max_daily_loss_usc": 100,
                    "mt5": {"expected_login": 123, "expected_server": "Demo", "magic": 777888}}
        self.record = {"schema_version": 1, "scope": baseline.account_scope(self.cfg),
                       "date": "2026-11-12", "observed_at": "2026-11-12T00:00:00+07:00",
                       "basis": baseline.BASIS, "source": "Broker statement 2026-11-12, position detail",
                       "positions": [{"position_id": 42, "volume": 1, "profit_usc": 80, "swap_usc": -5}]}
        self.stack.enter_context(patch.object(baseline, "day_window", side_effect=lambda cfg, now=None: day_window(cfg, now or self.now)))
        self.stack.enter_context(patch.object(risk, "day_window", side_effect=lambda cfg: day_window(cfg, self.now)))
        self.stack.enter_context(patch.object(risk, "load_config", return_value=self.cfg))
        self.stack.enter_context(patch.object(risk, "STATE_PATH", str(self.root / "risk.json")))
        self.stack.enter_context(patch.object(risk, "BASELINE_PATH", self.path))
        self.pnl = self.stack.enter_context(patch.object(risk, "get_today_deals_profit", return_value=0))
        self.positions = self.stack.enter_context(patch.object(risk, "get_open_positions", return_value=[]))
        self.carried = self.stack.enter_context(patch.object(risk, "get_day_start_position_ids", return_value=[42]))
        self.volumes = self.stack.enter_context(patch.object(risk, "get_day_start_position_volumes", return_value={42: 1}))
        self.reserve = self.stack.enter_context(patch.object(risk, "calculate_reserved_risk", return_value=0))

    def save(self):
        return baseline.import_baseline(self.record, self.cfg, self.path, now=self.now)

    def test_statement_floating_excludes_pre_midnight_cash_commission(self):
        self.assertEqual(self.save()["floating_usc"], 75)
        self.record["positions"][0]["commission_usc"] = -10
        with self.assertRaisesRegex(MT5DataError, "gross profit"):
            self.save()

    def test_carried_profit_reduces_today_capacity_instead_of_granting_credit(self):
        self.save()
        self.positions.return_value = [{"profit": 10, "swap": 0}]
        state = risk.sync_risk_status()
        self.assertTrue(state["data_available"])
        self.assertEqual(state["daily_baseline_status"], "imported_midnight")
        self.assertEqual(state["raw_total_pnl_usc"], 10)
        self.assertEqual(state["daily_pnl_usc"], -65)
        self.assertEqual(state["available_entry_budget_usc"], 35)

    def test_partial_then_full_close_subtracts_original_baseline_once(self):
        self.save()
        self.pnl.return_value = 32.5
        self.positions.return_value = [{"profit": 50, "swap": -3}]
        first = risk.sync_risk_status()
        self.assertEqual(first["daily_pnl_usc"], 4.5)
        self.assertEqual(first["profit_buffer_usc"], 4.5)
        self.pnl.return_value = 84
        self.positions.return_value = []
        final = risk.sync_risk_status()
        self.assertEqual(final["daily_pnl_usc"], 9)
        self.assertEqual(final["available_entry_budget_usc"], 109)
        self.assertEqual(final["profit_buffer_usc"], 9)

    def test_negative_midnight_floating_is_not_today_loss_when_fully_closed(self):
        self.record["positions"][0].update(profit_usc=-80, swap_usc=-5)
        self.save()
        self.pnl.return_value = -70
        state = risk.sync_risk_status()
        self.assertEqual(state["daily_pnl_usc"], 15)
        self.assertEqual(state["available_entry_budget_usc"], 115)
        self.assertEqual(state["profit_buffer_usc"], 0)

    def test_same_day_replacement_cannot_reset_budget(self):
        original = self.save()
        self.assertEqual(self.save(), original)
        self.record["positions"][0]["profit_usc"] = 0
        with self.assertRaisesRegex(MT5DataError, "immutable"):
            self.save()
        self.assertEqual(baseline.read_baseline(self.cfg, self.path, now=self.now), original)

    def test_baseline_survives_state_reload_without_rereading_statement(self):
        self.save()
        risk.sync_risk_status()
        self.carried.side_effect = AssertionError("Baseline already reconciled")
        self.path.unlink()
        self.positions.return_value = [{"profit": 75}]
        self.assertEqual(risk.sync_risk_status()["daily_pnl_usc"], 0)

    def test_rollover_never_reuses_previous_day_baseline(self):
        self.save()
        risk.sync_risk_status()
        self.now = datetime(2026, 11, 13, 5, tzinfo=timezone.utc)
        state = risk.sync_risk_status()
        self.assertFalse(state["daily_baseline_available"])
        self.assertIsNone(state["daily_pnl_usc"])
        self.assertEqual(state["available_entry_budget_usc"], 0)

    def test_scope_changes_invalidate_cached_baseline(self):
        self.save()
        risk.sync_risk_status()
        self.cfg["mt5"]["expected_login"] = 999
        self.assertFalse(risk.sync_risk_status()["data_available"])

    def test_flat_midnight_cache_is_also_bound_to_account(self):
        self.carried.return_value = []
        first = risk.sync_risk_status()
        self.assertTrue(first["daily_baseline_available"])
        self.cfg["mt5"]["expected_login"] = 999
        self.carried.return_value = [42]
        changed = risk.sync_risk_status()
        self.assertFalse(changed["daily_baseline_available"])
        self.assertEqual(changed["available_entry_budget_usc"], 0)

    def test_legacy_unbound_cache_is_reconciled_before_credit(self):
        from sal_trade.runtime import atomic_json
        atomic_json(risk.STATE_PATH, {"date": "2026-11-12", "halted": False,
                                     "daily_baseline_available": True, "day_start_floating_usc": 0})
        self.assertFalse(risk.sync_risk_status()["daily_baseline_available"])

    def test_wrong_statement_volume_blocks_entry(self):
        self.save()
        self.volumes.return_value = {42: .5}
        state = risk.sync_risk_status()
        self.assertFalse(state["daily_baseline_available"])
        self.assertEqual(state["available_entry_budget_usc"], 0)

    def test_volume_reconstruction_uses_midnight_before_today_partial_closes(self):
        cutoff = day_window(self.cfg, self.now)[0].timestamp()
        history = [NS(entry=mt5.DEAL_ENTRY_IN, type=mt5.DEAL_TYPE_BUY, volume=1, time=cutoff-100),
                   NS(entry=mt5.DEAL_ENTRY_OUT, type=mt5.DEAL_TYPE_SELL, volume=.2, time=cutoff-10),
                   NS(entry=mt5.DEAL_ENTRY_OUT, type=mt5.DEAL_TYPE_SELL, volume=.4, time=cutoff+10)]
        with patch.object(client, "load_config", return_value=self.cfg), \
             patch.object(client, "day_window", return_value=day_window(self.cfg, self.now)), \
             patch.object(client, "get_day_start_position_ids", return_value=[42]), \
             patch.object(mt5, "history_deals_get", return_value=history):
            self.assertEqual(client.get_day_start_position_volumes([777888], []), {42: .8})

    def test_missing_or_extra_carried_ids_block_entry(self):
        self.save()
        for ids in ([], [42, 43], [99]):
            with self.subTest(ids=ids):
                self.carried.return_value = ids
                state = risk.sync_risk_status()
                self.assertFalse(state["daily_baseline_available"])
                self.assertEqual(state["available_entry_budget_usc"], 0)

    def test_timestamp_date_and_scope_mismatch_rejected(self):
        for path, value in (("date", "2026-11-11"), ("observed_at", "2026-11-12T00:00:01+07:00"),
                            ("observed_at", "2026-11-12T00:00:00"), ("basis", "net_account_equity")):
            with self.subTest(field=path, value=value):
                changed = copy.deepcopy(self.record)
                changed[path] = value
                with self.assertRaises(MT5DataError):
                    baseline.import_baseline(changed, self.cfg, self.path, now=self.now)
        for path, value in (("login", 321), ("server", "Real"), ("currency", "USD"),
                            ("timezone", "UTC"), ("magics", [777888])):
            with self.subTest(scope=path):
                changed = copy.deepcopy(self.record)
                changed["scope"][path] = value
                with self.assertRaises(MT5DataError):
                    baseline.import_baseline(changed, self.cfg, self.path, now=self.now)

    def test_nonfinite_duplicates_and_invalid_source_rejected(self):
        for value in (float("nan"), float("inf"), None, True):
            with self.subTest(value=value):
                changed = copy.deepcopy(self.record)
                changed["positions"][0]["profit_usc"] = value
                with self.assertRaises(MT5DataError):
                    baseline.import_baseline(changed, self.cfg, self.path, now=self.now)
        changed = copy.deepcopy(self.record)
        changed["positions"] *= 2
        with self.assertRaises(MT5DataError):
            baseline.import_baseline(changed, self.cfg, self.path, now=self.now)
        self.record["source"] = ""
        with self.assertRaises(MT5DataError):
            self.save()

    def test_no_automatic_first_observation_baseline(self):
        self.positions.return_value = [{"profit": 100}]
        state = risk.sync_risk_status()
        self.assertFalse(state["daily_baseline_available"])
        self.assertEqual(state["available_entry_budget_usc"], 0)

    def test_adjusted_losses_trip_limit_even_with_positive_raw_cash_pnl(self):
        self.record["positions"][0].update(profit_usc=200, swap_usc=0)
        self.save()
        self.pnl.return_value = 60
        state = risk.sync_risk_status()
        self.assertEqual(state["daily_pnl_usc"], -140)
        self.assertTrue(state["halted"])
        self.assertEqual(state["halt_type"], "daily_loss")

    def test_non_strict_baseline_allows_continuous_trading_overnight(self):
        self.cfg["strict_midnight_baseline"] = False
        self.carried.return_value = [42]
        self.positions.return_value = [{"position_id": 42, "ticket": 42, "symbol": "BTCUSDc", "profit": -10.0, "swap": 0.0, "volume": 0.1, "price_open": 64000}]
        state = risk.sync_risk_status()
        self.assertTrue(state["daily_baseline_available"])
        self.assertEqual(state["daily_baseline_status"], "continuous_overnight")
        self.assertTrue(state["data_available"])
        self.assertFalse(state["halted"])
        self.assertGreater(state["available_entry_budget_usc"], 0)

    def test_cli_never_imports_mt5_or_sends_orders(self):
        from scripts import configure_mt5_baseline as cli
        source = self.root / "statement.json"
        source.write_text(json.dumps(self.record), encoding="utf-8")
        config = self.root / "config.json"
        config.write_text(json.dumps(self.cfg), encoding="utf-8")
        with patch.object(baseline, "day_window", side_effect=lambda cfg, now=None: day_window(cfg, self.now)):
            self.assertEqual(cli.main(["--input", str(source), "--config", str(config)]), 0)


if __name__ == "__main__":
    unittest.main()
