import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from scripts import estimate_mt5_costs as estimator
from sal_trade.cost_estimation import current_swap_reserve, rates_from_samples
from tests import test_mt5_cost_estimation as estimation_fixtures
from scripts.configure_mt5_costs import configure
from sal_trade.cost_settings import cost_readiness
from sal_trade.credentials import load_config_file


class CurrentSwapReserveTests(unittest.TestCase):
    def setUp(self):
        self.api = MagicMock(ORDER_TYPE_BUY=0, ORDER_TYPE_SELL=1)
        self.api.order_calc_profit.side_effect = lambda side, sym, volume, entry, stop: (
            (stop-entry) * (1 if side == 0 else -1) * volume * 100)
        self.info = NS(swap_mode=1, swap_long=-2, swap_short=-1, point=.01,
                       volume_min=.1, trade_calc_mode=0)
        self.tick = NS(ask=100, bid=100, time=1000)

    def reserve(self):
        return current_swap_reserve(self.api, "TEST", self.info, self.tick, now=1001)

    def test_points_converts_both_sides_in_native_account_currency(self):
        result = self.reserve()
        self.assertTrue(result["available"])
        self.assertAlmostEqual(result["reserve_per_lot_usc"], 6)
        self.assertEqual(result["rollover_charge_units"], 3)
        self.assertEqual(self.api.order_calc_profit.call_count, 2)
        self.api.order_send.assert_not_called()

    def test_sell_rate_can_define_larger_reserve(self):
        self.info.swap_short = -5
        self.assertAlmostEqual(self.reserve()["reserve_per_lot_usc"], 15)

    def test_larger_valid_probe_avoids_rounding_small_lot_swap_to_zero(self):
        self.info.volume_min, self.info.volume_step, self.info.volume_max = .01, .01, 100
        self.info.swap_long, self.info.swap_short = -.01, 0
        self.api.order_calc_profit.side_effect = lambda side, sym, volume, entry, stop: round(
            (stop-entry) * (1 if side == 0 else -1) * volume * 100, 2)
        result = self.reserve()
        self.assertTrue(result["available"])
        self.assertEqual(result["conversion_probe_volume"], 1)
        self.assertAlmostEqual(result["reserve_per_lot_usc"], .03)

    def test_deposit_currency_does_not_apply_cent_conversion_again(self):
        self.info.swap_mode = 4
        self.info.swap_short = -5
        result = self.reserve()
        self.assertAlmostEqual(result["reserve_per_lot_usc"], 15)
        self.api.order_calc_profit.assert_not_called()

    def test_annual_interest_uses_360_day_basis_for_forex_cfd(self):
        for mode in (5, 6):
            with self.subTest(mode=mode):
                self.info.swap_mode = mode
                self.info.swap_long, self.info.swap_short = -36, -18
                self.assertAlmostEqual(self.reserve()["reserve_per_lot_usc"], 30)
        self.info.trade_calc_mode = 37
        self.assertFalse(self.reserve()["available"])

    def test_current_supported_zero_rates_allow_intraday_history(self):
        self.info.swap_long = self.info.swap_short = 0
        current = self.reserve()
        sample = {"commission_per_lot_usc": 0, "swap_per_lot_usc": 0, "hold_minutes": 10}
        result = rates_from_samples([sample] * 3, {"slippage_points": 20}, current_swap=current)
        self.assertTrue(result["ready"])
        self.assertEqual(result["rates"]["expected_swap_per_lot_usc"], 0)

    def test_take_max_of_history_and_current_before_safety_factor(self):
        sample = {"commission_per_lot_usc": 0, "swap_per_lot_usc": 2, "hold_minutes": 10}
        result = rates_from_samples([sample] * 3, {"slippage_points": 20}, current_swap=self.reserve())
        self.assertAlmostEqual(result["rates"]["expected_swap_per_lot_usc"], 7.5)
        sample["swap_per_lot_usc"] = 10
        result = rates_from_samples([sample] * 3, {"slippage_points": 20}, current_swap=self.reserve())
        self.assertEqual(result["rates"]["expected_swap_per_lot_usc"], 12.5)

    def test_unsupported_missing_nonfinite_or_stale_data_never_guesses_zero(self):
        for mode in (2, 3, 7, 8, 999, None, True):
            with self.subTest(mode=mode):
                self.info.swap_mode = mode
                self.assertFalse(self.reserve()["available"])
        self.info.swap_mode = 1
        self.info.swap_long = math.nan
        self.assertFalse(self.reserve()["available"])
        self.info.swap_long = -2
        self.tick.time = 1
        self.assertFalse(self.reserve()["available"])

    def test_unavailable_conversion_does_not_create_a_ready_cost_profile(self):
        self.api.order_calc_profit.side_effect = None
        self.api.order_calc_profit.return_value = None
        current = self.reserve()
        self.assertFalse(current["available"])
        sample = {"commission_per_lot_usc": 0, "swap_per_lot_usc": 0, "hold_minutes": 10}
        result = rates_from_samples([sample] * 3, {"slippage_points": 20}, current_swap=current)
        self.assertFalse(result["ready"])

    def test_historical_zero_swap_does_not_override_unconverted_current_debits(self):
        sample = {"commission_per_lot_usc": 0, "swap_per_lot_usc": 0, "hold_minutes": 2000}
        current = {"available": False, "swap_long": -1.3, "swap_short": -1.5,
                   "reason": "quote unavailable"}
        result = rates_from_samples([sample] * 3, {"slippage_points": 20}, current_swap=current)
        self.assertFalse(result["ready"])
        self.assertTrue(result["invalidate_existing_profile"])

    def test_one_invalid_rate_does_not_hide_the_other_known_debit(self):
        self.info.swap_long, self.info.swap_short = -1.3, math.nan
        current = self.reserve()
        self.assertFalse(current["available"])
        self.assertEqual(current["swap_long"], -1.3)
        sample = {"commission_per_lot_usc": 0, "swap_per_lot_usc": 0, "hold_minutes": 2000}
        result = rates_from_samples([sample] * 3, {"slippage_points": 20}, current_swap=current)
        self.assertTrue(result["invalidate_existing_profile"])

    def test_small_clock_skew_is_tolerated_but_large_future_ticks_are_rejected(self):
        self.tick.time = 1002
        self.assertTrue(self.reserve()["available"])
        self.tick.time = 1004
        self.assertFalse(self.reserve()["available"])

    def test_larger_exposed_rollover_multiplier_increases_reserve(self):
        self.info.swap_wednesday = 5
        self.assertAlmostEqual(self.reserve()["reserve_per_lot_usc"], 10)


class EstimatorCurrentSwapIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = estimation_fixtures.CostEstimatorDeploymentTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_intraday_only_symbol_uses_current_swap_and_preserves_order_guard(self):
        fixture = self.fixture
        module = fixture.terminal()
        histories = {key: estimation_fixtures.history(key, commission=0, fee=0, swap=0) for key in (1, 2, 3)}
        module.history_deals_get.side_effect = lambda *a, **k: histories[k["position"]] if k else [h[-1] for h in histories.values()]
        module.symbol_info.return_value = NS(swap_mode=1, swap_long=-2, swap_short=-1,
                                            point=.01, volume_min=.1)
        module.ORDER_TYPE_BUY, module.ORDER_TYPE_SELL = 0, 1
        from datetime import datetime, timezone
        module.symbol_info_tick.return_value = NS(ask=100, bid=100, time=datetime.now(timezone.utc).timestamp())
        module.order_calc_profit.side_effect = lambda side, sym, volume, start, end: (end-start) * volume * 100 * (1 if side == 0 else -1)
        report = estimator.estimate(fixture.path, connect=True, loader=lambda name: module)
        result = report["symbols"]["ONE"]
        self.assertTrue(result["ready"])
        self.assertAlmostEqual(result["rates"]["expected_swap_per_lot_usc"], 7.5)
        applied = estimator.apply_estimates(fixture.path, report)
        self.assertIn("ONE", applied["applied"])
        module.order_send.assert_not_called()
        module.order_check.assert_not_called()

    def test_fresh_symbol_data_is_compared_with_time_after_history_collection(self):
        fixture = self.fixture
        module = fixture.terminal()
        start = datetime.now(timezone.utc)
        later = start + timedelta(seconds=5)
        class Clock:
            calls = 0
            @classmethod
            def now(cls, zone):
                cls.calls += 1
                return start if cls.calls <= 2 else later
        module.copy_rates_from_pos.return_value = estimation_fixtures.bars(now=later.timestamp())
        module.symbol_info.return_value = NS(swap_mode=1, swap_long=-2, swap_short=-1,
                                            point=.01, volume_min=.1)
        module.ORDER_TYPE_BUY, module.ORDER_TYPE_SELL = 0, 1
        module.symbol_info_tick.return_value = NS(ask=100, bid=100, time=later.timestamp())
        module.order_calc_profit.side_effect = lambda side, sym, volume, a, b: (b-a) * volume * 100 * (1 if side == 0 else -1)
        with patch.object(estimator, "datetime", Clock):
            report = estimator.estimate(fixture.path, connect=True, loader=lambda name: module)
        self.assertTrue(report["symbols"]["ONE"]["ready"])
        self.assertEqual(report["symbols"]["ONE"]["current_swap_specification"]["tick_age_seconds"], 0)

    def test_failed_current_conversion_blocks_old_zero_profile_until_recomputed(self):
        fixture = self.fixture
        configure(fixture.path, {"commission_per_lot_usc": 0, "expected_swap_per_lot_usc": 0,
                                 "slippage_points": 20}, "ONE")
        report = {"connected": True, "account": estimation_fixtures.account_binding(fixture.raw),
                  "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "symbols": {"ONE": {"ready": False, "invalidate_existing_profile": True}}}
        applied = estimator.apply_estimates(fixture.path, report)
        self.assertEqual(applied["blocked_symbols"], ["ONE"])
        self.assertFalse(cost_readiness(load_config_file(fixture.path))["ONE"]["ready"])
        report["symbols"]["ONE"] = {"ready": True, "rates": {"commission_per_lot_usc": 0,
            "expected_swap_per_lot_usc": 3, "slippage_points": 20}}
        estimator.apply_estimates(fixture.path, report)
        self.assertTrue(cost_readiness(load_config_file(fixture.path))["ONE"]["ready"])

    def test_atr_failure_still_invalidates_a_profile_contradicted_by_current_swap(self):
        fixture = self.fixture
        configure(fixture.path, {"commission_per_lot_usc": 0, "expected_swap_per_lot_usc": 0,
                                 "slippage_points": 20}, "ONE")
        module = fixture.terminal()
        module.symbol_info.return_value = NS(swap_mode=1, swap_long=-2, swap_short=0,
                                            point=.01, volume_min=.1)
        module.ORDER_TYPE_BUY, module.ORDER_TYPE_SELL = 0, 1
        module.symbol_info_tick.return_value = NS(ask=100, bid=100, time=datetime.now(timezone.utc).timestamp())
        module.order_calc_profit.side_effect = lambda side, sym, volume, a, b: (b-a) * volume * 100 * (1 if side == 0 else -1)
        module.copy_rates_from_pos.return_value = None
        report = estimator.estimate(fixture.path, connect=True, loader=lambda name: module)
        self.assertFalse(report["symbols"]["ONE"]["ready"])
        self.assertTrue(report["symbols"]["ONE"]["invalidate_existing_profile"])
        estimator.apply_estimates(fixture.path, report)
        self.assertFalse(cost_readiness(load_config_file(fixture.path))["ONE"]["ready"])

    def test_explicit_per_symbol_rates_can_resolve_a_block_without_clearing_other_blocks(self):
        fixture = self.fixture
        report = {"connected": True, "account": estimation_fixtures.account_binding(fixture.raw),
                  "observed_at_utc": datetime.now(timezone.utc).isoformat(), "symbols": {
                      name: {"ready": False, "invalidate_existing_profile": True} for name in ("ONE", "TWO")}}
        estimator.apply_estimates(fixture.path, report)
        configure(fixture.path, {"commission_per_lot_usc": 0, "expected_swap_per_lot_usc": 3,
                                 "slippage_points": 20}, "ONE")
        statuses = cost_readiness(load_config_file(fixture.path))
        self.assertTrue(statuses["ONE"]["ready"])
        self.assertFalse(statuses["TWO"]["ready"])


if __name__ == "__main__":
    unittest.main()
