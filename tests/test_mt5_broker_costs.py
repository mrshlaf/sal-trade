import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import MetaTrader5 as mt5

from sal_trade import broker
from sal_trade.trade_costs import estimate_net_outcomes, estimate_trade_costs
from tests import test_mt5_entry_execution as entry_fixtures


def calc(side, symbol, volume, entry, exit_price):
    return (exit_price - entry) * volume * (1 if side == "BUY" else -1)


class TradeCostTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"trade_costs": {"require_configured": True, "default": {
            "commission_per_lot_usc": 1, "expected_swap_per_lot_usc": 0,
            "slippage_points": 0}}}

    def test_costs_reduce_net_rr_and_increase_loss(self):
        result = estimate_net_outcomes(self.cfg, "TEST", "BUY", 1, 100, 75, 131.25,
                                       NS(point=0.01), calc)
        self.assertEqual(result["risk_usc"], 26)
        self.assertEqual(result["reward_usc"], 30.25)
        self.assertAlmostEqual(result["risk_reward_ratio"], 30.25 / 26)

    def test_buy_sell_adverse_slippage_symmetry(self):
        self.cfg["trade_costs"]["default"]["slippage_points"] = 2
        buy = estimate_net_outcomes(self.cfg, "TEST", "BUY", 1, 100, 75, 131.25, NS(point=.25), calc)
        sell = estimate_net_outcomes(self.cfg, "TEST", "SELL", 1, 100, 125, 68.75, NS(point=.25), calc)
        self.assertEqual(buy, sell)
        self.assertEqual(buy["risk_usc"], 26.5)
        self.assertEqual(buy["reward_usc"], 29.75)

    def test_zero_fee_rr_uses_nonlinear_account_currency_outcomes(self):
        cfg = {"trade_costs": {"default": {"commission_per_lot_usc": 0,
               "expected_swap_per_lot_usc": 0, "slippage_points": 0}}}
        result = estimate_net_outcomes(cfg, "USDJPY", "BUY", 1, 150, 149, 151.25,
                                       NS(point=.001),
                                       lambda side, symbol, volume, entry, exit_price:
                                           1000 * (exit_price - entry) / exit_price)
        expected = (1000 * 1.25 / 151.25) / (1000 / 149)
        self.assertAlmostEqual(result["risk_reward_ratio"], expected)
        self.assertLess(result["risk_reward_ratio"], 1.25)

    def test_missing_costs_are_unknown_and_required_blocks(self):
        self.assertFalse(estimate_trade_costs({}, "TEST", 1)["configured"])
        with self.assertRaisesRegex(ValueError, "Explicit"):
            estimate_trade_costs({"trade_costs": {"require_configured": True}}, "TEST", 1)

    def test_explicit_zero_costs_are_valid(self):
        self.cfg["trade_costs"]["default"]["commission_per_lot_usc"] = 0
        self.assertTrue(estimate_trade_costs(self.cfg, "TEST", 1)["configured"])

    def test_symbol_overrides_default_and_close_reserves_full_commission(self):
        self.cfg["trade_costs"]["symbols"] = {"TEST": {"commission_per_lot_usc": 4}}
        self.assertEqual(estimate_trade_costs(self.cfg, "TEST", .5, closing_only=True)["commission_usc"], 2)

    def test_invalid_cost_fields_fail_closed(self):
        for value in (-1, math.nan, math.inf, "bad"):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                self.cfg["trade_costs"]["default"]["commission_per_lot_usc"] = value
                estimate_trade_costs(self.cfg, "TEST", 1)

    def test_unknown_fields_are_not_silently_ignored(self):
        self.cfg["trade_costs"]["default"]["comission_per_lot_usc"] = 2
        with self.assertRaisesRegex(ValueError, "Unknown"):
            estimate_trade_costs(self.cfg, "TEST", 1)

    def test_invalid_broker_outcomes_block(self):
        for value in (None, math.nan, 0, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                estimate_net_outcomes(self.cfg, "TEST", "BUY", 1, 100, 75, 131.25,
                                      NS(point=.01), lambda *args: value)


class StopConstraintTests(unittest.TestCase):
    def setUp(self):
        self.info = NS(digits=2, trade_tick_size=.25, point=.01,
                       trade_stops_level=10, trade_freeze_level=5, spread=2)

    def test_tick_grid_directional_rounding(self):
        self.assertEqual(broker.normalize_stop_price(100.10, self.info, upward=True), 100.25)
        self.assertEqual(broker.normalize_stop_price(100.10, self.info, upward=False), 100)

    def test_float_noise_does_not_add_a_tick(self):
        info = NS(digits=5, trade_tick_size=.00001)
        for upward in (True, False):
            for price in (1.41500000000001, 1.41499999999999):
                self.assertEqual(broker.normalize_stop_price(price, info, upward=upward), 1.415)

    def test_invalid_price_rejected(self):
        for value in (0, -1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                broker.normalize_stop_price(value, self.info, upward=True)

    def test_stops_and_freeze_for_both_sides(self):
        for direction, sl, tp, bad in [("BUY", 99.75, 100.5, 99.95),
                                       ("SELL", 100.25, 99.5, 100.05)]:
            with self.subTest(direction=direction):
                broker.validate_stop_distance(self.info, NS(bid=100, ask=100), direction, sl, tp)
                with self.assertRaises(ValueError):
                    broker.validate_stop_distance(self.info, NS(bid=100, ask=100), direction, bad, tp)
                with self.assertRaisesRegex(ValueError, "freeze"):
                    broker.validate_stop_distance(self.info, NS(bid=100, ask=100), direction,
                                                   sl, tp, modifying=True, old_sl=bad)

    def test_modify_normalizes_and_sends_only_valid_stop(self):
        for side, requested, expected, current, old, tp in [
            (mt5.ORDER_TYPE_BUY, 100.1, 100.25, 102, 99, 105),
            (mt5.ORDER_TYPE_SELL, 100.1, 100, 98, 101, 95)]:
            pos = NS(ticket=1, symbol="TEST", type=side, price_current=current, sl=old, tp=tp)
            with self.subTest(side=side), \
                 patch.object(broker, "ensure_mt5_connected", return_value=True), \
                 patch.object(mt5, "positions_get", return_value=[pos]), \
                 patch.object(mt5, "symbol_info", return_value=self.info), \
                 patch.object(mt5, "symbol_info_tick", return_value=NS(bid=current, ask=current)), \
                 patch.object(mt5, "order_send", return_value=NS(retcode=mt5.TRADE_RETCODE_DONE)) as send:
                result = broker.modify_position_sl(1, requested)
                self.assertTrue(result["success"])
                self.assertEqual(send.call_args.args[0]["sl"], expected)
                self.assertEqual(result["new_sl"], expected)

    def test_invalid_modification_never_sent(self):
        pos = NS(ticket=1, symbol="TEST", type=mt5.ORDER_TYPE_BUY, price_current=100.3, sl=99, tp=105)
        with patch.object(broker, "ensure_mt5_connected", return_value=True), \
             patch.object(mt5, "positions_get", return_value=[pos]), \
             patch.object(mt5, "symbol_info", return_value=self.info), \
             patch.object(mt5, "symbol_info_tick", return_value=NS(bid=100.3, ask=100.31)), \
             patch.object(mt5, "order_send") as send:
            self.assertFalse(broker.modify_position_sl(1, 100.1)["success"])
            send.assert_not_called()

    def test_bep_covers_entry_fees_future_costs_and_swap(self):
        cfg = {"trade_costs": {"default": {"commission_per_lot_usc": 1,
               "expected_swap_per_lot_usc": .5, "slippage_points": 5}}}
        for side, sign in [(mt5.ORDER_TYPE_BUY, 1), (mt5.ORDER_TYPE_SELL, -1)]:
            pos = NS(ticket=1, symbol="TEST", type=side, price_open=100,
                     price_current=100 + sign * 10, sl=0, tp=100 + sign * 20, volume=1, swap=-.5)
            deal = NS(entry=mt5.DEAL_ENTRY_IN, volume=1, commission=-2, fee=-.5)
            with self.subTest(side=side), \
                 patch.object(broker, "ensure_mt5_connected", return_value=True), \
                 patch.object(broker, "load_config", return_value=cfg), \
                 patch.object(mt5, "positions_get", return_value=[pos]), \
                 patch.object(mt5, "symbol_info", return_value=self.info), \
                 patch.object(mt5, "history_deals_get", return_value=[deal]), \
                 patch.object(mt5, "order_calc_profit", side_effect=lambda side, sym, vol, entry, exit_price:
                              (exit_price - entry) * (1 if side == mt5.ORDER_TYPE_BUY else -1)), \
                 patch.object(broker, "modify_position_sl", return_value={"success": True}) as modify:
                result = broker.modify_position_bep(1)
                self.assertTrue(result["entry_costs_known"])
                # entry_cost=2.5 (covers roundtrip comm=1.0 without double-counting) + max(accrued_swap=0.5, expected_swap=0.5) = 3.0
                self.assertEqual(result["estimated_cost_usc"], 3.0)
                # 3.0 monetary costs plus .05 slippage, rounded away from entry.
                self.assertEqual(modify.call_args.args[1], 103.25 if sign == 1 else 96.75)

    def test_nonlinear_bep_verifies_adverse_exit_and_nearest_grid(self):
        info = NS(digits=3, trade_tick_size=.001, point=.001, spread=0)
        for side, sign, current in [(mt5.ORDER_TYPE_BUY, 1, 152),
                                    (mt5.ORDER_TYPE_SELL, -1, 148)]:
            position = NS(type=side, symbol="USDJPY", volume=1, price_open=150,
                          price_current=current)
            def monetary_profit(side, symbol, volume, entry, exit_price):
                return sign * 1000 * (exit_price - entry) / exit_price
            with self.subTest(side=side), patch.object(mt5, "order_calc_profit", side_effect=monetary_profit):
                stop = broker.find_cost_covering_stop(position, info, 5, 100)
                adverse = stop - sign * .1
                self.assertGreaterEqual(monetary_profit(side, "USDJPY", 1, 150, adverse), 5)
                self.assertLess(monetary_profit(side, "USDJPY", 1, 150, adverse - sign * .001), 5)
                self.assertLess(sign * (stop - current), 0)

    def test_bep_refuses_when_current_quote_cannot_cover_costs(self):
        info = NS(digits=3, trade_tick_size=.001, point=.001, spread=0)
        pos = NS(type=mt5.ORDER_TYPE_BUY, symbol="USDJPY", volume=1,
                 price_open=150, price_current=150.1)
        with patch.object(mt5, "order_calc_profit", side_effect=lambda side, sym, vol, entry, exit_price:
                          1000 * (exit_price - entry) / exit_price), self.assertRaisesRegex(ValueError, "cannot cover"):
            broker.find_cost_covering_stop(pos, info, 5, 0)

    def test_bep_refuses_unavailable_broker_profit(self):
        info = NS(digits=3, trade_tick_size=.001, point=.001, spread=0)
        pos = NS(type=mt5.ORDER_TYPE_BUY, symbol="USDJPY", volume=1,
                 price_open=150, price_current=152)
        for profit in (None, math.nan, math.inf):
            with self.subTest(profit=profit), patch.object(mt5, "order_calc_profit", return_value=profit), \
                 self.assertRaisesRegex(ValueError, "Cannot verify"):
                broker.find_cost_covering_stop(pos, info, 5, 0)

    def test_bep_unknown_costs_preserves_existing_stop(self):
        pos = NS(ticket=1, symbol="TEST", type=mt5.ORDER_TYPE_BUY, price_open=100,
                 price_current=110, sl=99, tp=120, volume=1)
        with patch.object(broker, "ensure_mt5_connected", return_value=True), \
             patch.object(broker, "load_config", return_value={}), \
             patch.object(mt5, "positions_get", return_value=[pos]), \
             patch.object(mt5, "symbol_info", return_value=self.info), \
             patch.object(mt5, "order_send") as send:
            result = broker.modify_position_bep(1)
            self.assertFalse(result["success"])
            self.assertEqual(result["protection_basis"], "unknown_costs")
            send.assert_not_called()


class BrokerEntryConstraintTests(unittest.TestCase):
    def setUp(self):
        self.fixture = entry_fixtures.EntryExecutionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_entry_sl_tp_round_toward_entry_and_risk_rechecked(self):
        f = self.fixture
        f.info.trade_tick_size = .25
        f.info.digits = 2
        result = f.execute(sl=98.9, tp=101.4)
        self.assertTrue(result["success"])
        request = f.send.call_args.args[0]
        self.assertEqual(request["sl"], 99)
        self.assertEqual(request["tp"], 101.25)

    def test_too_near_stop_rejected_without_send(self):
        f = self.fixture
        f.info.point = .01
        f.info.trade_stops_level = 100
        result = f.execute(sl=99, tp=101.25)
        self.assertFalse(result["success"])
        f.send.assert_not_called()

    def test_auto_execution_with_setup_info_adjusts_stops_cushion(self):
        f = self.fixture
        f.info.point = .01
        f.info.trade_stops_level = 100
        # When setup_info is present, SL inside trade_stops_level is automatically buffered to prevent rejection
        setup = {"risk_reward_ratio": 1.50, "direction": "BUY"}
        result = f.execute(sl=99.5, tp=101.5, setup_info=setup)
        self.assertTrue(result["success"])
        sent_request = f.send.call_args.args[0]
        self.assertLessEqual(sent_request["sl"], 98.80)
        self.assertGreaterEqual(sent_request["tp"], 101.80)

    def test_net_cost_rr_rejects_gross_rr_at_threshold(self):
        f = self.fixture
        f.cfg["trade_costs"] = {"default": {"commission_per_lot_usc": 10,
                              "expected_swap_per_lot_usc": 0, "slippage_points": 0}}
        self.assertFalse(f.execute()["success"])
        f.send.assert_not_called()

    def test_unknown_required_costs_block_entry(self):
        f = self.fixture
        f.cfg["trade_costs"] = {"require_configured": True}
        self.assertFalse(f.execute()["success"])
        f.send.assert_not_called()

    def test_fill_net_rr_reflects_actual_fill_and_costs(self):
        f = self.fixture
        f.cfg["trade_costs"] = {"default": {"commission_per_lot_usc": 10,
                              "expected_swap_per_lot_usc": 0, "slippage_points": 0}}
        f.result.price = 100.1
        result = f.execute(tp=102)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["fill_net_risk_usc"], 11.1)
        self.assertAlmostEqual(result["net_risk_reward_ratio"], 18.9 / 11.1)
        self.assertEqual(result["net_rr_basis"], "actual_fill_estimate")


class EmergencyPersistenceTests(unittest.TestCase):
    def test_disk_full_still_attempts_every_close(self):
        with patch.object(broker, "load_config", return_value={}), \
             patch.object(broker, "load_risk_state", return_value={}), \
             patch.object(broker, "save_risk_state", side_effect=OSError("disk full")), \
             patch.object(broker, "get_open_positions", return_value=[{"ticket": 1}, {"ticket": 2}]), \
             patch.object(broker, "close_position_by_ticket", side_effect=[RuntimeError(), {"success": True}]) as close:
            result = broker.emergency_lockdown()
            self.assertTrue(result["halted"])
            self.assertEqual(result["closed_count"], 1)
            self.assertEqual(close.call_count, 2)
            self.assertEqual(len(result["errors"]), 2)

    def test_bad_state_does_not_prevent_liquidation(self):
        with patch.object(broker, "load_config", return_value={}), \
             patch.object(broker, "load_risk_state", side_effect=ValueError("corrupt")), \
             patch.object(broker, "save_risk_state"), \
             patch.object(broker, "get_open_positions", return_value=[{"ticket": 1}]), \
             patch.object(broker, "close_position_by_ticket", return_value={"success": True}) as close:
            self.assertEqual(broker.emergency_lockdown()["closed_count"], 1)
            close.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
