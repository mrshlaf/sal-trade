"""Unit and quantitative tests for Dynamic Risk-Tier Position Sizer (TauricResearch/TradingAgents inspired)."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import MetaTrader5 as mt5

from sal_trade import risk_guardian
from sal_trade.replay import ReplaySpec, _dynamic_replay_lot


class RiskTierSizingTests(unittest.TestCase):
    def setUp(self):
        self.dyn_cfg = {
            "enabled": True,
            "risk_pct": 1.4,
            "min_risk_usc": 10.0,
            "max_risk_usc": 22.0,
            "risk_tiering_enabled": True,
            "tier1_min_confluence": 80.0,
            "tier1_risk_pct": 1.8,
            "tier2_risk_pct": 1.4,
            "tier3_risk_pct": 1.0,
        }
        self.cfg = {"dynamic_lot_sizing": self.dyn_cfg}

    def test_determine_risk_tier_prime_alpha(self):
        # 85% confluence with RVOL=1.35 -> Tier 1 (1.8% risk)
        setup = {
            "confluence_score_pct": 85.0,
            "volume_confirmation": {"rvol": 1.35},
            "spread_price": 0.0001,
            "atr": 0.0005,
        }
        risk_pct, tier = risk_guardian.determine_risk_tier(setup, self.dyn_cfg)
        self.assertEqual(risk_pct, 1.8)
        self.assertEqual(tier, "Tier-1 Prime Alpha")

    def test_determine_risk_tier_standard_alpha(self):
        # 72% confluence with normal RVOL=1.0 -> Tier 2 (1.4% risk)
        setup = {
            "confluence_score_pct": 72.0,
            "volume_confirmation": {"rvol": 1.0},
            "spread_price": 0.0001,
            "atr": 0.0005,
        }
        risk_pct, tier = risk_guardian.determine_risk_tier(setup, self.dyn_cfg)
        self.assertEqual(risk_pct, 1.4)
        self.assertEqual(tier, "Tier-2 Standard Alpha")

    def test_determine_risk_tier_defensive_on_high_spread(self):
        # High spread friction (spread 0.0006 vs ATR 0.0005 -> spread/atr = 1.2 > 1.0) -> Tier 3 (1.0% risk)
        setup = {
            "confluence_score_pct": 85.0,
            "volume_confirmation": {"rvol": 1.35},
            "spread_price": 0.0006,
            "atr": 0.0005,
        }
        risk_pct, tier = risk_guardian.determine_risk_tier(setup, self.dyn_cfg)
        self.assertEqual(risk_pct, 1.0)
        self.assertEqual(tier, "Tier-3 Defensive")

    def test_determine_risk_tier_defensive_on_low_confluence(self):
        # Confluence 62% (< 65%) -> Tier 3 (1.0% risk)
        setup = {
            "confluence_score_pct": 62.0,
            "volume_confirmation": {"rvol": 1.0},
            "spread_price": 0.0001,
            "atr": 0.0005,
        }
        risk_pct, tier = risk_guardian.determine_risk_tier(setup, self.dyn_cfg)
        self.assertEqual(risk_pct, 1.0)
        self.assertEqual(tier, "Tier-3 Defensive")

    def test_lot_allocation_scales_with_risk_tier(self):
        info = NS(volume_step=0.01, volume_min=0.01, volume_max=10.0)
        setup_prime = {"confluence_score_pct": 85.0, "volume_confirmation": {"rvol": 1.35}}
        setup_defensive = {"confluence_score_pct": 62.0, "volume_confirmation": {"rvol": 1.0}}

        with patch("sal_trade.risk_guardian.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.risk_guardian.get_account_summary", return_value={"equity": 1000.0}), \
             patch("sal_trade.risk_guardian.mt5.order_calc_profit", return_value=-200.0), \
             patch("sal_trade.risk_guardian.mt5.symbol_info", return_value=info):
            # Prime: 1000 * 1.8% = 18.0 USC / 200 = 0.09 lot
            lot_prime = risk_guardian.calculate_dynamic_lot("EURUSDc", "BUY", 1.0500, 1.0480, config=self.cfg, setup_info=setup_prime)
            self.assertEqual(lot_prime, 0.09)
            self.assertEqual(setup_prime.get("risk_tier"), "Tier-1 Prime Alpha")

            # Defensive: 1000 * 1.0% = 10.0 USC / 200 = 0.05 lot
            lot_def = risk_guardian.calculate_dynamic_lot("EURUSDc", "BUY", 1.0500, 1.0480, config=self.cfg, setup_info=setup_defensive)
            self.assertEqual(lot_def, 0.05)
            self.assertEqual(setup_defensive.get("risk_tier"), "Tier-3 Defensive")


class NetDynamicSizingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "max_loss_per_trade_usc": 12.0,
            "dynamic_lot_sizing": {
                "enabled": True, "risk_tiering_enabled": False,
                "risk_pct": 1.2, "min_risk_usc": 4.0, "max_risk_usc": 12.0,
            },
            "trade_costs": {"require_configured": True, "default": {
                "commission_per_lot_usc": 24.0, "expected_swap_per_lot_usc": 6.0,
                "slippage_points": 100.0,
            }},
        }
        self.spec = ReplaySpec("BTCUSDc", 0.04, 1.0, 6.4, .01, .01, 2,
                               volume_min=.01, volume_step=.01, volume_max=.10)

    def test_costs_and_available_budget_constrain_live_and_replay_lot(self):
        def calc(order_type, symbol, volume, start, end):
            self.assertLessEqual(volume, self.spec.volume_max)
            sign = 1 if order_type == mt5.ORDER_TYPE_BUY else -1
            return volume * sign * (end - start)

        for side, stop in (("BUY", 9900.0), ("SELL", 10100.0)):
            for budget, expected in ((12.0, .06), (5.0, .03), (1.3, 0.0), (0.0, 0.0)):
                live_setup = {"direction": side}
                replay_setup = dict(live_setup)
                with self.subTest(side=side, budget=budget), \
                     patch.object(risk_guardian, "ensure_mt5_connected", return_value=True), \
                     patch.object(mt5, "order_calc_profit", side_effect=calc), \
                     patch("sal_trade.error_logger.log_warning"):
                    live = risk_guardian.calculate_dynamic_lot(
                        "BTCUSDc", side, 10000.0, stop, config=self.cfg, account_equity=740.35,
                        setup_info=live_setup, available_budget_usc=budget, symbol_info=self.spec,
                    )
                    replay = _dynamic_replay_lot(self.spec, self.cfg, replay_setup, 740.35, 10000.0, stop,
                                                 available_budget_usc=budget)
                self.assertEqual(live, expected)
                self.assertEqual(replay, live)
                self.assertEqual(live_setup["lot_sizing"], replay_setup["lot_sizing"])
                if live:
                    self.assertAlmostEqual(live_setup["lot_sizing"]["risk_usc"], live * 131.0)

    def test_min_lot_can_exceed_soft_target_only_if_within_hard_caps(self):
        setup = {"direction": "BUY", "ai_risk_pct": 0.6}
        lot = _dynamic_replay_lot(self.spec, self.cfg, setup, 740.35, 10000.0, 9400.0,
                                  available_budget_usc=8.0)
        self.assertEqual(lot, .01)
        self.assertAlmostEqual(setup["lot_sizing"]["target_risk_usc"], 4.4421)
        self.assertAlmostEqual(setup["lot_sizing"]["risk_usc"], 6.31)
        lot = _dynamic_replay_lot(self.spec, self.cfg, setup, 740.35, 10000.0, 9400.0,
                                  available_budget_usc=6.30)
        self.assertEqual(lot, 0.0)
        self.assertEqual(setup["lot_sizing"]["code"], "MIN_LOT_OVER_RISK")

    def test_missing_broker_price_does_not_use_a_guessed_contract_value(self):
        setup = {"direction": "BUY"}
        with patch.object(risk_guardian, "ensure_mt5_connected", return_value=True), \
             patch.object(mt5, "order_calc_profit", return_value=None), \
             patch("sal_trade.error_logger.log_warning"):
            lot = risk_guardian.calculate_dynamic_lot(
                "BTCUSDc", "BUY", 10000.0, 9900.0, config=self.cfg, account_equity=740.35,
                setup_info=setup, symbol_info=self.spec,
            )
        self.assertEqual(lot, 0.0)
        self.assertEqual(setup["lot_sizing"]["code"], "SIZING_DATA_UNAVAILABLE")

    def test_final_validation_enforces_dynamic_cap_for_sized_orders(self):
        self.cfg["dynamic_lot_sizing"]["max_risk_usc"] = 7.0
        account = {"connected": True, "trade_allowed": True, "free_margin": 700.0,
                   "balance": 740.35, "equity": 740.35}
        with patch.object(risk_guardian, "load_config", return_value=self.cfg), \
             patch.object(risk_guardian, "sync_risk_status", return_value={"available_entry_budget_usc": 20.0}), \
             patch.object(risk_guardian, "get_account_summary", return_value=account), \
             patch.object(risk_guardian, "get_open_positions", return_value=[]), \
             patch.object(mt5, "symbol_info", return_value=self.spec), \
             patch.object(mt5, "order_calc_profit", side_effect=lambda *args: (args[4] - args[3]) * args[2]):
            failed, reason, _ = risk_guardian.validate_order(
                "BTCUSDc", "BUY", .06, 10000.0, 9900.0, 10200.0,
                require_broker_pricing=True, setup_info={"lot_sizing": {"code": "OK"}},
            )
            allowed, _, risk = risk_guardian.validate_order(
                "BTCUSDc", "BUY", .06, 10000.0, 9900.0, 10200.0, require_broker_pricing=True,
            )
        self.assertFalse(failed)
        self.assertIn("7.0 USC", reason)
        self.assertTrue(allowed)
        self.assertAlmostEqual(risk["risk_usc"], 7.86)

    def test_reading_risk_defaults_for_diagnostics_does_not_write_state(self):
        with patch.object(risk_guardian, "load_config", return_value={}), \
             patch.object(risk_guardian.os.path, "exists", return_value=False), \
             patch.object(risk_guardian, "save_risk_state") as save:
            state = risk_guardian.load_risk_state(persist=False)
        self.assertFalse(state["daily_baseline_available"])
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
