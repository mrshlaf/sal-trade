"""Unit and regression tests for Dynamic Lot Sizing and Multi-Stage Partial Take Profit."""
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import MetaTrader5 as mt5
from sal_trade import broker, risk_guardian


class AdvancedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "fixed_lots": {"EURUSDc": 0.08, "BTCUSDc": 0.2},
            "dynamic_lot_sizing": {
                "enabled": True,
                "risk_pct": 1.5,
                "min_risk_usc": 10.0,
                "max_risk_usc": 25.0,
            },
            "partial_take_profit": {
                "enabled": True,
                "trigger_r": 0.80,
                "ratio": 0.50,
                "move_sl_to_bep": True,
            },
        }

    def test_dynamic_lot_sizing_scales_with_equity(self):
        info = NS(volume_step=0.01, volume_min=0.01, volume_max=10.0)
        with patch("sal_trade.risk_guardian.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.risk_guardian.get_account_summary", return_value={"equity": 1000.0, "balance": 1000.0}), \
             patch("sal_trade.risk_guardian.mt5.order_calc_profit", return_value=-180.0), \
             patch("sal_trade.risk_guardian.mt5.symbol_info", return_value=info):
            # Target risk = 1000 * 1.5% = 15.0 USC. Risk for 1.0 lot = 180.0 USC.
            # Raw lot = 15.0 / 180.0 = 0.08333 -> normalized to 0.08 lot.
            lot = risk_guardian.calculate_dynamic_lot("EURUSDc", "BUY", 1.0500, 1.0482, config=self.cfg)
            self.assertEqual(lot, 0.08)

    def test_dynamic_lot_sizing_clamps_to_min_and_max_risk(self):
        info = NS(volume_step=0.01, volume_min=0.01, volume_max=10.0)
        # Small equity: 200 USC -> 1.5% = 3.0 USC, clamped to min_risk_usc = 10.0 USC
        with patch("sal_trade.risk_guardian.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.risk_guardian.get_account_summary", return_value={"equity": 200.0}), \
             patch("sal_trade.risk_guardian.mt5.order_calc_profit", return_value=-200.0), \
             patch("sal_trade.risk_guardian.mt5.symbol_info", return_value=info):
            lot = risk_guardian.calculate_dynamic_lot("EURUSDc", "BUY", 1.0500, 1.0480, config=self.cfg)
            # 10.0 / 200.0 = 0.05 lot
            self.assertEqual(lot, 0.05)

        # Huge equity: 5000 USC -> 1.5% = 75.0 USC, clamped to max_risk_usc = 25.0 USC
        with patch("sal_trade.risk_guardian.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.risk_guardian.get_account_summary", return_value={"equity": 5000.0}), \
             patch("sal_trade.risk_guardian.mt5.order_calc_profit", return_value=-250.0), \
             patch("sal_trade.risk_guardian.mt5.symbol_info", return_value=info):
            lot = risk_guardian.calculate_dynamic_lot("EURUSDc", "BUY", 1.0500, 1.0480, config=self.cfg)
            # 25.0 / 250.0 = 0.10 lot
            self.assertEqual(lot, 0.10)

    def test_dynamic_lot_sizing_fallback_when_disabled(self):
        cfg_disabled = {
            "fixed_lots": {"EURUSDc": 0.08},
            "dynamic_lot_sizing": {"enabled": False},
        }
        lot = risk_guardian.get_symbol_lot("EURUSDc", entry=1.05, sl=1.048, direction="BUY")
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_disabled):
            self.assertEqual(risk_guardian.get_symbol_lot("EURUSDc"), 0.08)

    def test_partial_close_position_success(self):
        pos = NS(ticket=12345, symbol="EURUSDc", volume=0.08, type=mt5.ORDER_TYPE_BUY, magic=777888)
        info = NS(volume_step=0.01, volume_min=0.01, volume_max=10.0, filling_mode=2)
        tick = NS(bid=1.0520, ask=1.0521)
        res = NS(retcode=mt5.TRADE_RETCODE_DONE, price=1.0520)

        with patch("sal_trade.broker.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.broker.mt5.positions_get", return_value=[pos]), \
             patch("sal_trade.broker.mt5.symbol_info", return_value=info), \
             patch("sal_trade.broker.mt5.symbol_info_tick", return_value=tick), \
             patch("sal_trade.broker.get_filling_type", return_value=mt5.ORDER_FILLING_IOC), \
             patch("sal_trade.broker.mt5.order_send", return_value=res) as mock_send:
            result = broker.partial_close_position(12345, ratio=0.50, comment="TP1-Partial")
            self.assertTrue(result["success"])
            self.assertEqual(result["closed_volume"], 0.04)
            self.assertEqual(result["remaining_volume"], 0.04)
            req = mock_send.call_args[0][0]
            self.assertEqual(req["action"], mt5.TRADE_ACTION_DEAL)
            self.assertEqual(req["position"], 12345)
            self.assertEqual(req["volume"], 0.04)
            self.assertEqual(req["type"], mt5.ORDER_TYPE_SELL)
            self.assertEqual(req["price"], 1.0520)

    def test_partial_close_rejects_unsplittable_volume(self):
        # Position volume is 0.01 (minimum lot); cannot close 50% because 0.005 < 0.01
        pos = NS(ticket=555, symbol="EURUSDc", volume=0.01, type=mt5.ORDER_TYPE_BUY, magic=777888)
        info = NS(volume_step=0.01, volume_min=0.01, volume_max=10.0, filling_mode=2)
        tick = NS(bid=1.0520, ask=1.0521)

        with patch("sal_trade.broker.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.broker.mt5.positions_get", return_value=[pos]), \
             patch("sal_trade.broker.mt5.symbol_info", return_value=info), \
             patch("sal_trade.broker.mt5.symbol_info_tick", return_value=tick):
            result = broker.partial_close_position(555, ratio=0.50)
            self.assertFalse(result["success"])
            self.assertIn("below broker minimum", result["error"])

    def test_lockdown_reports_broker_partial_fill_without_counting_full_close(self):
        pos = NS(ticket=555, symbol="EURUSDc", volume=0.03, type=mt5.ORDER_TYPE_BUY, magic=777888)
        fill = NS(retcode=mt5.TRADE_RETCODE_DONE_PARTIAL, price=1.0520, volume=0.01)
        with patch.object(broker, "ensure_mt5_connected", return_value=True), \
             patch.object(broker, "load_config", return_value={}), \
             patch.object(broker, "load_risk_state", return_value={}), \
             patch.object(broker, "save_risk_state") as save, \
             patch.object(broker, "get_open_positions", return_value=[{"ticket": pos.ticket}]), \
             patch.object(broker.mt5, "positions_get", return_value=[pos]), \
             patch.object(broker.mt5, "symbol_info", return_value=NS(filling_mode=2)), \
             patch.object(broker.mt5, "symbol_info_tick", return_value=NS(bid=1.0520, ask=1.0521)), \
             patch.object(broker.mt5, "order_send", return_value=fill):
            result = broker.emergency_lockdown()

        self.assertTrue(save.call_args.args[0]["halted"])
        self.assertEqual(result["closed_count"], 0)
        self.assertEqual(result["errors"], ["Ticket #555: penutupan sebagian, sisa 0.02 lot"])


if __name__ == "__main__":
    unittest.main()
