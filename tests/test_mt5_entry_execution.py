import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

try:
    import MetaTrader5 as mt5
except ImportError as error:
    raise unittest.SkipTest("MT5 bridge tests require the Windows MetaTrader5 package") from error
import pandas as pd

from sal_trade import broker, engine, mt5_client, risk_guardian, strategy
from sal_trade.telegram_bot import format_executed_trade_card


class EntryExecutionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.cfg = {
            "min_reward_risk": 1.25, "max_loss_per_trade_usc": 25,
            "max_open_trades": 5, "mt5": {"magic": 777888},
            "watched_symbols": ["EURUSDc"], "auto_execution": True,
        }
        self.info = NS(visible=True, digits=5, filling_mode=2,
                       volume_step=0.001, volume_min=0.001, volume_max=10)
        self.tick = NS(ask=100.0, bid=99.9)
        self.result = NS(retcode=mt5.TRADE_RETCODE_DONE, order=123, deal=456,
                         price=100.0, volume=0.01)
        for module in (broker, risk_guardian, engine):
            self.stack.enter_context(patch.object(module, "load_config", return_value=self.cfg))
        for module in (broker, mt5_client):
            self.stack.enter_context(patch.object(module, "ensure_mt5_connected", return_value=True))
        self.stack.enter_context(patch.object(broker, "resolve_symbol", return_value="EURUSDc"))
        self.stack.enter_context(patch.object(mt5_client, "resolve_symbol", return_value="EURUSDc"))
        self.stack.enter_context(patch.object(broker, "is_market_open", return_value=True))
        self.stack.enter_context(patch.object(risk_guardian, "sync_risk_status",
            return_value={"halted": False, "remaining_budget_usc": 100}))
        self.stack.enter_context(patch.object(risk_guardian, "get_account_summary",
            return_value={"connected": True, "trade_allowed": True, "free_margin": 100,
                          "balance": 1000, "equity": 1000}))
        self.stack.enter_context(patch.object(risk_guardian, "get_open_positions", return_value=[]))
        self.stack.enter_context(patch.object(mt5, "symbol_info", return_value=self.info))
        self.stack.enter_context(patch.object(mt5, "symbol_info_tick", return_value=self.tick))
        self.calc = self.stack.enter_context(patch.object(mt5, "order_calc_profit",
            side_effect=lambda side, sym, vol, entry, stop:
                (stop - entry if side == mt5.ORDER_TYPE_BUY else entry - stop) * vol * 1000))
        self.check = self.stack.enter_context(patch.object(mt5, "order_check",
            return_value=NS(retcode=0)))
        self.send = self.stack.enter_context(patch.object(mt5, "order_send", return_value=self.result))
        self.stack.enter_context(patch.object(broker, "log_error"))
        self.stack.enter_context(patch.object(broker, "log_warning"))
        # Any missed mock must fail before reaching a terminal or a remote service.
        for name in ("initialize", "terminal_info", "account_info", "positions_get", "history_deals_get"):
            self.stack.enter_context(patch.object(mt5, name, side_effect=AssertionError("Live MT5 call")))
        self.stack.enter_context(patch("urllib.request.urlopen", side_effect=AssertionError("Network call")))

    def execute(self, **kwargs):
        args = dict(symbol="EURUSDc", direction="BUY", volume=0.01, sl=99.0, tp=101.25)
        args.update(kwargs)
        return broker.execute_order(**args)

    def assert_rejected(self, **kwargs):
        result = self.execute(**kwargs)
        self.assertFalse(result["success"])
        self.check.assert_not_called()
        self.send.assert_not_called()
        return result

    def test_rsi_rising_falling_flat(self):
        for values, expected in [(range(1, 60), 100), (range(60, 1, -1), 0), ([100] * 60, 50)]:
            with self.subTest(expected=expected):
                self.assertEqual(strategy.calculate_rsi(pd.Series(values, dtype=float)).iloc[-1], expected)

    def test_rsi_mixed_returns(self):
        series = pd.Series([100, 102, 101, 103, 100], dtype=float)
        result = strategy.calculate_rsi(series, period=3)
        self.assertAlmostEqual(result.iloc[-1], 2800 / 59)
        self.assertTrue(result.between(0, 100).all())

    def _prepare_retest(self):
        self.cfg.update(strategy_mode="quant_trend", quant_trend={"retest_enabled": True},
                        ai_filter={"openai": {"enabled": True, "min_confidence": 72}})
        m15 = pd.Timestamp("2026-12-15T01:00:00Z")
        m5 = m15 + pd.Timedelta(minutes=15)
        signal = dict(timeframe="15m", time=str(m15), direction="BUY",
                      trigger_time=str(m5), expires_at=m5.timestamp() + 600)
        setup = dict(entry_signal=signal, trigger_time=str(m5),
                     ai_filter=dict(enabled=True, approved=True, confidence=85, quality="A"))
        for module, name, value in [
            (broker, "get_open_positions", []),
            (mt5_client, "get_recent_loss_closes", {}),
            (broker.time, "time", m5.timestamp() + 330),
        ]:
            self.stack.enter_context(patch.object(module, name, return_value=value))
        self.stack.enter_context(patch("sal_trade.protections.protection_status", return_value={}))
        return setup, m15, m5

    def test_retest_preflight_rejects_wrong_m5_even_when_m15_matches(self):
        setup, m15, m5 = self._prepare_retest()
        wrong = pd.DataFrame({"date": [m5 - pd.Timedelta(minutes=5)]})
        with patch.object(mt5_client, "get_ohlcv", side_effect=[pd.DataFrame({"date": [m15]}), wrong]) as feed:
            result = self.assert_rejected(setup_info=setup, signal_price=100)
        self.assertEqual(result["reason_code"], "CANDLE_EXPIRED")
        self.assertEqual(feed.call_args.kwargs["timeframe"], "5m")
        self.assertTrue(feed.call_args.kwargs["closed_only"])
        setup["ai_filter"]["approved"] = False
        self.assertEqual(self.assert_rejected(setup_info=setup)["reason_code"], "RETEST_REQUIRED")

    def test_retest_preflight_sends_once_with_persistent_journal(self):
        from sal_trade import entry_journal

        setup, m15, m5 = self._prepare_retest()
        frames = [pd.DataFrame({"date": [m15]}), pd.DataFrame({"date": [m5]})]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(entry_journal, "JOURNAL_PATH", Path(folder) / "journal.json"),
            patch.object(mt5, "account_info", return_value=NS(login=123, server="offline")),
            patch.object(mt5_client, "get_ohlcv", side_effect=frames * 2),
        ):
            first = self.execute(setup_info=setup, signal_price=100)
            self.assertTrue(first["success"], first.get("error"))
            self.assertEqual(entry_journal.read_journal()[first["reference"]]["status"], "filled")
            second = self.execute(setup_info=setup, signal_price=100)
            self.assertEqual(second["reason_code"], "ENTRY_JOURNAL_BLOCKED")
            self.send.assert_called_once()

    def test_quote_and_normalized_volume_are_validated(self):
        result = self.execute(volume=0.0109, signal_price=99.8)
        self.assertTrue(result["success"])
        req = self.send.call_args.args[0]
        self.assertEqual(req["price"], 100)
        self.assertEqual(req["volume"], 0.01)
        self.assertEqual(self.calc.call_count, 3)
        self.calc.assert_any_call(mt5.ORDER_TYPE_BUY, "EURUSDc", 0.01, 100, 99)
        self.assertAlmostEqual(result["risk_info"]["risk_usc"], 10)
        self.assertAlmostEqual(result["risk_reward_ratio"], 1.25)
        self.assertEqual(result["signal_price"], 99.8)

    def test_quote_deterioration_rejects_buy(self):
        self.tick.ask = 100.5
        self.assert_rejected()

    def test_quote_deterioration_rejects_sell(self):
        self.tick.bid = 99.5
        self.assert_rejected(direction="SELL", sl=101, tp=98.75)

    def test_sell_uses_bid(self):
        self.tick.bid = 100
        self.result.price = 100
        result = self.execute(direction="sell", sl=101, tp=98.75)
        self.assertTrue(result["success"])
        self.assertEqual(self.send.call_args.args[0]["type"], mt5.ORDER_TYPE_SELL)

    def test_below_minimum_lot_is_not_increased(self):
        self.info.volume_min = 0.1
        self.assert_rejected()

    def test_precision_below_two_decimals_is_preserved(self):
        self.result.volume = 0.001
        self.assertTrue(self.execute(volume=0.0019)["success"])
        self.assertEqual(self.send.call_args.args[0]["volume"], 0.001)

    def test_over_risk_limit_rejected_before_order_check(self):
        self.assert_rejected(volume=0.03)

    def test_unrounded_risk_limit_is_enforced(self):
        self.calc.side_effect = None
        self.calc.return_value = -25.004
        self.assert_rejected()

    def test_broker_calculation_failure_has_no_live_fallback(self):
        self.calc.side_effect = None
        for risk in (None, float("nan"), float("-inf"), 0, 10):
            with self.subTest(risk=risk):
                self.calc.return_value = risk
                self.assert_rejected()

    def test_bad_order_parameters_are_rejected(self):
        for kwargs in ({"direction": "HOLD"}, {"sl": 101}, {"tp": 99},
                       {"volume": float("nan")}, {"sl": float("nan")},
                       {"tp": float("inf")}, {"volume": -1}):
            with self.subTest(kwargs=kwargs):
                self.assert_rejected(**kwargs)

    def test_configured_rr_floor_is_enforced(self):
        self.cfg["min_reward_risk"] = 1.5
        self.assert_rejected()

    def test_actual_fill_is_reported_without_resubmitting(self):
        self.result.price = 100.1
        self.result.volume = 0.009
        result = self.execute()
        self.assertTrue(result["success"])
        self.assertEqual(result["volume"], 0.009)
        self.assertAlmostEqual(result["entry_slippage"], 0.1)
        self.assertAlmostEqual(result["risk_reward_ratio"], 1.15 / 1.1)
        self.send.assert_called_once()

    def test_halted_orders_are_not_sent(self):
        with patch.object(risk_guardian, "sync_risk_status", return_value={"halted": True}):
            self.assert_rejected()

    def test_closed_rates_start_after_live_bar(self):
        rows = [dict(time=1760000000, open=1, high=2, low=0.5, close=1.5, tick_volume=10)]
        with patch.object(mt5, "copy_rates_from_pos", return_value=rows) as rates:
            result = mt5_client.get_ohlcv("EURUSDc", "1m", 1, closed_only=True)
            rates.assert_called_once_with("EURUSDc", mt5.TIMEFRAME_M1, 1, 1)
            self.assertEqual(len(result), 1)

    def test_live_rates_still_available_for_exits(self):
        with patch.object(mt5, "copy_rates_from_pos", return_value=[]) as rates:
            mt5_client.get_ohlcv("EURUSDc", "1m", 20)
            rates.assert_called_once_with("EURUSDc", mt5.TIMEFRAME_M1, 0, 20)

    def test_all_confirmation_timeframes_use_closed_bars(self):
        with patch.object(mt5_client, "get_ohlcv", return_value=pd.DataFrame()) as rates:
            mt5_client.get_multi_timeframe_ohlcv("EURUSDc", closed_only=True)
            self.assertEqual(rates.call_count, 5)
            self.assertTrue(all(c.kwargs["closed_only"] for c in rates.call_args_list))

    def test_engine_routes_closed_signal_to_broker(self):
        setup = {"has_setup": True, "symbol": "EURUSDc", "direction": "BUY",
                 "entry_price": 99.8, "stop_price": 99, "target_price": 101.25}
        execution = {"success": True, "ticket": 123, "volume": 0.009,
                     "risk_info": {"risk_usc": 9}}
        bot = MagicMock()
        with patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "LAST_FAILED", {}), \
             patch.object(engine, "log_signal_decision"), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0.1, "digits": 5}), \
             patch.object(engine, "get_ohlcv", return_value=pd.DataFrame({"close": [99.8]})) as rates, \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}) as multi, \
             patch.object(engine, "evaluate_market_setup", return_value=setup), \
             patch.object(engine, "get_symbol_lot", return_value=0.01), \
             patch.object(engine, "register_execution") as journal, \
             patch.object(engine, "execute_order", return_value=execution) as execute, \
             patch.object(engine, "format_executed_trade_card", return_value="filled") as card, \
             patch.object(engine, "LAST_ALERTED", {}), patch.object(engine, "LAST_CLUSTER_ENTRY", {}):
            engine.scan_markets_and_execute(bot)
            self.assertTrue(rates.call_args.kwargs["closed_only"])
            self.assertTrue(multi.call_args.kwargs["closed_only"])
            self.assertEqual(execute.call_args.kwargs["signal_price"], 99.8)
            journal.assert_called_once_with(execution, setup)
            card.assert_called_once_with(setup, execution, execution["risk_info"], 0.009)
            bot.send_message.assert_called_once_with("filled")

    def test_card_reports_fill_rr_and_volume(self):
        setup = {"symbol": "EURUSDc", "direction": "BUY", "stop_price": 99,
                 "target_price": 101.25, "risk_reward_ratio": 1.25}
        execution = {"ticket": 123, "price": 100.1, "volume": 0.009,
                     "risk_reward_ratio": 1.15 / 1.1}
        card = format_executed_trade_card(setup, execution, {"risk_usc": 10}, 0.01)
        self.assertIn("1.045R harga fill", card)
        self.assertIn("0.009 Lot", card)


    def test_partial_ioc_fill_is_successful_exposure(self):
        self.result.retcode = mt5.TRADE_RETCODE_DONE_PARTIAL
        self.result.volume = 0.005
        result = self.execute()
        self.assertTrue(result["success"])
        self.assertTrue(result["partial_fill"])
        self.assertEqual(result["volume"], 0.005)
        self.send.assert_called_once()

    def test_fill_risk_failure_does_not_retry_filled_order(self):
        self.calc.side_effect = [-10.0, 12.5, None]
        result = self.execute()
        self.assertTrue(result["success"])
        self.assertIsNone(result["fill_risk_usc"])
        self.send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
