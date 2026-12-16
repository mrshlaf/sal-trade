"""Regression & parity test suite for v4.0.0 Swing Donchian + Infrastructure Bugfixes."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import broker, engine, replay, strategy


def _make_bars(closes, spread_hl=0.5, start="2026-01-01T00:00:00Z", freq="1h"):
    dates = pd.date_range(start=start, periods=len(closes), freq=freq, tz="UTC")
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) + spread_hl
    lows = np.minimum(opens, closes) - spread_hl
    return pd.DataFrame({
        "date": dates, "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": np.full(len(closes), 100.0),
    })


V4_CFG = {
    "strategy_mode": "swing_donchian",
    "timeframe": "1h",
    "swing_donchian": {
        "channel_period": 40,
        "d1_fast_ema": 20,
        "d1_slow_ema": 50,
        "sl_atr_mult": 2.0,
        "safety_tp_rr": 10.0,
        "max_spread_to_sl": 0.25,
    },
    "trailing_stop": {
        "enabled": True,
        "mode": "chandelier_atr",
        "atr_period": 14,
        "atr_mult": 3.5,
    },
    "bep_enabled": False,
    "bep_trigger_r": 99.0,
    "partial_take_profit": {"enabled": False},
}


class SwingDonchianStrategyTests(unittest.TestCase):
    def test_buy_breakout_aligned_with_bullish_d1(self):
        # 60 flat 1h bars around 100.0, final bar breaks cleanly above 40-bar high
        h1 = _make_bars([100.0] * 59 + [103.0], spread_hl=0.5, freq="1h")
        d1_bull = _make_bars(np.linspace(80.0, 105.0, 70), spread_hl=1.0, freq="1D")
        res = strategy.evaluate_market_setup(
            "ETHUSDc", h1, spread_price=0.1, digits=2,
            multi_tf_dfs={"1d": d1_bull}, config=V4_CFG, query_broker=False,
        )
        self.assertTrue(res["has_setup"])
        self.assertEqual(res["direction"], "BUY")
        self.assertEqual(res["htf_bias"], "BULLISH")
        self.assertIn("Donchian-40", res["setup_name"])
        self.assertAlmostEqual(res["risk_reward_ratio"], 10.0, places=2)
        self.assertLess(res["stop_price"], res["entry_price"])
        self.assertGreater(res["target_price"], res["entry_price"])

    def test_buy_breakout_blocked_when_d1_bearish(self):
        h1 = _make_bars([100.0] * 59 + [103.0], spread_hl=0.5, freq="1h")
        d1_bear = _make_bars(np.linspace(130.0, 95.0, 70), spread_hl=1.0, freq="1D")
        res = strategy.evaluate_market_setup(
            "ETHUSDc", h1, spread_price=0.1, digits=2,
            multi_tf_dfs={"1d": d1_bear}, config=V4_CFG, query_broker=False,
        )
        self.assertFalse(res["has_setup"])
        self.assertIn("blocked by D1 regime", res["reason"])

    def test_sell_breakdown_aligned_with_bearish_d1(self):
        h1 = _make_bars([100.0] * 59 + [97.0], spread_hl=0.5, freq="1h")
        d1_bear = _make_bars(np.linspace(130.0, 95.0, 70), spread_hl=1.0, freq="1D")
        res = strategy.evaluate_market_setup(
            "ETHUSDc", h1, spread_price=0.1, digits=2,
            multi_tf_dfs={"1d": d1_bear}, config=V4_CFG, query_broker=False,
        )
        self.assertTrue(res["has_setup"])
        self.assertEqual(res["direction"], "SELL")
        self.assertEqual(res["htf_bias"], "BEARISH")
        self.assertGreater(res["stop_price"], res["entry_price"])
        self.assertLess(res["target_price"], res["entry_price"])

    def test_missing_d1_fails_closed(self):
        h1 = _make_bars([100.0] * 59 + [103.0], spread_hl=0.5, freq="1h")
        res = strategy.evaluate_market_setup(
            "ETHUSDc", h1, spread_price=0.1, digits=2,
            multi_tf_dfs={}, config=V4_CFG, query_broker=False,
        )
        self.assertFalse(res["has_setup"])
        self.assertIn("D1", res["reason"])

    def test_chandelier_trailing_monotonic_and_no_premature_bep(self):
        # Initial entry=100, ATR=1.0, initial SL=98.0 (2.0 ATR). Trail=3.5 ATR.
        # At best=101.0 (+1.0 ATR = +0.5R), 101.0 - 3.5 = 97.5 <= 98.0 -> must NOT move SL!
        self.assertIsNone(
            strategy.calculate_chandelier_trailing_stop("BUY", 101.0, 98.0, 1.0, atr_mult=3.5, digits=2, current_price=100.8)
        )
        # At best=102.0 (+2.0 ATR = +1.0R), 102.0 - 3.5 = 98.5 > 98.0 -> tightens cleanly to 98.5 (still below BEP!)
        self.assertEqual(
            strategy.calculate_chandelier_trailing_stop("BUY", 102.0, 98.0, 1.0, atr_mult=3.5, digits=2, current_price=101.8),
            98.5,
        )
        # SELL symmetric: entry=100, SL=102.0, best=97.0 -> 97.0 + 3.5 = 100.5 < 102.0
        self.assertEqual(
            strategy.calculate_chandelier_trailing_stop("SELL", 97.0, 102.0, 1.0, atr_mult=3.5, digits=2, current_price=97.5),
            100.5,
        )


class StaleSLReanchorBrokerTests(unittest.TestCase):
    def _run_exec(self, tick_ask, signal_price, sl, tp, cfg_extra=None):
        import MetaTrader5 as mt5

        cfg = {
            "min_reward_risk": 1.25, "min_price_reward_risk": 1.25, "min_net_reward_risk": 1.0,
            "max_loss_per_trade_usc": 25.0, "max_open_trades": 4,
            "reanchor_stops_on_fill": True, "max_entry_drift_r": 0.35,
            "mt5": {"magic": 777888, "deviation": 20},
            "trade_costs": {"require_configured": False, "default": {"commission_per_lot_usc": 0, "expected_swap_per_lot_usc": 0, "slippage_points": 0}},
        }
        if cfg_extra:
            cfg.update(cfg_extra)
        info = NS(visible=True, digits=2, point=0.01, trade_stops_level=0,
                  filling_mode=2, volume_step=0.01, volume_min=0.01, volume_max=100.0)
        tick = NS(ask=tick_ask, bid=tick_ask - 0.1)
        sent = {}

        def fake_send(req):
            sent.update(req)
            return NS(retcode=mt5.TRADE_RETCODE_DONE, order=1, deal=2, price=req["price"], volume=req["volume"])

        with patch.object(broker, "load_config", return_value=cfg), \
             patch.object(broker, "ensure_mt5_connected", return_value=True), \
             patch.object(broker, "resolve_symbol", return_value="ETHUSDc"), \
             patch.object(broker, "is_market_open", return_value=True), \
             patch.object(broker, "validate_order", return_value=(True, "ok", {"risk_usc": 5.0, "risk_reward_ratio": 10.0})), \
             patch.object(mt5, "symbol_info", return_value=info), \
             patch.object(mt5, "symbol_info_tick", return_value=tick), \
             patch.object(mt5, "order_check", return_value=NS(retcode=0)), \
             patch.object(mt5, "order_send", side_effect=fake_send), \
             patch.object(mt5, "order_calc_profit", return_value=-5.0):
            res = broker.execute_order(
                "ETHUSDc", "BUY", 0.1, sl, tp,
                signal_price=signal_price, setup_info={"risk_reward_ratio": 10.0},
            )
        return res, sent

    def test_reanchors_stops_on_small_fill_drift(self):
        # Signal price 100.0, SL 98.0 (dist=2.0), TP 120.0 (dist=20.0, RR=10.0).
        # Live price dropped 0.50 (0.25R <= 0.35R) to 99.50 -> stops must re-anchor to 97.50 and 119.50!
        res, sent = self._run_exec(tick_ask=99.50, signal_price=100.0, sl=98.0, tp=120.0)
        self.assertTrue(res["success"])
        self.assertAlmostEqual(sent["sl"], 97.50, places=2)
        self.assertAlmostEqual(sent["tp"], 119.50, places=2)
        self.assertAlmostEqual(res["risk_reward_ratio"], 10.0, places=2)

    def test_rejects_excessive_stale_drift(self):
        # Live price moved 1.0 (0.50R > 0.35R) -> must reject stale entry!
        res, sent = self._run_exec(tick_ask=99.00, signal_price=100.0, sl=98.0, tp=120.0)
        self.assertFalse(res["success"])
        self.assertIn("drifted", res["error"])
        self.assertEqual(sent, {})


class ClusterCapAndReplayParityTests(unittest.TestCase):
    def test_max_positions_per_cluster_blocks_second_usd_major(self):
        cfg = {
            **V4_CFG,
            "watched_symbols": ["GBPUSDc"],
            "auto_execution": True,
            "max_open_trades": 4,
            "max_same_direction_positions": 3,
            "max_positions_per_cluster": 1,
            "loss_cooldown_sec": 0,
            "symbol_cooldown_sec": 0,
            "mt5": {"magic": 777888},
        }
        bot = MagicMock()
        h1 = _make_bars([1.30] * 59 + [1.33], spread_hl=0.002, freq="1h")
        d1 = _make_bars(np.linspace(1.20, 1.34, 70), spread_hl=0.005, freq="1D")
        open_pos = [{"ticket": 99, "symbol": "EURUSDc", "direction": "BUY"}]
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=open_pos), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0.0001, "digits": 5}), \
             patch.object(engine, "get_ohlcv", return_value=h1), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={"1d": d1}), \
             patch.object(engine, "log_signal_decision") as log_dec, \
             patch.object(engine, "execute_order") as exec_ord:
            engine.LAST_SCANNED_BAR.clear()
            engine.LAST_ALERTED.clear()
            engine.scan_markets_and_execute(bot)
        exec_ord.assert_not_called()
        log_dec.assert_called()
        self.assertEqual(log_dec.call_args.args[1], "SKIPPED_CLUSTER")

    def test_replay_supports_1h_swing_donchian_and_chandelier(self):
        # 65 days of 1h candles (1,560 bars): steady daily uptrend, flat 50h base around 150, then clean breakout!
        base = list(np.linspace(100.0, 150.0, 1300))
        consol = [150.0] * 50
        rally = list(np.linspace(153.0, 185.0, 100))
        pullback = list(np.linspace(184.0, 160.0, 110))
        closes = base + consol + rally + pullback
        df = _make_bars(closes, spread_hl=0.4, start="2026-01-01T00:00:00Z", freq="1h")
        spec = replay.ReplaySpec(
            symbol="ETHUSDc", volume=0.1, money_per_price_unit_per_lot=1.0,
            spread_price=0.2, point=0.01, tick_size=0.01, digits=2,
            base_minutes=60, volume_min=0.1, volume_step=0.01, volume_max=100.0,
        )
        cfg = {
            **V4_CFG,
            "budget": 731.54,
            "max_daily_loss_usc": 50.0,
            "max_loss_per_trade_usc": 15.0,
            "min_reward_risk": 1.25,
            "min_price_reward_risk": 1.25,
            "min_net_reward_risk": 1.0,
            "dynamic_lot_sizing": {"enabled": True, "risk_pct": 1.5, "min_risk_usc": 3.0, "max_risk_usc": 14.6, "risk_tiering_enabled": False},
            "trade_costs": {"require_configured": True, "default": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 0.0}},
            "daily_timezone": "UTC",
        }
        res = replay.replay(df, spec, cfg, start=df["date"].iloc[1320], monte_carlo_replays=1)
        self.assertGreaterEqual(len(res["signals"]), 1)
        self.assertGreaterEqual(len(res["trades"]), 1)
        # Chandelier trailing stop should have ratcheted above entry during the 153 -> 185 rally!
        first_trade = res["trades"][0]
        self.assertGreater(first_trade["final_sl"], first_trade["initial_sl"])
        self.assertGreater(first_trade["net_pnl_usc"], 0.0)

    def test_live_config_v500_safe_rollout_contract(self):
        cfg_path = Path(__file__).resolve().parents[1] / "sal_trade" / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["version"], "1.0.0")
        self.assertEqual(cfg["strategy_mode"], "quant_trend")
        self.assertEqual(cfg["timeframe"], "15m")
        self.assertTrue(cfg["auto_execution"])
        self.assertFalse(cfg["bep_enabled"])
        self.assertTrue(cfg["partial_take_profit"]["enabled"])
        self.assertEqual(cfg["partial_take_profit"]["mode"], "r_multiple")
        self.assertEqual(cfg["trailing_stop"]["mode"], "r_multiple")
        self.assertEqual(cfg["max_positions_per_cluster"], 1)
        self.assertTrue(cfg["ai_filter"]["openai"]["enabled"])
        self.assertEqual(cfg["ai_filter"]["openai"]["model"], "deepseek-v4.1-flash")
        self.assertEqual(cfg["ai_filter"]["openai"]["macro_cache_ttl_sec"], 1800)
        self.assertFalse(cfg["ai_filter"]["gemini"]["enabled"])
        for sym in ("BTCUSDc", "ETHUSDc", "USOILc", "XAUUSDc", "EURUSDc"):
            self.assertIn(sym, cfg["watched_symbols"])
        self.assertNotIn("XAGUSDc", cfg["watched_symbols"])
        self.assertNotIn("GBPJPYc", cfg["watched_symbols"])

    def test_v4_auto_buy_and_auto_sell_execution_end_to_end(self):
        cfg = {
            **V4_CFG,
            "watched_symbols": ["BTCUSDc", "EURUSDc"],
            "auto_execution": True,
            "max_open_trades": 4,
            "max_same_direction_positions": 3,
            "max_positions_per_cluster": 1,
            "loss_cooldown_sec": 0,
            "symbol_cooldown_sec": 0,
            "mt5": {"magic": 777888},
        }
        bot = MagicMock()
        h1_buy = _make_bars([50000.0] * 59 + [52000.0], spread_hl=100.0, freq="1h")
        d1_bull = _make_bars(np.linspace(40000.0, 52000.0, 70), spread_hl=400.0, freq="1D")
        h1_sell = _make_bars([1.10] * 59 + [1.08], spread_hl=0.002, freq="1h")
        d1_bear = _make_bars(np.linspace(1.20, 1.07, 70), spread_hl=0.005, freq="1D")

        def fake_ohlcv(sym, timeframe="1h", count=250, closed_only=True):
            return h1_buy if sym == "BTCUSDc" else h1_sell

        def fake_mtf(sym, timeframes=None, closed_only=True):
            return {"1d": d1_bull if sym == "BTCUSDc" else d1_bear}

        def fake_quote(sym):
            return {"spread_price": 10.0, "digits": 2} if sym == "BTCUSDc" else {"spread_price": 0.0001, "digits": 5}

        executed = []
        def fake_exec(symbol, direction, volume, sl, tp, **kw):
            executed.append((symbol, direction, volume, sl, tp))
            return {
                "success": True, "ticket": 100 + len(executed), "symbol": symbol,
                "direction": direction, "volume": volume, "price": kw.get("signal_price", 100.0),
                "sl": sl, "tp": tp, "risk_reward_ratio": 10.0,
                "risk_info": {"risk_usc": 10.0, "risk_idr": 1650, "remaining_budget_usc": 40.0},
            }

        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", side_effect=fake_quote), \
             patch.object(engine, "get_ohlcv", side_effect=fake_ohlcv), \
             patch.object(engine, "get_multi_timeframe_ohlcv", side_effect=fake_mtf), \
             patch.object(engine, "get_symbol_lot", return_value=0.02), \
             patch.object(engine, "execute_order", side_effect=fake_exec), \
             patch.object(engine, "register_execution"), \
             patch.object(engine, "log_signal_decision"):
            engine.LAST_SCANNED_BAR.clear()
            engine.LAST_ALERTED.clear()
            engine.LAST_CLUSTER_ENTRY.clear()
            engine.scan_markets_and_execute(bot)

        self.assertEqual([(x[0], x[1]) for x in executed], [("BTCUSDc", "BUY"), ("EURUSDc", "SELL")])
        self.assertEqual(bot.send_message.call_count, 2)

    def test_v4_all_keyboard_buttons_normalize_and_scan_matrix_check_work(self):
        from sal_trade.telegram_bot import TelegramBot, handle_matrix_command
        bot = MagicMock(spec=TelegramBot)
        bot.get_main_keyboard.return_value = TelegramBot.get_main_keyboard(bot)
        kb = bot.get_main_keyboard()
        labels = [btn["text"] for row in kb["keyboard"] for btn in row]
        self.assertEqual(len(labels), 13)
        for lbl in labels:
            self.assertNotEqual(engine.normalize_command(lbl), "unknown", f"Unmapped button: {lbl}")

        cfg = {
            **V4_CFG,
            "watched_symbols": ["ETHUSDc"],
            "auto_execution": True,
            "max_open_trades": 4,
            "max_positions_per_cluster": 1,
            "mt5": {"magic": 777888},
        }
        h1 = _make_bars([1500.0] * 59 + [1510.0], spread_hl=5.0, freq="1h")
        d1 = _make_bars(np.linspace(1200.0, 1520.0, 70), spread_hl=20.0, freq="1D")
        with patch.object(engine, "load_config", return_value=cfg), \
             patch("sal_trade.telegram_bot.load_config", return_value=cfg), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 1.0, "digits": 2}), \
             patch("sal_trade.telegram_bot.get_current_quote", return_value={"spread_price": 1.0, "digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=h1), \
             patch("sal_trade.mt5_client.get_ohlcv", return_value=h1), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={"1d": d1}), \
             patch("sal_trade.telegram_bot.get_multi_timeframe_ohlcv", return_value={"1d": d1}), \
             patch("sal_trade.mt5_client.get_today_deals_summary", return_value={"win_rate_pct": 50.0, "total_trades": 2, "wins": 1, "losses": 1, "realized_pnl": 5.0, "profit_factor": 1.5, "gross_profit": 10.0}), \
             patch.object(engine, "get_account_summary", return_value={"connected": True, "trade_allowed": True, "algo_trading": True, "free_margin": 700.0}), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True, "remaining_budget_usc": 50.0}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}):
            engine.handle_scan_command(bot)
            engine.handle_check_buy_command(bot)
            handle_matrix_command(bot)
        msgs = [c.args[0] for c in bot.send_message.call_args_list]
        self.assertEqual(len(msgs), 3)
        self.assertIn("Donchian-40", msgs[0])
        self.assertIn("Auto BUY/SELL", msgs[1])
        self.assertIn("MATRIKS REGIME D1", msgs[2])


if __name__ == "__main__":
    unittest.main()
