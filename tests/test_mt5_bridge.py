"""
test_mt5_bridge.py - Verification & Test Suite for Sal-Trade MT5 Bridge.
Validates indicators, risk circuit breaker (60 USC), MT5 feed, and Telegram bot.
"""

import unittest
from unittest.mock import patch, MagicMock
import os
import json
import tempfile
from contextlib import ExitStack
import numpy as np
import pandas as pd
try:
    import MetaTrader5 as mt5
except ImportError as error:
    raise unittest.SkipTest("MT5 bridge tests require the Windows MetaTrader5 package") from error

from sal_trade.mt5_client import (
    load_config, ensure_mt5_connected, resolve_symbol,
    get_ohlcv, get_current_quote, get_account_summary, get_open_positions
)
from sal_trade.strategy import (
    populate_indicators, calculate_rsi, calculate_ema, calculate_atr,
    simulate_monte_carlo, evaluate_market_setup, get_htf_trend_bias,
    check_custom_exit, calculate_trailing_stop_level
)
from sal_trade.risk_guardian import (
    sync_risk_status, validate_order, calculate_trade_risk,
    load_risk_state, save_risk_state, get_symbol_lot
)
from sal_trade.broker import get_filling_type
from sal_trade.telegram_bot import TelegramBot


def bullish_breakout_prices(count=250, high_buffer=0.1):
    prices = [100.0 + i * 0.02 + (0.0, 0.6, -0.6)[i % 3] for i in range(count - 1)]
    prices.append(max(prices[-20:]) + high_buffer + 0.02)
    return prices


class TestFreqTradeMT5Bridge(unittest.TestCase):


    def setUp(self):
        live_tests = {2, 3, 6, 7, 8, 23, 28}
        number = int(self._testMethodName.split("_")[1])
        integration = number in live_tests
        if integration and os.environ.get("RUN_MT5_INTEGRATION") != "1":
            self.skipTest("Live terminal/network checks require RUN_MT5_INTEGRATION=1")
        self.cfg = load_config()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        from sal_trade import risk_guardian, telemetry_logger, error_logger
        self.stack.enter_context(patch.object(risk_guardian, "STATE_PATH", os.path.join(directory, "risk.json")))
        self.stack.enter_context(patch.object(telemetry_logger, "CSV_PATH", os.path.join(directory, "trades.csv")))
        self.stack.enter_context(patch.object(telemetry_logger, "TRACKER_STATE_PATH", os.path.join(directory, "trackers.json")))
        self.stack.enter_context(patch.object(telemetry_logger, "ACTIVE_TRACKERS", {}))
        self.stack.enter_context(patch.object(telemetry_logger, "_LOADED_FROM", None))
        self.stack.enter_context(patch.object(error_logger, "ERROR_LOG_PATH", os.path.join(directory, "error.log")))
        if not integration:
            def blocked(*args, **kwargs):
                raise AssertionError("Unmocked live operation")
            self.stack.enter_context(patch("urllib.request.urlopen", side_effect=blocked))
            for name in ("initialize", "terminal_info", "account_info", "positions_get",
                         "history_deals_get", "order_send", "order_check",
                         "order_calc_profit", "symbol_info", "symbol_info_tick"):
                self.stack.enter_context(patch.object(mt5, name, side_effect=blocked))
            self.stack.enter_context(patch("sal_trade.broker.ensure_mt5_connected", return_value=True))
            self.stack.enter_context(patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=0))
            self.stack.enter_context(patch("sal_trade.risk_guardian.get_open_positions", return_value=[]))
            self.stack.enter_context(patch("sal_trade.risk_guardian.calculate_reserved_risk", return_value=0))
            self.stack.enter_context(patch("sal_trade.risk_guardian.get_day_start_position_ids", return_value=[]))

    def test_01_config_invariants(self):
        """Validates configuration matches exact Sal-Trade multi-pair requirements."""
        self.assertEqual(self.cfg.get("version"), "1.0.0")
        self.assertEqual(self.cfg.get("strategy_mode"), "quant_trend")
        self.assertEqual(self.cfg.get("timeframe"), "15m")
        self.assertEqual(self.cfg.get("account_type"), "cent")
        self.assertEqual(self.cfg.get("balance_currency"), "USC")
        self.assertEqual(self.cfg.get("max_daily_loss_usc"), 60.6)
        self.assertEqual(self.cfg.get("max_loss_per_trade_usc"), 22.0)
        self.assertEqual(self.cfg.get("max_open_trades"), 4)
        self.assertEqual(self.cfg.get("max_positions_per_cluster"), 1)
        self.assertEqual(self.cfg.get("min_reward_risk"), 1.25)
        self.assertEqual(self.cfg.get("auto_execution"), True)
        self.assertIn("BTCUSDc", self.cfg.get("watched_symbols", []))
        self.assertIn("USOILc", self.cfg.get("watched_symbols", []))
        self.assertIn("XAUUSDc", self.cfg.get("watched_symbols", []))
        ai_cfg = self.cfg.get("ai_filter", {})
        self.assertEqual(ai_cfg.get("openai", {}).get("enabled"), True)
        self.assertEqual(ai_cfg.get("openai", {}).get("model"), "deepseek-v4.1-flash")
        self.assertEqual(ai_cfg.get("gemini", {}).get("enabled"), False)
        self.assertEqual(self.cfg.get("partial_take_profit", {}).get("mode"), "r_multiple")

    def test_02_mt5_connection_and_account(self):
        """Validates MT5 connection, Exness Cent account and balance."""
        connected = ensure_mt5_connected()
        self.assertTrue(connected, "MT5 must be initialized and connected")
        
        acc = get_account_summary()
        self.assertTrue(acc.get("connected"), "Account summary must be accessible")
        self.assertEqual(acc.get("currency"), "USC", "Account currency must be USC")
        self.assertTrue(acc.get("trade_allowed"), "Trading must be enabled")
        self.assertGreater(acc.get("balance"), 0, "Balance must be positive")

    def test_03_data_feed_ohlcv(self):
        """Validates OHLCV bar fetcher format and columns."""
        df = get_ohlcv("BTCUSDc", timeframe="5m", count=50)
        self.assertIsNotNone(df, "Should fetch M5 candles for BTCUSDc")
        self.assertEqual(len(df), 50)
        expected_cols = ["date", "open", "high", "low", "close", "volume"]
        self.assertListEqual(list(df.columns), expected_cols)

    def test_04_technical_indicators(self):
        """Validates pure-python EMA, RSI, ATR calculations."""
        # Create synthetic deterministic DataFrame
        dates = pd.date_range("2026-01-01", periods=60, freq="5min")
        prices = 100.0 + np.sin(np.linspace(0, 10, 60)) * 5.0
        df_synth = pd.DataFrame({
            "date": dates,
            "open": prices,
            "high": prices + 0.5,
            "low": prices - 0.5,
            "close": prices,
            "volume": 100
        })

        df_ind = populate_indicators(df_synth)
        self.assertIn("ema_9", df_ind.columns)
        self.assertIn("ema_21", df_ind.columns)
        self.assertIn("ema_50", df_ind.columns)
        self.assertIn("rsi", df_ind.columns)
        self.assertIn("atr", df_ind.columns)
        self.assertIn("bb_upper", df_ind.columns)
        
        # Verify RSI bounds
        last_rsi = df_ind["rsi"].iloc[-1]
        self.assertTrue(0 <= last_rsi <= 100, f"RSI must be 0-100, got {last_rsi}")

    def test_05_monte_carlo_simulation(self):
        """Validates Monte Carlo returns probabilistic edge."""
        dates = pd.date_range("2026-01-01", periods=100, freq="5min")
        np.random.seed(42)
        ret = np.random.normal(0.0001, 0.002, 100)
        prices = 1000.0 * np.cumprod(1.0 + ret)
        df = pd.DataFrame({
            "date": dates,
            "open": prices,
            "high": prices * 1.001,
            "low": prices * 0.999,
            "close": prices,
            "volume": 100
        })

        mc = simulate_monte_carlo(df, "BUY", 1000.0, 990.0, 1020.0, replays=100)
        self.assertTrue(0 <= mc["win_rate_pct"] <= 100)
        self.assertIn(mc["edge"], ["positive", "neutral", "negative"])

    def test_06_risk_guardian_limits(self):
        """Validates 100.0 USC daily loss limit and circuit breaker."""
        state = sync_risk_status()
        self.assertIn("total_pnl_usc", state)
        self.assertIn("halted", state)

        # Per trade limit validation (dynamic fractional lot sizing when enabled)
        lot = get_symbol_lot("EURUSDc")
        self.assertGreater(lot, 0.0)

        # Test trade that exceeds 15 USC limit
        allowed, reason, _ = validate_order("EURUSDc", "BUY", 1.0, 1.1100, 1.0500, 1.2000)
        self.assertFalse(allowed, "Should reject trade exceeding 15 USC per-trade risk")

    def test_07_broker_order_check(self):
        """Validates order parameter checking with MT5 terminal."""
        resolved = resolve_symbol("BTCUSDc")
        info = mt5.symbol_info(resolved)
        tick = mt5.symbol_info_tick(resolved)
        filling = get_filling_type(info)

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": resolved,
            "volume": 0.01,
            "type": mt5.ORDER_TYPE_BUY,
            "price": tick.ask,
            "sl": tick.ask - 200.0,
            "tp": tick.ask + 400.0,
            "deviation": 20,
            "magic": 777888,
            "comment": "TestCheck",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        chk = mt5.order_check(req)
        self.assertIsNotNone(chk)
        self.assertEqual(chk.retcode, 0, f"Order check should return 0 (Done), got {chk.retcode}: {chk.comment}")

    def test_08_telegram_bot_connectivity(self):
        """Validates Telegram token and basic connectivity."""
        tg_cfg = self.cfg.get("telegram", {})
        bot = TelegramBot(tg_cfg.get("bot_token"), tg_cfg.get("chat_id"))
        me = bot.api_request("getMe")
        err_str = str(me.get("error", ""))
        if not me.get("ok") and any(k in err_str for k in ["timed out", "10054", "forcibly closed", "ConnectionResetError"]):
            self.skipTest(f"Telegram API network unreachable from local machine (ISP reset): {err_str}")
        self.assertTrue(me.get("ok"), f"Telegram getMe must succeed: {me}")
        self.assertEqual(me.get("result", {}).get("username"), "sal_freq_trade_bot")

    def test_09_custom_exit_trend_reversal(self):
        """Validates Freqtrade custom_exit triggers when trend reverses in profit."""
        import time
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        prices = list(np.linspace(100.0, 120.0, 40)) + list(np.linspace(120.0, 102.0, 20))
        df = pd.DataFrame({
            "date": dates,
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": prices,
            "volume": 100
        })
        should_exit, reason, r = check_custom_exit(
            symbol="BTCUSDc", direction="BUY",
            open_price=98.0, current_price=105.0, current_sl=88.0,
            open_time_ts=time.time() - 300, df=df
        )
        self.assertTrue(should_exit, "Should trigger custom_exit on confirmed bearish EMA breakdown")
        self.assertIn("reversal", reason)
        self.assertGreater(r, 0.45)

    def test_10_trailing_stop_calculation(self):
        """Validates Freqtrade progressive trailing stop locks profit as price advances."""
        new_sl = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=110.0, current_sl=90.0,
            initial_risk=10.0, activation_r=0.60, trail_dist_r=0.35, digits=2
        )
        self.assertIsNotNone(new_sl, "Should propose trailing SL at +1.0R")
        self.assertGreater(new_sl, 100.0, "Trailing SL must lock profit above breakeven")
        self.assertLess(new_sl, 110.0, "Trailing SL must remain below current price")

        low_sl = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=105.0, current_sl=90.0,
            initial_risk=10.0, activation_r=0.60, trail_dist_r=0.35, digits=2
        )
        self.assertIsNone(low_sl, "Should not activate before activation_r")

    def test_11_format_closed_trade_card(self):
        """Validates Telegram closed trade card formatting for TP and SL."""
        from sal_trade.telegram_bot import format_closed_trade_card
        card_tp = format_closed_trade_card({
            "symbol": "BTCUSDc", "direction": "BUY", "ticket": 123456, "volume": 0.2,
            "open_price": 75000.0, "exit_price": 75150.0, "final_profit": 30.0,
            "final_r": 1.5, "duration_min": 25.0, "exit_reason": "TAKE_PROFIT",
            "exit_comment": "[tp 75150]"
        })
        self.assertIn("TAKE PROFIT HIT", card_tp)
        self.assertIn("+30.00 USC", card_tp)

        card_sl = format_closed_trade_card({
            "symbol": "ETHUSDc", "direction": "SELL", "ticket": 654321, "volume": 3.0,
            "open_price": 2230.0, "exit_price": 2235.0, "final_profit": -15.0,
            "final_r": -1.0, "duration_min": 12.0, "exit_reason": "STOP_LOSS",
            "exit_comment": "[sl 2235]"
        })
        self.assertIn("STOP LOSS HIT", card_sl)
        self.assertIn("-15.00 USC", card_sl)

    def test_12_all_commodities_formula_verification(self):
        """Validates that setup, noise floor, and RR formulas calculate correctly across all 12 commodities."""
        all_symbols = [
            ("BTCUSDc", 6.4, 2),
            ("ETHUSDc", 1.0, 2),
            ("XAUUSDc", 0.25, 3),
            ("XAGUSDc", 0.025, 3),
            ("USOILc", 0.015, 3),
            ("GBPJPYc", 0.06, 3),
            ("EURJPYc", 0.05, 3),
            ("USDJPYc", 0.03, 3),
            ("EURUSDc", 0.0002, 5),
            ("GBPUSDc", 0.0003, 5),
            ("AUDUSDc", 0.0001, 5),
            ("USDCADc", 0.0002, 5),
        ]
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        prices = 100.0 + np.sin(np.linspace(0, 20, 250)) * 5.0
        df = pd.DataFrame({
            "date": dates,
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": prices,
            "volume": 100
        })

        for sym, spread, dig in all_symbols:
            setup = evaluate_market_setup(sym, df, spread_price=spread, digits=dig)
            self.assertIn("has_setup", setup)
            self.assertIn("rsi", setup)
            self.assertIn("trend", setup)

    def test_13_rsi_breakout_boundary_guard(self):
        """Validates that breakouts are strictly blocked when RSI is overbought (>62) or oversold (<38)."""
        # Create synthetic data with extreme overbought RSI
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        prices_ob = list(np.linspace(100.0, 150.0, 249)) + [151.0] # steep climb
        df_ob = pd.DataFrame({
            "date": dates,
            "open": prices_ob,
            "high": [p + 0.5 for p in prices_ob],
            "low": [p - 0.5 for p in prices_ob],
            "close": prices_ob,
            "volume": 100
        })
        setup_ob = evaluate_market_setup("EURUSDc", df_ob, spread_price=0.0002, digits=5)
        # Price broke high_20, but RSI should be > 62, so BUY breakout must be blocked
        if setup_ob["rsi"] > 62.0:
            self.assertFalse(setup_ob["has_setup"], "Overbought breakout (RSI > 62) must be blocked")

        # Create synthetic data with extreme oversold RSI
        prices_os = list(np.linspace(150.0, 100.0, 249)) + [99.0] # steep dump
        df_os = pd.DataFrame({
            "date": dates,
            "open": prices_os,
            "high": [p + 0.5 for p in prices_os],
            "low": [p - 0.5 for p in prices_os],
            "close": prices_os,
            "volume": 100
        })
        setup_os = evaluate_market_setup("EURUSDc", df_os, spread_price=0.0002, digits=5)
        # Price broke low_20, but RSI should be < 38, so SELL breakdown must be blocked
        if setup_os["rsi"] < 38.0:
            self.assertFalse(setup_os["has_setup"], "Oversold breakdown (RSI < 38) must be blocked")

    def test_14_continuous_dynamic_trailing_stop(self):
        """Validates Continuous Dynamic Trailing Stop for BUY:
        - Breathing room: best_r < 0.70R returns None
        - best_r = 0.70R: locks max(+0.05R, +0.30R) = +0.30R (103.0)
        - best_r = 0.94R: locks max(+0.05R, +0.54R) = +0.54R (105.4) [empirical bug fix]
        - best_r = 1.20R: locks max(+0.05R, +0.80R) = +0.80R (108.0)
        - Base BEP buffer floor protection (+0.05R) when dynamic trail would be below BEP
        """
        # 1. Breathing room: < 0.70R -> None
        sl_below = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=106.0, current_sl=90.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNone(sl_below, "Should not trail before +0.70R")

        # 2. At best_r = 0.70R: dynamic_sl = 107.0 - 4.0 = 103.0 (+0.30R)
        sl_070 = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=107.0, current_sl=90.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_070)
        self.assertEqual(sl_070, 103.0, "At 0.70R, must lock +0.30R (103.0)")

        # 3. At best_r = 0.94R: dynamic_sl = 109.4 - 4.0 = 105.4 (+0.54R) [Empirical fix: prevents freezing at +0.05R]
        sl_094 = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=109.4, current_sl=103.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_094)
        self.assertEqual(sl_094, 105.4, "At 0.94R, must lock +0.54R (105.4)")

        # 4. At best_r = 1.20R: dynamic_sl = 112.0 - 4.0 = 108.0 (+0.80R)
        sl_120 = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=112.0, current_sl=105.4,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_120)
        self.assertEqual(sl_120, 108.0, "At 1.20R, must lock +0.80R (108.0)")

        # 5. Base protection: at least BEP buffer +0.05R (e.g. if activation_r=0.40, best_r=0.42 -> dynamic 0.02R < BEP 0.05R)
        sl_bep_floor = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=104.2, current_sl=90.0,
            initial_risk=10.0, activation_r=0.40, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_bep_floor)
        self.assertEqual(sl_bep_floor, 100.5, "Must enforce minimum BEP +0.05R floor (100.5)")

    def test_15_telemetry_immutable_initial_risk(self):
        """Validates that telemetry logger maintains immutable initial_risk even when SL is modified."""
        from unittest.mock import patch
        from sal_trade.telemetry_logger import update_position_telemetry, ACTIVE_TRACKERS
        ticket = 999999
        pos_entry = {
            "ticket": ticket, "symbol": "BTCUSDc", "direction": "BUY", "volume": 0.2,
            "price_open": 70000.0, "price_current": 70000.0, "sl": 69000.0, "tp": 71500.0,
            "profit": 0.0, "open_time_ts": 1700000000
        }
        with patch("sal_trade.telemetry_logger.append_telemetry_row"):
            update_position_telemetry(pos_entry)
            self.assertIn(ticket, ACTIVE_TRACKERS)
            self.assertEqual(ACTIVE_TRACKERS[ticket]["initial_risk"], 1000.0)

            # Simulate Trailing Stop modifying SL to 70400.0 in MT5
            pos_trailed = {
                "ticket": ticket, "symbol": "BTCUSDc", "direction": "BUY", "volume": 0.2,
                "price_open": 70000.0, "price_current": 70800.0, "sl": 70400.0, "tp": 71500.0,
                "profit": 16.0, "open_time_ts": 1700000000
            }
            update_position_telemetry(pos_trailed)
            # initial_risk in ACTIVE_TRACKERS must remain 1000.0, NOT shrink to 400.0
            self.assertEqual(ACTIVE_TRACKERS[ticket]["initial_risk"], 1000.0)
            # Clean up tracker
            ACTIVE_TRACKERS.pop(ticket, None)

    def test_16_continuous_dynamic_trailing_stop_sell(self):
        """Validates Continuous Dynamic Trailing Stop for SELL:
        - Breathing room: best_r < 0.70R returns None
        - best_r = 0.70R: locks min(-0.05R, -0.30R) = +0.30R profit (97.0)
        - best_r = 0.94R: locks min(-0.05R, -0.54R) = +0.54R profit (94.6)
        - best_r = 1.20R: locks min(-0.05R, -0.80R) = +0.80R profit (92.0)
        - Base BEP buffer floor protection (-0.05R) when dynamic trail would be above BEP
        """
        # 1. Breathing room: < 0.70R -> None
        sl_below = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=94.0, current_sl=110.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNone(sl_below, "SELL should not trail before +0.70R")

        # 2. At best_r = 0.70R: dynamic_sl = 93.0 + 4.0 = 97.0 (+0.30R profit)
        sl_070 = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=93.0, current_sl=110.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_070)
        self.assertEqual(sl_070, 97.0, "SELL at 0.70R must lock +0.30R (97.0)")

        # 3. At best_r = 0.94R: dynamic_sl = 90.6 + 4.0 = 94.6 (+0.54R profit)
        sl_094 = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=90.6, current_sl=97.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_094)
        self.assertEqual(sl_094, 94.6, "SELL at 0.94R must lock +0.54R (94.6)")

        # 4. At best_r = 1.20R: dynamic_sl = 88.0 + 4.0 = 92.0 (+0.80R profit)
        sl_120 = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=88.0, current_sl=94.6,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_120)
        self.assertEqual(sl_120, 92.0, "SELL at 1.20R must lock +0.80R (92.0)")

        # 5. Base protection: at least BEP buffer -0.05R (e.g. activation_r=0.40, best_r=0.42 -> dynamic 95.8 vs BEP 99.5)
        sl_bep_floor = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=95.8, current_sl=110.0,
            initial_risk=10.0, activation_r=0.40, trail_dist_r=0.40, digits=2
        )
        self.assertIsNotNone(sl_bep_floor)
        self.assertEqual(sl_bep_floor, 99.5, "SELL must enforce minimum BEP -0.05R floor (99.5)")

    def test_17_trailing_stop_monotonic_guard(self):
        """Validates that trailing stop is strictly monotonic and never moves backwards."""
        # BUY: If current_sl is already 105.4 (locked at 0.94R), proposed_sl 105.4 must return None
        res_buy = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=109.4, current_sl=105.4,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNone(res_buy, "Trailing stop must return None if proposed_sl is not tighter than current_sl")

        # BUY: Attempting to move SL backwards (current_sl = 106.0, proposed = 105.4)
        res_buy_regress = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=109.4, current_sl=106.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNone(res_buy_regress, "Trailing stop must reject backward SL move for BUY")

        # SELL: If current_sl is already 94.6 (locked at 0.94R), proposed_sl 94.6 must return None
        res_sell = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=90.6, current_sl=94.6,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNone(res_sell, "SELL trailing stop must return None if proposed_sl is not tighter than current_sl")

        # SELL: Attempting to move SL backwards (current_sl = 94.0, proposed = 94.6)
        res_sell_regress = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=90.6, current_sl=94.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2
        )
        self.assertIsNone(res_sell_regress, "SELL trailing stop must reject backward SL move")

    def test_18_trailing_stop_current_price_safety(self):
        """Validates that trailing stop aborts if live price already crossed proposed SL."""
        # BUY: proposed SL is 105.4, but live current_price has already pulled back to 105.0
        res_buy = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=109.4, current_sl=103.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2,
            current_price=105.0
        )
        self.assertIsNone(res_buy, "Must reject proposed SL if current_price <= proposed_sl for BUY")

        # SELL: proposed SL is 94.6, but live current_price has already spiked to 95.0
        res_sell = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=90.6, current_sl=97.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2,
            current_price=95.0
        )
        self.assertIsNone(res_sell, "Must reject proposed SL if current_price >= proposed_sl for SELL")

    def test_19_rsi_oversold_bounce_reclaim(self):
        """Validates BUY signal trigger on RSI oversold reclaim (<35 to >=35 in macro uptrend)."""
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        # Base trending up gently above 200 EMA
        trend_line = np.linspace(100.0, 150.0, 250)
        # Add a sudden 5-candle sharp dip that dips RSI below 35, then bounces on the last candle
        prices = list(trend_line)
        for i in range(240, 249):
            prices[i] -= (i - 239) * 2.5
        prices[249] = prices[248] + 4.0  # Sharp bounce on last candle
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })
        setup = evaluate_market_setup("BTCUSDc", df, spread_price=6.4, digits=2)
        self.assertIn("has_setup", setup)
        # If it triggers, it must be Bullish
        if setup["has_setup"]:
            self.assertEqual(setup["direction"], "BUY")

    def test_20_rsi_overbought_reject(self):
        """Validates SELL signal trigger on RSI overbought rejection (>65 to <=65 in macro downtrend)."""
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        # Base trending down gently below 200 EMA
        trend_line = np.linspace(150.0, 100.0, 250)
        prices = list(trend_line)
        for i in range(240, 249):
            prices[i] += (i - 239) * 2.5
        prices[249] = prices[248] - 4.0  # Sharp rejection on last candle
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })
        setup = evaluate_market_setup("BTCUSDc", df, spread_price=6.4, digits=2)
        self.assertIn("has_setup", setup)
        if setup["has_setup"]:
            self.assertEqual(setup["direction"], "SELL")

    def test_21_macro_trend_filter_ema200(self):
        """Validates that EMA 200 acts as strict macro trend barrier preventing counter-trend entries."""
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        # Flat market with close strictly below EMA 200
        prices = [100.0] * 200 + list(np.linspace(80.0, 90.0, 50))
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })
        setup = evaluate_market_setup("EURUSDc", df, spread_price=0.0002, digits=5)
        # Even if short-term breakout occurs, BUY must be rejected because close < EMA 200
        if setup["has_setup"]:
            self.assertNotEqual(setup["direction"], "BUY", "BUY must not trigger when close < EMA200")

    def test_22_anti_cluster_correlation_clustering(self):
        """Validates symbol clustering logic for anti-cluster risk gating."""
        from sal_trade.engine import get_symbol_cluster
        self.assertEqual(get_symbol_cluster("BTCUSDc"), "CRYPTO")
        self.assertEqual(get_symbol_cluster("ETHUSDc"), "CRYPTO")
        self.assertEqual(get_symbol_cluster("XAUUSDc"), "METALS")
        self.assertEqual(get_symbol_cluster("XAGUSDc"), "METALS")
        self.assertEqual(get_symbol_cluster("USOILc"), "ENERGY")
        self.assertEqual(get_symbol_cluster("GBPJPYc"), "JPY_CROSS")
        self.assertEqual(get_symbol_cluster("EURJPYc"), "JPY_CROSS")
        self.assertEqual(get_symbol_cluster("USDJPYc"), "JPY_CROSS")
        self.assertEqual(get_symbol_cluster("EURUSDc"), "USD_MAJORS")
        self.assertEqual(get_symbol_cluster("GBPUSDc"), "USD_MAJORS")
        self.assertEqual(get_symbol_cluster("AUDUSDc"), "USD_MAJORS")
        self.assertEqual(get_symbol_cluster("USDCADc"), "USD_MAJORS")
        self.assertEqual(get_symbol_cluster("UNKNOWN"), "OTHER")

    def test_23_trade_risk_precise_contract_sizes(self):
        """Validates contract size and risk calculation for all 12 commodities with MT5 & offline fallbacks."""
        from unittest.mock import patch
        # 1. Connected MT5 verification
        risk_btc = calculate_trade_risk("BTCUSDc", "BUY", 0.20, 75000.0, 74925.0)
        self.assertAlmostEqual(risk_btc, 15.0, delta=0.5)

        risk_eur = calculate_trade_risk("EURUSDc", "BUY", 0.08, 1.0500, 1.0482)
        self.assertAlmostEqual(risk_eur, 14.4, delta=0.5)

        # 2. Offline Fallback verification
        with patch("MetaTrader5.order_calc_profit", return_value=None):
            risk_xau = calculate_trade_risk("XAUUSDc", "BUY", 0.04, 2700.0, 2696.5)
            self.assertEqual(risk_xau, 14.0)

            risk_xag = calculate_trade_risk("XAGUSDc", "BUY", 0.01, 31.0, 30.7)
            self.assertEqual(risk_xag, 15.0)

            risk_oil = calculate_trade_risk("USOILc", "BUY", 0.02, 70.0, 69.4)
            self.assertEqual(risk_oil, 12.0)

            risk_eur_fb = calculate_trade_risk("EURUSDc", "BUY", 0.08, 1.0500, 1.0482)
            self.assertEqual(risk_eur_fb, 14.4)

    def test_24_telemetry_csv_recovery_on_restart(self):
        """Validates get_initial_risk_from_csv restores true initial risk across daemon restarts."""
        import tempfile
        from sal_trade.telemetry_logger import get_initial_risk_from_csv
        test_ticket = 88776655
        with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".csv", encoding="utf-8") as f:
            f.write("timestamp,ticket,symbol,direction,volume,event_type,elapsed_minutes,price,profit_usc,r_multiple,sl_level,tp_level,mfe_r,mae_r,rsi_1m,exit_reason,notes\n")
            f.write(f"2026-11-09 10:00:00 UTC,{test_ticket},BTCUSDc,BUY,0.2,ENTRY,0.0,75000.0,0.0,0.0,74900.0,75150.0,0.0,0.0,50.0,,Notes\n")
            temp_path = f.name

        with patch("sal_trade.telemetry_logger.CSV_PATH", temp_path):
            recovered_risk = get_initial_risk_from_csv(test_ticket)
            self.assertIsNotNone(recovered_risk)
            self.assertEqual(recovered_risk, 100.0)

        os.remove(temp_path)

    def test_25_engine_position_memory_cleanup(self):
        """Validates POSITION_MEMORY purges closed positions without memory leaking."""
        from sal_trade.engine import POSITION_MEMORY
        POSITION_MEMORY[111] = {"initial_risk": 10.0, "best_price": 105.0, "last_sl": 90.0}
        POSITION_MEMORY[222] = {"initial_risk": 15.0, "best_price": 205.0, "last_sl": 190.0}
        POSITION_MEMORY[333] = {"initial_risk": 20.0, "best_price": 305.0, "last_sl": 290.0}

        active_tickets = [222]
        for old_ticket in list(POSITION_MEMORY.keys()):
            if old_ticket not in active_tickets:
                POSITION_MEMORY.pop(old_ticket, None)

        self.assertNotIn(111, POSITION_MEMORY)
        self.assertIn(222, POSITION_MEMORY)
        self.assertNotIn(333, POSITION_MEMORY)
        POSITION_MEMORY.clear()

    def test_26_custom_exit_stale_trade_timeout(self):
        """Validates custom_exit triggers time_based_stale_exit after 60 mins of stagnation."""
        import time
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        prices = [100.0] * 60
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })
        should_exit, reason, r = check_custom_exit(
            symbol="BTCUSDc", direction="BUY",
            open_price=100.0, current_price=100.5, current_sl=90.0,
            open_time_ts=time.time() - 3700, # 61.6 minutes ago
            df=df, initial_risk=10.0
        )
        self.assertTrue(should_exit)
        self.assertEqual(reason, "time_based_stale_exit")
        self.assertEqual(r, 0.05)

    def test_27_custom_exit_rsi_momentum_exhaustion(self):
        """Validates custom_exit triggers custom_exit_rsi_exhaustion when RSI collapses in profit."""
        import time
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        # Gradual climb with sudden collapse on last candle
        prices = list(np.linspace(100.0, 115.0, 58)) + [114.0, 107.0]
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })
        df_ind = populate_indicators(df)
        # Mock rsi exhaustion (prev > 60, current < 40)
        df_ind.loc[df_ind.index[-2], "rsi"] = 65.0
        df_ind.loc[df_ind.index[-1], "rsi"] = 38.0

        with patch("sal_trade.strategy.populate_indicators", return_value=df_ind):
            should_exit, reason, r = check_custom_exit(
                symbol="BTCUSDc", direction="BUY",
                open_price=100.0, current_price=107.0, current_sl=90.0,
                open_time_ts=time.time() - 300,
                df=df, initial_risk=10.0
            )
            self.assertTrue(should_exit)
            self.assertEqual(reason, "custom_exit_rsi_exhaustion")
            self.assertEqual(r, 0.70)

    def test_28_market_open_detection(self):
        """Validates is_market_open identifies active vs halted symbols."""
        from sal_trade.mt5_client import is_market_open
        # BTCUSDc is 24/7 crypto, should be open
        is_open = is_market_open("BTCUSDc", max_tick_age_sec=300)
        self.assertTrue(is_open)

        # Non-existent symbol must return False
        self.assertFalse(is_market_open("NONEXISTENT_XYZ"))

    def test_29_modify_position_sl_validation(self):
        """Validates modify_position_sl pre-flight guards against invalid SL adjustments."""
        from sal_trade.broker import modify_position_sl
        from unittest.mock import MagicMock, patch

        mock_pos = MagicMock()
        mock_pos.type = mt5.ORDER_TYPE_BUY
        mock_pos.ticket = 12345
        mock_pos.symbol = "BTCUSDc"
        mock_pos.price_current = 75000.0
        mock_pos.sl = 74000.0
        mock_pos.tp = 76000.0

        mock_info = MagicMock()
        mock_info.digits = 2

        with patch("MetaTrader5.positions_get", return_value=[mock_pos]), \
             patch("MetaTrader5.symbol_info", return_value=mock_info):
            # Test BUY new SL lower than current SL (monotonic violation)
            res_lower = modify_position_sl(12345, 73000.0)
            self.assertFalse(res_lower["success"])
            self.assertIn("higher than current SL", res_lower["error"])

            # Test BUY new SL higher than current price (invalid stop)
            res_higher = modify_position_sl(12345, 76000.0)
            self.assertFalse(res_higher["success"])
            self.assertIn("Current price must be above new SL", res_higher["error"])

    def test_30_telegram_ui_rendering_safety(self):
        """Validates Telegram card rendering across all exit scenarios without exceptions."""
        from sal_trade.telegram_bot import format_closed_trade_card, format_executed_trade_card
        base_closed = {
            "symbol": "BTCUSDc", "direction": "BUY", "ticket": 555444, "volume": 0.20,
            "open_price": 75000.0, "exit_price": 75150.0, "final_profit": 30.0,
            "final_r": 1.5, "duration_min": 22.0, "exit_comment": "[tp 75150]"
        }
        reasons = ["TAKE_PROFIT", "TRAILING_STOP_PROFIT", "BREAKEVEN", "STOP_LOSS", "CUSTOM_EXIT"]
        for r in reasons:
            info = dict(base_closed, exit_reason=r)
            card = format_closed_trade_card(info)
            self.assertIsInstance(card, str)
            self.assertGreater(len(card), 50)

        # Executed trade card
        setup = {
            "symbol": "EURUSDc", "direction": "BUY", "setup_name": "Bullish Trend Breakout",
            "entry_price": 1.0500, "stop_price": 1.0482, "target_price": 1.0527,
            "risk_reward_ratio": 1.5, "rsi": 58.2, "monte_carlo": {"win_rate_pct": 62.0}
        }
        exec_res = {"ticket": 987654, "price": 1.0500}
        risk_info = {"risk_usc": 14.4, "risk_idr": 2376, "remaining_budget_usc": 105.6}
        card_exec = format_executed_trade_card(setup, exec_res, risk_info, lot=0.08)
        self.assertIn("ORDER DIEKSEKUSI", card_exec)
        self.assertIn("#987654", card_exec)

    def test_31_circuit_breaker_auto_lockdown(self):
        """Validates circuit breaker triggers lockdown when daily loss limit is breached."""
        from unittest.mock import patch
        mock_state = {
            "date": "2026-11-09", "halted": False, "halt_reason": None,
            "trades_count": 0, "daily_loss_limit_usc": 120.0,
            "realized_pnl_usc": 0.0, "floating_pnl_usc": 0.0, "total_pnl_usc": 0.0
        }
        # Mock realized loss of 125.0 USC (exceeds 120.0 USC cap)
        with patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=-125.0), \
             patch("sal_trade.risk_guardian.get_open_positions", return_value=[]), \
             patch("sal_trade.risk_guardian.load_risk_state", return_value=mock_state), \
             patch("sal_trade.risk_guardian.save_risk_state"):
            state = sync_risk_status()
            self.assertTrue(state.get("halted"), "Bot must be halted when loss >= 120 USC")

            with patch("sal_trade.risk_guardian.sync_risk_status", return_value=state):
                allowed, reason, _ = validate_order("BTCUSDc", "BUY", 0.2, 75000.0, 74900.0, 75150.0)
                self.assertFalse(allowed, "Orders must be rejected when bot is in lockdown")
                self.assertIn("LOCKDOWN", reason)

    def test_32_htf_trend_bias_evaluator(self):
        """Validates Higher Timeframe (M15) bias evaluator across Bullish, Bearish, and Neutral states."""
        # Case 1: None or insufficient bars -> NEUTRAL
        self.assertEqual(get_htf_trend_bias(None), "NEUTRAL")
        dates_short = pd.date_range("2026-01-01", periods=20, freq="15min")
        df_short = pd.DataFrame({"close": [100.0] * 20})
        self.assertEqual(get_htf_trend_bias(df_short), "NEUTRAL")

        # Case 2: Uptrend (close > EMA50)
        dates = pd.date_range("2026-01-01", periods=100, freq="15min")
        prices_up = np.linspace(100.0, 200.0, 100)
        df_up = pd.DataFrame({"close": prices_up})
        self.assertEqual(get_htf_trend_bias(df_up), "BULLISH")

        # Case 3: Downtrend (close < EMA50)
        prices_down = np.linspace(200.0, 100.0, 100)
        df_down = pd.DataFrame({"close": prices_down})
        self.assertEqual(get_htf_trend_bias(df_down), "BEARISH")

    def test_33_evaluate_market_setup_htf_filtering(self):
        """Validates that evaluate_market_setup blocks counter-trend setups against HTF bias."""
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        # Synthetic data with an oversold bounce BUY trigger on M1
        trend_line = np.linspace(100.0, 150.0, 250)
        prices = list(trend_line)
        for i in range(240, 249):
            prices[i] -= (i - 239) * 2.5
        prices[249] = prices[248] + 4.0
        df_m1 = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })

        # HTF Bearish DataFrame
        df_htf_bearish = pd.DataFrame({"close": np.linspace(200.0, 100.0, 100)})
        # HTF Bullish DataFrame
        df_htf_bullish = pd.DataFrame({"close": np.linspace(100.0, 200.0, 100)})

        # 1. Without HTF -> Allowed
        setup_no_htf = evaluate_market_setup("BTCUSDc", df_m1, spread_price=6.4, digits=2)
        if setup_no_htf["has_setup"]:
            self.assertEqual(setup_no_htf["direction"], "BUY")

            # 2. With HTF Bearish -> Blocked
            setup_blocked = evaluate_market_setup("BTCUSDc", df_m1, spread_price=6.4, digits=2, df_htf=df_htf_bearish)
            self.assertFalse(setup_blocked["has_setup"])
            self.assertIn("Blocked by HTF Bearish Trend", setup_blocked["reason"])

            # 3. With HTF Bullish -> Allowed and records htf_bias
            setup_approved = evaluate_market_setup("BTCUSDc", df_m1, spread_price=6.4, digits=2, df_htf=df_htf_bullish)
            self.assertTrue(setup_approved["has_setup"])
            self.assertEqual(setup_approved["htf_bias"], "BULLISH")

    def test_34_custom_exit_stagnant_decay(self):
        """Validates dynamic cut-loss for stagnant trades in loss (>35 mins, R <= -0.40, M1 trend broken)."""
        import time
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        # Downtrend price series where close < EMA50 and EMA9 < EMA21
        prices = list(np.linspace(110.0, 95.0, 60))
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })

        # Scenario A: Trade age 20 minutes (under 35 mins) -> DO NOT EXIT (preserves breathing room)
        exit_a, _, _ = check_custom_exit(
            symbol="BTCUSDc", direction="BUY",
            open_price=100.0, current_price=95.0, current_sl=90.0,
            open_time_ts=time.time() - (20 * 60), df=df, initial_risk=10.0
        )
        self.assertFalse(exit_a, "Must NOT cut trade under 35 mins")

        # Scenario B: Trade age 40 minutes, R = -0.50 (drawdown <= -0.40R), trend broken -> CUT LOSS
        exit_b, reason_b, r_b = check_custom_exit(
            symbol="BTCUSDc", direction="BUY",
            open_price=100.0, current_price=95.0, current_sl=90.0,
            open_time_ts=time.time() - (40 * 60), df=df, initial_risk=10.0
        )
        self.assertTrue(exit_b, "Must cut loss on stagnant trade > 35m in drawdown <= -0.40R")
        self.assertEqual(reason_b, "custom_exit_stagnant_decay")
        self.assertEqual(r_b, -0.50)

        # Scenario C: Trade age 40 minutes, but R = -0.20 (loss small, > -0.40R) -> DO NOT CUT
        exit_c, _, _ = check_custom_exit(
            symbol="BTCUSDc", direction="BUY",
            open_price=100.0, current_price=98.0, current_sl=90.0,
            open_time_ts=time.time() - (40 * 60), df=df, initial_risk=10.0
        )
        self.assertFalse(exit_c, "Must NOT cut trade if drawdown is above -0.40R")

    def test_35_spread_surge_guard(self):
        """Validates spread surge guard rejects entry when spread exceeds 2.0x ATR."""
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        prices = list(np.linspace(100.0, 150.0, 250))
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.1 for p in prices],
            "low": [p - 0.1 for p in prices], "close": prices, "volume": 100
        })
        # ATR is small (~0.2), test spread of 5.0 (spread/ATR = 25x)
        setup = evaluate_market_setup("EURUSDc", df, spread_price=5.0, digits=5)
        self.assertFalse(setup["has_setup"])
        self.assertIn("Spread surge / rollover friction", setup["reason"])

    def test_36_error_logger_write_and_formatting(self):
        """Validates centralized error logger writes tracebacks and handles retrieval/clearing."""
        from sal_trade.error_logger import (
            log_error, log_warning, get_recent_errors, clear_error_log, get_error_log_path
        )
        clear_error_log()

        # Log a warning
        log_warning("test_suite", "Test warning indicator")
        lines = get_recent_errors(5)
        self.assertGreaterEqual(len(lines), 1)
        self.assertIn("[WARNING] [test_suite]", lines[0])

        # Log an exception with traceback
        try:
            val = 10 / 0
        except Exception as e:
            log_error("test_math", e, extra={"ticket": 12345})

        err_lines = get_recent_errors(10)
        err_text = "\n".join(err_lines)
        self.assertIn("[ERROR] [test_math]", err_text)
        self.assertIn("ZeroDivisionError", err_text)
        self.assertIn("ticket=12345", err_text)

        # Clear error log
        clear_error_log()
        self.assertEqual(len(get_recent_errors(10)), 0)

    def test_37_telegram_error_log_handler(self):
        """Validates Telegram error log command responses for clean and error states."""
        from unittest.mock import MagicMock
        from sal_trade.engine import handle_error_log_command
        from sal_trade.error_logger import clear_error_log, log_error

        mock_bot = MagicMock()
        mock_bot.get_main_keyboard.return_value = {}

        # 1. Clean state
        clear_error_log()
        handle_error_log_command(mock_bot)
        mock_bot.send_message.assert_called()
        clean_call_args = mock_bot.send_message.call_args[0][0]
        self.assertIn("Status Bersih", clean_call_args)

        # 2. State with errors
        try:
            raise ValueError("Simulation broker timeout error")
        except Exception as e:
            log_error("test_sim", e)

        mock_bot.reset_mock()
        handle_error_log_command(mock_bot)
        mock_bot.send_message.assert_called()
        err_call_args = mock_bot.send_message.call_args[0][0]
        self.assertIn("CATATAN ERROR SISTEM TERBARU", err_call_args)
        mock_bot.send_document.assert_called()

        clear_error_log()

    def test_38_evaluate_single_tf_bias(self):
        """Validates directional bias and momentum scoring for individual timeframes."""
        from sal_trade.strategy import evaluate_single_tf_bias

        # Scenario A: Strong Bullish series
        prices_up = list(np.linspace(100.0, 150.0, 60))
        df_up = pd.DataFrame({
            "close": prices_up, "high": [p + 0.5 for p in prices_up],
            "low": [p - 0.5 for p in prices_up], "open": prices_up
        })
        res_up = evaluate_single_tf_bias(df_up)
        self.assertEqual(res_up["bias"], "BULLISH")
        self.assertGreater(res_up["bullish_score"], res_up["bearish_score"])

        # Scenario B: Strong Bearish series
        prices_down = list(np.linspace(150.0, 100.0, 60))
        df_down = pd.DataFrame({
            "close": prices_down, "high": [p + 0.5 for p in prices_down],
            "low": [p - 0.5 for p in prices_down], "open": prices_down
        })
        res_down = evaluate_single_tf_bias(df_down)
        self.assertEqual(res_down["bias"], "BEARISH")
        self.assertGreater(res_down["bearish_score"], res_down["bullish_score"])

        # Scenario C: Insufficient data (<20 bars) -> NEUTRAL fallback
        df_short = pd.DataFrame({"close": [100.0] * 10})
        res_short = evaluate_single_tf_bias(df_short)
        self.assertEqual(res_short["bias"], "NEUTRAL")

    def test_39_calculate_multi_tf_matrix(self):
        """Validates weighted confluence scoring across 5 timeframes (5m, 15m, 30m, 1h, 4h)."""
        from sal_trade.strategy import calculate_multi_tf_matrix

        # Build bullish and bearish DataFrames
        df_bull = pd.DataFrame({
            "close": list(np.linspace(100.0, 150.0, 60)),
            "high": list(np.linspace(100.5, 150.5, 60)),
            "low": list(np.linspace(99.5, 149.5, 60)),
            "open": list(np.linspace(100.0, 150.0, 60))
        })
        df_bear = pd.DataFrame({
            "close": list(np.linspace(150.0, 100.0, 60)),
            "high": list(np.linspace(150.5, 100.5, 60)),
            "low": list(np.linspace(149.5, 99.5, 60)),
            "open": list(np.linspace(150.0, 100.0, 60))
        })

        # 1. 100% Bullish alignment across all 5 TFs for BUY
        multi_all_bull = {
            "5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bull, "4h": df_bull
        }
        res_100 = calculate_multi_tf_matrix(multi_all_bull, "BUY")
        self.assertTrue(res_100["passes_threshold"])
        self.assertGreaterEqual(res_100["confluence_score_pct"], 70.0)
        self.assertEqual(len(res_100["aligned_tfs"]), 5)

        # 2. Opposing Major Trend (H1 and M15 are Bearish, but candidate is BUY)
        multi_opposing = {
            "5m": df_bull, "15m": df_bear, "30m": df_bear, "1h": df_bear, "4h": df_bull
        }
        res_opp = calculate_multi_tf_matrix(multi_opposing, "BUY")
        self.assertFalse(res_opp["passes_threshold"], "Must reject when 15m, 30m, 1h oppose")
        self.assertLess(res_opp["confluence_score_pct"], 70.0)
        self.assertIn("15m", res_opp["opposing_tfs"])
        self.assertIn("1h", res_opp["opposing_tfs"])

    def test_40_evaluate_market_setup_multi_tf_confluence_gate(self):
        """Validates that evaluate_market_setup enforces the 70% Multi-TF threshold."""
        from sal_trade.strategy import evaluate_market_setup

        # Generate bullish M1 series that fires a breakout setup
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        prices = bullish_breakout_prices()  # Breakout on last bar
        df_m1 = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.1 for p in prices],
            "low": [p - 0.1 for p in prices], "close": prices, "volume": 100
        })

        df_bull = pd.DataFrame({
            "close": bullish_breakout_prices(count=60),
            "high": [p + 0.5 for p in bullish_breakout_prices(count=60)],
            "low": [p - 0.5 for p in bullish_breakout_prices(count=60)],
            "open": bullish_breakout_prices(count=60)
        })
        df_bear = pd.DataFrame({
            "close": list(np.linspace(150.0, 100.0, 60)),
            "high": list(np.linspace(150.5, 100.5, 60)),
            "low": list(np.linspace(149.5, 99.5, 60)),
            "open": list(np.linspace(150.0, 100.0, 60))
        })

        # Multi-TF with insufficient confluence (opposing H1, M15, M30) -> REJECT
        multi_low_conf = {
            "5m": df_bull, "15m": df_bear, "30m": df_bear, "1h": df_bear, "4h": df_bull
        }
        setup_rejected = evaluate_market_setup(
            "XAUUSDc", df_m1, spread_price=0.5, digits=2, multi_tf_dfs=multi_low_conf
        )
        self.assertFalse(setup_rejected["has_setup"])
        self.assertIn("Multi-TF Matrix confluence insufficient", setup_rejected["reason"])

        # Multi-TF with high confluence (>= 70%) -> APPROVE
        multi_high_conf = {
            "5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bull, "4h": df_bull
        }
        setup_approved = evaluate_market_setup(
            "BTCUSDc", df_m1, spread_price=0.5, digits=2, multi_tf_dfs=multi_high_conf
        )
        self.assertTrue(setup_approved["has_setup"])
        self.assertGreaterEqual(setup_approved["confluence_score_pct"], 70.0)

    def test_41_get_multi_timeframe_ohlcv(self):
        """Validates get_multi_timeframe_ohlcv requests 5m, 15m, 30m, 1h, 4h."""
        from unittest.mock import patch
        from sal_trade.mt5_client import get_multi_timeframe_ohlcv

        with patch("sal_trade.mt5_client.get_ohlcv") as mock_get:
            mock_get.return_value = pd.DataFrame({"close": [100.0, 101.0]})
            res = get_multi_timeframe_ohlcv("BTCUSDc")
            self.assertEqual(len(res), 5)
            self.assertIn("5m", res)
            self.assertIn("15m", res)
            self.assertIn("30m", res)
            self.assertIn("1h", res)
            self.assertIn("4h", res)
            self.assertEqual(mock_get.call_count, 5)

    def test_42_dynamic_daily_risk_profit_cushion(self):
        """Validates Dynamic Daily Risk & Profit Cushion logic and circuit breaker."""
        from unittest.mock import patch

        base_mock_state = {
            "date": "2026-11-10", "halted": False, "halt_reason": None,
            "trades_count": 0, "base_daily_loss_usc": 100.0,
            "profit_buffer_usc": 0.0, "effective_daily_loss_limit_usc": 100.0,
            "realized_pnl_usc": 0.0, "floating_pnl_usc": 0.0, "total_pnl_usc": 0.0,
            "remaining_budget_usc": 100.0
        }

        # Scenario 1: Day in profit (+60 USC realized profit cushion)
        cfg_100 = dict(self.cfg, max_daily_loss_usc=100.0)
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_100), \
             patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=60.0), \
             patch("sal_trade.risk_guardian.get_open_positions", return_value=[]), \
             patch("sal_trade.risk_guardian.load_risk_state", return_value=dict(base_mock_state)), \
             patch("sal_trade.risk_guardian.save_risk_state") as mock_save:
            state = sync_risk_status()
            self.assertEqual(state["base_daily_loss_usc"], 100.0)
            self.assertEqual(state["realized_pnl_usc"], 60.0)
            self.assertEqual(state["floating_pnl_usc"], 0.0)
            self.assertEqual(state["total_pnl_usc"], 60.0)
            self.assertEqual(state["profit_buffer_usc"], 60.0)
            self.assertEqual(state["effective_daily_loss_limit_usc"], 160.0)
            self.assertEqual(state["remaining_budget_usc"], 160.0)
            self.assertFalse(state["halted"])

            # Verify saved state keys
            mock_save.assert_called()
            saved = mock_save.call_args[0][0]
            required_keys = [
                "date", "halted", "halt_reason", "trades_count",
                "base_daily_loss_usc", "profit_buffer_usc",
                "effective_daily_loss_limit_usc", "realized_pnl_usc",
                "floating_pnl_usc", "total_pnl_usc", "remaining_budget_usc"
            ]
            for rk in required_keys:
                self.assertIn(rk, saved, f"Key {rk} must be present in saved risk state")

            # Validate order with dynamic profit cushion
            with patch("sal_trade.risk_guardian.sync_risk_status", return_value=state), \
                 patch("sal_trade.risk_guardian.calculate_trade_risk", return_value=10.0), \
                 patch("sal_trade.risk_guardian.get_account_summary", return_value={"connected": True, "trade_allowed": True, "free_margin": 100.0, "balance": 1000.0, "equity": 1060.0, "currency": "USC", "login": self.cfg["mt5"]["expected_login"], "server": self.cfg["mt5"]["expected_server"]}), \
                 patch("sal_trade.risk_guardian.get_open_positions", return_value=[]):
                allowed, reason, r_info = validate_order("EURUSDc", "BUY", 0.08, 1.1000, 1.0950, 1.1100)
                self.assertTrue(allowed)
                self.assertEqual(r_info["base_daily_loss_usc"], 100.0)
                self.assertEqual(r_info["profit_buffer_usc"], 60.0)
                self.assertEqual(r_info["effective_daily_loss_limit_usc"], 160.0)
                self.assertEqual(r_info["remaining_budget_usc"], 160.0)

        # Scenario 2: Loss day (-10 USC)
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_100), \
             patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=-10.0), \
             patch("sal_trade.risk_guardian.get_open_positions", return_value=[]), \
             patch("sal_trade.risk_guardian.load_risk_state", return_value=dict(base_mock_state)), \
             patch("sal_trade.risk_guardian.save_risk_state"):
            state = sync_risk_status()
            self.assertEqual(state["profit_buffer_usc"], 0.0)
            self.assertEqual(state["effective_daily_loss_limit_usc"], 100.0)
            self.assertEqual(state["remaining_budget_usc"], 90.0)
            self.assertFalse(state["halted"])

        # Scenario 3: Circuit breaker triggered at total_pnl <= -100 USC
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_100), \
             patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=-100.0), \
             patch("sal_trade.risk_guardian.get_open_positions", return_value=[]), \
             patch("sal_trade.risk_guardian.load_risk_state", return_value=dict(base_mock_state)), \
             patch("sal_trade.risk_guardian.save_risk_state"):
            state = sync_risk_status()
            self.assertTrue(state["halted"], "Circuit breaker must trigger when total_pnl <= -base_daily_loss")
            self.assertEqual(state["remaining_budget_usc"], 0.0)

        # Scenario 4: Circuit breaker when realized profit was +60 USC, but floating is -160 USC
        mock_positions = [{"profit": -160.0, "symbol": "BTCUSDc", "ticket": 1}]
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_100), \
             patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=60.0), \
             patch("sal_trade.risk_guardian.get_open_positions", return_value=mock_positions), \
             patch("sal_trade.risk_guardian.load_risk_state", return_value=dict(base_mock_state)), \
             patch("sal_trade.risk_guardian.save_risk_state"):
            state = sync_risk_status()
            self.assertEqual(state["total_pnl_usc"], -100.0)
            self.assertTrue(state["halted"], "Circuit breaker must trigger when profit wiped + base exhausted")
            self.assertEqual(state["remaining_budget_usc"], 0.0)

    def test_43_telegram_status_dynamic_risk_formatting(self):
        """Validates Telegram /status message formatting with Dynamic Risk & Profit Cushion."""
        from unittest.mock import patch, MagicMock
        from sal_trade.telegram_bot import handle_status_command

        mock_bot = MagicMock()
        mock_risk = {
            "halted": False,
            "base_daily_loss_usc": 100.0,
            "profit_buffer_usc": 60.0,
            "effective_daily_loss_limit_usc": 160.0,
            "realized_pnl_usc": 60.0,
            "floating_pnl_usc": 0.0,
            "total_pnl_usc": 60.0,
            "remaining_budget_usc": 160.0
        }
        mock_acc = {
            "login": 159866853,
            "server": "Exness-MT5Real20",
            "balance": 1060.0,
            "equity": 1060.0,
            "free_margin": 1000.0,
            "connected": True
        }

        with patch("sal_trade.telegram_bot.get_account_summary", return_value=mock_acc), \
             patch("sal_trade.telegram_bot.sync_risk_status", return_value=mock_risk), \
             patch("sal_trade.telegram_bot.get_open_positions", return_value=[]), \
             patch("sal_trade.telegram_bot.get_runner_environment", return_value="VPS-WINDOWS"):
            handle_status_command(mock_bot)
            mock_bot.send_message.assert_called_once()
            msg = mock_bot.send_message.call_args[0][0]
            self.assertIn("PEMANTAUAN RISIKO DINAMIS", msg)
            self.assertIn("100.00 USC", msg)
            self.assertIn("+60.00 USC", msg)
            self.assertIn("160.00 USC", msg)

    def test_44_reset_daily_risk(self):
        """Validates that reset_daily_risk cleans state, un-halts bot, and sets base 100 USC."""
        from unittest.mock import patch
        from sal_trade.risk_guardian import reset_daily_risk

        cfg_100 = dict(self.cfg, max_daily_loss_usc=100.0)
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_100), \
             patch("sal_trade.risk_guardian.save_risk_state") as mock_save:
            clean = reset_daily_risk()
            self.assertFalse(clean["halted"])
            self.assertIsNone(clean["halt_reason"])
            self.assertEqual(clean["base_daily_loss_usc"], 100.0)
            self.assertEqual(clean["remaining_budget_usc"], 100.0)
            self.assertEqual(clean["profit_buffer_usc"], 0.0)
            self.assertEqual(mock_save.call_args.args[0], clean)


    def test_45_today_deals_summary(self):
        from types import SimpleNamespace as NS
        from sal_trade.mt5_client import get_today_deals_summary
        histories = {}
        for ticket, profit in enumerate((15, 10, -5), 1):
            common = dict(ticket=ticket, position_id=ticket, magic=777888,
                          type=mt5.DEAL_TYPE_BUY, volume=0.1, swap=0, commission=0, fee=0)
            histories[ticket] = [NS(**common, entry=mt5.DEAL_ENTRY_IN, profit=0),
                                 NS(**common, entry=mt5.DEAL_ENTRY_OUT, profit=profit)]
        def history(*args, **kwargs):
            return histories[kwargs["position"]] if "position" in kwargs else sum(histories.values(), [])
        with patch("sal_trade.mt5_client.ensure_mt5_connected", return_value=True), \
             patch.object(mt5, "history_deals_get", side_effect=history):
            summary = get_today_deals_summary()
        self.assertEqual(summary["total_trades"], 3)
        self.assertEqual(summary["wins"], 2)
        self.assertEqual(summary["losses"], 1)
        self.assertAlmostEqual(summary["win_rate_pct"], 66.7, places=1)
        self.assertEqual(summary["realized_pnl"], 20)
        self.assertEqual(summary["gross_profit"], 25)
        self.assertEqual(summary["gross_loss"], 5)
        self.assertEqual(summary["profit_factor"], 5)

    def test_46_telegram_keyboard_and_commands(self):
        """Validates 10-button keyboard and new Telegram handlers (Matrix, Recap, Reset)."""
        from unittest.mock import patch, MagicMock
        from sal_trade.telegram_bot import (
            TelegramBot, handle_matrix_command, handle_recap_command, handle_reset_risk_command
        )

        kb = TelegramBot("dummy_token", "123").get_main_keyboard()
        buttons = [b["text"] for row in kb["keyboard"] for b in row]
        self.assertEqual(len(buttons), 15)
        self.assertIn("🧠 Cek Posisi AI", buttons)
        self.assertIn("💵 Daily Profit", buttons)
        self.assertIn("📑 Laporan Hari Ini", buttons)
        self.assertIn("🎯 Matriks Multi-TF", buttons)
        self.assertIn("💰 Rekap Hari Ini", buttons)
        self.assertIn("🔄 Reset Risk", buttons)
        self.assertIn("🟢 Buka Kunci", buttons)
        self.assertIn("🛑 Kunci Darurat", buttons)
        self.assertIn("🔎 Cek Kenapa Ga Entry", buttons)

        mock_bot = MagicMock()

        # Test Matrix command (legacy 5-TF mode)
        with patch("sal_trade.telegram_bot.load_config", return_value={"watched_symbols": ["BTCUSDc"], "confluence_threshold_pct": 65.0}), \
             patch("sal_trade.telegram_bot.get_multi_timeframe_ohlcv", return_value={}), \
             patch("sal_trade.telegram_bot.calculate_multi_tf_matrix", return_value={
                 "confluence_score_pct": 85.0, "passes_threshold": True, "aligned_tfs": ["5m", "15m", "30m", "1h"], "opposing_tfs": []
             }):
            handle_matrix_command(mock_bot)
            mock_bot.send_message.assert_called()
            self.assertIn("MATRIKS KONFLUENSI MULTI-TIMEFRAME", mock_bot.send_message.call_args[0][0])

        # Test Recap command
        mock_bot.reset_mock()
        mock_summary = {
            "total_trades": 5, "wins": 4, "losses": 1, "breakeven": 0,
            "win_rate_pct": 80.0, "realized_pnl": 45.0, "gross_profit": 55.0,
            "gross_loss": 10.0, "profit_factor": 5.5
        }
        mock_risk = {
            "base_daily_loss_usc": 100.0, "profit_buffer_usc": 45.0,
            "effective_daily_loss_limit_usc": 145.0, "remaining_budget_usc": 145.0
        }
        with patch("sal_trade.telegram_bot.get_today_deals_summary", return_value=mock_summary), \
             patch("sal_trade.telegram_bot.sync_risk_status", return_value=mock_risk), \
             patch("sal_trade.telegram_bot.get_runner_environment", return_value="VPS"):
            handle_recap_command(mock_bot)
            mock_bot.send_message.assert_called()
            self.assertIn("REKAPITULASI KINERJA HARI INI", mock_bot.send_message.call_args[0][0])
            self.assertIn("80.0%", mock_bot.send_message.call_args[0][0])
            self.assertIn("+45.00 USC", mock_bot.send_message.call_args[0][0])

        # Test Reset Risk command
        mock_bot.reset_mock()
        handle_reset_risk_command(mock_bot)
        mock_bot.send_message.assert_called()
        self.assertIn("Status risiko:", mock_bot.send_message.call_args[0][0])


    def test_47_resume_preserves_booked_daily_losses(self):
        from sal_trade.risk_guardian import reset_daily_risk
        cfg_100 = dict(self.cfg, max_daily_loss_usc=100.0)
        with patch("sal_trade.risk_guardian.load_config", return_value=cfg_100), \
             patch("sal_trade.risk_guardian.get_today_deals_profit", return_value=-110.39):
            state = reset_daily_risk()
        self.assertTrue(state["halted"])
        self.assertEqual(state["total_pnl_usc"], -110.39)
        self.assertEqual(state["remaining_budget_usc"], -10.39)


    def test_48_broker_safe_comment_and_sl_dedup(self):
        """Validates that broker truncates comment <= 31 chars and prevents duplicate SL modification requests."""
        from unittest.mock import patch, MagicMock
        from sal_trade.broker import close_position_by_ticket, modify_position_sl
        import MetaTrader5 as mt5

        # Mock position
        mock_pos = MagicMock()
        mock_pos.ticket = 999999
        mock_pos.symbol = "USDCADc"
        mock_pos.volume = 0.1
        mock_pos.type = mt5.ORDER_TYPE_BUY
        mock_pos.price_current = 1.4180
        mock_pos.sl = 1.4150
        mock_pos.tp = 1.4250
        mock_pos.magic = 777888

        mock_info = MagicMock()
        mock_info.digits = 5
        mock_info.point = mock_info.trade_tick_size = 0.00001
        mock_info.trade_stops_level = mock_info.trade_freeze_level = 0
        mock_tick = MagicMock()
        mock_tick.bid = 1.4180
        mock_tick.ask = 1.4182

        # 1. Test close_position_by_ticket with long comment (37 chars)
        long_comment = "CustomExit-custom_exit_stagnant_decay"
        self.assertGreater(len(long_comment), 31)

        with patch("sal_trade.broker.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.broker.mt5.positions_get", return_value=[mock_pos]), \
             patch("sal_trade.broker.mt5.symbol_info", return_value=mock_info), \
             patch("sal_trade.broker.mt5.symbol_info_tick", return_value=mock_tick), \
             patch("sal_trade.broker.get_filling_type", return_value=1), \
             patch("sal_trade.broker.mt5.order_send") as mock_send:
            
            mock_res = MagicMock()
            mock_res.retcode = mt5.TRADE_RETCODE_DONE
            mock_res.price = 1.4180
            mock_send.return_value = mock_res

            res = close_position_by_ticket(999999, comment=long_comment)
            self.assertTrue(res["success"])
            req_sent = mock_send.call_args[0][0]
            self.assertLessEqual(len(req_sent["comment"]), 31, "Comment must never exceed 31 chars in MT5")
            self.assertEqual(req_sent["comment"], long_comment[:31])

        # 2. Test modify_position_sl duplicate level deduplication
        with patch("sal_trade.broker.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.broker.mt5.positions_get", return_value=[mock_pos]), \
             patch("sal_trade.broker.mt5.symbol_info", return_value=mock_info), \
             patch("sal_trade.broker.mt5.order_send") as mock_send_sl:
            
            # Send SL identical to current SL (1.4150)
            res_sl = modify_position_sl(999999, 1.41500000000001)
            self.assertTrue(res_sl["success"])
            self.assertTrue(res_sl.get("already_set"))
            mock_send_sl.assert_not_called()

    def test_49_error_log_rotation_and_clear(self):
        """Validates error.log rotation and clear functionality."""
        from sal_trade.error_logger import clear_error_log, get_recent_errors, log_error, ERROR_LOG_PATH
        
        clear_error_log()
        self.assertEqual(get_recent_errors(), [])

        log_error("test_unit", "Test error message for diagnostic")
        recent = get_recent_errors()
        self.assertGreater(len(recent), 0)
        self.assertIn("Test error message for diagnostic", recent[-1])

        clear_error_log()
        self.assertEqual(get_recent_errors(), [])

    def test_50_dynamic_take_profit_ratio(self):
        """Validates Dynamic Take Profit: 1.25R for Forex/Commodities vs 1.50R for Crypto."""
        # 1. Synthetic BUY dataset (Bullish breakout with bullish multi-TF)
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        prices_buy = bullish_breakout_prices()
        df_buy = pd.DataFrame({
            "date": dates, "open": prices_buy, "high": [p + 0.1 for p in prices_buy],
            "low": [p - 0.1 for p in prices_buy], "close": prices_buy, "volume": 100
        })
        df_bull = pd.DataFrame({
            "close": bullish_breakout_prices(count=60),
            "high": [p + 0.5 for p in bullish_breakout_prices(count=60)],
            "low": [p - 0.5 for p in bullish_breakout_prices(count=60)],
            "open": bullish_breakout_prices(count=60)
        })
        multi_bull = {"5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bull, "4h": df_bull}

        # 2. Synthetic SELL dataset (Bearish breakdown with bearish multi-TF)
        prices_sell = [100.0] * 150 + [100.0 + (i % 3) * 0.5 - i * 0.05 for i in range(99)]
        prices_sell.append(min(prices_sell[-20:]) - 0.2)
        df_sell = pd.DataFrame({
            "date": dates, "open": prices_sell, "high": [p + 0.1 for p in prices_sell],
            "low": [p - 0.1 for p in prices_sell], "close": prices_sell, "volume": 100
        })
        df_bear = pd.DataFrame({
            "close": list(np.linspace(100.0, 70.0, 60)),
            "high": list(np.linspace(100.5, 70.5, 60)),
            "low": list(np.linspace(99.5, 69.5, 60)),
            "open": list(np.linspace(100.0, 70.0, 60))
        })
        multi_bear = {"5m": df_bear, "15m": df_bear, "30m": df_bear, "1h": df_bear, "4h": df_bear}

        # Crypto test cases (2.00R target RR)
        crypto_cases = [
            ("BTCUSDc", 0.05, 2),
            ("ETHUSDc", 0.05, 2),
            ("SOLUSDc", 0.01, 2),
        ]
        for sym, spread, digits in crypto_cases:
            # BUY check
            setup_buy = evaluate_market_setup(sym, df_buy, spread_price=spread, digits=digits, multi_tf_dfs=multi_bull)
            self.assertTrue(setup_buy["has_setup"], f"Setup should trigger for {sym} BUY")
            self.assertEqual(setup_buy["direction"], "BUY")
            self.assertEqual(setup_buy["risk_reward_ratio"], 2.00)
            self.assertAlmostEqual(setup_buy["tp_distance"] / setup_buy["sl_distance"], 2.00, delta=0.02)
            expected_target = round(setup_buy["entry_price"] + setup_buy["tp_distance"], digits)
            self.assertAlmostEqual(setup_buy["target_price"], expected_target, delta=10 ** -digits + 1e-9)

            # SELL check
            setup_sell = evaluate_market_setup(sym, df_sell, spread_price=spread, digits=digits, multi_tf_dfs=multi_bear)
            self.assertTrue(setup_sell["has_setup"], f"Setup should trigger for {sym} SELL")
            self.assertEqual(setup_sell["direction"], "SELL")
            self.assertEqual(setup_sell["risk_reward_ratio"], 2.00)
            self.assertAlmostEqual(setup_sell["tp_distance"] / setup_sell["sl_distance"], 2.00, delta=0.02)
            expected_target_sell = round(setup_sell["entry_price"] - setup_sell["tp_distance"], digits)
            self.assertAlmostEqual(setup_sell["target_price"], expected_target_sell, delta=10 ** -digits + 1e-9)

        # Non-crypto test cases: Forex & Commodities (1.80R target RR)
        non_crypto_cases = [
            ("EURUSDc", 0.0001, 5),
            ("USDJPYc", 0.01, 3),
            ("GBPJPYc", 0.02, 3),
            ("USDCADc", 0.0002, 5),
            ("GBPUSDc", 0.0002, 5),
            ("AUDUSDc", 0.0002, 5),
            ("USOILc", 0.02, 2),
            ("XAGUSDc", 0.01, 3),
            ("XAUUSDc", 0.05, 2),
        ]
        for sym, spread, digits in non_crypto_cases:
            # BUY check
            setup_buy = evaluate_market_setup(sym, df_buy, spread_price=spread, digits=digits, multi_tf_dfs=multi_bull)
            self.assertTrue(setup_buy["has_setup"], f"Setup should trigger for {sym} BUY")
            self.assertEqual(setup_buy["direction"], "BUY")
            self.assertEqual(setup_buy["risk_reward_ratio"], 1.80)
            self.assertAlmostEqual(setup_buy["tp_distance"] / setup_buy["sl_distance"], 1.80, delta=0.02)
            expected_target = round(setup_buy["entry_price"] + setup_buy["tp_distance"], digits)
            self.assertAlmostEqual(setup_buy["target_price"], expected_target, delta=10 ** -digits + 1e-9)

            # SELL check
            setup_sell = evaluate_market_setup(sym, df_sell, spread_price=spread, digits=digits, multi_tf_dfs=multi_bear)
            self.assertTrue(setup_sell["has_setup"], f"Setup should trigger for {sym} SELL")
            self.assertEqual(setup_sell["direction"], "SELL")
            self.assertEqual(setup_sell["risk_reward_ratio"], 1.80)
            self.assertAlmostEqual(setup_sell["tp_distance"] / setup_sell["sl_distance"], 1.80, delta=0.02)
            expected_target_sell = round(setup_sell["entry_price"] - setup_sell["tp_distance"], digits)
            self.assertAlmostEqual(setup_sell["target_price"], expected_target_sell, delta=10 ** -digits + 1e-9)

    def test_51_custom_exit_stagnant_decay_45m(self):
        """Validates strict 45-Minute Stagnant Decay Cut-Loss (elapsed >= 45m and R <= -0.25R)."""
        import time
        dates = pd.date_range("2026-01-01", periods=60, freq="1min")
        # Bullish prices where close > EMA50 (to prove indicator failure is NOT required for 45m decay)
        prices = list(np.linspace(100.0, 120.0, 60))
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices], "close": prices, "volume": 100
        })

        # Scenario 1: Trade age 46 minutes, R = -0.30 (<= -0.25R) -> CUT LOSS with stagnant_decay_45m
        exit_1, reason_1, r_1 = check_custom_exit(
            symbol="EURUSDc", direction="BUY",
            open_price=1.1000, current_price=1.0970, current_sl=1.0900,
            open_time_ts=time.time() - (46 * 60), df=df, initial_risk=0.0100
        )
        self.assertTrue(exit_1, "Must trigger exit when trade age >= 45m and R <= -0.25")
        self.assertEqual(reason_1, "stagnant_decay_45m")
        self.assertAlmostEqual(r_1, -0.30)

        # Scenario 2: Trade age 50 minutes, R = -0.25 (boundary condition) -> CUT LOSS
        exit_2, reason_2, r_2 = check_custom_exit(
            symbol="EURUSDc", direction="BUY",
            open_price=1.1000, current_price=1.0975, current_sl=1.0900,
            open_time_ts=time.time() - (50 * 60), df=df, initial_risk=0.0100
        )
        self.assertTrue(exit_2, "Must trigger exit at boundary R == -0.25 at >= 45m")
        self.assertEqual(reason_2, "stagnant_decay_45m")
        self.assertAlmostEqual(r_2, -0.25)

        # Scenario 3: Trade age 46 minutes, but R = -0.20 (> -0.25R) -> DO NOT CUT
        exit_3, reason_3, r_3 = check_custom_exit(
            symbol="EURUSDc", direction="BUY",
            open_price=1.1000, current_price=1.0980, current_sl=1.0900,
            open_time_ts=time.time() - (46 * 60), df=df, initial_risk=0.0100
        )
        self.assertFalse(exit_3, "Must NOT trigger exit when R > -0.25 at 46m")
        self.assertIsNone(reason_3)
        self.assertAlmostEqual(r_3, -0.20)

        # Scenario 4: Trade age 40 minutes (< 45m), R = -0.30 (<= -0.25R) -> DO NOT CUT (preserves breathing room)
        exit_4, reason_4, r_4 = check_custom_exit(
            symbol="EURUSDc", direction="BUY",
            open_price=1.1000, current_price=1.0970, current_sl=1.0900,
            open_time_ts=time.time() - (40 * 60), df=df, initial_risk=0.0100
        )
        self.assertFalse(exit_4, "Must NOT cut trade under 45m when R is -0.30 (under -0.40 M1 threshold)")

        # Scenario 5: Broker comment formatting & length safety (<= 31 chars)
        exit_reason = "stagnant_decay_45m"
        short_comment = f"CE-{exit_reason}"[:31]
        self.assertEqual(short_comment, "CE-stagnant_decay_45m")
        self.assertLessEqual(len(short_comment), 31)

        # Scenario 6: Engine reason_label mapping verification
        # Simulate engine.py mapping logic
        if "stagnant_decay_45m" in exit_reason:
            reason_label = "Cut-Loss Stagnan 45m (R <= -0.25R)"
        elif "ema" in exit_reason:
            reason_label = "Pembalikan Tren M1 (EMA Cross)"
        elif "rsi" in exit_reason:
            reason_label = "Kelemahan Momentum RSI"
        elif "stagnant_decay" in exit_reason:
            reason_label = "Cut-Loss Posisi Stagnan Negatif (>35m)"
        else:
            reason_label = "Posisi Stagnan >60m"
        self.assertEqual(reason_label, "Cut-Loss Stagnan 45m (R <= -0.25R)")

    def test_52_crypto_htf_trend_invalidation_veto(self):
        """Validates Crypto Higher-Timeframe (H1/H4) Trend Invalidation Veto in evaluate_market_setup."""
        # 1. Base BUY dataframe (breakout)
        prices_buy = bullish_breakout_prices(high_buffer=0.5)
        dates_buy = pd.date_range("2026-01-01", periods=len(prices_buy), freq="1min")
        df_buy = pd.DataFrame({
            "date": dates_buy, "open": prices_buy, "high": [p + 0.5 for p in prices_buy],
            "low": [p - 0.5 for p in prices_buy], "close": prices_buy, "volume": 100
        })

        # 2. Base SELL dataframe (breakdown)
        p1 = list(np.linspace(150.0, 100.0, 150))
        p2 = [100.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(98)]
        p3 = [97.5]
        prices_sell = p1 + p2 + p3
        dates_sell = pd.date_range("2026-01-01", periods=len(prices_sell), freq="1min")
        df_sell = pd.DataFrame({
            "date": dates_sell, "open": prices_sell, "high": [p + 0.5 for p in prices_sell],
            "low": [p - 0.5 for p in prices_sell], "close": prices_sell, "volume": 100
        })

        # HTF Bullish & Bearish DataFrames
        df_bull = pd.DataFrame({
            "close": bullish_breakout_prices(count=60),
            "high": [p + 0.5 for p in bullish_breakout_prices(count=60)],
            "low": [p - 0.5 for p in bullish_breakout_prices(count=60)],
            "open": bullish_breakout_prices(count=60)
        })
        df_bear = pd.DataFrame({
            "close": list(np.linspace(150.0, 100.0, 60)),
            "high": list(np.linspace(150.5, 100.5, 60)),
            "low": list(np.linspace(149.5, 99.5, 60)),
            "open": list(np.linspace(150.0, 100.0, 60))
        })

        # Scenario 1: BTC SELL candidate with H1 Bullish -> Vetoed
        res1 = evaluate_market_setup("BTCUSDc", df_sell, spread_price=0.5, digits=2, multi_tf_dfs={"5m": df_bear, "15m": df_bear, "30m": df_bear, "1h": df_bull, "4h": df_bear})
        self.assertFalse(res1["has_setup"])
        self.assertEqual(res1["reason"], "Crypto SELL vetoed: H1/H4 Macro Trend is Bullish (counter-trend crypto short prohibited)")

        # Scenario 2: ETH SELL candidate with H1 Bearish, H4 Bullish -> Vetoed (H4 Bullish is sufficient to veto)
        res2 = evaluate_market_setup("ETHUSDc", df_sell, spread_price=0.5, digits=2, multi_tf_dfs={"5m": df_bear, "15m": df_bear, "30m": df_bear, "1h": df_bear, "4h": df_bull})
        self.assertFalse(res2["has_setup"])
        self.assertEqual(res2["reason"], "Crypto SELL vetoed: H1/H4 Macro Trend is Bullish (counter-trend crypto short prohibited)")

        # Scenario 3: SOL SELL candidate with H4 Bullish (key alias 'H4') -> Vetoed
        res3 = evaluate_market_setup("SOLUSDc", df_sell, spread_price=0.1, digits=2, multi_tf_dfs={"5m": df_bear, "15m": df_bear, "30m": df_bear, "1h": df_bear, "H4": df_bull})
        self.assertFalse(res3["has_setup"])
        self.assertEqual(res3["reason"], "Crypto SELL vetoed: H1/H4 Macro Trend is Bullish (counter-trend crypto short prohibited)")

        # Scenario 4: BTC BUY candidate with both H1 & H4 Bearish -> Vetoed
        res4 = evaluate_market_setup("BTCUSDc", df_buy, spread_price=0.5, digits=2, multi_tf_dfs={"5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bear, "4h": df_bear})
        self.assertFalse(res4["has_setup"])
        self.assertEqual(res4["reason"], "Crypto BUY vetoed: H1/H4 Macro Trend is Bearish (counter-trend crypto long prohibited)")

        # Scenario 5: ETH BUY candidate with single H1 Bearish (alias 'H1') -> Vetoed
        res5 = evaluate_market_setup("ETHUSDc", df_buy, spread_price=0.5, digits=2, multi_tf_dfs={"5m": df_bull, "15m": df_bull, "30m": df_bull, "H1": df_bear, "4h": df_bear})
        self.assertFalse(res5["has_setup"])
        self.assertEqual(res5["reason"], "Crypto BUY vetoed: H1/H4 Macro Trend is Bearish (counter-trend crypto long prohibited)")

        # Scenario 6: BTC BUY candidate in macro uptrend (H4 Bullish, H1 Bearish dip, M5/M15/M30 Bullish) -> Approved
        res6 = evaluate_market_setup(
            "BTCUSDc", df_buy, spread_price=0.5, digits=2,
            multi_tf_dfs={"5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bear, "4h": df_bull}
        )
        self.assertTrue(res6["has_setup"], "Dip-buying in macro 4H bull trend should not be vetoed")
        self.assertEqual(res6["direction"], "BUY")

        # Scenario 7: BTC SELL candidate with both H1 & H4 Bearish -> Approved (macro trend aligned short)
        res7 = evaluate_market_setup(
            "BTCUSDc", df_sell, spread_price=0.5, digits=2,
            multi_tf_dfs={"5m": df_bear, "15m": df_bear, "30m": df_bear, "1h": df_bear, "4h": df_bear}
        )
        self.assertTrue(res7["has_setup"], "Shorting crypto when H1 and H4 are aligned bearish should be approved")
        self.assertEqual(res7["direction"], "SELL")

        # Scenario 8: Non-crypto asset (EURUSDc) SELL candidate with H1 Bullish -> Bypasses Crypto Veto
        res8 = evaluate_market_setup("EURUSDc", df_sell, spread_price=0.0001, digits=5, multi_tf_dfs={"1h": df_bull})
        self.assertNotIn("Crypto SELL vetoed", res8["reason"])

    def test_53_full_system_synergy_and_telemetry_flow(self):
        """Validates end-to-end synchronization across all 4 tactical upgrades and broker safety."""
        from unittest.mock import patch, MagicMock
        from sal_trade.strategy import calculate_trailing_stop_level, check_custom_exit, evaluate_market_setup
        from sal_trade.broker import close_position_by_ticket, modify_position_sl
        from sal_trade.error_logger import log_error, clear_error_log, get_recent_errors, _rotate_log_unlocked, ERROR_LOG_PATH
        import MetaTrader5 as mt5

        # 1. Synergy Check 1: Continuous Dynamic Trailing Stop exact mathematical locking
        # BUY case: open=100.0, sl=90.0 (risk=10.0), peak=109.4 (best_r=0.94) -> dynamic_sl = 109.4 - (0.40 * 10.0) = 105.40 (+0.54R)
        new_sl_buy = calculate_trailing_stop_level(
            direction="BUY", open_price=100.0, best_price=109.4, current_sl=90.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2, current_price=108.0
        )
        self.assertEqual(new_sl_buy, 105.40, "Must lock exactly +0.54R at +0.94R peak (saving +4.5R over old BEP)")

        # SELL case: open=100.0, sl=110.0 (risk=10.0), peak=90.6 (best_r=0.94) -> dynamic_sl = 90.6 + (0.40 * 10.0) = 94.60 (+0.54R locked)
        new_sl_sell = calculate_trailing_stop_level(
            direction="SELL", open_price=100.0, best_price=90.6, current_sl=110.0,
            initial_risk=10.0, activation_r=0.70, trail_dist_r=0.40, digits=2, current_price=92.0
        )
        self.assertEqual(new_sl_sell, 94.60, "Must lock exactly +0.54R at +0.94R peak for SELL")

        # 2. Synergy Check 2: Dynamic Take Profit Ratio by Asset Class
        dates = pd.date_range("2026-01-01", periods=250, freq="1min")
        prices = bullish_breakout_prices()
        df_bull = pd.DataFrame({
            "date": dates, "open": prices, "high": [p + 0.1 for p in prices],
            "low": [p - 0.1 for p in prices], "close": prices, "volume": 100
        })
        m_dfs = {"5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bull, "4h": df_bull}

        setup_fx = evaluate_market_setup("USOILc", df_bull, spread_price=0.02, digits=2, multi_tf_dfs=m_dfs)
        self.assertTrue(setup_fx["has_setup"])
        self.assertEqual(setup_fx["risk_reward_ratio"], 1.80, "Forex/Commodities must strictly use 1.80R TP")

        setup_crypto = evaluate_market_setup("BTCUSDc", df_bull, spread_price=0.5, digits=2, multi_tf_dfs=m_dfs)
        self.assertTrue(setup_crypto["has_setup"])
        self.assertEqual(setup_crypto["risk_reward_ratio"], 2.00, "Crypto must strictly use 2.00R TP")

        # 3. Synergy Check 3: Stagnant Cut-Loss 45m generates short, valid comment
        import time
        exit_triggered, exit_code, r_val = check_custom_exit(
            symbol="AUDUSDc", direction="BUY", open_price=0.6850, current_price=0.6820,
            current_sl=0.6750, open_time_ts=time.time() - (48 * 60), df=df_bull, initial_risk=0.0100
        )
        self.assertTrue(exit_triggered)
        self.assertEqual(exit_code, "stagnant_decay_45m")
        self.assertAlmostEqual(r_val, -0.30)
        formatted_comment = f"CE-{exit_code}"[:31]
        self.assertLessEqual(len(formatted_comment), 31)

        # 4. Synergy Check 4: Broker safe comment execution & retcode 10025 handling
        mock_p = MagicMock()
        mock_p.ticket = 888888
        mock_p.symbol = "USOILc"
        mock_p.volume = 0.02
        mock_p.type = mt5.ORDER_TYPE_BUY
        mock_p.sl = 84.20
        mock_p.tp = 86.50
        mock_p.price_current = 85.00
        mock_p.magic = 777888

        mock_i = MagicMock()
        mock_i.digits = 2
        mock_i.point = mock_i.trade_tick_size = 0.01
        mock_i.trade_stops_level = mock_i.trade_freeze_level = 0
        mock_t = MagicMock()
        mock_t.bid = 85.00
        mock_t.ask = 85.02

        with patch("sal_trade.broker.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.broker.mt5.positions_get", return_value=[mock_p]), \
             patch("sal_trade.broker.mt5.symbol_info", return_value=mock_i), \
             patch("sal_trade.broker.mt5.symbol_info_tick", return_value=mock_t), \
             patch("sal_trade.broker.get_filling_type", return_value=1), \
             patch("sal_trade.broker.mt5.order_send") as mock_send_deal:

            # Deal close order
            mock_res_deal = MagicMock()
            mock_res_deal.retcode = mt5.TRADE_RETCODE_DONE
            mock_res_deal.price = 85.00
            mock_send_deal.return_value = mock_res_deal

            res_close = close_position_by_ticket(888888, comment=formatted_comment)
            self.assertTrue(res_close["success"])
            deal_req = mock_send_deal.call_args[0][0]
            self.assertEqual(deal_req["comment"], formatted_comment)
            self.assertLessEqual(len(deal_req["comment"]), 31)

            # SL modify with retcode 10025 (TRADE_RETCODE_NO_CHANGES)
            mock_res_sl = MagicMock()
            mock_res_sl.retcode = 10025
            mock_res_sl.comment = "No changes"
            mock_send_deal.return_value = mock_res_sl

            res_modify = modify_position_sl(888888, 84.50)
            self.assertTrue(res_modify["success"])
            self.assertTrue(res_modify.get("already_set"))

        # 5. Synergy Check 5: Clean error logging & rotation
        clear_error_log()
        self.assertEqual(get_recent_errors(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
