"""Regression test suite for v3.3.0 comprehensive code & formula audit fixes."""

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


def _make_ohlcv(closes, spread_hl=0.0002, start="2026-11-01T00:00:00Z", freq="1min", volume=100.0):
    dates = pd.date_range(start=start, periods=len(closes), freq=freq, tz="UTC")
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) + spread_hl
    lows = np.minimum(opens, closes) - spread_hl
    return pd.DataFrame({
        "date": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": np.full(len(closes), volume, dtype=float),
    })


class StrategyFormulaAuditTests(unittest.TestCase):
    def test_value_zone_retest_mutually_exclusive_and_atr_scaled_on_forex(self):
        from sal_trade.strategy import is_value_zone_retest

        # EURUSD downtrend: 1.0900 -> 1.0800 (100 pips down, ~1.5 pip bars)
        closes = np.linspace(1.0900, 1.0800, 220)
        df = _make_ohlcv(closes, spread_hl=0.0001)
        # Bearish bar: cannot be BUY retest, and BUY/SELL must never both be True
        buy_flag = is_value_zone_retest(df, "BUY")
        sell_flag = is_value_zone_retest(df, "SELL")
        self.assertFalse(buy_flag and sell_flag)
        self.assertFalse(buy_flag)

        # Even if last bar closes slightly green 50 pips below EMA50/EMA200, must NOT trigger BUY retest
        df2 = df.copy()
        df2.loc[df2.index[-1], "open"] = 1.0799
        df2.loc[df2.index[-1], "close"] = 1.0800
        self.assertFalse(is_value_zone_retest(df2, "BUY"))

    def test_confluence_matrix_gives_zero_to_opposing_trend_tfs(self):
        from sal_trade.strategy import evaluate_single_tf_bias, calculate_multi_tf_matrix

        # Strong bearish series ending with RSI near 45-55 via small bounce still below EMA50 & EMA200
        down = list(np.linspace(1.1200, 1.0800, 215)) + [1.0802, 1.0805, 1.0807, 1.0809, 1.0811]
        df_bear = _make_ohlcv(down, spread_hl=0.0002)
        ev = evaluate_single_tf_bias(df_bear)
        self.assertEqual(ev["bias"], "BEARISH")
        self.assertEqual(ev["bullish_score"], 0.0)

        up = list(np.linspace(1.0500, 1.0900, 220))
        df_bull = _make_ohlcv(up, spread_hl=0.0002)
        mtf = {"5m": df_bull, "15m": df_bull, "30m": df_bull, "1h": df_bear, "4h": df_bear}
        res = calculate_multi_tf_matrix(mtf, "BUY", threshold_pct=65.0)
        # M5+M15+M30 max = 60%; bearish H1+H4 must contribute 0% -> cannot pass 65%!
        self.assertLessEqual(res["confluence_score_pct"], 60.0)
        self.assertFalse(res["passes_threshold"])

    def test_htf_bullish_and_bearish_mutually_exclusive(self):
        from sal_trade.strategy import is_htf_bullish, is_htf_bearish

        ambiguous = {"valid": True, "bias": "NEUTRAL", "close": 101.0, "ema50": 100.0,
                     "bullish_score": 0.45, "bearish_score": 0.55}
        self.assertFalse(is_htf_bullish(ambiguous) and is_htf_bearish(ambiguous))
        self.assertTrue(is_htf_bearish(ambiguous))

    def test_directional_overextension_allows_mean_reversion_buy(self):
        from sal_trade.strategy import evaluate_adversarial_debate, populate_indicators

        # Price crashes far below EMA50 (> 6x ATR below)
        closes = [100.0] * 55 + [99.0, 97.5, 95.0, 92.0, 90.0]
        df = populate_indicators(_make_ohlcv(closes, spread_hl=0.2))
        vetoed_buy, _, _ = evaluate_adversarial_debate("BTCUSDc", "BUY", df, None,
                                                       config={"adversarial_debate": {"enabled": True}})
        vetoed_sell, _, _ = evaluate_adversarial_debate("BTCUSDc", "SELL", df, None,
                                                        config={"adversarial_debate": {"enabled": True}})
        self.assertFalse(vetoed_buy)   # Mean-reversion BUY deep below EMA50 is NOT overextended upward
        self.assertTrue(vetoed_sell)   # Chasing SELL deep below EMA50 IS overextended downward

    def test_plan_stop_target_rr_180_200_ask_basis_and_swing_clamp(self):
        from sal_trade.strategy import plan_stop_target

        # Forex BUY with spread: centered on Ask = close + spread, 1.80R default
        plan_fx = plan_stop_target("EURUSDc", "BUY", "Bullish Trend Breakout",
                                   close=1.08000, atr=0.0010, spread_price=0.00020,
                                   digits=5, query_broker=False)
        self.assertAlmostEqual(plan_fx["entry_price"], 1.08020, places=5)
        self.assertAlmostEqual(plan_fx["target_rr"], 1.80, places=2)
        self.assertAlmostEqual(plan_fx["entry_price"] - plan_fx["stop_price"], plan_fx["sl_distance"], places=5)
        self.assertAlmostEqual(plan_fx["target_price"] - plan_fx["entry_price"], plan_fx["tp_distance"], places=5)

        # Crypto default 2.00R and swing TP clamps at max_swing_rr (3.00R) instead of snapping down
        htf = _make_ohlcv([90000.0] * 25, spread_hl=50.0)
        htf.loc[htf.index[-1], "high"] = 95000.0  # > 3.0R away
        plan_btc = plan_stop_target("BTCUSDc", "BUY", "Top-Down Value Bounce",
                                    close=90000.0, atr=100.0, spread_price=6.0,
                                    digits=2, df_htf=htf, query_broker=False)
        self.assertAlmostEqual(plan_btc["target_rr"], 3.00, places=2)

    def test_detect_entry_trigger_symmetric_and_honors_td_disabled(self):
        from sal_trade.strategy import detect_entry_trigger

        last = pd.Series({
            "open": 1.0800, "high": 1.0805, "low": 1.0799, "close": 1.0804,
            "rsi": 50.0, "ema_9": 1.0802, "ema_21": 1.0801, "ema_50": 1.0800, "ema_200": 1.0795,
            "atr": 0.0003, "high_20": 1.0900, "low_20": 1.0700,
        })
        prev = pd.Series({"rsi": 48.0, "ema_9": 1.0802, "ema_21": 1.0801, "high_20": 1.0900, "low_20": 1.0700})
        d1, s1 = detect_entry_trigger(last, prev, config={"top_down_bounce": {"enabled": True}})
        d2, s2 = detect_entry_trigger(last, prev, config={"top_down_bounce": {"enabled": False}})
        self.assertEqual((d1, s1), ("BUY", "Top-Down Value Bounce"))
        self.assertNotEqual(s2, "Top-Down Value Bounce")

        # Deep crash RSI reclaim must be symmetric for SELL (>70 turning down)
        last_sell = pd.Series({
            "open": 105.0, "high": 105.2, "low": 104.5, "close": 104.6,
            "rsi": 68.0, "ema_9": 103.0, "ema_21": 102.0, "ema_50": 101.0, "ema_200": 100.0,
            "atr": 0.5, "high_20": 110.0, "low_20": 95.0,
        })
        prev_sell = pd.Series({"rsi": 74.0, "ema_9": 103.0, "ema_21": 102.0, "high_20": 110.0, "low_20": 95.0})
        ds, ss = detect_entry_trigger(last_sell, prev_sell, config={"top_down_bounce": {"enabled": False}})
        self.assertEqual((ds, ss), ("SELL", "RSI Overbought Rejection"))


class SignalFeaturesAuditTests(unittest.TestCase):
    def test_htf_dist_ema50_uses_htf_atr_not_1m_atr(self):
        from sal_trade.signal_features import extract_signal_features
        from sal_trade.strategy import populate_indicators

        df_1m = populate_indicators(_make_ohlcv(np.linspace(100.0, 100.5, 80), spread_hl=0.01))
        df_4h = _make_ohlcv(np.linspace(100.0, 120.0, 60), spread_hl=1.5, freq="4h")
        plan = {"entry_price": 100.5, "stop_price": 100.0, "target_price": 101.5, "sl_distance": 0.5, "target_rr": 2.0}
        feats = extract_signal_features("BTCUSDc", "BUY", df_1m, {"4h": df_4h}, 0.01, plan)
        # If divided by 1m ATR (~0.025), 4h dist (~8.0) would explode to >300; with 4h ATR (~3.3) it is <10!
        self.assertLess(abs(float(feats["4h_dist_ema50_atr"])), 10.0)

    def test_shadow_outcome_rejects_inverted_target_and_uses_timestamp_checkpoint(self):
        from sal_trade.signal_features import shadow_outcome

        bars = _make_ohlcv([100.5, 100.6, 100.7], spread_hl=0.1, start="2026-11-01T00:01:00Z")
        # Spread pushes BUY entry above target -> must return None (never fake positive TARGET)
        bad_item = {"signal_id": "x1", "symbol": "BTCUSDc", "direction": "BUY",
                    "candle_time": "2026-11-01T00:00:00Z", "entry": 100.0, "stop": 99.0,
                    "target": 100.5, "spread": 1.0}
        self.assertIsNone(shadow_outcome(bad_item, bars, horizon_min=240, checkpoint_min=60))


class RiskSizingBrokerAuditTests(unittest.TestCase):
    def test_dynamic_lot_skips_when_vol_min_exceeds_max_risk(self):
        from sal_trade.risk_guardian import calculate_dynamic_lot

        cfg = {
            "dynamic_lot_sizing": {
                "enabled": True, "risk_pct": 1.0, "min_risk_usc": 5.0, "max_risk_usc": 14.0,
                "risk_tiering_enabled": False,
            },
            "max_loss_per_trade_usc": 25.0,
        }
        fake_info = SimpleNamespace(volume_step=0.01, volume_min=0.01, volume_max=100.0)
        with patch("sal_trade.risk_guardian.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.risk_guardian.mt5.order_calc_profit", return_value=-2250.0), \
             patch("sal_trade.risk_guardian.mt5.symbol_info", return_value=fake_info):
            # 0.01 lot risks 22.50 USC > max_risk_usc (14.0) -> MUST skip (0.0), not clamp up to 0.01!
            lot = calculate_dynamic_lot("XAGUSDc", "BUY", 31.0, 30.55, config=cfg, account_equity=1000.0)
            self.assertEqual(lot, 0.0)

    def test_calculate_trade_risk_fallback_multipliers(self):
        from sal_trade.risk_guardian import calculate_trade_risk

        with patch("sal_trade.risk_guardian.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.risk_guardian.mt5.order_calc_profit", return_value=None):
            # USDCADc at 1.40: 0.01 price diff * 0.1 lot * (100000 / 1.40) ≈ 71.43 USC (not 100.0)
            cad_risk = calculate_trade_risk("USDCADc", "BUY", 0.1, 1.4000, 1.3900)
            self.assertAlmostEqual(cad_risk, 71.43, delta=1.0)
            # SOLUSDc: multiplier 1.0 (not 100,000!)
            sol_risk = calculate_trade_risk("SOLUSDc", "BUY", 1.0, 200.0, 195.0)
            self.assertEqual(sol_risk, 5.0)

    def test_bep_no_spread_double_charge_and_no_commission_double_count(self):
        from sal_trade.broker import find_cost_covering_stop

        pos = SimpleNamespace(type=0, symbol="BTCUSDc", volume=0.2, price_open=90000.0, price_current=90005.0)
        info = SimpleNamespace(point=0.01, trade_tick_size=0.01, digits=2, spread=640)  # $6.40 spread
        # At $90,005 (+$5 above open), old code rejected because $90,000 + $6.40 > $90,005!
        # With slippage=150 pts ($1.50) and 0 fixed cost, BEP should be $90,001.50!
        with patch("sal_trade.broker.mt5.ORDER_TYPE_BUY", 0), \
             patch("sal_trade.broker.mt5.order_calc_profit",
                   side_effect=lambda t, s, v, o, c: (c - o) * v):
            stop = find_cost_covering_stop(pos, info, total_cost=0.0, slippage_points=150.0)
            self.assertAlmostEqual(stop, 90001.50, places=2)

    def test_flat_recovery_tolerates_ntp_skew_and_broker_credit(self):
        from sal_trade.flat_recovery import create_recovery, validate_recovery

        cfg = {
            "mt5": {"expected_login": 159866853, "expected_server": "Exness-MT5Real20", "magic": 777888},
            "balance_currency": "USC",
            "daily_timezone": "Asia/Jakarta",
        }
        now = datetime(2026, 11, 29, 10, 0, 30, tzinfo=timezone.utc)
        acc = {"connected": True, "login": 159866853, "server": "Exness-MT5Real20",
               "currency": "USC", "balance": 1000.0, "credit": 50.0, "equity": 1050.0}
        rec = create_recovery(cfg, -10.0, acc, [], now=now)
        # Simulate 20s backward NTP clock step
        validated = validate_recovery(rec, cfg, now=now - timedelta(seconds=20))
        self.assertEqual(validated["anchor_realized_usc"], -10.0)

    def test_daily_baseline_rejects_mismatched_floating_checksum(self):
        from sal_trade.daily_baseline import validate_baseline, account_scope
        from sal_trade.runtime import MT5DataError, day_window

        cfg = {
            "mt5": {"expected_login": 159866853, "expected_server": "Exness-MT5Real20", "magic": 777888},
            "balance_currency": "USC",
            "daily_timezone": "Asia/Jakarta",
        }
        start, _, day = day_window(cfg)
        bad_stmt = {
            "schema_version": 1, "scope": account_scope(cfg), "date": day,
            "observed_at": start.isoformat(), "basis": "position_profit_plus_swap",
            "source": "broker_statement",
            "positions": [{"position_id": 1, "volume": 0.1, "profit_usc": -5.0, "swap_usc": 0.0}],
            "floating_usc": 50.0,  # Wrong checksum!
        }
        with self.assertRaises(MT5DataError):
            validate_baseline(bad_stmt, cfg)


class EngineMT5TelemetryAuditTests(unittest.TestCase):
    def test_effective_exposure_direction_inverts_usd_base_pairs(self):
        from sal_trade.engine import effective_exposure_direction

        self.assertEqual(effective_exposure_direction("EURUSDc", "BUY"), "BUY")
        self.assertEqual(effective_exposure_direction("USDCADc", "SELL"), "BUY")  # Same short-USD risk!
        self.assertEqual(effective_exposure_direction("USDCADc", "BUY"), "SELL")  # Offsets BUY EURUSD

    def test_recent_loss_closes_ignores_winning_tp1_position_with_tiny_bep_loss(self):
        from sal_trade.mt5_client import get_recent_loss_closes

        now_ts = int(datetime.now(timezone.utc).timestamp())
        d_in = SimpleNamespace(entry=0, position_id=101, symbol="XAUUSDc", magic=777888, volume=0.04,
                               profit=0.0, swap=0.0, commission=0.0, fee=0.0, time=now_ts - 600, time_msc=(now_ts - 600) * 1000)
        d_tp1 = SimpleNamespace(entry=1, position_id=101, symbol="XAUUSDc", magic=777888, volume=0.02,
                                profit=8.0, swap=0.0, commission=0.0, fee=0.0, time=now_ts - 300, time_msc=(now_ts - 300) * 1000)
        d_bep = SimpleNamespace(entry=1, position_id=101, symbol="XAUUSDc", magic=777888, volume=0.02,
                                profit=-0.10, swap=0.0, commission=0.0, fee=0.0, time=now_ts - 60, time_msc=(now_ts - 60) * 1000)

        def fake_deals(*args, **kwargs):
            if "position" in kwargs:
                return (d_in, d_tp1, d_bep)
            return (d_in, d_tp1, d_bep)

        with patch("sal_trade.mt5_client.mt5.DEAL_ENTRY_IN", 0), \
             patch("sal_trade.mt5_client.mt5.DEAL_ENTRY_OUT", 1), \
             patch("sal_trade.mt5_client.mt5.DEAL_ENTRY_OUT_BY", 3), \
             patch("sal_trade.mt5_client.mt5.history_deals_get", side_effect=fake_deals), \
             patch("sal_trade.mt5_client.mt5.symbol_info_tick", return_value=SimpleNamespace(time=now_ts)):
            losses = get_recent_loss_closes([777888], lookback_sec=900)
            self.assertNotIn("XAUUSDc", losses)

    def test_is_market_open_rejects_closeonly(self):
        from sal_trade.mt5_client import is_market_open

        now_ts = int(datetime.now(timezone.utc).timestamp())
        with patch("sal_trade.mt5_client.ensure_mt5_connected", return_value=True), \
             patch("sal_trade.mt5_client.resolve_symbol", return_value="EURUSDc"), \
             patch("sal_trade.mt5_client.mt5.SYMBOL_TRADE_MODE_DISABLED", 0), \
             patch("sal_trade.mt5_client.mt5.SYMBOL_TRADE_MODE_CLOSEONLY", 3), \
             patch("sal_trade.mt5_client.mt5.symbol_info", return_value=SimpleNamespace(trade_mode=3, visible=True)), \
             patch("sal_trade.mt5_client.mt5.symbol_info_tick", return_value=SimpleNamespace(time=now_ts)):
            self.assertFalse(is_market_open("EURUSDc"))

    def test_stop_stage_sell_with_zero_sl_is_not_trail(self):
        from sal_trade.telemetry_logger import stop_stage

        tracker = {"direction": "SELL", "sl": 0.0, "initial_sl": 105.0, "open_price": 100.0, "initial_risk": 5.0}
        self.assertEqual(stop_stage(tracker), "INITIAL")

    def test_telegram_manual_close_label_and_empty_matrix_and_token_redaction(self):
        from sal_trade.telegram_bot import format_closed_trade_card, handle_matrix_command
        from sal_trade.error_logger import format_log_entry

        card = format_closed_trade_card({
            "ticket": 123, "symbol": "BTCUSDc", "direction": "BUY", "volume": 0.1,
            "open_price": 90000.0, "exit_price": 90500.0, "final_profit": 50.0,
            "final_r": 1.0, "duration_min": 15.0, "exit_reason": "MANUAL_CLOSE",
        })
        self.assertIn("MANUAL CLOSE", card)
        self.assertNotIn("STOP LOSS HIT", card)

        sent = []
        fake_bot = SimpleNamespace(send_message=lambda text, **kw: sent.append(text), get_main_keyboard=lambda: {})
        with patch("sal_trade.telegram_bot.load_config", return_value={"watched_symbols": [], "confluence_threshold_pct": 65.0}):
            handle_matrix_command(fake_bot)
            self.assertEqual(len(sent), 1)

        redacted = format_log_entry("ERROR", "test", "https://api.telegram.org/bot123456789:AAFakeSecretTokenValue12345678/getUpdates")
        self.assertNotIn("AAFakeSecretTokenValue", redacted)
        self.assertIn("bot<REDACTED>", redacted)


class ReplayResearchScriptsAuditTests(unittest.TestCase):
    def test_closed_timeframes_retains_rollover_4h_bars_without_lookahead(self):
        from sal_trade.replay import closed_timeframes

        # Build 4 hours of 1m bars with a 60-minute rollover gap (missing 21:00..21:59 UTC)
        t1 = pd.date_range("2026-11-01T20:00:00Z", periods=60, freq="1min", tz="UTC")
        t2 = pd.date_range("2026-11-01T22:00:00Z", periods=120, freq="1min", tz="UTC")
        dates = t1.append(t2)
        df = pd.DataFrame({
            "date": dates,
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        })
        cutoff = pd.Timestamp("2026-11-02T00:00:00Z")
        tfs = closed_timeframes(df, cutoff, base_minutes=1)
        # The 20:00-24:00 4h bar is closed at 00:00 and MUST be kept despite the 60m rollover break
        self.assertEqual(len(tfs["4h"]), 1)
        # Lookahead guard: before 00:00, the 20:00-24:00 4h bar must NOT appear
        tfs_early = closed_timeframes(df, pd.Timestamp("2026-11-01T23:59:00Z"), base_minutes=1)
        self.assertEqual(len(tfs_early["4h"]), 0)

    def test_walkforward_metrics_chronological_deterministic_and_deep_merge_costs(self):
        from scripts import research_walkforward as wf

        t_a = {"exit_time": "2026-11-01T01:00:00Z", "symbol": "A", "net_r": -1.0, "net_pnl_usc": -10.0}
        t_b = {"exit_time": "2026-11-01T02:00:00Z", "symbol": "B", "net_r": 2.0, "net_pnl_usc": 10.0}
        t_c = {"exit_time": "2026-11-01T03:00:00Z", "symbol": "A", "net_r": -1.0, "net_pnl_usc": -10.0}
        m1 = wf.metrics([t_a, t_b, t_c])
        m2 = wf.metrics([t_c, t_a, t_b])
        self.assertEqual(m1["max_drawdown_r"], m2["max_drawdown_r"])
        self.assertAlmostEqual(m1["profit_factor"], 1.0, places=6)  # R-based PF: 2.0 / 2.0 = 1.0

        base = {"trade_costs": {"default": {"slippage_points": 1.0}, "symbols": {"BTCUSDc": {"slippage_points": 150.0}}}}
        live = {"default": {"slippage_points": 5.0}, "symbols": {}}
        merged = wf.deep_merge(base, {"trade_costs": live})
        self.assertEqual(merged["trade_costs"]["symbols"], {})

    def test_analyze_trades_since_preserves_exit_metadata(self):
        from scripts import analyze_trades

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "snap.csv"
            pd.DataFrame([
                {"timestamp": "2026-11-18 23:00:00 UTC", "event_type": "ENTRY", "ticket": 1, "symbol": "BTCUSDc",
                 "direction": "BUY", "setup_name": "EMA Pullback", "profit_usc": 0.0, "r_multiple": 0.0,
                 "mfe_r": 0.0, "mae_r": 0.0, "elapsed_minutes": 0.0, "exit_reason": "", "open_time_utc": "2026-11-18 23:00:00 UTC",
                 "spread_price": 5.0, "atr": 50.0},
                {"timestamp": "2026-11-19 01:00:00 UTC", "event_type": "EXIT", "ticket": 1, "symbol": "BTCUSDc",
                 "direction": "BUY", "setup_name": "EMA Pullback", "profit_usc": 12.0, "r_multiple": 1.2,
                 "mfe_r": 1.3, "mae_r": -0.1, "elapsed_minutes": 120.0, "exit_reason": "TAKE_PROFIT",
                 "open_time_utc": "2026-11-18 23:00:00 UTC", "spread_price": 5.0, "atr": 50.0},
            ]).to_csv(p, index=False)
            _, exits = analyze_trades.load(str(p), since="2026-11-19")
            self.assertEqual(len(exits), 1)
            self.assertEqual(exits.iloc[0]["setup_name"], "EMA Pullback")

    def test_estimate_mt5_costs_stale_atr_does_not_block_valid_swap_symbol(self):
        from scripts import estimate_mt5_costs

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps({
                "mt5": {"expected_login": 159866853, "expected_server": "Exness-MT5Real20", "magic": 777888},
                "balance_currency": "USC",
                "watched_symbols": ["XAUUSDc"],
                "trade_costs": {
                    "require_configured": True,
                    "default": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 5.0, "slippage_points": 20.0},
                    "symbols": {},
                },
            }), encoding="utf-8")

            now = datetime.now(timezone.utc).timestamp()
            deals = []
            for idx in range(1, 5):
                deals.append(SimpleNamespace(ticket=idx * 10, position_id=idx, symbol="XAUUSDc", magic=777888,
                                             entry=0, type=0, volume=0.1, commission=0.0, fee=0.0, swap=0.0, time=now - 5000 + idx))
                deals.append(SimpleNamespace(ticket=idx * 10 + 1, position_id=idx, symbol="XAUUSDc", magic=777888,
                                             entry=1, type=1, volume=0.1, commission=0.0, fee=0.0, swap=-0.5, time=now - 4000 + idx))

            fake_mt5 = SimpleNamespace(
                DEAL_ENTRY_IN=0, DEAL_ENTRY_OUT=1, DEAL_ENTRY_OUT_BY=3, DEAL_TYPE_BUY=0, DEAL_TYPE_SELL=1,
                ORDER_TYPE_BUY=0, ORDER_TYPE_SELL=1, TIMEFRAME_M1=1, SYMBOL_SWAP_MODE_DISABLED=0,
                initialize=lambda: True, shutdown=lambda: None,
                account_info=lambda: SimpleNamespace(login=159866853, server="Exness-MT5Real20", currency="USC"),
                terminal_info=lambda: SimpleNamespace(connected=True),
                history_deals_get=lambda *a, **kw: (
                    tuple(d for d in deals if d.position_id == kw["position"]) if "position" in kw else tuple(deals)
                ),
                symbol_info=lambda s: SimpleNamespace(swap_mode=4, swap_long=-1.0, swap_short=-0.5, point=0.01),
                symbol_info_tick=lambda s: SimpleNamespace(ask=2700.0, bid=2699.8, time=now),
                copy_rates_from_pos=lambda *a, **kw: None,  # Simulate weekend / missing M1 bars
            )
            rep = estimate_mt5_costs.estimate(cfg_path, connect=True, loader=lambda name: fake_mt5)
            self.assertFalse(rep["symbols"]["XAUUSDc"]["invalidate_existing_profile"])


if __name__ == "__main__":
    unittest.main()
