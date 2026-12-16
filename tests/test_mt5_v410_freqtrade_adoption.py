"""Regression & parity tests for v4.1.0 Upstream Freqtrade Feature Adoption."""

import json
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import engine, ft_strategy, protections, replay, strategy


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


class FreqtradeStrategyAdoptionTests(unittest.TestCase):
    def test_istrategy_lifecycle_matches_swing_donchian_buy_and_sell(self):
        cfg = {"swing_donchian": {"channel_period": 40, "d1_fast_ema": 20, "d1_slow_ema": 50, "max_spread_to_sl": 0.25}}
        strat = ft_strategy.get_strategy_adapter(cfg)

        h1 = _make_bars([100.0] * 59 + [103.0], spread_hl=0.5, freq="1h")
        d1_bull = _make_bars(np.linspace(80.0, 105.0, 70), spread_hl=1.0, freq="1D")
        df_ind = strat.populate_indicators(h1, {"multi_tf_dfs": {"1d": d1_bull}})
        df_ent = strat.populate_entry_trend(df_ind, {"multi_tf_dfs": {"1d": d1_bull}})
        df_ex = strat.populate_exit_trend(df_ent, {})

        self.assertTrue(bool(df_ent["enter_long"].iloc[-1]))
        self.assertFalse(bool(df_ent["enter_short"].iloc[-1]))
        self.assertFalse(bool(df_ex["exit_long"].iloc[-1]))
        ok, _ = strat.confirm_trade_entry("ETHUSDc", "BUY", 0.2, 2.0, df_ent, {})
        self.assertTrue(ok)
        ok_wide, reason = strat.confirm_trade_entry("ETHUSDc", "BUY", 1.0, 2.0, df_ent, {})
        self.assertFalse(ok_wide)
        self.assertIn("Spread too wide", reason)

    def test_minimal_roi_time_decay_r_thresholds(self):
        roi = {"0": 6.0, "720": 3.5, "1440": 2.0, "2880": 1.0}
        self.assertEqual(ft_strategy.min_roi_target_r(roi, 10), 6.0)
        self.assertIsNone(ft_strategy.min_roi_reached(roi, 5.5, 10))
        self.assertEqual(ft_strategy.min_roi_target_r(roi, 800), 3.5)
        self.assertEqual(ft_strategy.min_roi_reached(roi, 3.6, 800), 3.5)
        self.assertEqual(ft_strategy.min_roi_target_r(roi, 3000), 1.0)
        self.assertEqual(ft_strategy.min_roi_reached(roi, 1.05, 3000), 1.0)

    def test_stepped_custom_stoploss_ratchet_buy_and_sell(self):
        steps = [[2.0, 0.5], [3.5, 1.75], [5.0, 3.0]]
        # Entry=100, risk=2 (initial SL=98). Best=103 (+1.5R) -> None (below 2.0R trigger)
        self.assertIsNone(
            ft_strategy.calculate_stepped_custom_stoploss("BUY", 100.0, 103.0, 98.0, 2.0, steps=steps, digits=2, current_price=102.5)
        )
        # Best=104 (+2.0R) -> locks +0.5R = 101.0!
        self.assertEqual(
            ft_strategy.calculate_stepped_custom_stoploss("BUY", 100.0, 104.0, 98.0, 2.0, steps=steps, digits=2, current_price=103.8),
            101.0,
        )
        # Best=107 (+3.5R) -> locks +1.75R = 103.5!
        self.assertEqual(
            ft_strategy.calculate_stepped_custom_stoploss("BUY", 100.0, 107.0, 101.0, 2.0, steps=steps, digits=2, current_price=106.5),
            103.5,
        )
        # SELL symmetric: entry=100, risk=2 (SL=102), best=93 (+3.5R) -> locks +1.75R = 96.5!
        self.assertEqual(
            ft_strategy.calculate_stepped_custom_stoploss("SELL", 100.0, 93.0, 102.0, 2.0, steps=steps, digits=2, current_price=93.5),
            96.5,
        )

    def test_engine_executes_minimal_roi_and_stepped_custom_stoploss(self):
        cfg = {
            "strategy_mode": "swing_donchian",
            "timeframe": "1h",
            "minimal_roi": {"0": 4.0, "60": 1.5},
            "use_custom_stoploss": True,
            "custom_stoploss_steps": [[2.0, 0.5]],
            "trailing_stop": {"enabled": False},
            "partial_take_profit": {"enabled": False},
            "bep_enabled": False,
            "bep_trigger_r": 99.0,
            "custom_exit": {"enabled": False},
            "mt5": {"magic": 777888},
        }
        bot = MagicMock()
        # Trade opened 90 min ago, currently at +2.0R -> triggers ROI at 60m threshold (1.5R)!
        pos = [{
            "ticket": 555, "symbol": "ETHUSDc", "direction": "BUY",
            "price_open": 100.0, "price_current": 104.0, "sl": 98.0,
            "open_time_ts": time.time() - 5400.0, "profit": 20.0,
        }]
        engine.POSITION_MEMORY.clear()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 2.0, "mfe_r": 2.0}), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "close_position_by_ticket", return_value={"success": True, "price": 104.0}) as close_mock:
            engine.manage_active_positions_and_exits(bot)
        close_mock.assert_called_once()
        self.assertIn("ROI-1.5R", close_mock.call_args.kwargs.get("comment", ""))

    def test_replay_parity_with_minimal_roi_and_custom_stoploss(self):
        base = list(np.linspace(100.0, 150.0, 1300))
        consol = [150.0] * 50
        rally = list(np.linspace(153.0, 195.0, 100))
        pullback = list(np.linspace(194.0, 160.0, 110))
        df = _make_bars(base + consol + rally + pullback, spread_hl=0.4, start="2026-01-01T00:00:00Z", freq="1h")
        spec = replay.ReplaySpec(
            symbol="ETHUSDc", volume=0.1, money_per_price_unit_per_lot=1.0,
            spread_price=0.2, point=0.01, tick_size=0.01, digits=2,
            base_minutes=60, volume_min=0.1, volume_step=0.01, volume_max=100.0,
        )
        cfg = {
            "strategy_mode": "swing_donchian",
            "timeframe": "1h",
            "swing_donchian": {"channel_period": 40, "d1_fast_ema": 20, "d1_slow_ema": 50, "sl_atr_mult": 2.0, "safety_tp_rr": 10.0},
            "minimal_roi": {"0": 8.0, "600": 3.0},
            "use_custom_stoploss": True,
            "custom_stoploss_steps": [[2.0, 0.5], [3.5, 1.75]],
            "trailing_stop": {"enabled": True, "mode": "chandelier_atr", "atr_period": 14, "atr_mult": 3.5},
            "partial_take_profit": {"enabled": False},
            "bep_enabled": False,
            "bep_trigger_r": 99.0,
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
        self.assertGreaterEqual(len(res["trades"]), 1)
        self.assertGreater(res["trades"][0]["net_pnl_usc"], 0.0)

    def test_protections_since_cutoff_ignores_pre_v4_1m_losses(self):
        cutoff_iso = "2026-12-04T00:00:00Z"
        cutoff_ts = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc).timestamp()
        # 20 losing trades BEFORE cutoff must NOT trigger a pause after cutoff!
        old_losses = [{"symbol": "USDJPYc", "close_time": cutoff_ts - 3600 * (i + 1), "net": -5.0} for i in range(20)]
        cfg = {
            "protections": {
                "symbol_performance": {
                    "enabled": True, "since": cutoff_iso,
                    "lookback_trades": 30, "min_trades": 15,
                    "min_expectancy_usc": 0.0, "pause_hours": 12,
                },
                "stoploss_guard": {
                    "enabled": True, "since": cutoff_iso,
                    "max_losses": 4, "window_minutes": 360, "pause_minutes": 180,
                },
            }
        }
        res = protections.evaluate(old_losses, cfg, now=cutoff_ts + 60)
        self.assertIsNone(res["global_pause"])
        self.assertEqual(res["paused_symbols"], {})

        # New post-cutoff losing streak SHOULD still protect!
        new_losses = [{"symbol": "USDJPYc", "close_time": cutoff_ts + 60 * (i + 1), "net": -5.0} for i in range(16)]
        res_new = protections.evaluate(old_losses + new_losses, cfg, now=cutoff_ts + 2000)
        self.assertIn("USDJPYc", res_new["paused_symbols"])
        self.assertIsNotNone(res_new["global_pause"])

        # Naive ISO & numeric timestamp formats parse safely
        self.assertEqual(protections._parse_since("2026-12-04T00:00:00"), cutoff_ts)
        self.assertEqual(protections._parse_since(cutoff_ts), cutoff_ts)

    def test_engine_executes_stepped_custom_stoploss_with_trailing_disabled(self):
        cfg = {
            "strategy_mode": "swing_donchian",
            "timeframe": "1h",
            "minimal_roi": {"0": 10.0},
            "use_custom_stoploss": True,
            "custom_stoploss_steps": [[2.0, 0.5], [3.5, 1.75]],
            "trailing_stop": {"enabled": False},
            "partial_take_profit": {"enabled": False},
            "bep_enabled": False,
            "bep_trigger_r": 99.0,
            "custom_exit": {"enabled": False},
            "mt5": {"magic": 777888},
        }
        bot = MagicMock()
        pos = [{
            "ticket": 556, "symbol": "ETHUSDc", "direction": "BUY", "volume": 0.1,
            "price_open": 100.0, "price_current": 104.2, "sl": 98.0,
            "open_time_ts": time.time() - 600.0, "profit": 42.0,
        }]
        engine.POSITION_MEMORY.clear()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 2.0, "mfe_r": 2.1}), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "record_stop_change") as stop_log_mock, \
             patch.object(engine, "modify_position_sl", return_value={"success": True, "new_sl": 101.0}) as mod_mock:
            engine.manage_active_positions_and_exits(bot)
        mod_mock.assert_called_once_with(556, 101.0)
        stop_log_mock.assert_called_once_with(556, 101.0)

        # Second cycle returning already_set=True must not re-fsync telemetry state
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "record_stop_change") as stop_log_mock2, \
             patch.object(engine, "modify_position_sl", return_value={"success": True, "new_sl": 101.0, "already_set": True}):
            engine.manage_active_positions_and_exits(bot)
        stop_log_mock2.assert_not_called()

    def test_engine_chandelier_atr_runs_when_initial_risk_unavailable_and_confirm_exit_hook(self):
        cfg = {
            "strategy_mode": "swing_donchian",
            "timeframe": "1h",
            "minimal_roi": {"0": 10.0},
            "use_custom_stoploss": True,
            "custom_stoploss_steps": [[2.0, 0.5]],
            "trailing_stop": {"enabled": True, "mode": "chandelier_atr", "atr_period": 14, "atr_mult": 3.5},
            "partial_take_profit": {"enabled": False},
            "bep_enabled": False,
            "custom_exit": {"enabled": False},
            "mt5": {"magic": 777888},
        }
        bot = MagicMock()
        h1 = _make_bars(np.linspace(100.0, 120.0, 60), spread_hl=1.0, freq="1h")
        # Recovered profit-locked position -> initial_risk=0.0, SL=105, cur=120, ATR~1.7 -> Chandelier moves SL up!
        pos = [{
            "ticket": 557, "symbol": "ETHUSDc", "direction": "BUY", "volume": 0.1,
            "price_open": 100.0, "price_current": 120.0, "sl": 105.0,
            "open_time_ts": time.time() - 3600.0, "profit": 200.0,
        }]
        engine.POSITION_MEMORY.clear()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 0.0, "mfe_r": 0.0}), \
             patch.object(engine, "get_initial_risk_from_csv", return_value=0.0), \
             patch.object(engine, "position_has_exit_deals", return_value=False), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=h1), \
             patch.object(engine, "record_stop_change"), \
             patch.object(engine, "modify_position_sl", return_value={"success": True, "new_sl": 114.0}) as mod_mock:
            engine.manage_active_positions_and_exits(bot)
        mod_mock.assert_called_once()
        self.assertGreater(mod_mock.call_args[0][1], 105.0)

        # confirm_trade_exit returning False vetoes minimal_roi close
        engine.POSITION_MEMORY.clear()
        pos_roi = [{
            "ticket": 558, "symbol": "ETHUSDc", "direction": "BUY", "volume": 0.1,
            "price_open": 100.0, "price_current": 122.0, "sl": 98.0,
            "open_time_ts": time.time() - 600.0, "profit": 220.0,
        }]
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos_roi), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 2.0, "mfe_r": 11.0}), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=h1), \
             patch.object(ft_strategy.SwingDonchianStrategy, "confirm_trade_exit", return_value=(False, "hold")), \
             patch.object(engine, "close_position_by_ticket") as close_mock, \
             patch.object(engine, "modify_position_sl", return_value={"success": True, "new_sl": 115.0}):
            engine.manage_active_positions_and_exits(bot)
        close_mock.assert_not_called()

    def test_broker_reanchor_preserves_planned_sl_reference_for_lot_shrink(self):
        from types import SimpleNamespace
        from sal_trade import broker

        info = SimpleNamespace(
            visible=True, digits=2, point=0.01, trade_tick_size=0.01,
            volume_min=0.01, volume_step=0.01, volume_max=100.0,
            trade_stops_level=0, trade_freeze_level=0, filling_mode=2,
        )
        # Signal at 100.0 with SL 98.0 (planned distance 2.0); live ask drifted +0.25R to 100.5.
        # With reanchor_stops_on_fill=True, live SL shifts to 98.5 (distance STILL 2.0) -> lot 0.20 must NOT shrink!
        tick = SimpleNamespace(ask=100.50, bid=100.40)
        cfg = {
            "mt5": {"magic": 777888, "deviation": 20},
            "max_entry_drift_r": 0.35,
            "reanchor_stops_on_fill": True,
            "dynamic_lot_sizing": {"max_risk_usc": 20.0},
        }
        setup_info = {"setup_name": "Swing Donchian-40 (1H)", "risk_reward_ratio": 10.0}
        order_res = SimpleNamespace(retcode=10009, order=901, deal=902, price=100.50, volume=0.20, comment="FreqTrade-Auto")
        with patch.object(broker, "load_config", return_value=cfg), \
             patch.object(broker, "ensure_mt5_connected", return_value=True), \
             patch.object(broker, "resolve_symbol", return_value="ETHUSDc"), \
             patch.object(broker, "is_market_open", return_value=True), \
             patch.object(broker, "validate_order", return_value=(True, "OK", {"risk_usc": 4.0})) as val_mock, \
             patch.object(broker.mt5, "symbol_info", return_value=info), \
             patch.object(broker.mt5, "symbol_info_tick", return_value=tick), \
             patch.object(broker.mt5, "order_calc_profit", return_value=-4.0), \
             patch.object(broker.mt5, "order_check", return_value=SimpleNamespace(retcode=0, comment="OK")), \
             patch.object(broker.mt5, "order_send", return_value=order_res):
            res = broker.execute_order(
                "ETHUSDc", "BUY", 0.20, 98.0, 120.0,
                signal_price=100.0, setup_info=setup_info,
            )
        self.assertTrue(res["success"])
        self.assertEqual(val_mock.call_args[0][2], 0.20)

    def test_normalize_cek_kenapa_and_swing_card_and_signal_bar_minutes(self):
        from sal_trade import signal_features, telegram_bot
        self.assertEqual(engine.normalize_command("/cek_kenapa"), "check")
        self.assertEqual(engine.normalize_command("/kenapa_ga_entry"), "check")

        card = telegram_bot.format_executed_trade_card(
            {"symbol": "EURUSDc", "direction": "SELL", "setup_name": "Swing Donchian-40 (1H)", "htf_bias": "BEARISH", "stop_price": 1.08271, "target_price": 1.05947, "confluence_score_pct": 100.0},
            {"price": 1.0806, "sl": 1.08271, "tp": 1.05947, "ticket": 4844481541, "volume": 0.05},
            {"risk_usc": 10.55, "risk_idr": 174075, "remaining_budget_usc": 39.45},
            0.05,
        )
        self.assertIn("Regime D1", card)
        self.assertNotIn("Multi-TF Score", card)

        # Verify bar_minutes=60 shifts shadow checkpoint cutoff by 60m (not 1m)
        bars = _make_bars([100.5, 100.2, 102.0], spread_hl=0.1, start="2026-01-01T01:00:00Z", freq="30min")
        out = signal_features.shadow_outcome(
            {
                "signal_id": "s1", "symbol": "ETHUSDc", "direction": "BUY",
                "candle_time": "2026-01-01T00:00:00Z", "entry": 100.0, "stop": 98.0, "target": 104.0,
                "spread": 0.0, "entry_is_exec": True, "bar_minutes": 60,
            },
            bars, horizon_min=180, checkpoint_min=30,
        )
        self.assertIsNotNone(out)
        self.assertGreater(out["bars"], 0)

        # Verify INVALID D1 bias on negative/NaN D1 price & walkforward Swing Donchian grid knobs
        strat = ft_strategy.get_strategy_adapter({})
        h1 = _make_bars([100.0] * 60, spread_hl=0.5, freq="1h")
        d1_bad = _make_bars([-1.0] * 60, spread_hl=0.5, freq="1D")
        ind_bad = strat.populate_indicators(h1, {"multi_tf_dfs": {"1d": d1_bad}})
        self.assertEqual(ind_bad["d1_bias"].iloc[-1], "INVALID")
        from scripts import research_walkforward as wf
        patched = wf.apply_params({}, {"channel_period": 30, "chandelier_atr_mult": 4.0})
        self.assertEqual(patched["swing_donchian"]["channel_period"], 30)
        self.assertEqual(patched["trailing_stop"]["atr_mult"], 4.0)

    def test_symbol_entered_since_prevents_same_1h_bar_reentry_on_restart(self):
        from sal_trade import mt5_client
        cfg = {
            "strategy_mode": "swing_donchian",
            "timeframe": "1h",
            "watched_symbols": ["EURUSDc"],
            "mt5": {"magic": 777888},
            "loss_cooldown_sec": 0,
            "symbol_cooldown_sec": 0,
        }
        recent_start = (pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=60)).isoformat()
        h1 = _make_bars([1.08] * 60, spread_hl=0.001, start=recent_start, freq="1h")
        engine.LAST_SCANNED_BAR.clear()
        bot = MagicMock()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0.0001, "digits": 5}), \
             patch.object(engine, "get_ohlcv", return_value=h1), \
             patch.object(engine, "symbol_entered_since", return_value=True) as dealt_mock, \
             patch.object(engine, "evaluate_market_setup") as eval_mock:
            engine.scan_markets_and_execute(bot)
        dealt_mock.assert_called_once()
        eval_mock.assert_not_called()
        # Also verify symbol_entered_since handles bare non-tuple mocks safely
        with patch.object(mt5_client, "ensure_mt5_connected", return_value=True), \
             patch.object(mt5_client, "resolve_symbol", return_value="EURUSDc"), \
             patch.object(mt5_client.mt5, "history_deals_get", return_value=MagicMock()):
            self.assertFalse(mt5_client.symbol_entered_since("EURUSDc", 1700000000.0, [777888]))


if __name__ == "__main__":
    unittest.main()
