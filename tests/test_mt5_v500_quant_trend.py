"""Regression & integration-mock test suite for v5.0.0 Quant Trend + AI Filter."""

import io
import json
import os
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import (
    ai_filter,
    credentials,
    engine,
    ft_strategy,
    mt5_client,
    replay,
    risk_guardian,
    strategy,
    telegram_bot,
    telemetry_logger,
)


def _make_bars(closes, spread_hl=0.5, volumes=None, start="2026-06-01T00:00:00Z", freq="15min"):
    dates = pd.date_range(start=start, periods=len(closes), freq=freq, tz="UTC")
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) + spread_hl
    lows = np.minimum(opens, closes) - spread_hl
    vols = np.full(len(closes), 100.0) if volumes is None else np.asarray(volumes, dtype=float)
    return pd.DataFrame({
        "date": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    })


def _make_sideways_bars(count=80, center=100000.0, freq="15min"):
    closes = [center + 30.0 * np.sin(i * 0.9) for i in range(count)]
    return _make_bars(closes, spread_hl=20.0, freq=freq)


def _make_trending_long_bars(count=90, start_price=100000.0, freq="15min"):
    # Flat base followed by steady climb with pullbacks so EMA20 > EMA50,
    # ADX is elevated (trend_strength >= 0.5), and RSI stays inside [45, 75].
    closes = [start_price] * 35
    px = start_price
    for i in range(count - 35):
        step = -120.0 if (i % 3 == 2) else 110.0
        px += step
        closes.append(px)
    vols = [100.0] * (count - 1) + [180.0]
    return _make_bars(closes, spread_hl=20.0, volumes=vols, freq=freq)


def _make_trending_short_bars(count=90, start_price=100000.0, freq="15min"):
    closes = [start_price] * 35
    px = start_price
    for i in range(count - 35):
        step = 120.0 if (i % 3 == 2) else -110.0
        px += step
        closes.append(px)
    vols = [100.0] * (count - 1) + [180.0]
    return _make_bars(closes, spread_hl=20.0, volumes=vols, freq=freq)


def _quant_cfg(**overrides):
    cfg = {
        "version": "5.0.0",
        "strategy_mode": "quant_trend",
        "timeframe": "15m",
        "watched_symbols": ["BTCUSDc"],
        "auto_execution": True,
        "max_open_trades": 4,
        "max_same_direction_positions": 3,
        "max_positions_per_cluster": 1,
        "max_daily_loss_usc": 50.0,
        "max_loss_per_trade_usc": 20.0,
        "min_reward_risk": 1.25,
        "min_price_reward_risk": 1.25,
        "min_net_reward_risk": 1.0,
        "symbol_cooldown_sec": 0,
        "loss_cooldown_sec": 0,
        "cluster_cooldown_sec": 0,
        "bep_enabled": False,
        "bep_trigger_r": 99.0,
        "use_custom_stoploss": False,
        "custom_exit": {"enabled": False},
        "signal_logging": {"enabled": False},
        "quant_trend": {
            "ema_fast": 20,
            "ema_slow": 50,
            "rsi_period": 14,
            "atr_period": 14,
            "sl_atr_mult": 5.0,
            "tp_rr": 3.0,
            "min_volume_ratio": 1.0,
            "min_trend_strength": 0.5,
            "rsi_long_min": 45.0,
            "rsi_long_max": 75.0,
            "rsi_short_min": 25.0,
            "rsi_short_max": 55.0,
            "max_spread_to_sl": 0.25,
        },
        "ai_filter": {
            "openai": {
                "enabled": True,
                "api_key": "sk-test-key",
                "model": "gpt-4o-mini",
                "min_confidence": 75.0,
                "timeout_sec": 20.0,
                "require_approval": True,
                "allow_adaptive_sizing": True,
                "min_risk_pct": 0.5,
                "max_risk_pct": 2.0,
                "min_sl_atr_mult": 1.5,
                "max_sl_atr_mult": 5.0,
                "min_tp_rr": 1.5,
                "max_tp_rr": 5.0,
            },
            "gemini": {"enabled": False},
        },
        "dynamic_lot_sizing": {
            "enabled": True,
            "risk_pct": 2.0,
            "min_risk_usc": 3.0,
            "max_risk_usc": 20.0,
            "risk_tiering_enabled": False,
        },
        "partial_take_profit": {
            "enabled": True,
            "mode": "pnl_pct",
            "trigger_pnl_pct": 15.0,
            "leverage": 15.0,
            "ratio": 0.5,
            "move_sl_to_bep": True,
        },
        "trailing_stop": {
            "enabled": True,
            "mode": "r_multiple",
            "activation_r": 0.8,
            "trail_distance_r": 0.45,
        },
        "mt5": {"magic": 777888, "deviation": 20},
    }
    cfg.update(overrides)
    return cfg


class QuantTrendStrategyTests(unittest.TestCase):
    def test_strategy_adapter_dispatch(self):
        qt = ft_strategy.get_strategy_adapter({"strategy_mode": "quant_trend"})
        sd = ft_strategy.get_strategy_adapter({"strategy_mode": "swing_donchian"})
        self.assertIsInstance(qt, ft_strategy.QuantTrendStrategy)
        self.assertIsInstance(sd, ft_strategy.SwingDonchianStrategy)
        self.assertEqual(qt.timeframe, "15m")
        self.assertEqual(qt.startup_candle_count, 60)

    def test_sideways_market_rejected_without_calling_ai(self):
        cfg = _quant_cfg()
        df_sideways = _make_sideways_bars()
        ai_mock = MagicMock()
        res = strategy.evaluate_market_setup(
            "BTCUSDc", df_sideways, spread_price=10.0, digits=2,
            multi_tf_dfs={"5m": _make_sideways_bars(60, freq="5min"), "1h": _make_sideways_bars(60, freq="1h")},
            config=cfg, query_broker=False, ai_evaluator=ai_mock,
        )
        self.assertFalse(res["has_setup"])
        self.assertEqual(res["regime"], "SIDEWAYS")
        self.assertIn("Sideways", res["reason"])
        ai_mock.assert_not_called()

    def test_trending_long_and_short_setups_call_ai_evaluator(self):
        cfg = _quant_cfg()
        df_long = _make_trending_long_bars()
        df_short = _make_trending_short_bars()
        mtf_long = {
            "5m": _make_trending_long_bars(70, freq="5min"),
            "1h": _make_trending_long_bars(70, freq="1h"),
        }
        mtf_short = {
            "5m": _make_trending_short_bars(70, freq="5min"),
            "1h": _make_trending_short_bars(70, freq="1h"),
        }
        ai_decision = {
            "approved": True,
            "confidence": 86.0,
            "quality": "A",
            "risk_pct": 1.0,
            "sl_atr_mult": 2.2,
            "tp_rr": 3.0,
            "reason": "Clean EMA20/50 trend",
        }
        ai_long = MagicMock(return_value=dict(ai_decision))
        res_long = strategy.evaluate_market_setup(
            "BTCUSDc", df_long, spread_price=10.0, digits=2,
            multi_tf_dfs=mtf_long, config=cfg, query_broker=False, ai_evaluator=ai_long,
        )
        ai_long.assert_called_once()
        self.assertTrue(res_long["has_setup"], msg=res_long.get("reason"))
        self.assertEqual(res_long["direction"], "BUY")
        self.assertEqual(res_long["regime"], "TRENDING")
        self.assertGreaterEqual(res_long["trend_strength"], 0.5)
        self.assertGreaterEqual(res_long["rvol"], 1.0)
        self.assertEqual(res_long["ai_risk_pct"], 1.0)
        self.assertLess(res_long["stop_price"], res_long["entry_price"])
        self.assertGreater(res_long["target_price"], res_long["entry_price"])

        ai_short = MagicMock(return_value=dict(ai_decision))
        res_short = strategy.evaluate_market_setup(
            "BTCUSDc", df_short, spread_price=10.0, digits=2,
            multi_tf_dfs=mtf_short, config=cfg, query_broker=False, ai_evaluator=ai_short,
        )
        ai_short.assert_called_once()
        self.assertTrue(res_short["has_setup"], msg=res_short.get("reason"))
        self.assertEqual(res_short["direction"], "SELL")
        self.assertEqual(res_short["regime"], "TRENDING")
        self.assertGreaterEqual(res_short["trend_strength"], 0.5)
        self.assertGreaterEqual(res_short["rvol"], 1.0)
        self.assertGreater(res_short["stop_price"], res_short["entry_price"])
        self.assertLess(res_short["target_price"], res_short["entry_price"])


class OpenAIFilterTests(unittest.TestCase):
    def test_gemini_disabled_and_only_openai_endpoint_called(self):
        cfg = _quant_cfg()
        called_urls = []

        def fake_requester(url, payload, headers, timeout):
            called_urls.append(url)
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "approve": True,
                            "confidence": 82,
                            "quality": "A",
                            "risk_pct": 1.0,
                            "sl_atr_mult": 2.2,
                            "tp_rr": 3.0,
                            "reason": "Confirmed momentum",
                        })
                    }
                }]
            }

        res = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=fake_requester)
        self.assertTrue(res["approved"])
        self.assertEqual(len(called_urls), 1)
        self.assertIn("openai.com", called_urls[0])
        self.assertNotIn("generativelanguage", called_urls[0])

    def test_missing_api_key_fails_closed(self):
        cfg = _quant_cfg()
        cfg["ai_filter"]["openai"]["api_key"] = ""
        requester = MagicMock()
        res = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=requester)
        self.assertFalse(res["approved"])
        self.assertIn("missing", res["reason"].lower())
        requester.assert_not_called()

    def test_http_and_json_exception_fail_closed_and_redact_api_key(self):
        secret = "sk-super-secret-leak-98765"
        cfg = _quant_cfg()
        cfg["ai_filter"]["openai"]["api_key"] = secret

        def http_fail(url, payload, headers, timeout):
            raise urllib.error.HTTPError(
                url, 401, f"Unauthorized with key {secret}", hdrs=None, fp=None
            )

        res_http = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=http_fail)
        self.assertFalse(res_http["approved"])
        self.assertFalse(res_http["retryable"])
        self.assertNotIn(secret, res_http["reason"])
        self.assertIn("[REDACTED]", res_http["reason"])

        def json_fail(url, payload, headers, timeout):
            raise ValueError(f"Malformed JSON for {secret}")

        res_json = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=json_fail)
        self.assertFalse(res_json["approved"])
        self.assertNotIn(secret, res_json["reason"])
        self.assertIn("[REDACTED]", res_json["reason"])

    def test_low_confidence_rejected_even_when_approve_true(self):
        cfg = _quant_cfg()

        def low_conf(url, payload, headers, timeout):
            return {
                "approve": True,
                "confidence": 74.9,
                "quality": "B",
                "risk_pct": 1.0,
                "sl_atr_mult": 2.2,
                "tp_rr": 3.0,
                "reason": "Marginal signal",
            }

        res = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=low_conf)
        self.assertFalse(res["approved"])
        self.assertEqual(res["confidence"], 74.9)
        self.assertFalse(res["adaptive_applied"])

    def test_rejects_malformed_ai_approval_and_out_of_range_confidence(self):
        cfg = _quant_cfg()
        for approve, confidence in (({"decision": "no"}, 90), (1, 90), ("true", 90), (True, 101)):
            with self.subTest(approve=approve, confidence=confidence):
                requester = MagicMock(return_value={"approve": approve, "confidence": confidence})
                response = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=requester)
                self.assertFalse(response["approved"])
                self.assertTrue(response["reason"].startswith("OpenAI error: ValueError:"))

    def test_adaptive_sizing_applied_and_out_of_bounds_clamped(self):
        cfg = _quant_cfg()

        def in_bounds(url, payload, headers, timeout):
            return {
                "approve": True,
                "confidence": 85.0,
                "quality": "A",
                "risk_pct": 1.0,
                "sl_atr_mult": 2.2,
                "tp_rr": 3.0,
                "reason": "High conviction",
            }

        res_ok = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=in_bounds)
        self.assertTrue(res_ok["approved"])
        self.assertTrue(res_ok["adaptive_applied"])
        self.assertEqual(res_ok["risk_pct"], 1.0)
        self.assertEqual(res_ok["sl_atr_mult"], 2.2)
        self.assertEqual(res_ok["tp_rr"], 3.0)

        def out_of_bounds(url, payload, headers, timeout):
            return {
                "approve": True,
                "confidence": 92.0,
                "quality": "A",
                "risk_pct": 99.0,
                "sl_atr_mult": 99.0,
                "tp_rr": 99.0,
                "reason": "Extreme recommendation",
            }

        res_clamped = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=out_of_bounds)
        self.assertTrue(res_clamped["approved"])
        self.assertEqual(res_clamped["risk_pct"], 2.0)
        self.assertEqual(res_clamped["sl_atr_mult"], 5.0)
        self.assertEqual(res_clamped["tp_rr"], 5.0)


    def test_nusagate_base_url_max_tokens_and_daily_budget_cap(self):
        cfg = _quant_cfg()
        cfg["ai_filter"]["openai"]["base_url"] = "https://api.nusagate.com/v1"
        cfg["ai_filter"]["openai"]["model"] = "glm-5.3-flash"
        cfg["ai_filter"]["openai"]["max_tokens"] = 180
        cfg["ai_filter"]["openai"]["max_daily_calls"] = 2

        captured = []
        def ok_requester(url, payload, headers, timeout):
            captured.append((url, payload))
            return {"choices": [{"message": {"content": json.dumps({
                "approve": True, "confidence": 82.0, "quality": "A",
                "risk_pct": 1.0, "sl_atr_mult": 2.2, "tp_rr": 3.0, "reason": "Aligned",
            })}}]}

        ai_filter.reset_daily_call_budget()
        try:
            r1 = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=ok_requester)
            r2 = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=ok_requester)
            r3 = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=ok_requester)
            self.assertTrue(r1["approved"])
            self.assertTrue(r2["approved"])
            self.assertFalse(r3["approved"])
            self.assertIn("daily call cap", r3["reason"])
            self.assertEqual(len(captured), 2)
            self.assertEqual(captured[0][0], "https://api.nusagate.com/v1/chat/completions")
            self.assertEqual(captured[0][1]["max_tokens"], 180)
            self.assertEqual(captured[0][1]["model"], "glm-5.3-flash")
        finally:
            ai_filter.reset_daily_call_budget()


class CredentialsAndRiskTests(unittest.TestCase):
    def test_load_config_file_reads_secrets_and_env_override_without_leaking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg_path = root / "config.json"
            sec_path = root / "secrets.json"
            raw_cfg = {
                "version": "5.0.0",
                "ai_filter": {"openai": {"enabled": True, "model": "gpt-4o-mini"}},
                "telegram": {"chat_id": "100", "owner_id": "100"},
            }
            cfg_path.write_text(json.dumps(raw_cfg), encoding="utf-8")
            sec_path.write_text(json.dumps({"openai_api_key": "sk-local-file-111"}), encoding="utf-8")

            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
                loaded = credentials.load_config_file(cfg_path)
                settings = credentials.openai_settings(loaded)
                self.assertEqual(settings["api_key"], "sk-local-file-111")

            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-env-override-222"}, clear=False):
                loaded_env = credentials.load_config_file(cfg_path)
                settings_env = credentials.openai_settings(loaded_env)
                self.assertEqual(settings_env["api_key"], "sk-env-override-222")

            on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("api_key", on_disk["ai_filter"]["openai"])
            self.assertNotIn("sk-local-file-111", cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("sk-env-override-222", cfg_path.read_text(encoding="utf-8"))

    def test_dynamic_lot_honors_ai_risk_pct_and_quality_label(self):
        cfg = _quant_cfg()
        s_info = SimpleNamespace(volume_step=0.01, volume_min=0.01, volume_max=100.0)
        setup_1pct = {"ai_risk_pct": 1.0, "quality": "A"}
        setup_2pct = {"ai_risk_pct": 2.0, "quality": "A"}

        with patch.object(risk_guardian, "ensure_mt5_connected", return_value=True), \
             patch.object(risk_guardian.mt5, "order_calc_profit", return_value=-100.0), \
             patch.object(risk_guardian.mt5, "symbol_info", return_value=s_info):
            lot_1 = risk_guardian.calculate_dynamic_lot(
                "BTCUSDc", "BUY", 100000.0, 99900.0,
                config=cfg, account_equity=1000.0, setup_info=setup_1pct,
            )
            lot_2 = risk_guardian.calculate_dynamic_lot(
                "BTCUSDc", "BUY", 100000.0, 99900.0,
                config=cfg, account_equity=1000.0, setup_info=setup_2pct,
            )
        self.assertEqual(lot_1, 0.10)
        self.assertEqual(lot_2, 0.20)
        self.assertEqual(setup_1pct["risk_tier"], "Quality A (1.0%)")
        self.assertEqual(setup_2pct["risk_tier"], "Quality A (2.0%)")


class EngineAndReplayV500Tests(unittest.TestCase):
    def setUp(self):
        engine.LAST_SCANNED_BAR.clear()
        engine.LAST_AI_RETRY_BAR.clear()
        engine.LAST_ALERTED.clear()
        engine.LAST_CLUSTER_ENTRY.clear()
        engine.LAST_FAILED.clear()
        engine.POSITION_MEMORY.clear()

    def tearDown(self):
        engine.LAST_SCANNED_BAR.clear()
        engine.LAST_AI_RETRY_BAR.clear()
        engine.LAST_ALERTED.clear()
        engine.LAST_CLUSTER_ENTRY.clear()
        engine.LAST_FAILED.clear()
        engine.POSITION_MEMORY.clear()

    def test_scan_markets_sideways_logs_skip_and_never_calls_ai(self):
        cfg = _quant_cfg()
        df_side = _make_sideways_bars()
        bot = MagicMock()
        buf = io.StringIO()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=df_side), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(ai_filter, "evaluate_ai_filter") as ai_mock, \
             patch.object(engine, "execute_order") as exec_mock, \
             redirect_stdout(buf):
            engine.scan_markets_and_execute(bot)
        out = buf.getvalue()
        self.assertIn("[INFO] Price=", out)
        self.assertIn("Signal=none Regime=SIDEWAYS Position=NO", out)
        self.assertIn("[SKIP] Sideways market.", out)
        ai_mock.assert_not_called()
        exec_mock.assert_not_called()

    def test_scan_markets_executes_approved_signal_and_deduplicates_same_15m_bar(self):
        cfg = _quant_cfg()
        df_long = _make_trending_long_bars()
        mtf = {
            "5m": _make_trending_long_bars(70, freq="5min"),
            "1h": _make_trending_long_bars(70, freq="1h"),
        }
        bot = MagicMock()
        ai_ok = {
            "enabled": True,
            "provider": "openai",
            "approved": True,
            "confidence": 88.0,
            "quality": "A",
            "risk_pct": 1.0,
            "sl_atr_mult": 2.2,
            "tp_rr": 3.0,
            "reason": "Strong bullish trend",
            "adaptive_applied": True,
        }
        exec_res = {
            "success": True,
            "ticket": 99001,
            "volume": 0.10,
            "price": float(df_long["close"].iloc[-1]) + 10.0,
            "sl": 99500.0,
            "tp": 106000.0,
            "risk_reward_ratio": 3.0,
            "risk_info": {"risk_usc": 10.0, "risk_idr": 165000, "remaining_budget_usc": 40.0, "balance": 1000.0},
        }
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=df_long), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value=mtf), \
             patch.object(ai_filter, "evaluate_ai_filter", return_value=ai_ok) as ai_mock, \
             patch.object(engine, "get_symbol_lot", return_value=0.10), \
             patch.object(engine, "execute_order", return_value=exec_res) as exec_mock, \
             patch.object(engine, "register_execution"), \
             patch.object(engine, "log_signal_decision"), \
             patch.object(engine, "format_executed_trade_card", wraps=telegram_bot.format_executed_trade_card) as card_mock, \
             redirect_stdout(io.StringIO()):
            engine.scan_markets_and_execute(bot)
            # Second scan on the exact same 15m bar must skip via LAST_SCANNED_BAR
            engine.scan_markets_and_execute(bot)

        ai_mock.assert_called_once()
        exec_mock.assert_called_once()
        card_mock.assert_called_once()
        bot.send_message.assert_called_once()
        sent_card = bot.send_message.call_args[0][0]
        self.assertIn("AI ANALYSIS", sent_card)
        self.assertIn("OPEN POSITION", sent_card)

    def test_scan_markets_retries_ai_timeout_once_and_reports_entry_outcome(self):
        cfg = _quant_cfg()
        df = _make_trending_long_bars()
        approved = {
            "approve": True, "confidence": 88.0, "quality": "A",
            "risk_pct": 1.0, "sl_atr_mult": 2.0, "tp_rr": 2.0,
            "reason": "Trend confirmed",
        }
        fill = {
            "success": True, "ticket": 99001, "volume": 0.01,
            "price": float(df["close"].iloc[-1]), "sl": 99500.0, "tp": 106000.0,
            "risk_info": {"risk_usc": 5.0, "remaining_budget_usc": 40.0, "balance": 1000.0},
        }
        cases = (
            ("approved", approved, fill, "OPEN POSITION"),
            ("risk blocked", approved, {"success": False, "risk_rejected": True, "error": "Risk cap"}, "ENTRY TERTAHAN"),
            ("retry exhausted", TimeoutError(), None, "Setup dilewati setelah pemeriksaan ulang"),
        )
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as tmp_budget, \
             patch.object(ai_filter, "CALL_BUDGET_PATH", Path(tmp_budget) / "ai_call_budget.json"):
            for case, outcome, order_result, last_message in cases:
                with self.subTest(case=case), ExitStack() as stack:
                    for obj, attr, val in (
                        (engine, "LAST_SCANNED_BAR", {}),
                        (engine, "LAST_AI_RETRY_BAR", {}),
                        (engine, "LAST_ALERTED", {}),
                    ):
                        stack.enter_context(patch.object(obj, attr, val))
                    stack.enter_context(patch.object(engine, "load_config", return_value=cfg))
                    stack.enter_context(patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}))
                    stack.enter_context(patch.object(engine, "get_open_positions", return_value=[]))
                    stack.enter_context(patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}))
                    stack.enter_context(patch.object(engine, "is_market_open", return_value=True))
                    stack.enter_context(patch.object(engine, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}))
                    stack.enter_context(patch.object(engine, "get_ohlcv", return_value=df))
                    stack.enter_context(patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}))
                    requester = stack.enter_context(patch.object(ai_filter, "_default_requester", side_effect=[TimeoutError(), outcome]))
                    stack.enter_context(patch.object(engine, "get_symbol_lot", return_value=0.01))
                    execute = stack.enter_context(patch.object(engine, "execute_order", return_value=order_result))
                    stack.enter_context(patch.object(engine, "register_execution", side_effect=OSError("telemetry unavailable")))
                    log_error = stack.enter_context(patch.object(engine, "log_error"))
                    stack.enter_context(patch.object(engine, "log_signal_decision"))
                    stack.enter_context(redirect_stdout(io.StringIO()))

                    bot = MagicMock()
                    engine.scan_markets_and_execute(bot)
                    execute.assert_not_called()
                    self.assertIn("Konfirmasi AI tertunda", bot.send_message.call_args.args[0])

                    engine.scan_markets_and_execute(bot)
                    engine.scan_markets_and_execute(bot)
                    self.assertEqual(requester.call_count, 2)
                    self.assertEqual(execute.call_count, int(order_result is not None))
                    self.assertEqual(bot.send_message.call_count, 2)
                    self.assertIn(last_message, bot.send_message.call_args.args[0])
                    self.assertEqual(log_error.call_count, int(last_message == "OPEN POSITION"))

    def test_engine_partial_tp_reports_rounded_fill_and_moves_bep(self):
        cfg = _quant_cfg()
        bot = MagicMock()
        # 15% leveraged PnL triggers the 50% request. Lot rounding leaves a 0.02-lot runner.
        pos = [{
            "ticket": 8801,
            "symbol": "BTCUSDc",
            "direction": "BUY",
            "volume": 0.03,
            "price_open": 100000.0,
            "price_current": 101000.0,
            "sl": 99000.0,
            "open_time_ts": 1700000000.0,
            "profit": 100.0,
        }]
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 1000.0, "mfe_r": 1.0}), \
             patch.object(engine, "position_has_exit_deals", return_value=False), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "partial_close_position", return_value={"success": True, "closed_volume": 0.01, "remaining_volume": 0.02}) as partial_mock, \
             patch.object(engine, "modify_position_bep", return_value={"success": True, "new_sl": 100010.0}) as bep_mock, \
             patch.object(engine, "record_stop_change"):
            engine.manage_active_positions_and_exits(bot)
        partial_mock.assert_called_once_with(8801, ratio=0.5, comment="TP1-Partial")
        bep_mock.assert_called_once_with(8801)
        bot.send_message.assert_called_once()
        msg = bot.send_message.call_args[0][0]
        self.assertIn("+15.0%", msg)
        self.assertIn("0.01 Lot` (33.3% volume awal)", msg)
        self.assertIn("0.02 Lot", msg)

    def test_replay_partial_tp_pnl_pct_closes_half_and_moves_sl_to_bep(self):
        # Build trending BUY setup over 90 bars, then +1.1% close on bar 90 (triggers 15% PnL at 15x lev),
        # then pullback to entry (100000) so BEP stop exits the remaining 50%.
        df_trend = _make_trending_long_bars(90, start_price=100000.0, freq="15min")
        entry_px = float(df_trend["close"].iloc[-1])
        # Next bar opens at entry_px, stays safely inside SL/TP, and closes +1.1% above entry (+16.5% PnL at 15x)
        bar_tp1 = entry_px * 1.011
        # Following bar drops back to entry_px * 0.999 to trigger BEP stop
        bar_bep_hit = entry_px * 0.999
        closes = list(df_trend["close"]) + [bar_tp1, bar_bep_hit]
        vols = list(df_trend["volume"]) + [150.0, 150.0]
        df = _make_bars(closes, spread_hl=20.0, volumes=vols, freq="15min")
        spec = replay.ReplaySpec(
            symbol="BTCUSDc",
            volume=0.10,
            money_per_price_unit_per_lot=1.0,
            spread_price=0.0,
            point=0.01,
            tick_size=0.01,
            digits=2,
            base_minutes=15,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=100.0,
        )
        cfg = _quant_cfg(
            budget=2000.0,
            max_daily_loss_usc=200.0,
            max_loss_per_trade_usc=100.0,
            dynamic_lot_sizing={"enabled": False},
            trailing_stop={"enabled": False},
            trade_costs={
                "require_configured": True,
                "default": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 0.0},
            },
            daily_timezone="UTC",
        )
        res = replay.replay(df, spec, cfg, start=df["date"].iloc[90], monte_carlo_replays=1)
        self.assertGreaterEqual(len(res["trades"]), 1, msg=f"rejected={res.get('rejected')}")
        trade = res["trades"][0]
        self.assertTrue(trade["partial_tp_hit"])
        self.assertGreaterEqual(trade["final_sl"], trade["entry"])
        self.assertGreater(trade["net_pnl_usc"], 0.0)

        min_lot_spec = replace(spec, volume=spec.volume_min)
        min_lot_result = replay.replay(df, min_lot_spec, cfg, start=df["date"].iloc[90], monte_carlo_replays=1)
        self.assertEqual(len(min_lot_result["trades"]), 1)
        min_trade = min_lot_result["trades"][0]
        self.assertFalse(min_trade["partial_tp_hit"])
        self.assertGreaterEqual(min_trade["final_sl"], min_trade["entry"])
        self.assertAlmostEqual(min_trade["net_pnl_usc"], 0.0, places=2)


class TelegramV500CardAndMatrixTests(unittest.TestCase):
    def test_format_executed_trade_card_quant_trend(self):
        setup = {
            "symbol": "BTCUSDc",
            "direction": "BUY",
            "strategy_mode": "quant_trend",
            "regime": "TRENDING",
            "quality": "A",
            "ai_risk_pct": 1.0,
            "sl_atr_mult": 2.2,
            "tp_rr": 3.0,
            "stop_price": 99500.0,
            "target_price": 101500.0,
            "ai_filter": {
                "enabled": True,
                "confidence": 87.5,
                "quality": "A",
                "risk_pct": 1.0,
                "sl_atr_mult": 2.2,
                "tp_rr": 3.0,
                "reason": "Strong bullish continuation",
            },
        }
        exec_res = {"ticket": 123456, "volume": 0.05, "price": 100000.0, "sl": 99500.0, "tp": 101500.0, "risk_reward_ratio": 3.0}
        risk_info = {"risk_usc": 10.0, "risk_idr": 165000, "remaining_budget_usc": 40.0, "balance": 1000.0}
        card = telegram_bot.format_executed_trade_card(setup, exec_res, risk_info, 0.05)
        for expected in ("AI ANALYSIS", "Confidence", "87.5%", "Quality", "Risk", "1.0%", "SL ATR", "2.2", "TP RR", "3.0", "OPEN POSITION"):
            self.assertIn(expected, card)

    def test_handle_matrix_command_quant_trend(self):
        cfg = _quant_cfg()
        df_15m = _make_trending_long_bars()
        mtf = {
            "5m": _make_trending_long_bars(65, freq="5min"),
            "15m": df_15m,
            "1h": _make_trending_long_bars(65, freq="1h"),
        }
        bot = MagicMock()
        with patch.object(telegram_bot, "load_config", return_value=cfg), \
             patch("sal_trade.mt5_client.get_ohlcv", return_value=df_15m), \
             patch.object(telegram_bot, "get_multi_timeframe_ohlcv", return_value=mtf), \
             patch.object(telegram_bot, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}):
            telegram_bot.handle_matrix_command(bot)
        bot.send_message.assert_called_once()
        card = bot.send_message.call_args[0][0]
        self.assertIn("MATRIKS QUANT TREND", card)
        self.assertIn("BTCUSDc", card)
        self.assertIn("OpenAI", card)
        self.assertIn("Gemini", card)


class LineByLineAuditFixTests(unittest.TestCase):
    def test_partial_close_position_detects_partial_fill_and_zero_volume(self):
        from sal_trade import broker

        pos = SimpleNamespace(ticket=9101, symbol="BTCUSDc", volume=0.05, type=0, magic=777888)
        info = SimpleNamespace(volume_step=0.01, volume_min=0.01, volume_max=100.0, filling_mode=2)
        tick = SimpleNamespace(bid=50000.0, ask=50010.0)
        partial_res = SimpleNamespace(retcode=broker.mt5.TRADE_RETCODE_DONE_PARTIAL, volume=0.0, price=50000.0)
        with patch.object(broker, "ensure_mt5_connected", return_value=True), \
             patch.object(broker, "load_config", return_value={"mt5": {"deviation": 20}}), \
             patch.object(broker.mt5, "positions_get", return_value=[pos]), \
             patch.object(broker.mt5, "symbol_info", return_value=info), \
             patch.object(broker.mt5, "symbol_info_tick", return_value=tick), \
             patch.object(broker.mt5, "order_send", return_value=partial_res):
            res = broker.partial_close_position(9101, ratio=0.5)
        self.assertTrue(res["success"])
        self.assertTrue(res["partial_fill"])
        self.assertEqual(res["closed_volume"], 0.0)
        self.assertEqual(res["remaining_volume"], 0.05)

    def test_deals_summary_rounds_ieee754_breakeven_dust(self):
        d_in = SimpleNamespace(position_id=101, ticket=1, entry=mt5_client.mt5.DEAL_ENTRY_IN, volume=0.01, profit=0.0, commission=-0.10, swap=0.0)
        d_out = SimpleNamespace(position_id=101, ticket=2, entry=mt5_client.mt5.DEAL_ENTRY_OUT, volume=0.01, profit=0.30, commission=-0.20, swap=0.0)
        with patch.object(mt5_client, "_today_trading_deals", return_value=[d_in, d_out]), \
             patch.object(mt5_client.mt5, "history_deals_get", return_value=[d_in, d_out]), \
             patch.object(mt5_client, "load_config", return_value={"daily_timezone": "Asia/Jakarta"}):
            summary = mt5_client.get_today_deals_summary()
        self.assertEqual(summary["total_trades"], 1)
        self.assertEqual(summary["breakeven"], 1)
        self.assertEqual(summary["losses"], 0)
        self.assertIsNone(summary["profit_factor"])

    def test_engine_retries_pending_tp1_bep_when_bep_enabled_false(self):
        cfg = _quant_cfg()
        bot = MagicMock()
        pos = [{
            "ticket": 9202, "symbol": "BTCUSDc", "direction": "BUY", "volume": 0.02,
            "price_open": 50000.0, "price_current": 50600.0, "sl": 49500.0, "tp": 51000.0,
            "open_time_ts": 1000.0, "profit": 12.0,
        }]
        engine.POSITION_MEMORY.clear()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True}), \
             patch.object(engine, "get_open_positions", return_value=pos), \
             patch.object(engine, "record_closed_positions_telemetry"), \
             patch.object(engine, "update_position_telemetry"), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 500.0, "mfe_r": 1.2}), \
             patch.object(engine, "position_has_exit_deals", return_value=False), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "partial_close_position", return_value={"success": True, "closed_volume": 0.01, "remaining_volume": 0.01}), \
             patch.object(engine, "modify_position_bep", side_effect=[{"success": False, "error": "temporary"}, {"success": True, "new_sl": 50005.0}]) as bep_m, \
             patch.object(engine, "record_stop_change"):
            engine.manage_active_positions_and_exits(bot)
            self.assertTrue(engine.POSITION_MEMORY[9202].get("tp1_bep_pending"))
            engine.POSITION_MEMORY[9202]["bep_retry_at"] = 0.0
            engine.manage_active_positions_and_exits(bot)
            self.assertFalse(engine.POSITION_MEMORY[9202].get("tp1_bep_pending", False))
            self.assertEqual(bep_m.call_count, 2)
        engine.POSITION_MEMORY.clear()

    def test_telegram_send_message_splits_long_payload(self):
        bot = telegram_bot.TelegramBot("1:x", "10", "10")
        long_msg = ("Line entry\n" * 500).strip()
        with patch.object(bot, "api_request", return_value={"ok": True}) as req_m:
            res = bot.send_message(long_msg, reply_markup={"keyboard": []})
        self.assertTrue(res["ok"])
        self.assertGreater(req_m.call_count, 1)
        for idx, call in enumerate(req_m.call_args_list):
            payload = call.args[1]
            self.assertLessEqual(len(payload["text"]), 4096)
            if idx < len(req_m.call_args_list) - 1:
                self.assertNotIn("reply_markup", payload)
            else:
                self.assertIn("reply_markup", payload)

    def test_reserved_risk_does_not_double_count_accrued_negative_swap(self):
        cfg = {"trade_costs": {"require_configured": False, "default": {"commission_per_lot_usc": 1.0, "expected_swap_per_lot_usc": 3.0, "slippage_points": 0.0}, "symbols": {}}}
        pos = [{"symbol": "BTCUSDc", "direction": "BUY", "volume": 1.0, "price_current": 50000.0, "sl": 49900.0, "swap": -2.0}]
        with patch.object(risk_guardian, "load_config", return_value=cfg), \
             patch.object(risk_guardian.mt5, "order_calc_profit", return_value=-100.0):
            reserved = risk_guardian.calculate_reserved_risk(pos)
        # 100.0 SL loss + 1.0 commission + max(0, 3.0 - 2.0 accrued) = 102.0 (not 104.0)
        self.assertAlmostEqual(reserved, 102.0, places=4)

    def test_roi_exit_comment_not_tagged_as_manual_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(telemetry_logger, "CSV_PATH", os.path.join(tmp, "snap.csv")), \
                 patch.object(telemetry_logger, "TRACKER_STATE_PATH", os.path.join(tmp, "state.json")), \
                 patch.object(telemetry_logger, "ACTIVE_TRACKERS", {303: {"symbol": "BTCUSDc", "direction": "BUY", "volume": 0.01, "open_price": 50000.0, "sl": 49500.0, "tp": 51000.0, "initial_sl": 49500.0, "initial_risk": 500.0, "open_ts": 1000.0, "next_bucket_min": 5, "mfe_r": 2.0, "mae_r": 0.0, "mfe_minutes": 5.0, "mae_minutes": 0.0, "partial_tp_hit": False}}), \
                 patch.object(telemetry_logger, "_LOADED_FROM", None), \
                 patch.object(telemetry_logger.mt5, "history_deals_get", return_value=[
                     SimpleNamespace(entry=telemetry_logger.mt5.DEAL_ENTRY_IN, time=1000, price=50000.0, volume=0.01, profit=0.0, commission=0.0, swap=0.0, fee=0.0, comment=""),
                     SimpleNamespace(entry=telemetry_logger.mt5.DEAL_ENTRY_OUT, time=1300, price=51000.0, volume=0.01, profit=10.0, commission=0.0, swap=0.0, fee=0.0, comment="ROI-2.0R"),
                 ]), \
                 patch.object(telemetry_logger, "append_telemetry_row") as app_m:
                telemetry_logger.record_closed_positions_telemetry([])
            app_m.assert_called_once()
            self.assertEqual(app_m.call_args.kwargs["exit_reason"], "CUSTOM_EXIT")

    def test_glm_thinking_disabled_and_think_block_stripping(self):
        cfg = _quant_cfg()
        cfg["ai_filter"]["openai"]["model"] = "glm-5.3-flash"
        captured = []

        def fake_req(url, payload, headers, timeout):
            captured.append(payload)
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "<think>internal chain</think>\n" + json.dumps({
                            "approve": True, "confidence": 80.0, "quality": "A",
                            "risk_pct": 1.0, "sl_atr_mult": 2.0, "tp_rr": 2.0, "reason": "Clean trend",
                        })
                    },
                }]
            }

        res = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=fake_req)
        self.assertTrue(res["approved"])
        self.assertEqual(captured[0].get("thinking"), {"type": "disabled"})

    def test_truncated_length_and_429_are_retryable(self):
        cfg = _quant_cfg()

        def empty_len(url, payload, headers, timeout):
            return {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}

        r_len = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=empty_len)
        self.assertFalse(r_len["approved"])
        self.assertTrue(r_len["retryable"])

        def err_429(url, payload, headers, timeout):
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", hdrs=None, fp=None)

        r_429 = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc"}, cfg, requester=err_429)
        self.assertFalse(r_429["approved"])
        self.assertTrue(r_429["retryable"])

    def test_ai_status_warns_missing_key(self):
        cfg = _quant_cfg()
        cfg["ai_filter"]["openai"]["api_key"] = ""
        with patch.dict(os.environ, {}, clear=True), \
             patch("sal_trade.credentials._read_secrets", return_value={}):
            txt = engine._ai_filter_status_text(cfg)
        self.assertIn("KEY KOSONG", txt)

    def test_quant_trend_scan_check_and_matrix_rvol_precision_and_zero_trade_dashes(self):
        cfg = _quant_cfg()
        df = _make_trending_long_bars()
        df.loc[df.index[-1], "volume"] = 99.5129
        df_no_vol = df.drop(columns=["volume"])
        deals = {
            "total_trades": 0, "wins": 0, "losses": 0, "breakeven": 0,
            "win_rate_pct": 0.0, "realized_pnl": 4.99, "gross_profit": 0.0,
            "gross_loss": 0.0, "profit_factor": None,
        }
        bot = MagicMock()
        bot.get_main_keyboard.return_value = {}
        with patch.object(engine, "load_config", return_value=cfg), \
             patch("sal_trade.mt5_client.get_today_deals_summary", return_value=deals), \
             patch.object(engine, "idr_rate", return_value=165.0), \
             patch.object(engine, "get_runner_environment", return_value="VPS"), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=df), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}):
            engine.handle_scan_command(bot)
        scan_msg = bot.send_message.call_args.args[0]
        self.assertIn("0.995129x", scan_msg)
        self.assertIn("*—* (0W / 0L dari 0 Trade)", scan_msg)
        self.assertIn("Profit Factor*     : `—`", scan_msg)

        bot.reset_mock()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "get_account_summary", return_value={"connected": True, "trade_allowed": True, "algo_trading": True, "free_margin": 500.0}), \
             patch.object(engine, "load_risk_state", return_value={"halted": False, "data_available": True, "available_entry_budget_usc": 72.89}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=df_no_vol), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}):
            engine.handle_check_buy_command(bot)
        check_msg = bot.send_message.call_args.args[0]
        self.assertIn("RVOL `N/A`", check_msg)

        bot.reset_mock()
        with patch.object(telegram_bot, "load_config", return_value=cfg), \
             patch("sal_trade.mt5_client.get_ohlcv", return_value=df_no_vol), \
             patch.object(telegram_bot, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(telegram_bot, "get_current_quote", return_value={"spread_price": 10.0, "digits": 2}):
            telegram_bot.handle_matrix_command(bot)
        matrix_msg = bot.send_message.call_args.args[0]
        self.assertIn("RVOL `N/A`", matrix_msg)
        self.assertNotIn("1.00x", matrix_msg)

    def test_entry_journal_reconciles_disconnect_and_fast_closed_fill_without_duplicate(self):
        import time as _time
        from sal_trade import broker, entry_journal

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "entry_journal.json"
            now = _time.time()
            account = SimpleNamespace(login=159866853, server="Exness-MT5Real20")
            sig = {"timeframe": "15m", "time": "2026-12-15 01:00:00+00:00", "direction": "BUY", "expires_at": now + 900}
            info = SimpleNamespace(
                visible=True, point=0.01, digits=2, trade_stops_level=0, trade_freeze_level=0,
                filling_mode=2, volume_min=0.01, volume_step=0.01, volume_max=10.0,
                trade_mode=broker.mt5.SYMBOL_TRADE_MODE_FULL,
            )
            tick = SimpleNamespace(bid=100000.0, ask=100010.0, time=int(now))
            df_bar = _make_bars([100000.0] * 3, freq="15min")
            df_bar.loc[df_bar.index[-1], "date"] = pd.Timestamp(sig["time"])
            cfg = _quant_cfg(dynamic_lot_sizing={"enabled": False})

            with patch.object(entry_journal, "JOURNAL_PATH", jpath), \
                 patch.object(broker, "ensure_mt5_connected", return_value=True), \
                 patch.object(broker, "resolve_symbol", return_value="BTCUSDc"), \
                 patch.object(broker, "load_config", return_value=cfg), \
                 patch.object(broker, "validate_order", return_value=(True, "OK", {"risk_usc": 5.0})), \
                 patch.object(broker, "get_open_positions", return_value=[]), \
                 patch("sal_trade.mt5_client.get_ohlcv", return_value=df_bar), \
                 patch("sal_trade.mt5_client.get_recent_loss_closes", return_value={}), \
                 patch("sal_trade.protections.protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
                 patch.object(broker.mt5, "symbol_info", return_value=info), \
                 patch.object(broker.mt5, "symbol_info_tick", return_value=tick), \
                 patch.object(broker.mt5, "account_info", return_value=account), \
                 patch.object(broker.mt5, "order_check", return_value=SimpleNamespace(retcode=0)), \
                 patch.object(broker.mt5, "order_send", side_effect=RuntimeError("IPC lost")):
                res1 = broker.execute_order(
                    "BTCUSDc", "BUY", 0.01, 99500.0, 101000.0,
                    setup_info={"entry_signal": sig},
                )
            self.assertFalse(res1["success"])
            self.assertTrue(res1["pending"])
            ref = res1["reference"]

            # Reconcile when the entry order filled and closed before positions_get ran.
            deal_in = SimpleNamespace(
                entry=broker.mt5.DEAL_ENTRY_IN, type=broker.mt5.DEAL_TYPE_BUY,
                symbol="BTCUSDc", magic=777888, comment=ref, order=77123, volume=0.01,
            )
            with patch.object(entry_journal, "JOURNAL_PATH", jpath), \
                 patch.object(broker.mt5, "account_info", return_value=account), \
                 patch.object(broker.mt5, "orders_get", return_value=()), \
                 patch.object(broker.mt5, "positions_get", return_value=()), \
                 patch.object(broker.mt5, "history_orders_get", return_value=()), \
                 patch.object(broker.mt5, "history_deals_get", return_value=(deal_in,)):
                remaining_pending = broker.reconcile_pending_entries(now + 10.0)
            self.assertEqual(remaining_pending, [])

            # Same candle cannot be re-dispatched after reconciliation.
            with patch.object(entry_journal, "JOURNAL_PATH", jpath):
                with self.assertRaisesRegex(ValueError, "already sent for this candle"):
                    entry_journal.begin_entry(entry_journal.account_scope(account), {"symbol": "BTCUSDc", "magic": 777888}, sig, now + 15.0)

    def test_sync_risk_status_continuous_budget_formula_matches_audit_example(self):
        cfg = _quant_cfg(
            max_daily_loss_usc=60.60,
            strict_midnight_baseline=False,
            intraday_flat_recovery=False,
        )
        pos = [{"ticket": 1, "symbol": "BTCUSDc", "direction": "BUY", "volume": 0.01,
                "price_open": 100000.0, "sl": 99000.0, "profit": 26.95, "swap": 0.0}]
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "risk_state.json")
            base_path = Path(tmp) / "daily_baselines.json"
            with patch.object(risk_guardian, "STATE_PATH", state_path), \
                 patch.object(risk_guardian, "BASELINE_PATH", base_path), \
                 patch.object(risk_guardian, "load_config", return_value=cfg), \
                 patch.object(risk_guardian, "ensure_mt5_connected", return_value=True), \
                 patch.object(risk_guardian, "get_open_positions", return_value=pos), \
                 patch.object(risk_guardian, "get_today_deals_profit", return_value=4.99), \
                 patch.object(risk_guardian, "calculate_reserved_risk", return_value=19.65):
                state = risk_guardian.sync_risk_status()
        self.assertTrue(state["data_available"])
        self.assertAlmostEqual(state["profit_buffer_usc"], 4.99, places=2)
        self.assertAlmostEqual(state["remaining_budget_usc"], 92.54, places=2)
        self.assertEqual(state["available_entry_budget_usc"], 72.89, msg=state) if False else self.assertAlmostEqual(state["available_entry_budget_usc"], 72.89, places=2)

    def test_two_tier_macro_cache_and_quality_risk_cap(self):
        cfg = _quant_cfg()
        cfg["ai_filter"]["openai"]["min_confidence"] = 62.0
        cfg["ai_filter"]["openai"]["macro_cache_ttl_sec"] = 1800
        cfg["ai_filter"]["openai"]["max_risk_pct"] = 2.0
        cfg["dynamic_lot_sizing"]["risk_pct"] = 1.2
        calls = []

        def fake_req(url, payload, headers, timeout):
            calls.append(payload)
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps({
                            "approve": True,
                            "confidence": 70.0,
                            "quality": "B",
                            "risk_pct": 2.0,
                            "sl_atr_mult": 2.0,
                            "tp_rr": 2.0,
                            "reason": "Moderate bull trend",
                        })
                    },
                }]
            }

        ai_filter.reset_daily_call_budget()
        try:
            ctx = {"symbol": "USOILc", "direction": "BUY", "htf_bias": "BULLISH"}
            r1 = ai_filter.evaluate_ai_filter(ctx, cfg, requester=fake_req)
            r2 = ai_filter.evaluate_ai_filter(ctx, cfg, requester=fake_req)
            r3 = ai_filter.evaluate_ai_filter({**ctx, "htf_bias": "BEARISH"}, cfg, requester=fake_req)
            self.assertTrue(r1["approved"])
            self.assertEqual(r1["risk_pct"], 1.0)  # Quality B capped at grade_b_max_risk_pct (1.0%)
            self.assertTrue(r2["approved"])
            self.assertTrue(r2.get("cache_hit"))
            self.assertEqual(r2["mode"], "live_cached")
            self.assertEqual(len(calls), 2)  # r2 hit cache; r3 invalidated on htf_bias change
            self.assertFalse(r3.get("cache_hit", False))
        finally:
            ai_filter.reset_daily_call_budget()

    def test_concurrent_ai_worker_tracks_multiple_symbols_independently(self):
        import concurrent.futures
        worker = engine._AIWorker()
        try:
            with patch("sal_trade.ai_filter.evaluate_ai_filter", side_effect=[
                {"approved": True, "symbol": "BTCUSDc"},
                {"approved": True, "symbol": "XAUUSDc"},
            ]):
                p1 = worker.evaluate({"symbol": "BTCUSDc", "time": "t1", "direction": "BUY"}, {})
                p2 = worker.evaluate({"symbol": "XAUUSDc", "time": "t1", "direction": "SELL"}, {})
                self.assertEqual(p1["status"], "pending")
                self.assertEqual(p2["status"], "pending")
                self.assertEqual(len(worker.futures), 2)
                concurrent.futures.wait(list(worker.futures.values()), timeout=5.0)
                r1 = worker.evaluate({"symbol": "BTCUSDc", "time": "t1", "direction": "BUY"}, {})
                r2 = worker.evaluate({"symbol": "XAUUSDc", "time": "t1", "direction": "SELL"}, {})
                self.assertTrue(r1["approved"])
                self.assertTrue(r2["approved"])
                self.assertEqual(len(worker.futures), 0)
        finally:
            worker.pool.shutdown(wait=True)

    def test_reject_quality_c_blocks_entry_when_enabled(self):
        ai_filter.reset_daily_call_budget()
        try:
            cfg = _quant_cfg()
            cfg["ai_filter"]["openai"]["reject_quality_c"] = True
            cfg["ai_filter"]["openai"]["min_confidence"] = 70.0
            res = ai_filter.evaluate_ai_filter(
                {"symbol": "BTCUSDc", "direction": "BUY"},
                cfg,
                requester=lambda *_: {
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "approve": True, "confidence": 80.0, "quality": "C",
                        "risk_pct": 1.0, "sl_atr_mult": 2.0, "tp_rr": 2.0, "reason": "Marginal setup",
                    })}}]
                },
            )
            self.assertFalse(res["approved"])
            self.assertEqual(res["reason_code"], "AI_QUALITY_C_REJECTED")
        finally:
            ai_filter.reset_daily_call_budget()

    def test_daily_cost_idr_cap_stops_calls_after_500_idr(self):
        ai_filter.reset_daily_call_budget()
        try:
            cfg = _quant_cfg()
            cfg["ai_filter"]["openai"]["max_daily_calls"] = 500
            cfg["ai_filter"]["openai"]["max_daily_cost_idr"] = 500.0
            calls = []

            def fake_req(url, payload, headers, timeout):
                calls.append(1)
                return {
                    "usage": {"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600, "cost_idr": 500.5},
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "approve": True, "confidence": 82.0, "quality": "A",
                        "risk_pct": 1.5, "sl_atr_mult": 2.0, "tp_rr": 2.0, "reason": "Strong trend",
                    })}}],
                }

            r1 = ai_filter.evaluate_ai_filter({"symbol": "BTCUSDc", "direction": "BUY", "htf_bias": "BULLISH"}, cfg, requester=fake_req)
            r2 = ai_filter.evaluate_ai_filter({"symbol": "ETHUSDc", "direction": "SELL", "htf_bias": "BEARISH"}, cfg, requester=fake_req)
            self.assertTrue(r1["approved"])
            self.assertFalse(r2["approved"])
            self.assertEqual(r2["reason_code"], "AI_BUDGET_EXHAUSTED")
            self.assertIn("Rp 500", r2["reason"])
            self.assertEqual(len(calls), 1)
            budget = ai_filter.get_daily_ai_budget_status(cfg, persist=False)
            self.assertEqual(budget["cost_idr"], 500.5)
            self.assertEqual(budget["remaining_cost_idr"], 0.0)
        finally:
            ai_filter.reset_daily_call_budget()

    def test_evaluate_position_review_and_get_entry_feature_by_ticket(self):
        from sal_trade.signal_features import get_entry_feature_by_ticket
        import tempfile, csv

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "signal_features.csv"
            with p.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=["ticket", "symbol", "rsi", "adx", "rvol", "htf_bias", "candle_time"])
                writer.writeheader()
                writer.writerow({"ticket": "4932296793", "symbol": "BTCUSDc", "rsi": "42.5", "adx": "29.1", "rvol": "1.2", "htf_bias": "BEARISH", "candle_time": "2026-12-16 14:30"})
            row = get_entry_feature_by_ticket(4932296793, features_path=str(p))
            self.assertEqual(row["rsi"], "42.5")
            self.assertEqual(row["htf_bias"], "BEARISH")
            self.assertEqual(get_entry_feature_by_ticket(999999, features_path=str(p)), {})

        ai_filter.reset_daily_call_budget()
        try:
            cfg = _quant_cfg()
            res = ai_filter.evaluate_position_review(
                {"ticket": 4932296793, "symbol": "BTCUSDc", "direction": "SELL", "technical_aligned": True},
                cfg,
                requester=lambda *_: {
                    "usage": {"cost_idr": 1.25, "total_tokens": 200},
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "action": "HOLD", "aligned": True, "confidence": 84.0,
                        "changed": "Harga turun sesuai arah", "reason": "Tren H1 dan M15 masih bearish solid",
                    })}}],
                },
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["action"], "HOLD")
            self.assertTrue(res["aligned"])
            self.assertEqual(res["confidence"], 84.0)
        finally:
            ai_filter.reset_daily_call_budget()

    def test_handle_ai_positions_command_and_periodic_review(self):
        cfg = _quant_cfg()
        cfg["ai_position_review"] = {
            "enabled": True, "interval_minutes": 30, "min_open_minutes": 10,
            "alert_confidence_min": 70.0, "notify_when_aligned": False,
            "auto_move_bep": True, "min_bep_profit_r": 0.4, "auto_close_on_reversal": False,
        }
        now_ts = 1_700_000_000.0
        pos_profit = {
            "ticket": 101, "symbol": "BTCUSDc", "direction": "SELL", "volume": 0.02,
            "price_open": 43500.0, "price_current": 43250.0, "sl": 44000.0, "tp": 42500.0,
            "profit": 5.0, "swap": 0.0, "open_time": now_ts - 900.0,
        }
        bot = MagicMock()
        bot.get_main_keyboard.return_value = {"keyboard": []}
        engine._POSITION_AI_REVIEW_TS.clear()

        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "get_open_positions", return_value=[pos_profit]), \
             patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 500.0}), \
             patch("sal_trade.signal_features.get_entry_feature_by_ticket", return_value={"rsi": "41.0", "adx": "28.0", "rvol": "1.1", "htf_bias": "BEARISH"}):
            # 1. On-demand button command sends summary + position card with inline BEP/Close buttons
            engine.handle_ai_positions_command(bot, ai_reviewer=lambda ctx, c: {
                "status": "ok", "action": "HOLD", "aligned": True, "confidence": 85.0,
                "changed": "Profit berjalan +0.50R", "reason": "Struktur bearish masih utuh",
            })
            self.assertEqual(bot.send_message.call_count, 2)
            card = bot.send_message.call_args_list[1].args[0]
            markup = bot.send_message.call_args_list[1].kwargs["reply_markup"]
            self.assertIn("🟡 SELL", card)
            self.assertIn("🟢 +5.00 USC", card)
            self.assertIn("SEARAH (HOLD)", card)
            self.assertEqual(markup["inline_keyboard"][0][0]["callback_data"], "bep_101")

            # 2. Periodic review: aligned HOLD stays silent; MOVE_BEP triggers BEP and sends alert
            bot.reset_mock()
            engine._POSITION_AI_REVIEW_TS.clear()
            sent_hold = engine.review_open_positions_with_ai(
                bot, cfg, now_ts=now_ts,
                ai_reviewer=lambda ctx, c: {
                    "status": "ok", "action": "HOLD", "aligned": True, "confidence": 82.0,
                    "changed": "Masih aman", "reason": "Tetap hold",
                },
            )
            self.assertEqual(sent_hold, 0)
            bot.send_message.assert_not_called()

            with patch.object(engine, "modify_position_bep", return_value={"success": True, "new_sl": 43490.0}) as mock_bep:
                sent_bep = engine.review_open_positions_with_ai(
                    bot, cfg, now_ts=now_ts + 2000.0,
                    ai_reviewer=lambda ctx, c: {
                        "status": "ok", "action": "MOVE_BEP", "aligned": True, "confidence": 78.0,
                        "changed": "Momentum melambat di area demand", "reason": "Amankan ke BEP",
                    },
                )
                self.assertEqual(sent_bep, 1)
                mock_bep.assert_called_once_with(101)
                self.assertIn("SL otomatis digeser ke BEP", bot.send_message.call_args.args[0])

    def test_check_buy_shows_overall_score_and_threshold_for_all_symbols(self):
        cfg = _quant_cfg()
        cfg["watched_symbols"] = ["BTCUSDc", "GBPUSDc"]
        cfg["max_open_trades"] = 4
        cfg["max_same_direction_positions"] = 2
        cfg["ai_filter"]["openai"]["min_confidence"] = 72.0

        passed_setup = {
            "has_setup": True, "symbol": "BTCUSDc", "strategy_mode": "quant_trend",
            "direction": "SELL", "regime": "TRENDING", "trend_strength": 0.71,
            "close": 43700.0, "ema_fast": 43800.0, "ema_slow": 44100.0,
            "rsi": 35.0, "atr": 250.0, "rvol_raw": 1.9, "htf_bias": "BEARISH",
        }
        blocked_setup = {
            "has_setup": False, "symbol": "GBPUSDc", "strategy_mode": "quant_trend",
            "regime": "SIDEWAYS", "trend_strength": 0.17, "reason": "Sideways market (trend_strength < min)",
            "close": 1.275, "ema_fast": 1.274, "ema_slow": 1.273,
            "rsi": 48.0, "atr": 0.001, "rvol_raw": 1.5, "htf_bias": "NEUTRAL",
        }
        sc_pass = engine._score_quant_trend_candidate(passed_setup, engine._quant_trend_metrics(pd.DataFrame(), passed_setup, cfg), cfg)
        sc_fail = engine._score_quant_trend_candidate(blocked_setup, engine._quant_trend_metrics(pd.DataFrame(), blocked_setup, cfg), cfg)
        self.assertGreaterEqual(sc_pass["overall_score"], 75)
        self.assertLess(sc_fail["overall_score"], 75)

        bot = MagicMock()
        bot.get_main_keyboard.return_value = {"keyboard": []}
        dummy_df = pd.DataFrame({
            "close": [100.0] * 60, "open": [100.0] * 60, "high": [101.0] * 60, "low": [99.0] * 60,
        })
        open_positions = [
            {"ticket": 1, "symbol": "XAUUSDc", "direction": "SELL"},
            {"ticket": 2, "symbol": "GBPUSDc", "direction": "SELL"},
        ]
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "get_account_summary", return_value={"connected": True, "trade_allowed": True, "algo_trading": True, "free_margin": 770.0}), \
             patch.object(engine, "load_risk_state", return_value={"halted": False, "data_available": True, "available_entry_budget_usc": 81.85}), \
             patch.object(engine, "get_open_positions", return_value=open_positions), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_current_quote", return_value={"spread_price": 0.1, "digits": 2}), \
             patch.object(engine, "get_ohlcv", return_value=dummy_df), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(engine, "_evaluate_quant_trend_offline", side_effect=[passed_setup, blocked_setup]):
            engine.handle_check_buy_command(bot)

        full_msg = "\n".join(c.args[0] for c in bot.send_message.call_args_list)
        self.assertIn("*Skor*", full_msg)
        self.assertIn("Syarat ≥ `75` + AI ≥ `72%`", full_msg)
        self.assertIn("Batas 2 posisi searah SELL penuh", full_msg)
        self.assertIn("Sudah Ada Posisi Terbuka", full_msg)
        # Verify balanced Telegram Markdown V1 (never raw unmatched asterisks or underscores outside `...`)
        import re as _re
        for msg_chunk in (c.args[0] for c in bot.send_message.call_args_list):
            no_code = _re.sub(r"`[^`]*`", "", msg_chunk)
            self.assertEqual(msg_chunk.count("`") % 2, 0)
            self.assertEqual(no_code.count("*") % 2, 0)
            self.assertEqual(no_code.count("_") % 2, 0)

    def test_daily_profit_lock_ratchets_tiers_halts_and_resets_next_day(self):
        import tempfile
        from sal_trade import risk_guardian as rg

        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "risk_state.json")
            cfg = _quant_cfg()
            cfg["max_daily_loss_usc"] = 60.6
            cfg["strict_midnight_baseline"] = False
            cfg["daily_profit_lock"] = {
                "enabled": True,
                "tiers": [
                    {"trigger_usc": 60.0, "lock_floor_usc": 30.0},
                    {"trigger_usc": 90.0, "lock_floor_usc": 65.0},
                ],
            }
            with patch.object(rg, "STATE_PATH", state_path), \
                 patch.object(rg, "load_config", return_value=cfg), \
                 patch.object(rg, "get_open_positions", return_value=[]), \
                 patch.object(rg, "calculate_reserved_risk", return_value=0.0):
                # 1. Peak reaches +62 USC -> floor locks at +30 USC, still open to trade
                with patch.object(rg, "get_today_deals_profit", return_value=62.0):
                    s1 = rg.sync_risk_status()
                self.assertFalse(s1["halted"])
                self.assertEqual(s1["daily_peak_pnl_usc"], 62.0)
                self.assertEqual(s1["profit_lock_floor_usc"], 30.0)

                # 2. Peak advances to +95 USC -> ratchet lifts floor to +65 USC
                with patch.object(rg, "get_today_deals_profit", return_value=95.0):
                    s2 = rg.sync_risk_status()
                self.assertFalse(s2["halted"])
                self.assertEqual(s2["daily_peak_pnl_usc"], 95.0)
                self.assertEqual(s2["profit_lock_floor_usc"], 65.0)

                # 3. PnL pulls back to +64.5 USC (<= 65 floor) -> halts new entries
                with patch.object(rg, "get_today_deals_profit", return_value=64.5):
                    s3 = rg.sync_risk_status()
                self.assertTrue(s3["halted"])
                self.assertEqual(s3["halt_type"], "daily_profit_lock")
                self.assertIn("+65.00 USC", s3["halt_reason"])

                # 4. Next day rollover automatically clears daily_profit_lock halt
                with patch.object(rg, "day_window", return_value=(None, None, "2099-01-01")):
                    s_next = rg.load_risk_state(persist=False)
                self.assertFalse(s_next["halted"])
                self.assertIsNone(s_next["profit_lock_floor_usc"])
                self.assertEqual(s_next["daily_peak_pnl_usc"], 0.0)

    def test_daily_profit_log_and_telegram_command(self):
        import tempfile
        from sal_trade import telegram_bot, telemetry_logger

        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "daily_profit_log.csv")
            risk = {
                "date": "2026-12-17",
                "realized_pnl_usc": 18.50,
                "floating_pnl_usc": 4.25,
                "total_pnl_usc": 22.75,
                "daily_peak_pnl_usc": 35.10,
                "profit_lock_floor_usc": None,
                "profit_lock_triggered": False,
                "remaining_budget_usc": 83.35,
                "halt_type": None,
            }
            bot = MagicMock()
            bot.get_main_keyboard.return_value = {"keyboard": []}
            with patch.object(telemetry_logger, "DAILY_PROFIT_LOG_PATH", log_path), \
                 patch.object(telegram_bot, "load_config", return_value={"ai_filter": {"openai": {"max_daily_cost_idr": 500.0}}}), \
                 patch.object(telegram_bot, "idr_rate", return_value=165.0), \
                 patch.object(telegram_bot, "sync_risk_status", return_value=risk), \
                 patch("sal_trade.ai_filter.get_daily_ai_budget_status", return_value={"count": 12, "cost_idr": 4.5, "max_daily_cost_idr": 500.0}):
                telegram_bot.handle_daily_profit_command(bot)

            rows = telemetry_logger.read_daily_profit_log(limit=7, path=log_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["date"], "2026-12-17")
            self.assertEqual(rows[0]["total_pnl_usc"], "22.75")
            self.assertEqual(rows[0]["ai_cost_idr"], "4.50")

            bot.send_message.assert_called_once()
            msg = bot.send_message.call_args.args[0]
            self.assertIn("DAILY PROFIT & LOG HARIAN", msg)
            self.assertIn("+22.75 USC", msg)
            self.assertIn("Rp 4.50 / Rp 500", msg)
            bot.send_document.assert_called_once()
            self.assertEqual(bot.send_document.call_args.args[0], log_path)


class LiveM15UpgradedAITests(unittest.TestCase):
    def _trending_m15_df(self, count: int = 250):
        idx = pd.date_range("2026-12-15 00:00:00+00:00", periods=count, freq="15min")
        deltas = np.array([0.00022 if i % 2 == 1 else -0.00014 for i in range(count)])
        closes = 1.0800 + np.cumsum(deltas)
        opens = np.concatenate([[1.0800], closes[:-1]])
        highs = np.maximum(opens, closes) + 0.00012
        lows = np.minimum(opens, closes) - 0.00010
        vols = np.full(count, 100.0)
        vols[-1] = 220.0
        return pd.DataFrame({
            "date": idx,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        })

    def test_m15_setup_enriches_ai_context_and_routes_m15_prompt(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "sal_trade" / "config.json").read_text())
        cfg["quant_trend"]["retest_enabled"] = False
        cfg["ai_filter"]["enabled"] = True
        cfg["ai_filter"]["openai"]["enabled"] = True

        df_m15 = self._trending_m15_df(250)
        df_1h = self._trending_m15_df(250)
        captured_ctx = {}

        def fake_eval(ctx, _cfg):
            captured_ctx.update(ctx)
            return {
                "enabled": True, "provider": "openai", "mode": "live", "approved": True,
                "confidence": 82.0, "confidence_raw": 82.0, "quality": "A",
                "risk_pct": 1.5, "sl_atr_mult": 2.0, "tp_rr": 2.0,
                "reason": "Tren 1h searah, RVOL 2.2x kuat",
            }

        res = strategy.evaluate_quant_trend_setup(
            "EURUSDc",
            df_m15,
            spread_price=0.00012,
            digits=5,
            multi_tf_dfs={"1h": df_1h},
            config=cfg,
            query_broker=False,
            run_ai_filter=True,
            ai_evaluator=fake_eval,
        )
        self.assertTrue(res["has_setup"], msg=res)
        self.assertEqual(captured_ctx.get("setup_type"), "m15_quant_trend")
        self.assertIn("m15_candle", captured_ctx)
        for key in (
            "body_atr",
            "directional_body_atr",
            "adverse_wick_atr",
            "support_wick_atr",
            "extension_from_ema_fast_atr",
            "ema_separation_atr",
        ):
            self.assertIn(key, captured_ctx["m15_candle"])
        self.assertIn("spread_to_base_sl", captured_ctx)

        captured_payload = {}

        def requester(_url, payload, _headers, _timeout):
            captured_payload.update(payload)
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "approve": True,
                            "confidence": 85,
                            "quality": "A",
                            "risk_pct": 1.5,
                            "sl_atr_mult": 2.0,
                            "tp_rr": 2.0,
                            "reason": "Tren H1 searah, RVOL kuat, spread rendah",
                        })
                    }
                }]
            }

        ai_cfg = {
            "ai_filter": {
                "enabled": True,
                "provider": "openai",
                "openai": {
                    "enabled": True,
                    "api_key": "test-key",
                    "model": "deepseek-v4.1-flash",
                    "min_confidence": 72.0,
                    "reject_quality_c": True,
                },
            }
        }
        ai_filter._MACRO_CACHE.clear()
        ai_filter.reset_daily_call_budget()
        decision = ai_filter.evaluate_ai_filter(captured_ctx, ai_cfg, requester=requester)
        self.assertTrue(decision["approved"])
        self.assertEqual(captured_payload["messages"][0]["content"], ai_filter._M15_PROMPT)

    def test_m15_approval_requires_explicit_quality_and_reason_and_caches_per_candle(self):
        ai_cfg = {
            "ai_filter": {
                "enabled": True,
                "provider": "openai",
                "openai": {
                    "enabled": True,
                    "api_key": "test-key",
                    "model": "deepseek-v4.1-flash",
                    "min_confidence": 72.0,
                    "reject_quality_c": True,
                    "macro_cache_ttl_sec": 1800,
                },
            }
        }
        ctx = {
            "symbol": "BTCUSDc",
            "direction": "BUY",
            "htf_bias": "BULLISH",
            "time": "2026-12-18 11:00:00+00:00",
            "setup_type": "m15_quant_trend",
            "m15_candle": {"body_atr": 0.9},
        }
        for bad_body in (
            {"approve": True, "confidence": 82, "reason": "Tren searah"},
            {"approve": True, "confidence": 82, "quality": "A", "reason": ""},
        ):
            ai_filter._MACRO_CACHE.clear()
            ai_filter.reset_daily_call_budget()
            res = ai_filter.evaluate_ai_filter(
                ctx,
                ai_cfg,
                requester=lambda *_args: {"choices": [{"message": {"content": json.dumps(bad_body)}}]},
            )
            self.assertFalse(res["approved"])
            self.assertEqual(res["reason_code"], "AI_PROVIDER_ERROR")

        calls = []

        def valid_requester(_url, payload, _headers, _timeout):
            calls.append(json.loads(payload["messages"][1]["content"])["time"])
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "approve": False,
                            "confidence": 60,
                            "quality": "C",
                            "reason": "Sumbu lawan besar di M15",
                        })
                    }
                }]
            }

        ai_filter._MACRO_CACHE.clear()
        ai_filter.reset_daily_call_budget()
        r1 = ai_filter.evaluate_ai_filter(ctx, ai_cfg, requester=valid_requester)
        r1_cached = ai_filter.evaluate_ai_filter(ctx, ai_cfg, requester=valid_requester)
        r2_new_candle = ai_filter.evaluate_ai_filter(
            dict(ctx, time="2026-12-18 11:15:00+00:00"), ai_cfg, requester=valid_requester
        )
        self.assertEqual(r1["mode"], "live")
        self.assertEqual(r1_cached["mode"], "live_cached")
        self.assertTrue(r1_cached["cache_hit"])
        self.assertEqual(r2_new_candle["mode"], "live")
        self.assertEqual(calls, ["2026-12-18 11:00:00+00:00", "2026-12-18 11:15:00+00:00"])

    def test_ai_worker_has_completed_futures_and_cluster_mappings(self):
        import threading

        self.assertEqual(engine.get_symbol_cluster("US30c"), "INDICES")
        self.assertEqual(engine.get_symbol_cluster("US500c"), "INDICES")
        self.assertEqual(engine.get_symbol_cluster("USTECc"), "INDICES")
        self.assertEqual(engine.get_symbol_cluster("USDCHFc"), "USD_MAJORS")
        self.assertEqual(engine.get_symbol_cluster("NZDUSDc"), "USD_MAJORS")
        self.assertEqual(engine.get_symbol_cluster("XAGUSDc"), "METALS")

        release = threading.Event()
        worker = engine._AIWorker()
        try:
            def slow_eval(_ctx, _cfg):
                release.wait(timeout=2.0)
                return {"enabled": True, "approved": True, "status": "approved"}

            with patch("sal_trade.ai_filter.evaluate_ai_filter", side_effect=slow_eval):
                first = worker.evaluate(
                    {"symbol": "EURUSDc", "time": "2026-12-18 11:00:00+00:00", "direction": "BUY"}, {}
                )
                self.assertEqual(first["reason_code"], "AI_PENDING")
                self.assertFalse(worker.has_completed_futures())
                release.set()
                fut = next(iter(worker.futures.values()))
                fut.result(timeout=2.0)
                self.assertTrue(worker.has_completed_futures())
                done = worker.evaluate(
                    {"symbol": "EURUSDc", "time": "2026-12-18 11:00:00+00:00", "direction": "BUY"}, {}
                )
                self.assertTrue(done["approved"])
                self.assertFalse(worker.has_completed_futures())
        finally:
            release.set()
            worker.pool.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
