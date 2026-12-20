"""Offline retest gates. Synthetic bars, provider, clock and broker."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import ai_filter, broker, engine, mt5_client, replay, risk_guardian, strategy, telegram_bot
from sal_trade.position_sizing import size_dynamic_volume
from scripts import shadow_retest
from tests.test_mt5_v500_quant_trend import (
    _make_bars,
    _make_trending_long_bars,
    _make_trending_short_bars,
    _quant_cfg,
)


SYMBOL = "BTCUSDc"
QUOTE = {"spread_price": 1.0, "digits": 2}
APPROVED = {"enabled": True, "approved": True, "confidence": 83, "quality": "A", "risk_pct": 1.0}


def candles(sign, end, minutes, count=120):
    data = _make_bars(100000 + sign * np.arange(count), spread_hl=0.1)
    freq = f"{minutes}min"
    data["date"] = pd.date_range(end=end.floor(freq), periods=count + 1, freq=freq)[:-1]
    return data


def fixture(side="BUY", offset=5, touch=True):
    sign = 1 if side == "BUY" else -1
    bars = _make_trending_long_bars() if sign > 0 else _make_trending_short_bars()
    now = bars.date.iloc[-1] + pd.Timedelta(minutes=15 + offset)
    frames = {tf: candles(sign, now, minutes) for tf, minutes in (("5m", 5), ("30m", 30), ("4h", 240))}
    if touch:
        reaction(frames["5m"], side, -1)
    return bars, frames, now


def reaction(data, side, index):
    key, delta = ("low", -6.0) if side == "BUY" else ("high", 6.0)
    data.loc[data.index[index], key] = data.close.iloc[index] + delta


def config():
    cfg = _quant_cfg()
    cfg["quant_trend"]["retest_enabled"] = True
    cfg["dynamic_lot_sizing"].update(hard_risk_pct_cap=True, risk_pct=1.5, max_risk_usc=22)
    cfg["ai_filter"]["openai"].update(min_confidence=72, macro_cache_ttl_sec=1800)
    return cfg


def evaluate(bars, frames, now, ai=None):
    return strategy.evaluate_market_setup(
        SYMBOL,
        bars,
        **QUOTE,
        config=config(),
        multi_tf_dfs=frames,
        as_of=now,
        query_broker=False,
        run_ai_filter=ai is not None,
        ai_evaluator=ai,
    )


class RetestTests(unittest.TestCase):
    def test_repository_profile(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "sal_trade/config.json").read_text())
        self.assertFalse(cfg["quant_trend"]["retest_enabled"])
        self.assertTrue(cfg["dynamic_lot_sizing"]["hard_risk_pct_cap"])
        self.assertEqual(cfg["dynamic_lot_sizing"]["grade_b_max_risk_pct"], 1.0)
        self.assertEqual(cfg["dynamic_lot_sizing"]["grade_a_max_risk_pct"], 1.5)
        self.assertFalse(cfg["ai_position_review"]["auto_move_bep"])
        self.assertFalse(cfg["ai_position_review"]["auto_close_on_reversal"])
        self.assertFalse(cfg["daily_profit_lock"]["limit_entry_to_floor_room"])
        self.assertFalse(cfg["experiments"]["h1_priority_ordering"])
        self.assertFalse(cfg["experiments"]["audusd_conditional_enabled"])
        self.assertFalse(cfg["experiments"]["gbpjpy_secondary_enabled"])
        self.assertFalse(cfg["experiments"]["tier_a_110_enabled"])
        self.assertEqual(cfg["ai_filter"]["openai"]["max_daily_cost_idr"], 150.0)
        self.assertEqual(cfg["dynamic_lot_sizing"]["risk_pct"], 1.5)
        self.assertEqual(cfg["ai_filter"]["openai"]["max_risk_pct"], 1.5)
        self.assertEqual(cfg["quant_trend"]["tp_rr"], 2)
        self.assertEqual(cfg["max_daily_loss_usc"], 60.6)

    def test_both_sides_and_three_possible_trigger_times(self):
        for side in ["BUY", "SELL"]:
            for offset in [0, 5, 10]:
                with self.subTest(side=side, offset=offset):
                    bars, frames, now = fixture(side, offset)
                    ai = MagicMock(return_value=APPROVED)
                    setup = evaluate(bars, frames, now, ai)
                    self.assertTrue(setup["has_setup"], setup.get("reason"))
                    self.assertEqual(setup["direction"], side)
                    self.assertEqual(setup["entry_price"], frames["5m"].close.iloc[-1] + int(side == "BUY"))
                    self.assertEqual(setup["rechecked_m15"], offset == 0)
                    self.assertEqual(pd.Timestamp(setup["trigger_time"]), now - pd.Timedelta(minutes=5))
                    ai.assert_called_once()
                    ctx = ai.call_args.args[0]
                    self.assertEqual(ctx["m15_close"], bars.close.iloc[-1])
                    self.assertEqual(ctx["close"], frames["5m"].close.iloc[-1])
                    self.assertEqual(set(ctx["htf_regimes"]), {"4h", "30m"})
                    self.assertAlmostEqual(
                        ctx["spread_to_base_sl"], round(1.0 / (ctx["atr"] * ctx["base_sl_atr_mult"]), 4)
                    )
                    self.assertGreater(ctx["retest_m5"]["body_atr_m15"], 0)
                    self.assertGreater(ctx["retest_m5"]["wick_depth_atr_m15"], 0)

    def test_missing_stale_future_or_invalid_price_never_reaches_ai(self):
        ai = MagicMock(return_value=APPROVED)
        for name in ["5m", "30m", "4h"]:
            for case in ["absent", "old", "duplicate", "nan", "short"]:
                with self.subTest(frame=name, case=case):
                    bars, m, now = fixture()
                    if case == "absent":
                        del m[name]
                    elif case == "old":
                        m[name] = m[name].iloc[:-1]
                    elif case == "short":
                        m[name] = m[name].tail(20)
                    elif case == "duplicate":
                        m[name].loc[m[name].index[-1], "date"] = m[name].date.iloc[-2]
                    else:
                        m[name].loc[m[name].index[-1], "low"] = np.nan
                    self.assertEqual(evaluate(bars, m, now, ai)["reason_code"], "RETEST_DATA")
        bars, m, now = fixture(touch=False)
        future = m["5m"].tail(1).copy()
        future["date"] = now
        reaction(future, "BUY", -1)
        m["5m"] = pd.concat([m["5m"], future], ignore_index=True)
        self.assertEqual(evaluate(bars, m, now, ai)["reason_code"], "WAIT_RETEST")
        self.assertEqual(evaluate(bars, m, now + pd.Timedelta(minutes=10), ai)["reason_code"], "CANDLE_EXPIRED")
        ai.assert_not_called()

    def test_earlier_trigger_is_not_reused_or_replaced(self):
        bars, m, now = fixture(offset=10)
        reaction(m["5m"], "BUY", -2)
        self.assertEqual(evaluate(bars, m, now)["reason_code"], "WAIT_RETEST")
        m["5m"] = m["5m"].drop(m["5m"].index[-2])
        self.assertEqual(evaluate(bars, m, now)["reason_code"], "RETEST_DATA")

    def test_rollover_demands_two_valid_setups(self):
        bars, m, now = fixture(offset=0)
        bars.loc[bars.index[-2], "volume"] = 1
        self.assertEqual(evaluate(bars, m, now)["reason_code"], "WAIT_RETEST")
        bars, m, now = fixture(offset=0)
        bars.loc[bars.index[-1], "volume"] = 1
        self.assertEqual(evaluate(bars, m, now)["reason_code"], "RVOL_BELOW_MIN")
        bars, m, now = fixture(offset=0)
        # A last-minute M30 reversal cannot retroactively authorize the old M15.
        m["30m"] = candles(-1, now, 30)
        m["30m"].loc[m["30m"].index[-1], ["close", "high"]] = 101000
        self.assertEqual(evaluate(bars, m, now)["reason_code"], "WAIT_RETEST")

    def test_trend_volume_and_sideways_filters_precede_ai(self):
        ai = MagicMock(return_value=APPROVED)
        for name, minutes in [("30m", 30), ("4h", 240)]:
            bars, m, now = fixture()
            m[name] = candles(-1, now, minutes)
            self.assertEqual(evaluate(bars, m, now, ai)["reason_code"], "HTF_MISMATCH")
        flat = _make_bars([100000.0] * 90, spread_hl=1)
        self.assertEqual(evaluate(flat, m, now, ai)["reason_code"], "SIDEWAYS")
        ai.assert_not_called()

    def test_ai_cannot_bypass_retest_approval(self):
        for change in [dict(enabled=False), dict(confidence=71.99), dict(quality="C"), dict(approved=False)]:
            setup = evaluate(*fixture(), ai=MagicMock(return_value=dict(APPROVED, **change)))
            self.assertFalse(setup["has_setup"])
            self.assertFalse(setup["ai_filter"]["approved"])

    def test_retest_provider_cannot_omit_or_invent_quality(self):
        ai_filter.reset_daily_call_budget()
        self.addCleanup(ai_filter.reset_daily_call_budget)
        ctx = {"symbol": SYMBOL, "direction": "BUY", "trigger_time": "2026-06-01 22:30:00+00:00"}
        for grade in ({}, {"quality": "AA"}):
            raw = json.dumps(dict(approve=True, confidence=94, **grade))
            provider = MagicMock(return_value={"choices": [{"message": {"content": raw}}]})
            result = ai_filter.evaluate_ai_filter(ctx, config(), requester=provider)
            self.assertFalse(result["approved"])
            self.assertEqual(result["reason_code"], "AI_PROVIDER_ERROR")

    def test_retest_does_not_inherit_a_cached_approval(self):
        ai_filter.reset_daily_call_budget()
        self.addCleanup(ai_filter.reset_daily_call_budget)
        ctx = {"symbol": SYMBOL, "direction": "BUY", "htf_bias": "BULLISH"}

        def response(approved):
            raw = json.dumps(dict(approve=approved, confidence=91, quality="A", reason="test"))
            return {"choices": [{"message": {"content": raw}}]}

        provider = MagicMock(side_effect=[response(True), response(False)])
        self.assertTrue(ai_filter.evaluate_ai_filter(ctx, config(), requester=provider)["approved"])
        ctx["trigger_time"] = "2026-06-01 22:30:00+00:00"
        self.assertFalse(ai_filter.evaluate_ai_filter(ctx, config(), requester=provider)["approved"])
        self.assertEqual(provider.call_count, 2)
        baseline, retest_request = [call.args[1]["messages"][0]["content"] for call in provider.call_args_list]
        self.assertNotEqual(baseline, retest_request)
        self.assertIn("spread_to_base_sl", retest_request)

    def test_retest_provider_must_explain_approval(self):
        ai_filter.reset_daily_call_budget()
        self.addCleanup(ai_filter.reset_daily_call_budget)
        raw = json.dumps(dict(approve=True, confidence=94, quality="A"))
        provider = MagicMock(return_value={"choices": [{"message": {"content": raw}}]})
        result = ai_filter.evaluate_ai_filter({"trigger_time": "2026-06-01"}, config(), requester=provider)
        self.assertFalse(result["approved"])
        self.assertEqual(result["reason_code"], "AI_PROVIDER_ERROR")

    def test_commodity_shadow_only_queues_feasible_minimum_lot(self):
        bars, _, now = fixture(offset=0)
        symbol = "XAGUSDc"
        feed = MagicMock()
        feed.get_account_summary.return_value = {"connected": True, "currency": "USC", "equity": 800}
        feed.resolve_symbol.return_value = symbol
        feed.get_open_positions.return_value = []
        cfg = dict(config(), balance_currency="USC", max_positions_per_cluster=1)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(broker.mt5, "symbol_info", return_value=SimpleNamespace(volume_min=0.01, point=0.001)),
            patch.object(broker.mt5, "order_calc_profit") as pnl,
            patch.object(broker.mt5, "order_send") as send,
            patch.object(ai_filter, "evaluate_ai_filter") as ai,
            patch("scripts.shadow_commodity.current_swap_reserve",
                  return_value={"available": True, "reserve_per_lot_usc": 1}),
        ):
            path = Path(folder)
            log = shadow_retest.ShadowLog(path, "commodity_m15")
            audit = shadow_retest.CommodityAudit(path)
            pnl.side_effect = [-20.9, 41]
            rejected = shadow_retest.compare_commodity(feed, symbol, cfg, bars, QUOTE, now, log, audit)
            self.assertEqual(rejected["commodity_m15"], "MIN_LOT_OVER_TARGET")
            self.assertEqual(rejected["risk_cap_usc"], 12)
            self.assertFalse(Path(log.pending_path).exists())
            audit = shadow_retest.CommodityAudit(path)
            self.assertEqual(shadow_retest.compare_commodity(feed, symbol, cfg, bars, QUOTE, now, log, audit), {})

            bars = bars.assign(date=bars.date + pd.Timedelta(minutes=15))
            now += pd.Timedelta(minutes=15)
            feed.get_open_positions.return_value = [{"symbol": "XAUUSDc", "direction": "BUY"}]
            pnl.side_effect = [-6, 12]
            blocked = shadow_retest.compare_commodity(feed, symbol, cfg, bars, QUOTE, now, log, audit)
            self.assertEqual(blocked["commodity_m15"], "CLUSTER_FULL")
            self.assertFalse(Path(log.pending_path).exists())

            bars = bars.assign(date=bars.date + pd.Timedelta(minutes=15))
            now += pd.Timedelta(minutes=15)
            feed.get_open_positions.return_value = []
            pnl.side_effect = [-6, 12]
            ready = shadow_retest.compare_commodity(feed, symbol, cfg, bars, QUOTE, now, log, audit)
            self.assertEqual(ready["commodity_m15"], "SHADOW_ELIGIBLE")
            self.assertEqual(len(json.loads(Path(log.pending_path).read_text())), 1)
            ai.assert_not_called()
            send.assert_not_called()

    def test_strict_sizing_overrides_floor_and_minimum_lot(self):
        info = SimpleNamespace(volume_step=0.01, volume_min=0.01, volume_max=10)
        for equity, ai_pct, loss, expected in [
            (100, 1.5, 1.6, 0),
            (100, 1.0, 1.1, 0),
            (100, 2.0, 1.5, 0.01),
            (751.38, 1.5, 14, 0),
            (10000, 1.5, 21, 0),
        ]:
            setup = {"ai_risk_pct": ai_pct}
            size = size_dynamic_volume(config(), setup, equity, info, lambda v: loss * v * 100)
            self.assertEqual(size, expected)
            if not size:
                self.assertEqual(setup["lot_sizing"]["code"], "MIN_LOT_OVER_TARGET")

    def test_final_price_uses_fresh_equity(self):
        acc = dict(connected=True, trade_allowed=True, equity=600, free_margin=250)
        with ExitStack() as stack:
            for method, value in [
                ("load_config", config()),
                ("sync_risk_status", {"remaining_budget_usc": 50}),
                ("get_account_summary", acc),
                ("get_open_positions", []),
                ("calculate_trade_risk", 9.01),
            ]:
                stack.enter_context(patch.object(risk_guardian, method, return_value=value))
            allowed, reason, _ = risk_guardian.validate_order(SYMBOL, "BUY", 0.01, 100, 90, 120)
            self.assertFalse(allowed)
            self.assertIn("batas per trade", reason)

    def test_engine_waits_rechecks_and_only_submits_once(self):
        cfg = config()
        bars, waiting, first = fixture(touch=False)
        _, ready, later = fixture(offset=10)
        worker = MagicMock()
        worker.evaluate.side_effect = [{"enabled": True, "approved": False, "status": "pending"}, APPROVED]
        bot = MagicMock()
        with ExitStack() as stack:
            for attr in [
                "LAST_SCANNED_BAR",
                "LAST_RETEST_WAIT",
                "LAST_AI_RETRY_BAR",
                "LAST_ENTRY_DECISION",
                "LAST_CANDLE_DECISION",
                "LAST_FAILED",
                "LAST_ALERTED",
                "LAST_CLUSTER_ENTRY",
                "ENTRY_RETRY",
            ]:
                stack.enter_context(patch.object(engine, attr, {}))
            for method, value in [
                ("load_config", cfg),
                ("reconcile_pending_entries", []),
                ("get_open_positions", []),
                (
                    "get_account_summary",
                    dict(connected=True, trade_allowed=True, algo_trading=True, free_margin=200),
                ),
                ("sync_risk_status", dict(halted=False, data_available=True)),
                ("protection_status", dict(global_pause=None, paused_symbols={})),
                ("is_market_open", True),
                ("symbol_entered_since", False),
                ("get_ohlcv", bars),
                ("get_current_quote", QUOTE),
                ("get_symbol_lot", 0.01),
                ("register_execution", None),
                ("log_signal_decision", None),
                ("format_executed_trade_card", "simulated"),
            ]:
                stack.enter_context(patch.object(engine, method, return_value=value))
            fetch = stack.enter_context(patch.object(engine, "get_multi_timeframe_ohlcv", return_value=waiting))
            clock = stack.enter_context(patch.object(engine.time, "time", return_value=first.timestamp() + 10))
            order = stack.enter_context(
                patch.object(
                    engine,
                    "execute_order",
                    return_value=dict(success=True, ticket=1, volume=0.01, risk_info={"balance": 700}),
                )
            )
            for _ in range(2):
                engine.scan_markets_and_execute(bot, ai_worker=worker)
            worker.evaluate.assert_not_called()
            fetch.assert_called_once()
            self.assertNotIn(SYMBOL, engine.LAST_SCANNED_BAR)
            self.assertEqual(engine.LAST_ENTRY_DECISION[SYMBOL]["decision"], "WAIT_RETEST")
            clock.return_value = later.timestamp() + 10
            fetch.return_value = ready
            engine.scan_markets_and_execute(bot, ai_worker=worker)
            order.assert_not_called()
            self.assertEqual(engine.LAST_ENTRY_DECISION[SYMBOL]["decision"], "AI_PENDING")
            for _ in range(2):
                engine.scan_markets_and_execute(bot, ai_worker=worker)
            order.assert_called_once()
            signal = order.call_args.kwargs["setup_info"]["entry_signal"]
            self.assertEqual(signal["expires_at"], later.timestamp() + 300)
            self.assertEqual(signal["time"], str(bars.date.iloc[-1]))
            self.assertEqual(signal["trigger_time"], str(ready["5m"].date.iloc[-1]))
            self.assertEqual(worker.evaluate.call_count, 2)
            bot.send_message.assert_called_once()

    def test_replay_rescans_each_m5_not_every_minute(self):
        cfg = config()
        cfg["trade_costs"] = {
            "default": {"slippage_points": 0, "commission_per_lot_usc": 0, "expected_swap_per_lot_usc": 0}
        }
        sp = replay.ReplaySpec(SYMBOL, 0.01, 1, 0.2, 0.01, 0.01, 2)
        bars = _make_bars([100.0] * (57 * 15), freq="1min")
        wait = {"has_setup": False, "reason_code": "WAIT_RETEST"}
        with patch.object(strategy, "evaluate_quant_trend_setup", return_value=wait) as mock:
            replay.replay(bars, sp, cfg)
            self.assertEqual(mock.call_count, 6)
            for call in mock.call_args_list:
                self.assertFalse(call.kwargs["run_ai_filter"])
                self.assertEqual(
                    call.kwargs["multi_tf_dfs"]["5m"].date.iloc[-1] + pd.Timedelta(minutes=5),
                    call.kwargs["as_of"],
                )
        with self.assertRaisesRegex(ValueError, "M5 retest"):
            replay.replay(bars, replay.ReplaySpec(SYMBOL, 0.01, 1, 0.2, 0.01, 0.01, 2, base_minutes=15), cfg)

    def test_shadow_is_isolated_and_uses_trigger_candle(self):
        bars, frames, now = fixture(offset=0)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(ai_filter, "evaluate_ai_filter") as ai,
            patch.object(broker.mt5, "order_send") as send,
        ):
            logs = shadow_retest.recorders(Path(folder))
            for _ in range(2):
                shadow_retest.compare(SYMBOL, config(), bars, frames, QUOTE, now, logs)
            logs = shadow_retest.recorders(Path(folder))
            self.assertEqual(shadow_retest.compare(SYMBOL, config(), bars, frames, QUOTE, now, logs), {})
            for label, mins in (("m15", 15), ("retest", 5)):
                rows = json.loads((Path(folder) / f"{label}_pending.json").read_text())
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["bar_minutes"], mins)
                self.assertEqual(pd.Timestamp(rows[0]["candle_time"]) + pd.Timedelta(minutes=mins), now)
                self.assertEqual(rows[0]["entry"], (bars if mins == 15 else frames["5m"]).close.iloc[-1] + 1)
                feed = MagicMock(
                    return_value=pd.DataFrame(
                        {
                            "date": [now],
                            "high": [rows[0]["target"] + 1],
                            "low": [rows[0]["entry"] - 1],
                            "close": [rows[0]["target"]],
                        }
                    )
                )
                self.assertEqual(
                    logs[label].process_due(feed, horizon_min=1, checkpoint_min=1, now=now.timestamp() + 200), 1
                )
                self.assertEqual(pd.Timestamp(feed.call_args.args[1]), now)
                outcome = pd.read_csv(logs[label].outcomes_path).iloc[0]
                self.assertEqual(outcome.first_hit, "TARGET")
                self.assertEqual(outcome.minutes_to_hit, 1.0)
            ai.assert_not_called()
            send.assert_not_called()

    def test_matrix_displays_higher_frames_without_paid_ai(self):
        bars, frames, _ = fixture()
        bot = MagicMock()
        with (
            patch.object(telegram_bot, "load_config", return_value=config()),
            patch.object(mt5_client, "get_ohlcv", return_value=bars),
            patch.object(telegram_bot, "get_multi_timeframe_ohlcv", return_value=frames) as fetch,
            patch.object(telegram_bot, "get_current_quote", return_value=QUOTE),
            patch.object(ai_filter, "evaluate_ai_filter") as ai,
        ):
            telegram_bot.handle_matrix_command(bot)
        ai.assert_not_called()
        self.assertEqual(fetch.call_args.kwargs["timeframes"], ["5m", "30m", "4h"])
        self.assertIn("H4 / M30 / M15 / M5", bot.send_message.call_args.args[0])
        self.assertIn("8/21/55", bot.send_message.call_args.args[0])

    def test_compare_commodity_multi_candidate_mid_bar_and_default_costs(self):
        import types
        from tempfile import TemporaryDirectory
        from scripts import shadow_commodity, shadow_retest

        bars, _, _ = fixture()
        setup_time = pd.to_datetime(bars["date"].iloc[-1], utc=True) + pd.Timedelta(minutes=15)
        mid_bar_now = setup_time + pd.Timedelta(minutes=7)
        self.assertEqual(mid_bar_now.floor("15min"), setup_time)
        self.assertNotEqual(mid_bar_now.floor("5min"), setup_time)

        cfg = config()
        cfg["watched_symbols"] = ["BTCUSDc"]
        cfg["balance_currency"] = "USC"
        cfg["mt5"] = {}
        cfg["max_open_trades"] = 4
        cfg["max_positions_per_cluster"] = 1

        fake_mt5 = types.SimpleNamespace(
            ORDER_TYPE_BUY=0,
            ORDER_TYPE_SELL=1,
            SWAP_MODE_POINTS=0,
            symbol_info=lambda _s: types.SimpleNamespace(
                volume_min=0.01,
                volume_step=0.01,
                volume_max=10.0,
                point=0.1,
                digits=1,
                trade_contract_size=1.0,
                currency_profit="USC",
                swap_mode=0,
                swap_long=-1.0,
                swap_short=-1.0,
                swap_rollover3days=3,
            ),
            symbol_info_tick=lambda _s: types.SimpleNamespace(
                bid=99.95, ask=100.05, time=mid_bar_now.timestamp()
            ),
            order_calc_profit=lambda side, _sym, lot, entry, price: (
                (price - entry) if side == 0 else (entry - price)
            ) * lot * 10.0,
        )
        fake_feed = MagicMock()
        fake_feed.get_account_summary.return_value = {"connected": True, "currency": "USC", "equity": 1000.0}
        fake_feed.resolve_symbol.side_effect = lambda sym: sym
        fake_feed.bot_magics.return_value = {777888}
        fake_feed.get_open_positions.return_value = []

        setup_stub = {
            "has_setup": True,
            "reason_code": "M15_BUY_VALID",
            "setup_name": "QUANT_TREND_BUY",
            "direction": "BUY",
            "entry_price": 100.0,
            "stop_price": 99.0,
            "target_price": 102.0,
            "sl_distance": 1.0,
            "tp_rr": 2.0,
            "atr": 0.5,
            "rsi": 58.0,
            "rvol": 1.4,
            "time": str(bars["date"].iloc[-1]),
            "trend_strength": 0.65,
            "regime": "TRENDING",
            "adx": 30.0,
            "volume_ratio": 1.4,
            "htf_bias": "BULLISH",
            "htf_regimes": {"1h": "BULLISH"},
            "market_session": "LONDON",
        }
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "no_default").mkdir()
            (folder / "with_default").mkdir()
            with patch.dict("sys.modules", {"MetaTrader5": fake_mt5}), patch.object(
                shadow_retest, "shadow_setup", return_value=setup_stub
            ):
                audit1 = shadow_commodity.CommodityAudit(folder / "no_default")
                log1 = shadow_retest.ShadowLog(folder / "no_default", "commodity_m15")
                blocked = shadow_retest.compare_commodity(
                    fake_feed, "US30c", cfg, bars, QUOTE, mid_bar_now, log1, audit1, allow_default_costs=False
                )
                self.assertEqual(blocked["commodity_m15"], "COSTS_UNAVAILABLE")

                audit2 = shadow_commodity.CommodityAudit(folder / "with_default")
                log2 = shadow_retest.ShadowLog(folder / "with_default", "commodity_m15")
                eligible = shadow_retest.compare_commodity(
                    fake_feed, "US30c", cfg, bars, QUOTE, mid_bar_now, log2, audit2, allow_default_costs=True
                )
                self.assertEqual(eligible["commodity_m15"], "SHADOW_ELIGIBLE")
                self.assertIn("US30c", log2.last)
                self.assertEqual(audit2.checked, {("US30c", str(bars["date"].iloc[-1]))})

    def test_shadow_retest_cli_supports_multiple_non_watched_candidates(self):
        from tempfile import TemporaryDirectory
        from sal_trade import mt5_client
        from scripts import shadow_retest

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with (
                patch.object(mt5_client, "load_config", return_value={
                    "strategy_mode": "quant_trend",
                    "timeframe": "15m",
                    "watched_symbols": ["BTCUSDc"],
                    "signal_logging": {"horizon_minutes": 60, "checkpoint_minutes": 60},
                }),
                patch.object(mt5_client, "is_market_open", return_value=False) as is_open,
                patch.object(mt5_client, "get_closed_bars_range", return_value=pd.DataFrame()),
            ):
                shadow_retest.main([
                    "--commodity-candidate", "XAGUSDc", "US30c", "AUDUSDc",
                    "--output-dir", str(out_dir),
                ])
            checked = [call.args[0] for call in is_open.call_args_list]
            self.assertEqual(checked, ["BTCUSDc", "XAGUSDc", "US30c", "AUDUSDc"])

            with (
                patch.object(mt5_client, "load_config", return_value={
                    "strategy_mode": "quant_trend",
                    "timeframe": "15m",
                    "watched_symbols": ["BTCUSDc"],
                }),
                self.assertRaises(SystemExit),
            ):
                shadow_retest.main([
                    "--commodity-candidate", "XAGUSDc", "BTCUSDc",
                    "--output-dir", str(out_dir),
                ])
