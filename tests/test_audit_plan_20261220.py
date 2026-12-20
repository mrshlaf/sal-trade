"""Acceptance & regression tests for research_reports/audit_plan_20261220 (P0-P3)."""

from __future__ import annotations

from concurrent.futures import Future
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import (
    ai_filter,
    broker,
    decision_report,
    engine,
    mt5_client,
    position_sizing,
    protections,
    replay,
    risk_guardian,
    signal_features as sf,
    telegram_bot,
    telemetry_logger,
)
from scripts import shadow_portfolios


def _base_cfg(**overrides):
    cfg = json.loads((Path(__file__).resolve().parents[1] / "sal_trade" / "config.json").read_text(encoding="utf-8"))
    cfg["ai_filter"]["openai"]["api_key"] = "offline-test-key"
    for k, v in overrides.items():
        cfg[k] = v
    return cfg


def _make_m1_frame(start_iso: str, n: int, base_price: float, drift: float = 0.0, vol: float = 100.0):
    dates = pd.date_range(start_iso, periods=n, freq="1min", tz="UTC")
    closes = base_price + np.arange(n) * drift
    opens = closes - drift * 0.5
    highs = np.maximum(opens, closes) + max(abs(drift) * 0.5, base_price * 0.0005)
    lows = np.minimum(opens, closes) - max(abs(drift) * 0.5, base_price * 0.0005)
    return pd.DataFrame({
        "date": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": np.full(n, vol, dtype=float),
    })


class P0DailyLossEscalationTests(unittest.TestCase):
    def _run_sequence(self, values, *, limit_floor=False):
        cfg = _base_cfg()
        cfg["daily_profit_lock"]["limit_entry_to_floor_room"] = limit_floor
        rows = []
        with tempfile.TemporaryDirectory() as td, \
             patch.object(risk_guardian, "STATE_PATH", str(Path(td) / "risk_state.json")), \
             patch.object(risk_guardian, "load_config", return_value=cfg), \
             patch.object(risk_guardian, "get_open_positions", return_value=[]), \
             patch.object(risk_guardian, "calculate_reserved_risk", return_value=0.0), \
             patch.object(risk_guardian, "_maybe_log_daily_profit"):
            for val in values:
                with patch.object(risk_guardian, "get_today_deals_profit", return_value=val), \
                     contextlib.redirect_stdout(io.StringIO()):
                    state = risk_guardian.sync_risk_status()
                with patch.object(engine, "load_config", return_value=cfg), \
                     patch.object(engine, "get_open_positions", return_value=[]), \
                     patch.object(engine, "record_closed_positions_telemetry"), \
                     patch.object(engine, "sync_risk_status", return_value=state), \
                     patch.object(engine, "emergency_lockdown", return_value={"closed_count": 0, "errors": []}) as emer:
                    engine.manage_active_positions_and_exits(MagicMock())
                    rows.append((val, state, emer.called))
        return rows

    def test_daily_loss_always_escalates_past_profit_lock(self):
        rows = self._run_sequence([62, 31, 29, -61])
        self.assertEqual(rows[2][1]["halt_type"], "daily_profit_lock")
        self.assertFalse(rows[2][1]["liquidation_required"])
        self.assertEqual(rows[2][1]["available_entry_budget_usc"], 0.0)
        self.assertFalse(rows[2][2])

        final_state, final_emer = rows[3][1], rows[3][2]
        self.assertEqual(final_state["halt_type"], "daily_loss")
        self.assertTrue(final_state["liquidation_required"])
        self.assertTrue(final_state["block_new_entries"])
        self.assertTrue(final_state["halt_escalated"])
        self.assertEqual(final_state["initial_halt_type"], "daily_profit_lock")
        self.assertEqual(final_state["available_entry_budget_usc"], 0.0)
        self.assertTrue(final_emer)

    def test_other_loss_trajectories_and_exact_boundary(self):
        for seq in ([62, -61], [95, 64, -61], [-60.60]):
            with self.subTest(seq=seq):
                out = self._run_sequence(seq)
                self.assertEqual(out[-1][1]["halt_type"], "daily_loss")
                self.assertTrue(out[-1][1]["liquidation_required"])
                self.assertTrue(out[-1][2])

    def test_floor_entry_room_formula_policy_gated(self):
        off = self._run_sequence([62, 31], limit_floor=False)
        on = self._run_sequence([62, 31], limit_floor=True)
        self.assertAlmostEqual(off[1][1]["available_entry_budget_usc"], 91.6, places=2)
        self.assertAlmostEqual(on[1][1]["available_entry_budget_usc"], 1.0, places=2)

    def test_manual_halt_not_weakened_by_daily_loss(self):
        cfg = _base_cfg()
        with tempfile.TemporaryDirectory() as td, \
             patch.object(risk_guardian, "STATE_PATH", str(Path(td) / "risk_state.json")), \
             patch.object(risk_guardian, "load_config", return_value=cfg), \
             patch.object(risk_guardian, "get_open_positions", return_value=[]), \
             patch.object(risk_guardian, "calculate_reserved_risk", return_value=0.0), \
             patch.object(risk_guardian, "_maybe_log_daily_profit"):
            risk_guardian.save_risk_state({"date": risk_guardian.day_window(cfg)[2], "halted": True, "halt_type": "manual"})
            with patch.object(risk_guardian, "get_today_deals_profit", return_value=-65.0):
                state = risk_guardian.sync_risk_status()
            self.assertEqual(state["halt_type"], "manual")
            self.assertTrue(state["liquidation_required"])
            self.assertEqual(state["available_entry_budget_usc"], 0.0)

    def test_restart_persistence_cross_wib_and_idempotent_lockdown(self):
        cfg = _base_cfg()
        with tempfile.TemporaryDirectory() as td, \
             patch.object(risk_guardian, "STATE_PATH", str(Path(td) / "risk_state.json")), \
             patch.object(risk_guardian, "load_config", return_value=cfg), \
             patch.object(risk_guardian, "get_open_positions", return_value=[]), \
             patch.object(risk_guardian, "calculate_reserved_risk", return_value=0.0), \
             patch.object(risk_guardian, "_maybe_log_daily_profit"):
            # Escalate profit lock -> daily loss, then simulate restart (reload from disk).
            for val in (62, 29, -61):
                with patch.object(risk_guardian, "get_today_deals_profit", return_value=val), \
                     contextlib.redirect_stdout(io.StringIO()):
                    risk_guardian.sync_risk_status()
            reloaded = risk_guardian.load_risk_state()
            self.assertTrue(reloaded["liquidation_required"])
            self.assertEqual(reloaded["halt_type"], "daily_loss")

            # Cross-WIB midnight: daily_loss clears while manual + liquidation_required persists.
            tomorrow_cfg = _base_cfg()
            with patch.object(risk_guardian, "day_window", return_value=(None, None, "2099-01-01")):
                rolled = risk_guardian.load_risk_state(persist=False)
                self.assertFalse(rolled["halted"])
                self.assertFalse(rolled["liquidation_required"])
            risk_guardian.save_risk_state({"date": risk_guardian.day_window(cfg)[2], "halted": True, "halt_type": "manual"})
            with patch.object(risk_guardian, "day_window", return_value=(None, None, "2099-01-01")):
                rolled_manual = risk_guardian.load_risk_state(persist=False)
                self.assertTrue(rolled_manual["halted"])
                self.assertEqual(rolled_manual["halt_type"], "manual")
                self.assertTrue(rolled_manual["liquidation_required"])

            # Emergency lockdown retry: market closed first, then closes cleanly, then flat (no dup close).
            pos = [{"ticket": 77, "symbol": "EURUSDc", "volume": 0.01}]
            with patch.object(broker, "load_config", return_value=tomorrow_cfg), \
                 patch.object(broker, "get_open_positions", side_effect=[pos, pos, []]), \
                 patch.object(broker, "close_position_by_ticket", side_effect=[
                     {"success": False, "error": "Market closed"},
                     {"success": True, "price": 1.08},
                 ]) as close_mock:
                r1 = broker.emergency_lockdown(manual=False)
                r2 = broker.emergency_lockdown(manual=False)
                r3 = broker.emergency_lockdown(manual=False)
            self.assertEqual(r1["closed_count"], 0)
            self.assertTrue(r1["errors"])
            self.assertEqual(r2["closed_count"], 1)
            self.assertEqual(r3["closed_count"], 0)
            self.assertEqual(close_mock.call_count, 2)

    def test_open_position_without_sl_still_escalates_daily_loss(self):
        cfg = _base_cfg()
        with tempfile.TemporaryDirectory() as td, \
             patch.object(risk_guardian, "STATE_PATH", str(Path(td) / "risk_state.json")), \
             patch.object(risk_guardian, "load_config", return_value=cfg), \
             patch.object(risk_guardian, "get_open_positions", return_value=[{"profit": -70.0, "swap": 0.0, "sl": 0.0}]), \
             patch.object(risk_guardian, "calculate_reserved_risk", side_effect=risk_guardian.MT5DataError("no SL")), \
             patch.object(risk_guardian, "get_today_deals_profit", return_value=0.0), \
             patch.object(risk_guardian, "_maybe_log_daily_profit"), \
             contextlib.redirect_stdout(io.StringIO()):
            state = risk_guardian.sync_risk_status()
        self.assertFalse(state["data_available"])
        self.assertEqual(state["halt_type"], "daily_loss")
        self.assertTrue(state["liquidation_required"])
        self.assertEqual(state["available_entry_budget_usc"], 0.0)


class P0SizingAndAIRiskTests(unittest.TestCase):
    def tearDown(self):
        ai_filter.reset_daily_call_budget()

    def test_m15_ai_rejects_missing_or_nonfinite_risk_pct(self):
        cfg = _base_cfg()
        for body in (
            {"approve": True, "quality": "B", "confidence": 75, "reason": "ok", "sl_atr_mult": 2, "tp_rr": 2},
            {"approve": True, "quality": "B", "confidence": 75, "reason": "ok", "risk_pct": "bad", "sl_atr_mult": 2, "tp_rr": 2},
            {"approve": True, "quality": "B", "confidence": 75, "reason": "ok", "risk_pct": 0.0, "sl_atr_mult": 2, "tp_rr": 2},
            {"approve": True, "quality": "A", "confidence": 82, "reason": "ok", "risk_pct": 1.0, "tp_rr": 2},
        ):
            ai_filter.reset_macro_cache()
            res = ai_filter.evaluate_ai_filter(
                {"symbol": "ETHUSDc", "time": "2026-12-20T01:00:00Z", "direction": "BUY", "setup_type": "m15_quant_trend"},
                cfg,
                requester=lambda *_: {"choices": [{"message": {"content": json.dumps(body)}}]},
            )
            self.assertFalse(res["approved"])
            self.assertEqual(res["reason_code"], "AI_PROVIDER_ERROR")

    def test_grade_b_capped_at_1pct_and_p3_never_inflates_grade_a(self):
        cfg = _base_cfg()
        res_b = ai_filter.evaluate_ai_filter(
            {"symbol": "ETHUSDc", "time": "2026-12-20T01:00:00Z", "direction": "BUY", "setup_type": "m15_quant_trend"},
            cfg,
            requester=lambda *_: {"choices": [{"message": {"content": json.dumps({
                "approve": True, "quality": "B", "confidence": 76, "risk_pct": 1.5,
                "sl_atr_mult": 2.0, "tp_rr": 2.0, "reason": "tren cukup kuat",
            })}}]},
        )
        self.assertTrue(res_b["approved"])
        self.assertEqual(res_b["risk_pct"], 1.0)
        self.assertEqual(res_b["prompt_version"], "m15_v2")

        # P3 A-tier 1.10% enabled: 1.0% stays 1.0%, 1.5% is capped to 1.10%.
        cfg_p3 = _base_cfg()
        cfg_p3["experiments"]["tier_a_110_enabled"] = True
        cfg_p3["experiments"]["tier_a_110_risk_pct"] = 1.10
        info = SimpleNamespace(volume_min=0.01, volume_step=0.01, volume_max=100.0)
        setup_a10 = {"quality": "A", "ai_risk_pct": 1.0}
        setup_a15 = {"quality": "A", "ai_risk_pct": 1.5}
        setup_b15 = {"quality": "B", "ai_risk_pct": 1.5}
        setup_c = {"quality": "C", "ai_risk_pct": 1.0}

        lim_a10 = position_sizing.compute_risk_limits(cfg_p3, setup_a10, 1000.0)
        lim_a15 = position_sizing.compute_risk_limits(cfg_p3, setup_a15, 1000.0)
        lim_b15 = position_sizing.compute_risk_limits(cfg_p3, setup_b15, 1000.0)
        lim_c = position_sizing.compute_risk_limits(cfg_p3, setup_c, 1000.0)
        self.assertAlmostEqual(lim_a10["risk_pct"], 1.0)
        self.assertAlmostEqual(lim_a15["risk_pct"], 1.10)
        self.assertAlmostEqual(lim_b15["risk_pct"], 1.0)
        self.assertFalse(lim_c["ok"])

        # Strict minimum-lot rejection at 846.65 USC equity.
        setup_xau = {"quality": "B", "ai_risk_pct": 1.0}
        vol = position_sizing.size_dynamic_volume(cfg, setup_xau, 846.65, info, lambda v: 1500.0 * v, available_budget_usc=50.0)
        self.assertEqual(vol, 0.0)
        self.assertEqual(setup_xau["lot_sizing"]["code"], "MIN_LOT_OVER_TARGET")

    def test_separate_ai_budget_bucket_for_position_review(self):
        cfg = _base_cfg()
        cfg["ai_position_review"]["max_daily_calls"] = 1
        req = lambda *_: {"usage": {"cost_idr": 1.0, "total_tokens": 100},
                          "choices": [{"message": {"content": json.dumps({
                              "action": "HOLD", "aligned": True, "confidence": 80,
                              "changed": "stabil", "reason": "masih searah",
                          })}}]}
        first = ai_filter.evaluate_position_review({"ticket": 1}, cfg, requester=req)
        second = ai_filter.evaluate_position_review({"ticket": 2}, cfg, requester=req)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["reason_code"], "AI_BUDGET_EXHAUSTED")
        status = ai_filter.get_daily_ai_budget_status(cfg, persist=False)
        self.assertEqual(status["buckets"]["position_review"]["count"], 1)


class P0PeriodicReviewAndProtectionsTests(unittest.TestCase):
    def test_mt5_open_time_ts_and_async_review_worker(self):
        cfg = _base_cfg()
        now_ts = 1_700_000_900.0
        mock_mt5 = MagicMock(ORDER_TYPE_BUY=0)
        mock_mt5.account_info.return_value = SimpleNamespace(
            login=cfg["mt5"]["expected_login"], server=cfg["mt5"]["expected_server"]
        )
        mock_mt5.positions_get.return_value = [SimpleNamespace(
            ticket=55, symbol="ETHUSDc", type=0, volume=0.12, price_open=1600.0,
            price_current=1610.0, sl=1580.0, tp=1640.0, profit=1.2, swap=0.0,
            magic=cfg["mt5"]["magic"], comment="", time=1_700_000_000,
        )]
        with patch.object(mt5_client, "mt5", mock_mt5), \
             patch.object(mt5_client, "ensure_mt5_connected", return_value=True), \
             patch.object(mt5_client, "load_config", return_value=cfg):
            pos = mt5_client.get_open_positions()[0]

        self.assertAlmostEqual(engine._position_open_minutes(pos, now_ts), 15.0)
        self.assertAlmostEqual(engine._position_open_minutes(pos, 1_700_000_540.0), 9.0)
        self.assertAlmostEqual(engine._position_open_minutes({"time_open": "2023-11-14 22:13:20 UTC"}, 1_700_000_900.0), 15.0)

        engine._POSITION_AI_REVIEW_TS.clear()
        worker = engine._PositionReviewWorker()
        bot = MagicMock()
        try:
            with patch.object(engine, "get_open_positions", return_value=[pos]), \
                 patch.object(engine, "get_current_quote", return_value={"digits": 2}), \
                 patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
                 patch.object(engine, "get_position_tracking", return_value={"initial_risk": 20.0}), \
                 patch.object(engine, "idr_rate", return_value=165.0), \
                 patch("sal_trade.signal_features.get_entry_feature_by_ticket", return_value={}):
                reviewer = lambda ctx, c: {
                    "status": "ok", "action": "MOVE_BEP", "aligned": True, "confidence": 60.0,
                    "changed": "melambat", "reason": "pantau",
                }
                # First call submits non-blocking work; wait for completion then poll again.
                engine.review_open_positions_with_ai(bot, cfg, now_ts=now_ts, ai_reviewer=reviewer, review_worker=worker)
                fut = worker.futures[55][0]
                fut.result(timeout=5)
                with patch.object(engine, "modify_position_bep") as bep:
                    # Live config has auto_move_bep=False AND conf 60 < 70 -> notification only!
                    sent = engine.review_open_positions_with_ai(
                        bot, cfg, now_ts=now_ts + 1, ai_reviewer=reviewer, review_worker=worker
                    )
                    self.assertEqual(sent, 1)
                    bep.assert_not_called()
                    self.assertIn("REVIEW AI BERKALA", bot.send_message.call_args.args[0])
        finally:
            worker.shutdown()
            engine._POSITION_AI_REVIEW_TS.clear()

    def test_protections_distinguish_empty_vs_failed_vs_stale_and_partial(self):
        cfg = _base_cfg()
        protections.reset_cache()
        self.addCleanup(protections.reset_cache)
        with patch.object(protections, "mt5") as m:
            m.DEAL_TYPE_BUY, m.DEAL_TYPE_SELL = 0, 1
            m.DEAL_ENTRY_IN, m.DEAL_ENTRY_OUT, m.DEAL_ENTRY_OUT_BY = 0, 1, 3
            m.history_deals_get.return_value = ()
            empty = protections.protection_status(cfg, [777888], ["BTCUSDc"])
            self.assertEqual(empty["history_status"], "empty_verified")
            self.assertTrue(empty["data_reliable"])
            self.assertIsNone(empty["global_pause"])

            # Expire cache and simulate broker failure -> must mark stale & block entries!
            protections._CACHE["ts"] -= protections.CACHE_SECONDS + 5
            m.history_deals_get.return_value = None
            stale = protections.protection_status(cfg, [777888], ["BTCUSDc"])
            self.assertEqual(stale["history_status"], "stale")
            self.assertFalse(stale["data_reliable"])
            self.assertTrue(stale["history_unavailable"])
            self.assertIsNotNone(stale["global_pause"])

            # Fresh failure without cache -> failed.
            protections.reset_cache()
            failed = protections.protection_status(cfg, [777888], ["BTCUSDc"])
            self.assertEqual(failed["history_status"], "failed")
            self.assertTrue(failed["history_unavailable"])

            # Partial history (missing overnight position lookup) -> partial & blocks new entries.
            protections.reset_cache()
            orphan_exit = SimpleNamespace(
                type=1, entry=1, position_id=999, symbol="BTCUSDc", volume=0.01,
                magic=777888, time=1_700_000_000, profit=-2.0, swap=0.0, commission=0.0, fee=0.0,
            )
            m.history_deals_get.side_effect = lambda *a, **k: None if "position" in k else [orphan_exit]
            partial = protections.protection_status(cfg, [777888], ["BTCUSDc"])
            self.assertEqual(partial["history_status"], "partial")
            self.assertFalse(partial["data_reliable"])
            self.assertTrue(partial["history_unavailable"])
            self.assertIsNotNone(partial["global_pause"])

    def test_periodic_review_skips_auto_bep_on_volume_change_and_stale_tick(self):
        bot = MagicMock()
        rev_cfg = {"auto_move_bep": True, "auto_close_on_reversal": False, "min_open_minutes": 10,
                   "alert_confidence_min": 70.0, "min_bep_profit_r": 0.4, "notify_when_aligned": True}
        snap = {"ticket": 99, "symbol": "BTCUSDc", "direction": "BUY", "volume": 0.04,
                "price_open": 100.0, "price_current": 102.0, "sl": 98.0, "open_time_ts": 1_700_000_000}
        live_changed = dict(snap, volume=0.02)
        review = {"ticket": 99, "symbol": "BTCUSDc", "direction": "BUY", "pnl_usc": 4.0,
                  "current_r": 1.0, "ai": {"status": "ok", "action": "MOVE_BEP", "aligned": True,
                                            "confidence": 85.0, "changed": "parsial", "reason": "cek"}}
        with patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "modify_position_bep") as bep, \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 2.0}):
            sent = engine._apply_periodic_review_result(bot, live_changed, snap, review, rev_cfg,
                                                        rate=165.0, now_val=1_700_001_000)
            self.assertTrue(sent)
            bep.assert_not_called()
            self.assertIn("volume berubah", bot.send_message.call_args.args[0])

        with patch.object(engine, "is_market_open", return_value=False), \
             patch.object(engine, "modify_position_bep") as bep, \
             patch.object(engine, "get_position_tracking", return_value={"initial_risk": 2.0}):
            bot.reset_mock()
            sent2 = engine._apply_periodic_review_result(bot, snap, snap, review, rev_cfg,
                                                         rate=165.0, now_val=1_700_001_000)
            self.assertTrue(sent2)
            bep.assert_not_called()
            self.assertIn("pasar tutup", bot.send_message.call_args.args[0])

    def test_periodic_review_state_persists_across_restart(self):
        with tempfile.TemporaryDirectory() as td:
            state_file = str(Path(td) / "position_review_state.json")
            with patch.object(engine, "_REVIEW_STATE_PATH", state_file):
                engine._POSITION_AI_REVIEW_TS.clear()
                engine._POSITION_AI_REVIEW_TS[42] = 1_700_000_123.0
                engine._save_review_timestamps()
                engine._POSITION_AI_REVIEW_TS.clear()
                engine._load_review_timestamps()
                self.assertEqual(engine._POSITION_AI_REVIEW_TS[42], 1_700_000_123.0)
                engine._POSITION_AI_REVIEW_TS.clear()


class P1DecisionAndWorkerTests(unittest.TestCase):
    def test_unconsumed_ai_future_triggers_early_scan_once_and_prunes(self):
        w = engine._AIWorker(max_age_sec=60.0)
        try:
            f = Future()
            f.set_result({"approved": True})
            w.futures[("UKOILc", "old_bar", "BUY", None)] = f
            w.submitted_at[("UKOILc", "old_bar", "BUY", None)] = 100.0
            self.assertEqual([w.has_completed_futures() for _ in range(3)], [True, False, False])
            pruned = w.prune_obsolete("UKOILc", keep_bar="new_bar", now=120.0, reason="new_bar")
            self.assertEqual(len(pruned), 1)
            self.assertEqual(w.futures, {})
        finally:
            w.pool.shutdown()

    def test_decision_report_preserves_retest_expiry_and_replays_audit_extract(self):
        rows = [
            {"timestamp": "2026-12-20 01:00:00 UTC", "decision_id": "a", "symbol": "BTCUSDc", "decision": "CANDLE_EXPIRED", "stage": "preflight", "reason": "data belum tersedia"},
            {"timestamp": "2026-12-20 01:00:30 UTC", "decision_id": "a", "symbol": "BTCUSDc", "decision": "SKIPPED_EXPOSURE", "stage": "candidate", "reason_code": "SETUP_READY"},
            {"timestamp": "2026-12-20 01:00:40 UTC", "decision_id": "a", "symbol": "BTCUSDc", "decision": "CANDLE_EXPIRED", "stage": "preflight", "reason": "data belum tersedia"},
            {"timestamp": "2026-12-20 01:01:00 UTC", "decision_id": "b", "symbol": "ETHUSDc", "decision": "CANDLE_EXPIRED", "stage": "retest", "reason_code": "CANDLE_EXPIRED", "reason": "Retest M5 kedaluwarsa"},
        ]
        rep = decision_report.summarize_decisions(rows)
        self.assertEqual(rep["final_count"], 2)
        self.assertEqual(rep["data_wait_only"], 0)
        self.assertEqual(rep["reasons"]["SKIPPED_EXPOSURE"], 1)
        self.assertEqual(rep["reasons"]["CANDLE_EXPIRED"], 1)

        extract = Path(__file__).resolve().parents[1] / "research_reports" / "audit_plan_20261220" / "raw" / "signal_decisions.csv"
        if extract.exists():
            full = decision_report.read_decision_report(extract)
            self.assertEqual(full["recorded_candles"], 1582)
            self.assertEqual(full["final_count"], 1555)
            self.assertEqual(full["data_wait_only"], 17)
            self.assertEqual(full["unresolved_pending"], 10)
            self.assertEqual(full["decisions"]["EXECUTED"], 44)
            self.assertEqual(full["reasons"].get("SETUP_READY", 0), 0)

    def test_signal_outcome_marks_incomplete_and_gap(self):
        item = {"signal_id": "s1", "symbol": "US500c", "direction": "BUY",
                "candle_time": "2026-12-18 10:00:00", "entry": 100.0, "stop": 99.0, "target": 102.0, "spread": 0.0}
        short_bars = pd.DataFrame({
            "date": pd.date_range("2026-12-18 10:01", periods=55, freq="1min", tz="UTC"),
            "open": 100.0, "high": 100.5, "low": 99.8, "close": 100.1,
        })
        out = sf.shadow_outcome(item, short_bars, 240, checkpoint_min=60)
        self.assertFalse(out["complete"])
        self.assertEqual(out["outcome_status"], "INCOMPLETE_SESSION_END")
        self.assertEqual(out["expected_bars"], 240)
        self.assertEqual(out["tie_rule"], "STOP_FIRST")

        gap_bars = pd.DataFrame({
            "date": pd.date_range("2026-12-18 10:01", periods=2, freq="1min", tz="UTC"),
            "open": [100.0, 98.5], "high": [100.1, 98.8], "low": [99.9, 98.2], "close": [100.0, 98.5],
        })
        gap_out = sf.shadow_outcome(item, gap_bars, 60)
        self.assertTrue(gap_out["complete"])
        self.assertEqual(gap_out["gap_hit"], "STOP_GAP")
        self.assertEqual(gap_out["outcome_r"], -1.5)

    def test_telegram_http_400_429_502_handling(self):
        import urllib.error

        bot = telegram_bot.TelegramBot("123456:secret", "999", "999")
        err_400 = urllib.error.HTTPError("https://example", 400, "Bad Request", {}, io.BytesIO(
            json.dumps({"description": "Bad Request: can't parse entities"}).encode()
        ))
        err_429 = urllib.error.HTTPError("https://example", 429, "Too Many Requests", {}, io.BytesIO(
            json.dumps({"description": "Too Many Requests", "parameters": {"retry_after": 3}}).encode()
        ))
        err_502 = urllib.error.HTTPError("https://example", 502, "Bad Gateway", {}, io.BytesIO(
            json.dumps({"description": "Bad Gateway"}).encode()
        ))
        with patch.object(telegram_bot.urllib.request, "urlopen", side_effect=err_429):
            res = bot.api_request("getUpdates", {"timeout": 1})
            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], 429)
            self.assertEqual(res["parameters"]["retry_after"], 3)
        with patch.object(telegram_bot.urllib.request, "urlopen", side_effect=err_502):
            res = bot.api_request("sendMessage", {"text": "hi"})
            self.assertEqual(res["error_code"], 502)
        with patch.object(bot, "api_request", side_effect=[
            {"ok": False, "error_code": 400, "error": "can't parse entities"},
            {"ok": True},
        ]) as req:
            res = bot.send_message("bad *markdown", parse_mode="Markdown")
            self.assertTrue(res["ok"])
            self.assertEqual(req.call_count, 2)
            self.assertNotIn("parse_mode", req.call_args_list[1].args[1])


class P2PortfolioShadowTests(unittest.TestCase):
    def test_shadow_portfolios_module_has_no_order_send(self):
        import ast
        src = (Path(__file__).resolve().parents[1] / "scripts" / "shadow_portfolios.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("broker", alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("broker", node.module or "")
                for alias in node.names:
                    self.assertNotEqual(alias.name, "execute_order")
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("order_send", "execute_order"))
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, ("order_send", "execute_order"))

    def test_rank_candidates_respects_flag_and_h1_priority(self):
        cands = [
            {"symbol": "BTCUSDc", "order_idx": 0, "h1_aligned_strong": False, "trend_strength": 0.9},
            {"symbol": "EURUSDc", "order_idx": 5, "h1_aligned_strong": True, "trend_strength": 0.6},
            {"symbol": "USDJPYc", "order_idx": 7, "h1_aligned_strong": True, "trend_strength": 0.8},
        ]
        cfg_off = _base_cfg()
        cfg_off["experiments"]["h1_priority_ordering"] = False
        self.assertEqual([c["symbol"] for c in engine.rank_candidates(cands, cfg_off)], ["BTCUSDc", "EURUSDc", "USDJPYc"])

        cfg_on = _base_cfg()
        cfg_on["experiments"]["h1_priority_ordering"] = True
        self.assertEqual([c["symbol"] for c in engine.rank_candidates(cands, cfg_on)], ["USDJPYc", "EURUSDc", "BTCUSDc"])

    def test_replay_portfolio_and_shadow_comparison_run_offline(self):
        cfg = _base_cfg(budget=1000.0)
        cfg["trade_costs"] = {
            "require_configured": True,
            "default": {"commission_per_lot_usc": 0.0, "expected_swap_per_lot_usc": 0.0, "slippage_points": 0.0},
            "symbols": {},
        }
        frames = {
            "BTCUSDc": _make_m1_frame("2026-11-01 00:00", 60 * 15, 50000.0, drift=0.05),
            "AUDUSDc": _make_m1_frame("2026-11-01 00:00", 60 * 15, 0.6600, drift=0.00001),
        }
        specs = {
            "BTCUSDc": replay.ReplaySpec("BTCUSDc", 0.01, 1.0, 1.0, 0.01, 0.01, 2, base_minutes=1),
            "AUDUSDc": replay.ReplaySpec("AUDUSDc", 0.01, 100000.0, 0.0001, 0.00001, 0.00001, 5, base_minutes=1),
        }
        report = shadow_portfolios.run_comparison(
            frames, specs, cfg, portfolios=["control_strict", "h1_priority", "audusd_conditional", "tier_a_110_shadow"]
        )
        self.assertEqual(set(report["baseline"]), {"control_strict", "h1_priority", "audusd_conditional", "tier_a_110_shadow"})
        self.assertEqual(set(report), {"baseline", "cost_15x_0m", "delay_10x_1m", "stress_15x_delay1", "gates", "control"})
        with tempfile.TemporaryDirectory() as td:
            shadow_portfolios.write_outputs(Path(td), report)
            with (Path(td) / "portfolio_summary.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            for col in ("weekday_fills_100h", "weekend_fills_100h", "cost_15x_usc", "delay_1m_usc",
                        "stress_15x_1m_usc", "without_best_week_usc", "sess_london_usc"):
                self.assertIn(col, rows[0])
            # Verify --ai-decisions CSV loader parses explicit AI outcomes only.
            dec_csv = Path(td) / "dec.csv"
            dec_csv.write_text(
                "symbol,time,ai_status,ai_confidence,ai_quality,ai_risk_pct\n"
                "BTCUSDc,2026-11-01 00:00:00+00:00,approved,78,A,1.0\n"
                "ETHUSDc,2026-11-01 00:00:00+00:00,not_checked,,,\n",
                encoding="utf-8",
            )
            ai_map = shadow_portfolios.load_ai_decisions(dec_csv)
            self.assertEqual(len(ai_map), 1)
            self.assertTrue(ai_map[("BTCUSDc", "2026-11-01 00:00:00+00:00")]["approved"])
        for name, res in report["baseline"].items():
            self.assertEqual(res["summary"]["risk_breaches"], 0)
            self.assertEqual(res["summary"]["duplicate_orders"], 0)
            self.assertIn("fills_per_100_active_hours", res["summary"])
            self.assertIn("by_session", res["summary"])
            self.assertFalse(report["gates"][name]["ready_for_demo"])

    def test_late_signal_revalidation_flag_and_daily_report_sync(self):
        cfg = _base_cfg()
        cfg["experiments"]["revalidate_late_signals"] = True
        cfg["signal_logging"] = {"enabled": False}
        bars = _make_m1_frame("2026-12-20 00:00", 60, 100.0, drift=0.1)
        bars["date"] = pd.date_range("2026-12-20 00:00", periods=60, freq="15min", tz="UTC")
        bar_close_ts = bars["date"].iloc[-1].timestamp() + 900.0
        late_now = bar_close_ts + 250.0
        setup_late = {
            "has_setup": True, "symbol": "BTCUSDc", "direction": "BUY", "setup_name": "quant_trend_m15",
            "entry_price": 106.0, "stop_price": 104.0, "target_price": 110.0, "ema_fast": 105.5,
            "time": str(bars["date"].iloc[-1]), "ai_filter": {"enabled": True, "approved": True, "confidence": 80, "quality": "A"},
        }
        bot = MagicMock()
        with patch.object(engine, "load_config", return_value=cfg), \
             patch.object(engine, "sync_risk_status", return_value={"halted": False, "data_available": True, "available_entry_budget_usc": 50.0}), \
             patch.object(engine, "get_open_positions", return_value=[]), \
             patch.object(engine, "get_recent_loss_closes", return_value={}), \
             patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
             patch.object(engine, "LAST_FAILED", {}), patch.object(engine, "LAST_ALERTED", {}), \
             patch.object(engine, "LAST_CLUSTER_ENTRY", {}), patch.object(engine, "LAST_SCANNED_BAR", {}), \
             patch.object(engine, "ENTRY_RETRY", {}), patch.object(engine, "LAST_AI_RETRY_BAR", {}), \
             patch.object(engine, "is_market_open", return_value=True), \
             patch.object(engine, "get_ohlcv", return_value=bars), \
             patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
             patch.object(engine, "get_current_quote", side_effect=[
                 {"bid": 105.9, "ask": 106.0, "spread_price": 0.1, "digits": 2},
                 {"bid": 104.9, "ask": 105.0, "spread_price": 0.1, "digits": 2},
             ]), \
             patch.object(engine, "evaluate_market_setup", return_value=setup_late), \
             patch.object(engine, "log_signal_decision"), \
             patch.object(engine, "execute_order") as exec_mock, \
             patch.object(engine.time, "time", return_value=late_now), \
             contextlib.redirect_stdout(io.StringIO()):
            engine.scan_markets_and_execute(bot)
            exec_mock.assert_not_called()
            self.assertEqual(engine.LAST_ENTRY_DECISION["BTCUSDc"]["decision"], "REJECTED_PREFLIGHT")
            self.assertEqual(engine.LAST_ENTRY_DECISION["BTCUSDc"]["reason_code"], "LATE_SIGNAL_INVALIDATED")

        # Verify send_daily_report appends unified decision summary.
        with tempfile.TemporaryDirectory() as td:
            dec_file = Path(td) / "sig.csv"
            dec_file.write_text(
                "timestamp,symbol,decision_id,decision,stage,reason_code\n"
                "2026-12-20 01:00:00 UTC,BTCUSDc,x1,REJECTED_TECH,technical,SIDEWAYS\n",
                encoding="utf-8",
            )
            rbot = MagicMock()
            with patch.object(telegram_bot, "load_config", return_value=cfg), \
                 patch.object(telegram_bot, "get_day_deals_summary", side_effect=telegram_bot.MT5DataError("offline")), \
                 patch.object(telemetry_logger, "SIGNAL_LOG_PATH", str(dec_file)), \
                 patch.object(telemetry_logger, "daily_summary", return_value={"date": "2026-12-20", "trades": 0, "wins": 0, "losses": 0, "breakeven": 0, "net_usc": 0.0, "gross_profit_usc": 0.0}):
                telegram_bot.send_daily_report(rbot, pd.Timestamp("2026-12-20").date(), attach=False)
            msg = rbot.send_message.call_args.args[0]
            self.assertIn("Keputusan Entry Terpadu", msg)
            self.assertIn("SIDEWAYS (1)", msg)


if __name__ == "__main__":
    unittest.main()
