"""Offline tests for research_walkforward.py and the opt-in replay parity features."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from sal_trade import replay as replay_module
from scripts import research_walkforward as wf


def candles(count, start="2026-01-01T00:00:00Z", price=100.0):
    return pd.DataFrame({"date": pd.date_range(start, periods=count, freq="1min"),
                         "open": price, "high": price + .1, "low": price - .1, "close": price})


BASE_CFG = {"trade_costs": {"require_configured": True, "default": {
    "commission_per_lot_usc": 0, "expected_swap_per_lot_usc": 0, "slippage_points": 0}},
    "daily_timezone": "UTC", "trailing_stop": {"enabled": False}, "bep_trigger_r": 999,
    "symbol_cooldown_sec": 0}
SPEC = replay_module.ReplaySpec("TEST", 1, 1, 0, .01, .01, 2)


class GridTests(unittest.TestCase):
    def test_parse_and_apply_grid_never_mutates_base(self):
        grid = wf.parse_grid("confluence_threshold_pct=65,70;exit_r=0.5")
        self.assertEqual(len(wf.grid_combinations(grid)), 2)
        base = {"trailing_stop": {"activation_r": .7}}
        cfg = wf.apply_params(base, {"exit_r": .5, "confluence_threshold_pct": 70})
        self.assertEqual(cfg["partial_take_profit"]["trigger_r"], .5)
        self.assertEqual(cfg["trailing_stop"]["activation_r"], .5)
        self.assertEqual(cfg["bep_trigger_r"], .5)
        self.assertEqual(base, {"trailing_stop": {"activation_r": .7}})
        with self.assertRaises(ValueError):
            wf.apply_params(base, {"unknown": 1})

    def test_metrics(self):
        trades = [{"net_r": 1.0, "net_pnl_usc": 10}, {"net_r": -0.5, "net_pnl_usc": -5},
                  {"net_r": -0.5, "net_pnl_usc": -5}]
        m = wf.metrics(trades)
        self.assertEqual(m["trades"], 3)
        self.assertAlmostEqual(m["expectancy_r"], 0.0)
        self.assertAlmostEqual(m["profit_factor"], 1.0)
        self.assertAlmostEqual(m["max_drawdown_r"], 1.0)
        self.assertIsNone(wf.score(m, min_trades=5))
        self.assertEqual(wf.metrics([])["trades"], 0)


class StopWidthKnobTests(unittest.TestCase):
    def test_default_stop_unchanged_and_atr_mult_widens(self):
        from tests.test_mt5_top_down_bounce import _make_ohlcv, _make_zigzag_uptrend
        from sal_trade.strategy import evaluate_market_setup, populate_indicators
        prices = _make_zigzag_uptrend(80) + [112.5, 112.0, 111.4, 111.0]
        df = _make_ohlcv(prices, freq="15min")
        ind = populate_indicators(df)
        ema21, ema9 = float(ind["ema_21"].iloc[-1]), float(ind["ema_9"].iloc[-1])
        df = pd.concat([df, pd.DataFrame([{"date": pd.Timestamp("2026-01-02 12:00:00"),
                                           "open": ema21 - .1, "low": ema21 - .4, "high": ema9 + .3,
                                           "close": ema9 + .1, "volume": 200.0}])], ignore_index=True)
        kwargs = dict(spread_price=0.0001, digits=5, query_broker=False, monte_carlo=False)
        default = evaluate_market_setup("EURUSDc", df, **kwargs)
        explicit = evaluate_market_setup("EURUSDc", df, config={"stop_loss": {"atr_mult": 2.0}}, **kwargs)
        wide = evaluate_market_setup("EURUSDc", df, config={"stop_loss": {"atr_mult": 3.0}}, **kwargs)
        self.assertTrue(default["has_setup"])
        self.assertEqual(default["stop_price"], explicit["stop_price"])
        self.assertAlmostEqual(wide["sl_distance"] / default["sl_distance"], 1.5, places=2)
        self.assertEqual(wf.apply_params({}, {"sl_atr_mult": 3})["stop_loss"]["atr_mult"], 3)


class ReplayParityTests(unittest.TestCase):
    setup = {"has_setup": True, "direction": "BUY", "stop_price": 99, "target_price": 103,
             "setup_name": "Unit Setup", "confluence_score_pct": 80}

    def run_replay(self, frame, cfg, **kwargs):
        with patch.object(replay_module.strategy, "evaluate_market_setup",
                          side_effect=[self.setup] + [{"has_setup": False}] * len(frame)):
            return replay_module.replay(frame, SPEC, cfg, start=frame.date.iloc[55], monte_carlo_replays=1, **kwargs)

    def test_partial_tp_banks_half_and_moves_stop_to_bep(self):
        frame = candles(90)
        frame.loc[57:, ["open", "high", "low", "close"]] = [101.0, 101.1, 100.9, 101.0]  # +1R close
        frame.loc[60:, ["open", "high", "low", "close"]] = [99.5, 99.6, 98.0, 99.0]      # falls back
        spec = replay_module.ReplaySpec("TEST", 2, 1, 0, .01, .01, 2, volume_step=1, volume_min=1)
        cfg = {**BASE_CFG, "partial_take_profit": {"enabled": True, "trigger_r": .8, "ratio": .5}}
        with patch.object(replay_module.strategy, "evaluate_market_setup",
                          side_effect=[self.setup] + [{"has_setup": False}] * len(frame)):
            trade = replay_module.replay(frame, spec, cfg, start=frame.date.iloc[55],
                                         monte_carlo_replays=1)["trades"][0]
        self.assertTrue(trade["partial_tp_hit"])
        self.assertGreater(trade["final_sl"], trade["initial_sl"])   # moved to BEP
        self.assertGreater(trade["net_pnl_usc"], 0)                  # banked half at +1R
        self.assertEqual(trade["setup_name"], "Unit Setup")

    def test_without_partial_key_old_behaviour_is_unchanged(self):
        frame = candles(90)
        frame.loc[55, "high"] = 104
        trade = self.run_replay(frame, BASE_CFG)["trades"][0]
        self.assertFalse(trade["partial_tp_hit"])
        self.assertAlmostEqual(trade["gross_pnl_usc"], 3)

    def test_loss_cooldown_blocks_reentry(self):
        frame = candles(120)
        frame.loc[56:, "low"] = 98  # every entry is stopped out on its first candle
        with patch.object(replay_module.strategy, "evaluate_market_setup", return_value=self.setup):
            fast = replay_module.replay(frame, SPEC, {**BASE_CFG, "max_daily_loss_usc": 1000},
                                        start=frame.date.iloc[55], monte_carlo_replays=1)
            slow = replay_module.replay(frame, SPEC, {**BASE_CFG, "max_daily_loss_usc": 1000,
                                                      "loss_cooldown_sec": 7200},
                                        start=frame.date.iloc[55], monte_carlo_replays=1)
        self.assertGreater(len(fast["trades"]), len(slow["trades"]))
        self.assertEqual(len(slow["trades"]), 1)

    def test_net_rr_threshold_matches_live_validate_order(self):
        # entry 100, SL 99, TP 101.1 -> net RR 1.1 with zero costs: rejected by the
        # 1.25 legacy default, accepted with the live config's min_net_reward_risk 0.8.
        frame = candles(90)
        frame.loc[57, "high"] = 102
        setup = dict(self.setup, target_price=101.1)
        for cfg, expected in (({**BASE_CFG}, 0),
                              ({**BASE_CFG, "min_net_reward_risk": .8, "min_price_reward_risk": 1.0}, 1)):
            with patch.object(replay_module.strategy, "evaluate_market_setup",
                              side_effect=[setup] + [{"has_setup": False}] * len(frame)):
                result = replay_module.replay(frame, SPEC, cfg, start=frame.date.iloc[55], monte_carlo_replays=1)
            self.assertEqual(len(result["trades"]), expected, cfg)

    def test_setup_cache_gates_by_threshold_and_reuses_evaluations(self):
        frame = candles(70)
        frame.loc[55, "high"] = 104
        cache = {}
        calls = []

        def signal(*args, **kwargs):
            calls.append(kwargs["confluence_threshold_pct"])
            return dict(self.setup, confluence_score_pct=68) if len(calls) == 1 else {"has_setup": False}

        with patch.object(replay_module.strategy, "evaluate_market_setup", side_effect=signal):
            low = replay_module.replay(frame, SPEC, {**BASE_CFG, "confluence_threshold_pct": 65},
                                       start=frame.date.iloc[55], monte_carlo_replays=1, setup_cache=cache)
            evaluated = len(calls)
            high = replay_module.replay(frame, SPEC, {**BASE_CFG, "confluence_threshold_pct": 70},
                                        start=frame.date.iloc[55], monte_carlo_replays=1, setup_cache=cache)
        self.assertEqual(len(low["trades"]), 1)
        self.assertEqual(len(high["trades"]), 0)          # 68% < 70% gate
        self.assertTrue(all(t == 0.0 for t in calls))     # cached at threshold 0
        self.assertLessEqual(len(calls) - evaluated, 1)   # second run reuses cache


class WalkForwardRunTests(unittest.TestCase):
    def test_end_to_end_offline_run_writes_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            frame = candles(60 * 24 * 4)  # 4 days of flat 1m candles
            frame.to_csv(data / "candles_TEST.csv", index=False)
            (data / "spec_TEST.json").write_text(json.dumps(SPEC.__dict__), encoding="utf-8")
            (root / "config.json").write_text(json.dumps(BASE_CFG), encoding="utf-8")
            out = root / "report"
            # jobs=1 runs in-process, so the strategy can be stubbed for speed.
            stub = patch.object(replay_module.strategy, "evaluate_market_setup",
                                return_value={"has_setup": False})
            stub.start()
            self.addCleanup(stub.stop)
            code = wf.main(["run", "--data-dir", str(data), "--config", str(root / "config.json"),
                            "--train-days", "1", "--test-days", "1", "--warmup-days", "1",
                            "--grid", "confluence_threshold_pct=65,70", "--jobs", "1",
                            "--output-dir", str(out)])
            self.assertEqual(code, 0)
            report = json.loads((out / "walkforward_report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["folds"]["TEST"]), 2)
            self.assertEqual(report["out_of_sample"]["baseline_current_config"]["trades"], 0)
            self.assertTrue((out / "walkforward_summary.md").exists())
            self.assertTrue((out / "oos_trades_selected.csv").exists())
            # Existing output folder is never overwritten.
            with self.assertRaises(FileExistsError):
                wf.main(["run", "--data-dir", str(data), "--config", str(root / "config.json"),
                         "--jobs", "1", "--output-dir", str(out)])

    def test_fetch_requires_explicit_connect(self):
        self.assertEqual(wf.main(["fetch", "--out-dir", "unused"]), 2)


class AnalyzeTradesTests(unittest.TestCase):
    def test_report_from_legacy_csv_derives_diagnosis(self):
        from scripts import analyze_trades
        from sal_trade.telemetry_logger import CSV_HEADERS
        rows = []
        for ticket, (profit, r, mfe, minutes) in enumerate([(10, 1.0, 1.2, 20), (-12, -1, .05, 3),
                                                            (-12, -1, .6, 30)], start=1):
            base = {k: "" for k in CSV_HEADERS[:50]}
            base.update(timestamp="2026-11-19 10:00:00 UTC", ticket=ticket, symbol="EURUSDc",
                        direction="BUY", event_type="ENTRY", setup_name="S", open_time_utc="2026-11-19 09:00:00 UTC")
            rows.append(dict(base, profit_usc=0, r_multiple=0, mfe_r=0, mae_r=0, elapsed_minutes=0))
            rows.append(dict(base, event_type="EXIT", profit_usc=profit, r_multiple=r, mfe_r=mfe,
                             mae_r=-1, elapsed_minutes=minutes, exit_reason="STOP_LOSS" if profit < 0 else "TAKE_PROFIT"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snap.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            df, exits = analyze_trades.load(path)
            report = analyze_trades.build_report(df, exits)
            out = Path(directory) / "r.md"
            self.assertEqual(analyze_trades.main([str(path), "--output", str(out)]), 0)
            self.assertEqual(analyze_trades.main([str(path), "--output", str(out)]), 2)  # never overwrite
        self.assertEqual(sorted(exits["loss_diagnosis"]), ["-", "NOISE_STOP", "REVERSAL_AFTER_PROFIT"])
        self.assertIn("Closed trades: **3**", report)


class CompareToolTests(unittest.TestCase):
    def test_deep_merge_signal_key_and_tier(self):
        base = {"adversarial_debate": {"enabled": True, "check_rsi_divergence": True}, "loss_cooldown_sec": 900}
        merged = wf.deep_merge(base, {"adversarial_debate": {"check_rsi_divergence": False}, "loss_cooldown_sec": 0})
        self.assertEqual(merged["adversarial_debate"], {"enabled": True, "check_rsi_divergence": False})
        self.assertEqual(base["adversarial_debate"]["check_rsi_divergence"], True)   # base untouched
        # Exit-only overrides share the signal cache; signal-shaping overrides do not.
        self.assertEqual(wf.signal_key(base), wf.signal_key(wf.deep_merge(base, {"loss_cooldown_sec": 0})))
        self.assertNotEqual(wf.signal_key(base), wf.signal_key(merged))
        cfg = {"dynamic_lot_sizing": {"tier1_min_confluence": 80}}
        self.assertEqual(wf.tier_label({"confluence_score_pct": 85, "rvol": 1.2}, cfg), "Tier-1")
        self.assertEqual(wf.tier_label({"confluence_score_pct": 85, "rvol": 0.9}, cfg), "Tier-2")
        self.assertEqual(wf.tier_label({"confluence_score_pct": 60, "rvol": 2.0}, cfg), "Tier-3")
        self.assertEqual(wf.tier_label({"confluence_score_pct": 90, "rvol": 2.0, "spread_atr": 1.5}, cfg), "Tier-3")

    def test_compare_end_to_end_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            candles(60 * 24 * 3).to_csv(data / "candles_TEST.csv", index=False)
            (data / "spec_TEST.json").write_text(json.dumps(SPEC.__dict__), encoding="utf-8")
            (root / "config.json").write_text(json.dumps(BASE_CFG), encoding="utf-8")
            (root / "sc.json").write_text(json.dumps({"baseline": {}, "cooldown_off": {"loss_cooldown_sec": 0}}),
                                          encoding="utf-8")
            setup = {"has_setup": True, "direction": "BUY", "stop_price": 99, "target_price": 103,
                     "setup_name": "S", "confluence_score_pct": 85, "rvol": 1.2, "atr": 0.5}
            calls = {"n": 0}

            def signal(*args, **kwargs):
                calls["n"] += 1
                return setup if calls["n"] % 50 == 1 else {"has_setup": False}

            stub = patch.object(replay_module.strategy, "evaluate_market_setup", side_effect=signal)
            stub.start()
            self.addCleanup(stub.stop)
            out = root / "out"
            code = wf.main(["compare", "--data-dir", str(data), "--config", str(root / "config.json"),
                            "--scenarios", str(root / "sc.json"), "--warmup-days", "1", "--jobs", "1",
                            "--output-dir", str(out)])
            self.assertEqual(code, 0)
            summary = (out / "compare_summary.md").read_text(encoding="utf-8")
            for text in ("Versus baseline", "baseline_live_cost_reserves", "By RVOL at entry",
                         "By risk tier the live sizer would assign", "Net R per month"):
                self.assertIn(text, summary)
            report = json.loads((out / "compare_report.json").read_text(encoding="utf-8"))
            self.assertEqual(set(report["overall"]), {"baseline", "cooldown_off", "baseline_live_cost_reserves"})
            self.assertTrue((out / "compare_trades.csv").exists())

    def test_observed_cost_profile_is_written_for_watched_symbols(self):
        from scripts import configure_mt5_costs as cc
        from sal_trade.cost_settings import OBSERVED_COST_PROFILE, load_local_costs
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({"watched_symbols": ["BTCUSDc", "EURUSDc"], "balance_currency": "USC",
                                          "mt5": {"expected_login": 1, "expected_server": "S"},
                                          "trade_costs": {"require_configured": True, "default": {}, "symbols": {}}}),
                              encoding="utf-8")
            self.assertEqual(cc.main(["--config", str(config), "--profile", "observed"]), 0)
            stored = json.loads((Path(directory) / "costs.local.json").read_text(encoding="utf-8"))
            merged = load_local_costs(json.loads(config.read_text(encoding="utf-8")), config)
        self.assertEqual(stored["trade_costs"]["default"], OBSERVED_COST_PROFILE["default"])
        self.assertEqual(set(stored["trade_costs"]["symbols"]), {"BTCUSDc", "EURUSDc"})   # only watched symbols
        self.assertEqual(merged["trade_costs"]["symbols"]["BTCUSDc"]["slippage_points"], 150.0)


if __name__ == "__main__":
    unittest.main()
