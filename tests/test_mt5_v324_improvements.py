"""Tests for v3.2.4: portfolio same-direction exposure cap and wick-timeframe knob."""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from sal_trade import engine, strategy


def scan(cfg, positions, setups, symbols):
    """Runs one scan with everything external stubbed; returns (execute_mock, decision_mock)."""
    def setup_for(symbol, *args, **kwargs):
        return dict(setups[symbol])

    with patch.object(engine, "load_config", return_value=dict(cfg, watched_symbols=symbols)), \
         patch.object(engine, "sync_risk_status", return_value={"halted": False}), \
         patch.object(engine, "get_open_positions", return_value=positions), \
         patch.object(engine, "get_recent_loss_closes", return_value={}), \
         patch.object(engine, "protection_status", return_value={"global_pause": None, "paused_symbols": {}}), \
         patch.object(engine, "LAST_FAILED", {}), patch.object(engine, "LAST_ALERTED", {}), \
         patch.object(engine, "LAST_CLUSTER_ENTRY", {}), \
         patch.object(engine, "is_market_open", return_value=True), \
         patch.object(engine, "get_current_quote", return_value={"spread_price": 0, "digits": 5}), \
         patch.object(engine, "get_ohlcv", return_value=MagicMock()), \
         patch.object(engine, "get_multi_timeframe_ohlcv", return_value={}), \
         patch.object(engine, "evaluate_market_setup", side_effect=setup_for), \
         patch.object(engine, "get_symbol_lot", return_value=0.01), \
         patch.object(engine, "register_execution"), \
         patch.object(engine, "format_executed_trade_card", return_value="card"), \
         patch.object(engine, "capture_signal"), \
         patch.object(engine, "get_symbol_cluster", side_effect=lambda s: s), \
         patch.object(engine, "log_signal_decision") as decisions, \
         patch.object(engine, "execute_order", side_effect=lambda symbol, direction, *a, **k: {
             "success": True, "ticket": 1, "volume": 0.01, "risk_info": {}}) as execute:
        engine.scan_markets_and_execute(MagicMock())
    return execute, decisions


def setup(symbol, direction):
    return {"has_setup": True, "symbol": symbol, "direction": direction, "entry_price": 1.0,
            "stop_price": 0.9 if direction == "BUY" else 1.1, "target_price": 1.2 if direction == "BUY" else 0.8}


class SameDirectionCapTests(unittest.TestCase):
    def test_cap_blocks_only_the_crowded_direction(self):
        positions = [{"symbol": "A", "direction": "SELL"}, {"symbol": "B", "direction": "SELL"}]
        setups = {"C": setup("C", "SELL"), "D": setup("D", "BUY")}
        execute, decisions = scan({"max_same_direction_positions": 2}, positions, setups, ["C", "D"])
        self.assertEqual([c.args[0] for c in execute.call_args_list], ["D"])
        skipped = [c for c in decisions.call_args_list if c.args[1] == "SKIPPED_EXPOSURE"]
        self.assertEqual(len(skipped), 1)
        self.assertIn("cap 2", skipped[0].args[2])

    def test_cap_counts_entries_made_earlier_in_the_same_scan(self):
        setups = {"C": setup("C", "SELL"), "D": setup("D", "SELL"), "E": setup("E", "SELL")}
        execute, _ = scan({"max_same_direction_positions": 2}, [], setups, ["C", "D", "E"])
        self.assertEqual([c.args[0] for c in execute.call_args_list], ["C", "D"])

    def test_cap_off_by_default(self):
        positions = [{"symbol": s, "direction": "SELL"} for s in "ABCDEFGH"]
        execute, _ = scan({}, positions, {"Z": setup("Z", "SELL")}, ["Z"])
        execute.assert_called_once()


class WickTimeframeKnobTests(unittest.TestCase):
    def test_default_checks_both_and_knob_limits_timeframes(self):
        calls = []

        def fake_wick(df, direction):
            calls.append(df)
            return False, None

        frames = {"15m": pd.DataFrame({"close": [1.0]}), "1h": pd.DataFrame({"close": [2.0]})}
        df = pd.DataFrame({"close": np.ones(10)})
        with patch.object(strategy, "check_wick_rejection", side_effect=fake_wick):
            strategy.evaluate_adversarial_debate("EURUSDc", "BUY", df, frames,
                                                 {"adversarial_debate": {"check_rsi_divergence": False}})
            self.assertEqual(len(calls), 2)
            calls.clear()
            strategy.evaluate_adversarial_debate("EURUSDc", "BUY", df, frames,
                                                 {"adversarial_debate": {"check_rsi_divergence": False,
                                                                         "htf_wick_timeframes": ["15m"]}})
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0], frames["15m"])


class TelegramResilienceTests(unittest.TestCase):
    def test_poll_loop_survives_unexpected_exception(self):
        from sal_trade.telegram_bot import TelegramBot
        bot = TelegramBot("secret-token", "10", "10")
        calls = {"n": 0}

        def flaky_poll(method, data):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom secret-token")
            bot._stop_io.set()
            return {"ok": True, "result": []}

        with patch.object(bot, "api_request", side_effect=flaky_poll), \
             patch.object(bot._stop_io, "wait"), \
             patch("sal_trade.error_logger.log_warning") as warn:
            bot._poll_loop()
        self.assertEqual(calls["n"], 2)
        self.assertNotIn("secret-token", warn.call_args.args[1])

    def test_send_loop_survives_queue_get_error(self):
        from sal_trade.telegram_bot import TelegramBot
        bot = TelegramBot("1:x", "10", "10")
        calls = {"n": 0}

        def flaky_get(timeout=0.5):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient queue error")
            bot._stop_io.set()
            return ("send_message", ("hi",), {})

        with patch.object(bot._outgoing, "get", side_effect=flaky_get), \
             patch.object(bot._outgoing, "task_done") as done, \
             patch.object(bot, "send_message", return_value={"ok": True}), \
             patch.object(bot._stop_io, "wait"), \
             patch("sal_trade.error_logger.log_warning"):
            bot._send_loop()
        self.assertEqual(calls["n"], 2)
        done.assert_called_once()

    def test_ensure_background_io_restarts_dead_threads(self):
        from sal_trade.telegram_bot import TelegramBot
        bot = TelegramBot("1:x", "10", "10")
        bot._background = True
        bot._poll_thread = MagicMock(is_alive=MagicMock(return_value=False))
        bot._send_thread = MagicMock(is_alive=MagicMock(return_value=True))
        bot._upload_thread = MagicMock(is_alive=MagicMock(return_value=True))
        with patch("threading.Thread") as thread_cls, \
             patch("sal_trade.error_logger.log_warning"):
            bot.ensure_background_io()
        thread_cls.assert_called_once()
        self.assertEqual(thread_cls.call_args.kwargs["target"], bot._poll_loop)
        thread_cls.return_value.start.assert_called_once()

    def test_text_delivered_while_document_upload_is_waiting(self):
        from threading import Event
        from sal_trade.telegram_bot import TelegramBot

        bot = TelegramBot("1:x", "10", "10")
        uploading, release_upload, sent_text = Event(), Event(), Event()
        send_document = bot.send_document

        def document(file_path, caption="", *, _synchronous=False):
            if not _synchronous:
                return send_document(file_path, caption)
            uploading.set()
            released = release_upload.wait(5)
            return {"ok": released}

        def request(method, data):
            if method == "sendMessage":
                sent_text.set()
            return {"ok": True}

        with patch.object(bot, "_poll_loop"), patch.object(bot, "send_document", side_effect=document), \
             patch.object(bot, "api_request", side_effect=request):
            bot.start_background_io()
            try:
                self.assertTrue(bot.send_document("report.csv")["queued"])
                self.assertTrue(uploading.wait(2))
                self.assertTrue(bot.send_message("Order executed")["queued"])
                self.assertTrue(sent_text.wait(2))
            finally:
                release_upload.set()
                bot.stop_background_io()
                bot._upload_thread.join(2)
                bot._send_thread.join(2)

    def test_api_request_uses_at_least_15s_timeout(self):
        from io import BytesIO
        from sal_trade.telegram_bot import TelegramBot
        bot = TelegramBot("1:x", "10", "10")
        timeouts = []

        class Resp:
            def __enter__(self): return BytesIO(b'{"ok": true}')
            def __exit__(self, *a): return False

        def fake_open(req, timeout=None, context=None):
            timeouts.append(timeout)
            return Resp()

        with patch("urllib.request.urlopen", side_effect=fake_open):
            bot.api_request("getMe")
            bot.api_request("getUpdates", {"timeout": 10})
        self.assertGreaterEqual(timeouts[0], 15)
        self.assertGreaterEqual(timeouts[1], 22)


if __name__ == "__main__":
    unittest.main()
