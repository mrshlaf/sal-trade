"""Regression tests for operator reports without live broker or Telegram traffic."""

from contextlib import redirect_stdout
from datetime import date, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from scripts import analyze_trades
from sal_trade import mt5_client as client
from sal_trade import signal_features, telegram_bot, telemetry_logger
from sal_trade.decision_report import read_decision_report


class BrokerReportTests(TestCase):
    @staticmethod
    def deal(ticket, entry, time, volume, profit=0, commission=0):
        return SimpleNamespace(
            ticket=ticket, position_id=123, magic=777888, type=client.mt5.DEAL_TYPE_BUY,
            entry=entry, time=int(datetime.fromisoformat(time).timestamp()),
            volume=volume, profit=profit, commission=commission, swap=0, fee=0)

    def test_partial_and_cash_stay_in_the_correct_wib_days(self):
        opened = self.deal(1, client.mt5.DEAL_ENTRY_IN, "2026-01-19T16:58:00Z", 0.03, commission=-0.5)
        partial = self.deal(2, client.mt5.DEAL_ENTRY_OUT, "2026-01-19T16:59:00Z", 0.01, profit=5.49)
        closed = self.deal(3, client.mt5.DEAL_ENTRY_OUT, "2026-01-19T17:00:00Z", 0.02, profit=-4.99)
        all_deals = [opened, partial, closed]

        def history(*args, **kwargs):
            if "position" in kwargs:
                return tuple(reversed(all_deals))
            start, end = args
            # Model the broker returning the upper endpoint inclusively.
            return tuple(d for d in all_deals if start.timestamp() <= d.time <= end.timestamp())

        with patch.object(client, "load_config", return_value={"daily_timezone": "Asia/Jakarta"}), \
             patch.object(client, "ensure_mt5_connected", return_value=True), \
             patch.object(client.mt5, "history_deals_get", side_effect=history):
            first = client.get_day_deals_summary(date(2026, 1, 19), [777888])
            second = client.get_day_deals_summary(date(2026, 1, 20), [777888])
        self.assertEqual((first["opened_positions"], first["partial_close_deals"], first["total_trades"]),
                         (1, 1, 0))
        self.assertEqual(first["realized_pnl"], 4.99)
        self.assertEqual((second["opened_positions"], second["partial_close_deals"], second["total_trades"]),
                         (0, 0, 1))
        self.assertEqual(second["realized_pnl"], -4.99)
        self.assertEqual(second["closed_trade_pnl"], 0)
        self.assertEqual((second["losses"], second["breakeven"]), (0, 1))
        with patch.object(telegram_bot, "idr_rate", return_value=165):
            card = telegram_bot.format_daily_report({"date": "2026-01-19", "trades": 0}, "HARI INI", deals=first)
        self.assertIn("+4.99 USC", card)
        self.assertIn("posisi yang tercatat selesai", card)
        self.assertIn("Deal tutup parsial", card)
        self.assertIn("Tingkat menang* · `—`", card)

    def test_csv_daily_summary_excludes_break_even_from_loss_diagnosis(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trades.csv"
            path.write_text(
                "timestamp,event_type,symbol,profit_usc,r_multiple,loss_diagnosis\n"
                "2026-01-19 02:00:00 UTC,EXIT,BTCUSDc,0,0,LATE_ENTRY\n"
                "2026-01-19 03:00:00 UTC,EXIT,BTCUSDc,-2,-1,NOISE_STOP\n"
                "2026-01-19 04:00:00 UTC,EXIT,BTCUSDc,nan,0,NOISE_STOP\n",
                encoding="utf-8",
            )
            with patch.object(telemetry_logger, "CSV_PATH", path):
                summary = telemetry_logger.daily_summary(date(2026, 1, 19))
        self.assertEqual((summary["trades"], summary["losses"], summary["breakeven"]), (2, 1, 1))
        self.assertEqual(summary["diagnosis"], {"NOISE_STOP": {"count": 1, "net_usc": -2.0}})


class DecisionReportTests(TestCase):
    def test_audit_and_cli_report_reasons_without_exit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            signal_log = root / "signal_decisions.csv"
            snapshot = root / "trade_snapshots.csv"
            snapshot.write_text("event_type,ticket,timestamp\n", encoding="utf-8")
            signal_log.write_text(
                "timestamp,symbol,time,timeframe,decision_id,decision,reason_code\n"
                "2026-01-18 12:30:00 UTC,BTCUSDc,2026-01-18 12:15:00,15m,old,REJECTED_AI,OLD\n"
                "2026-01-19 12:30:00 UTC,BTCUSDc,2026-01-19 12:15:00,15m,a,AI_RETRY_PENDING,TIMEOUT\n"
                "2026-01-19 12:30:30 UTC,BTCUSDc,2026-01-19 12:15:00,15m,a,REJECTED_SPREAD,SPREAD_TOO_WIDE\n"
                "2026-01-19 12:45:00 UTC,BTCUSDc,2026-01-19 12:30:00,15m,b,ORDER_PENDING,RECONCILE\n"
                "2026-01-19 13:00:00 UTC,BTCUSDc,,15m,,WAITING,NO_CANDLE\n",
                encoding="utf-8",
            )
            since = datetime.fromisoformat("2026-01-19T00:00:00Z")
            counts = read_decision_report(signal_log, since)
            self.assertEqual((counts["recorded_candles"], counts["pending"]), (2, 1))
            self.assertEqual(counts["reasons"], {"SPREAD_TOO_WIDE": 1})
            self.assertEqual(counts["runner_events"], {"NO_CANDLE": 1})
            with redirect_stdout(StringIO()) as out:
                result = analyze_trades.main([str(snapshot), "--signals", str(signal_log), "--since", "2026-01-19"])
            self.assertEqual(result, 0)
            self.assertIn("No closed positions", out.getvalue())
            self.assertIn("SPREAD_TOO_WIDE", out.getvalue())
            self.assertNotIn("AI_RETRY_PENDING", out.getvalue())
            bot = MagicMock()
            with patch.object(telemetry_logger, "CSV_PATH", root / "missing.csv"), \
                 patch.object(telemetry_logger, "SIGNAL_LOG_PATH", signal_log), \
                 patch.object(signal_features, "FEATURES_PATH", root / "features.csv"), \
                 patch.object(signal_features, "OUTCOMES_PATH", root / "outcomes.csv"), \
                 patch.object(telegram_bot, "load_config", return_value={}):
                telegram_bot.handle_audit_command(bot)
            bot.send_document.assert_called_once()
            self.assertEqual(bot.send_document.call_args.args[0], signal_log)
            self.assertIn("SPREAD_TOO_WIDE", bot.send_message.call_args.args[0])
