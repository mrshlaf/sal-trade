import builtins
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from scripts import export_mt5_candles as export


class CandleExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "candles.csv"
        self.start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.end = self.start + timedelta(minutes=3)
        self.cfg = {"mt5": {"expected_login": 1, "expected_server": "DEMO"}, "balance_currency": "USC"}
        self.api = MagicMock()
        self.api.initialize.return_value = True
        self.api.account_info.return_value = NS(login=1, server="DEMO", currency="USC")
        self.api.TIMEFRAME_M1 = 1
        self.api.ORDER_TYPE_BUY = 0
        self.api.ORDER_TYPE_SELL = 1
        self.info = NS(chart_mode=0, point=.01, trade_tick_size=.01, volume_min=.01,
                       volume_step=.01, volume_max=10, digits=2, trade_stops_level=0,
                       trade_freeze_level=0)
        self.api.symbol_info.return_value = self.info
        self.api.symbol_info_tick.return_value = NS(bid=100, ask=100.1)
        self.cfg["fixed_lots"] = {"TEST": .1}
        self.rows = [dict(time=int((self.start + timedelta(minutes=i)).timestamp()),
                          open=100, high=101, low=99, close=100.5, tick_volume=10) for i in range(4)]
        self.api.copy_rates_range.return_value = self.rows

    def run_export(self):
        return export.export_candles(self.api, self.cfg, "TEST", "1m", self.start,
                                     self.end, self.path, now=self.end + timedelta(days=1))

    def test_exports_only_fully_closed_candles_and_never_trades(self):
        result = self.run_export()
        self.assertEqual(result["rows"], 3)
        with self.path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["date"], self.start.isoformat())
        self.api.order_send.assert_not_called()
        self.api.order_check.assert_not_called()
        self.api.login.assert_not_called()
        self.api.shutdown.assert_called_once()

    def test_mismatched_account_fails_before_data_read(self):
        self.api.account_info.return_value.login = 2
        with self.assertRaisesRegex(ValueError, "binding"):
            self.run_export()
        self.api.copy_rates_range.assert_not_called()
        self.api.shutdown.assert_called_once()
        self.assertFalse(self.path.exists())

    def test_existing_csv_never_overwritten(self):
        self.path.write_text("original", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exists"):
            self.run_export()
        self.assertEqual(self.path.read_text(encoding="utf-8"), "original")
        self.api.initialize.assert_not_called()

    def test_bad_ohlc_or_unordered_candles_fail_without_artifact(self):
        for rows in ([dict(self.rows[0], high=90)], [self.rows[1], self.rows[0]]):
            with self.subTest(rows=rows):
                self.api.copy_rates_range.return_value = rows
                with self.assertRaises(ValueError):
                    self.run_export()
                self.assertFalse(self.path.exists())

    def test_empty_history_and_live_bar_only_fail(self):
        for rows in (None, [], [self.rows[-1]]):
            with self.subTest(rows=rows):
                self.api.copy_rates_range.return_value = rows
                with self.assertRaises(ValueError):
                    self.run_export()
                self.assertFalse(self.path.exists())

    def test_future_range_and_oversized_range_never_initialize(self):
        for end in (self.end + timedelta(days=32), self.end):
            now = self.end - timedelta(seconds=1)
            with self.assertRaises(ValueError):
                export.export_candles(self.api, self.cfg, "TEST", "1m", self.start, end, self.path, now=now)
        self.api.initialize.assert_not_called()

    def test_cli_requires_explicit_connection_before_mt5_import(self):
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name == "MetaTrader5":
                raise AssertionError("Unexpected MT5 import")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded), redirect_stdout(io.StringIO()):
            result = export.main(["--symbol", "TEST", "--start", "2026-01-01T00:00:00Z",
                                  "--end", "2026-01-02T00:00:00Z", "--output", str(self.path)])
        self.assertEqual(result, 2)

    def test_utc_offsets_required(self):
        self.assertEqual(export.utc_time("2026-01-01T07:00:00+07:00"), self.start)
        with self.assertRaises(ValueError):
            export.utc_time("2026-01-01T00:00:00")

    def test_last_price_charts_are_not_mislabeled_bid(self):
        self.info.chart_mode = 1
        with self.assertRaisesRegex(ValueError, "bid-based"):
            self.run_export()
        self.api.copy_rates_range.assert_not_called()

    def test_optional_spec_uses_verified_linear_conversion_and_never_trades(self):
        self.api.order_calc_profit.side_effect = lambda side, sym, volume, start, end: (end-start)*volume*100*(1 if side == 0 else -1)
        destination = self.path.with_name("spec.json")
        export.export_candles(self.api, self.cfg, "TEST", "1m", self.start, self.end,
                              self.path, now=self.end, spec_output=destination)
        spec = json.loads(destination.read_text(encoding="utf-8"))
        self.assertAlmostEqual(spec["money_per_price_unit_per_lot"], 100)
        self.assertEqual(spec["volume"], .1)
        self.api.order_send.assert_not_called()

    def test_nonlinear_conversion_refuses_spec_before_writing_candles(self):
        self.api.order_calc_profit.side_effect = lambda side, sym, volume, start, end: (end-start)*volume*100/end*(1 if side == 0 else -1)
        destination = self.path.with_name("spec.json")
        with self.assertRaisesRegex(ValueError, "Nonlinear"):
            export.export_candles(self.api, self.cfg, "TEST", "1m", self.start, self.end,
                                  self.path, now=self.end, spec_output=destination)
        self.assertFalse(self.path.exists())
        self.assertFalse(destination.exists())

    def test_piecewise_gain_loss_or_buy_sell_conversion_refuses_spec(self):
        for asymmetric_side in (False, True):
            with self.subTest(asymmetric_side=asymmetric_side):
                def calculator(side, symbol, volume, start, end):
                    gain = (end-start) * (1 if side == 0 else -1)
                    factor = 100 if (side == 0 if asymmetric_side else gain > 0) else 99
                    return gain * volume * factor
                self.api.order_calc_profit.side_effect = calculator
                with self.assertRaisesRegex(ValueError, "Nonlinear"):
                    export.replay_specification(self.api, self.cfg, "TEST", "1m")


if __name__ == "__main__":
    unittest.main()
