import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import run_bot


class LaunchReadinessTests(unittest.TestCase):
    def test_unknown_or_conflicting_flags_never_load_trading_configuration(self):
        for args in (["--check-risk-config"], ["--scan", "--status"], ["--check-config", "--scan"]):
            with self.subTest(args=args), patch.object(run_bot, "load_config_file") as load, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(run_bot.main(args), 2)
                load.assert_not_called()

    def test_credentials_check_reports_pending_costs_without_disabling_management(self):
        config = {"telegram": {"bot_token": "test-only", "owner_id": "1", "chat_id": "1"},
                  "watched_symbols": ["TEST"], "trade_costs": {"require_configured": True}}
        with patch.object(run_bot, "load_config_file", return_value=config), \
             patch.object(run_bot, "create_tls_context"), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(run_bot.main(["--check-config"]), 0)
        self.assertIn("Biaya belum terverifikasi", output.getvalue())
        self.assertNotIn("test-only", output.getvalue())


if __name__ == "__main__":
    unittest.main()
