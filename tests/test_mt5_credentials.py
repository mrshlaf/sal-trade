import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import configure_mt5_telegram as setup
import run_bot
from sal_trade.credentials import load_config_file, telegram_settings, TelegramConfigurationError


class CredentialDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "config.json"
        self.raw = {"telegram": {"chat_id": "10", "owner_id": "11"}}
        self.path.write_text(json.dumps(self.raw), encoding="utf-8")
        self.env = patch.dict("os.environ", {"FREQTRADE_MT5_TELEGRAM_TOKEN": ""})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_missing_token_has_setup_instruction(self):
        with self.assertRaises(TelegramConfigurationError) as error:
            telegram_settings(load_config_file(self.path))
        self.assertIn("configure_mt5_telegram.py", str(error.exception))

    def test_secret_is_loaded_on_this_host(self):
        self.path.with_name("secrets.json").write_text('{"telegram_bot_token":"123:local"}', encoding="utf-8")
        self.assertEqual(telegram_settings(load_config_file(self.path))["bot_token"], "123:local")

    def test_environment_overrides_local_secret(self):
        self.path.with_name("secrets.json").write_text('{"telegram_bot_token":"123:local"}', encoding="utf-8")
        with patch.dict("os.environ", {"FREQTRADE_MT5_TELEGRAM_TOKEN": "123:env"}):
            self.assertEqual(load_config_file(self.path)["telegram"]["bot_token"], "123:env")

    def test_migration_only_selects_matching_chat_and_owner(self):
        wrong = {"telegram": {"chat_id": "99", "owner_id": "11", "bot_token": "123:wrong"}}
        correct = {"telegram": dict(self.raw["telegram"], bot_token="123:old")}
        results = ["a" * 40 + "\n" + "b" * 40, json.dumps(wrong), json.dumps(correct)]
        with patch.object(subprocess, "run", side_effect=[
                subprocess.CompletedProcess([], 0, value, "") for value in results]), \
             redirect_stdout(io.StringIO()) as output:
            setup.configure(self.path, migrate=True, root=self.root)
        saved = json.loads(self.path.with_name("secrets.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["telegram_bot_token"], "123:old")
        self.assertNotIn("123:old", output.getvalue())
        self.assertEqual(json.loads(self.path.read_text()), self.raw)

    def test_existing_secret_is_not_overwritten(self):
        self.path.with_name("secrets.json").write_text('{"telegram_bot_token":"123:current"}', encoding="utf-8")
        with patch.object(setup, "legacy_token_from_git") as migrate, redirect_stdout(io.StringIO()):
            setup.configure(self.path, migrate=True, root=self.root)
            migrate.assert_not_called()

    def test_interactive_token_is_not_echoed(self):
        with patch.object(setup.getpass, "getpass", return_value="123:new"), redirect_stdout(io.StringIO()) as output:
            setup.configure(self.path)
        self.assertNotIn("123:new", output.getvalue())
        self.assertEqual(load_config_file(self.path)["telegram"]["bot_token"], "123:new")

    def test_check_config_stops_before_loading_trading_engine(self):
        import builtins
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.startswith("sal_trade.engine") or name == "MetaTrader5":
                raise AssertionError("Trading engine must not load")
            return original(name, *args, **kwargs)
        with patch.object(run_bot, "CONFIG_PATH", self.path), \
             patch("builtins.__import__", side_effect=guarded), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(run_bot.main(["--check-config"]), 2)
        self.assertIn("configure_mt5_telegram.py", output.getvalue())

    def test_valid_check_config_does_not_connect_or_trade(self):
        self.path.with_name("secrets.json").write_text('{"telegram_bot_token":"123:local"}', encoding="utf-8")
        with patch.object(run_bot, "CONFIG_PATH", self.path), redirect_stdout(io.StringIO()):
            self.assertEqual(run_bot.main(["--check-config"]), 0)

    def test_unavailable_git_history_does_not_write_secret(self):
        with patch.object(subprocess, "run", side_effect=FileNotFoundError), \
             self.assertRaises(ValueError):
            setup.configure(self.path, migrate=True, root=self.root)
        self.assertFalse(self.path.with_name("secrets.json").exists())


if __name__ == "__main__":
    unittest.main()
