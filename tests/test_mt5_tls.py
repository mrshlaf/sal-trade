import io
import json
import ssl
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from scripts import diagnose_mt5_telegram as diagnostic
from sal_trade import tls


class TLSConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict("os.environ", {"FREQTRADE_MT5_CA_BUNDLE": "", "SSL_CERT_FILE": ""})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_native_context_keeps_verification_and_hostname_check(self):
        context = MagicMock()
        factory = MagicMock(return_value=context)
        with patch.object(tls.importlib, "import_module", return_value=NS(SSLContext=factory)):
            self.assertIs(tls.create_tls_context(), context)
        factory.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_missing_optional_dependency_has_verified_fallback(self):
        with patch.object(tls.importlib, "import_module", side_effect=ImportError):
            context = tls.create_tls_context()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_explicit_ca_is_added_to_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provider.pem"
            path.write_text("mocked certificate", encoding="utf-8")
            context = MagicMock()
            with patch.dict("os.environ", {"FREQTRADE_MT5_CA_BUNDLE": str(path)}), \
                 patch.object(tls.importlib, "import_module", return_value=NS(SSLContext=lambda _: context)):
                tls.create_tls_context()
            context.load_verify_locations.assert_called_once_with(cafile=str(path))

    def test_missing_custom_ca_fails_closed(self):
        with patch.dict("os.environ", {"FREQTRADE_MT5_CA_BUNDLE": "Z:/nonexistent-provider-ca.pem"}):
            with self.assertRaises(tls.TLSConfigurationError):
                tls.create_tls_context()

    def test_invalid_ca_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pem"
            path.write_text("not a certificate", encoding="utf-8")
            with patch.dict("os.environ", {"FREQTRADE_MT5_CA_BUNDLE": str(path)}), \
                 patch.object(tls.importlib, "import_module", side_effect=ImportError):
                with self.assertRaises(tls.TLSConfigurationError):
                    tls.create_tls_context()

    def test_diagnostic_hides_token_and_does_not_send_messages(self):
        settings = {"bot_token": "123:secret", "chat_id": "10"}
        error = urllib.error.HTTPError("https://example.invalid", 401, "bad", None,
                    io.BytesIO(json.dumps({"description": "Unauthorized 123:secret"}).encode()))
        with patch("urllib.request.urlopen", side_effect=error) as call, redirect_stdout(io.StringIO()) as output:
            self.assertFalse(diagnostic.check_api(settings, MagicMock(), "getMe"))
        self.assertNotIn("123:secret", output.getvalue())
        self.assertIn("401", output.getvalue())
        self.assertTrue(call.call_args.args[0].full_url.endswith("/getMe"))

    def test_diagnostic_checks_identity_and_chat_without_mt5(self):
        settings = {"bot_token": "123:secret", "chat_id": "10", "owner_id": "11"}
        with patch.object(diagnostic, "load_config_file", return_value={}), \
             patch.object(diagnostic, "telegram_settings", return_value=settings), \
             patch.object(diagnostic, "create_tls_context", return_value=MagicMock()), \
             patch.object(diagnostic, "check_api", return_value=True) as check, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(diagnostic.main(), 0)
        self.assertEqual([c.args[2] for c in check.call_args_list], ["getMe", "getChat"])


if __name__ == "__main__":
    unittest.main()
