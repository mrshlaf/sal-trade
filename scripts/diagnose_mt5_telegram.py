"""Read-only Telegram TLS/auth/chat checks; never imports MT5 or sends messages."""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.credentials import load_config_file, telegram_settings
from sal_trade.tls import create_tls_context, tls_backend


CONFIG_PATH = ROOT / "sal_trade" / "config.json"


def check_api(settings, context, method, data=None):
    token = settings["bot_token"]
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}",
        data=json.dumps(data or {}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10, context=context) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            result = json.loads(error.read().decode("utf-8"))
        except (ValueError, UnicodeError):
            result = {"description": f"HTTP {error.code}"}
        result.update(ok=False, error_code=error.code)
    except (OSError, ValueError) as error:
        result = {"ok": False, "description": str(error), "error_code": "transport"}
    if result.get("ok"):
        print(f"{method}: OK")
        return True
    reason = " ".join(str(result.get("description") or "Unknown error").replace(token, "[redacted]").split())[:300]
    print(f"{method}: FAILED ({result.get('error_code', 'unknown')}): {reason}")
    return False


def main():
    try:
        settings = telegram_settings(load_config_file(CONFIG_PATH))
        context = create_tls_context()
    except (ValueError, OSError):
        print("Konfigurasi token/chat atau file CA tidak valid. Periksa konfigurasi lokal.")
        return 2
    print("TLS backend: " + tls_backend(context))
    print("Pemeriksaan read-only; tidak mengirim pesan, mengambil updates, atau menjalankan MT5.")
    if not check_api(settings, context, "getMe"):
        print("Untuk error sertifikat, gunakan CA resmi dari penyedia VPS/proxy melalui FREQTRADE_MT5_CA_BUNDLE.")
        return 2
    if not check_api(settings, context, "getChat", {"chat_id": settings["chat_id"]}):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
