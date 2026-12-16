"""Launch the MT5 bridge, or validate host configuration without connecting."""

import sys
from pathlib import Path

from sal_trade.credentials import TelegramConfigurationError, load_config_file, telegram_settings
from sal_trade.cost_settings import CostConfigurationError, cost_readiness
from sal_trade.tls import TLSConfigurationError, create_tls_context


CONFIG_PATH = Path(__file__).resolve().parent / "sal_trade" / "config.json"


if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        h_in = kernel32.GetStdHandle(-10)
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(h_in, ctypes.byref(mode)):
            kernel32.SetConsoleMode(h_in, (mode.value & ~0x0040) | 0x0080)
    except Exception:
        pass


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1 or any(arg not in ("--scan", "--status", "--check-config") for arg in argv):
        print("Usage: python run_bot.py [--scan | --status | --check-config]")
        return 2
    try:
        config = load_config_file(CONFIG_PATH)
        settings = telegram_settings(config)
        create_tls_context()
    except (TelegramConfigurationError, OSError, ValueError) as error:
        message = str(error) if isinstance(error, (TelegramConfigurationError, TLSConfigurationError, CostConfigurationError)) else (
            "config.json atau secrets.json tidak dapat dibaca. Periksa format JSON dan izin file.")
        print("[CONFIG] " + message)
        return 2

    try:
        readiness = cost_readiness(config)
        missing = [symbol for symbol, result in readiness.items() if not result["ready"]]
    except (ValueError, TypeError):
        missing = config.get("watched_symbols", []) or ["konfigurasi biaya"]
    if missing:
        print(f"[RISIKO] Biaya belum terverifikasi untuk {len(missing)} simbol. Jalankan python configure_mt5_costs.py --check.")
        print("Entry yang belum memiliki biaya lengkap diblokir; pengelolaan posisi terbuka tetap berjalan.")

    if "--check-config" in argv:
        print("Konfigurasi Telegram tersedia. Pemeriksaan ini tidak menghubungi MT5/Telegram atau mengirim order.")
        return 0

    try:
        from sal_trade.engine import run_engine_daemon, scan_markets_and_execute
        from sal_trade.telegram_bot import TelegramBot, handle_status_command, get_runner_environment
        from sal_trade.error_logger import setup_global_exception_handler
        from sal_trade.runtime import single_instance
    except ImportError:
        print("[CONFIG] Dependensi bridge belum lengkap. Jalankan python -m pip install -r requirements-mt5.txt")
        return 2
    setup_global_exception_handler()
    print(f"Runner Environment: {get_runner_environment()}")
    bot = TelegramBot(settings["bot_token"], settings["chat_id"], settings["owner_id"])
    lock_path = Path(__file__).resolve().parent / "sal_trade" / "engine.lock"
    try:
        if "--scan" in argv:
            with single_instance(lock_path):
                scan_markets_and_execute(bot)
        elif "--status" in argv:
            # Read-only status command must work even while the live daemon holds engine.lock.
            handle_status_command(bot)
        else:
            run_engine_daemon()
    except RuntimeError as error:
        print(f"[INSTANCE] {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
