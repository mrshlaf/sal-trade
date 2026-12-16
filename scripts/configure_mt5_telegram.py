"""Configure a host-local Telegram credential without displaying it."""

import argparse
import getpass
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.credentials import load_config_file, telegram_settings
from sal_trade.runtime import atomic_json


CONFIG_PATH = ROOT / "sal_trade" / "config.json"


def legacy_token_from_git(root, current_config):
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                encoding="utf-8", timeout=15, check=True)
        return result.stdout
    try:
        # Full file history: a fixed "-n 20" window silently stops finding the
        # token once enough later commits touch config.json.
        revisions = git("log", "--format=%H", "--", "sal_trade/config.json").splitlines()
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Riwayat Git tidak tersedia. Masukkan token dengan mode interaktif.") from None
    current = current_config.get("telegram", {})
    for revision in revisions:
        if not re.fullmatch(r"[0-9a-fA-F]{40,64}", revision):
            continue
        try:
            historical = json.loads(git("show", revision + ":sal_trade/config.json")).get("telegram", {})
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
        matching = all(str(historical.get(key, "")) == str(current.get(key, ""))
                       for key in ("chat_id", "owner_id"))
        token = historical.get("bot_token")
        if matching and isinstance(token, str) and token.strip():
            return token.strip()
    raise ValueError("Token instalasi lama tidak ditemukan untuk owner/chat ini. Gunakan mode interaktif.")


def _load_secrets_dict(secret_path):
    secret = {}
    if secret_path.exists():
        with secret_path.open(encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError("Format secrets.json harus berupa JSON object.")
        secret = loaded
    return secret


def configure_openai_key(path=None):
    path = Path(CONFIG_PATH if path is None else path)
    api_key = getpass.getpass("OpenAI API Key (tidak ditampilkan): ").strip()
    if not api_key:
        raise ValueError("OpenAI API Key tidak boleh kosong.")
    secret_path = path.with_name("secrets.json")
    secret = _load_secrets_dict(secret_path)
    secret["openai_api_key"] = api_key
    atomic_json(secret_path, secret)
    print("OpenAI API Key disimpan pada file lokal sal_trade/secrets.json; nilainya tidak ditampilkan.")


def configure(path=None, *, migrate=False, replace=False, openai_key=False, root=ROOT):
    path = Path(CONFIG_PATH if path is None else path)
    if openai_key and not migrate and not replace:
        configure_openai_key(path)
        return
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    configured = load_config_file(path)
    existing = configured.get("telegram", {}).get("bot_token")
    if existing and not replace:
        telegram_settings(configured)
        print("Kredensial Telegram sudah tersedia. Tidak ada token yang ditimpa.")
    else:
        token = legacy_token_from_git(root, raw) if migrate else getpass.getpass("Token Telegram baru (tidak ditampilkan): ").strip()
        if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
            raise ValueError("Format token Telegram tidak valid.")
        validation = dict(raw)
        validation["telegram"] = dict(raw.get("telegram", {}), bot_token=token)
        telegram_settings(validation)
        secret_path = path.with_name("secrets.json")
        secret = _load_secrets_dict(secret_path)
        secret["telegram_bot_token"] = token
        atomic_json(secret_path, secret)
        print("Token disimpan pada file lokal sal_trade/secrets.json; nilainya tidak ditampilkan.")
        if migrate:
            print("Migrasi memakai token lama. Rotasikan token tersebut melalui BotFather.")
    if openai_key:
        configure_openai_key(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migrate-from-git", action="store_true",
                        help="Explicitly recover the previous host credential from matching Git history")
    parser.add_argument("--replace", action="store_true", help="Replace an existing local credential")
    parser.add_argument("--openai-key", action="store_true",
                        help="Prompt for and store OpenAI API key in local secrets.json")
    args = parser.parse_args(argv)
    try:
        configure(CONFIG_PATH, migrate=args.migrate_from_git, replace=args.replace, openai_key=args.openai_key)
    except (OSError, ValueError, subprocess.SubprocessError):
        print("Konfigurasi gagal. Periksa config.json/izin file; jika migrasi tidak tersedia, "
              "jalankan python configure_mt5_telegram.py dan masukkan token baru.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
