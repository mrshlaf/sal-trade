"""Import an exact midnight broker statement; never contacts MT5 or sends orders."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sal_trade.daily_baseline import import_baseline
from sal_trade.runtime import MT5DataError, single_instance


CONFIG_PATH = ROOT / "sal_trade" / "config.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSON containing the exact midnight statement")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    try:
        with args.config.open(encoding="utf-8") as handle:
            config = json.load(handle)
        with args.input.open(encoding="utf-8") as handle:
            record = json.load(handle)
        with single_instance(args.config.with_name("engine.lock")):
            normalized = import_baseline(record, config, args.config.with_name("daily_baselines.json"))
    except (MT5DataError, OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"[BASELINE] Import ditolak: {error}")
        return 2
    print(f"[BASELINE] Statement tengah malam {normalized['date']} disimpan untuk akun yang dikonfigurasi.")
    print("Tidak menghubungi MT5/Telegram. Kelengkapan posisi tetap diperiksa engine sebelum entry.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
