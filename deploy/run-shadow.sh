#!/usr/bin/env bash
set -euo pipefail

export WINEPREFIX="${WINEPREFIX:-$HOME/.wine-mt5}"
export DISPLAY="${DISPLAY:-:99}"
export WINEDEBUG=-all
export SAL_TRADE_PATH="${SAL_TRADE_PATH:-C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe}"

wine_python="${SAL_TRADE_WINE_PYTHON:-$WINEPREFIX/drive_c/users/$(id -un)/AppData/Local/Programs/Python/Python312/python.exe}"
output_dir="${SAL_TRADE_SHADOW_DATA:-$HOME/.local/share/sal-trade-shadow/data}"
mkdir -p "$output_dir"
output_windows=$(winepath -w "$output_dir")
exec wine "$wine_python" -B -X utf8 -u scripts/shadow_retest.py --output-dir "$output_windows" "$@"
