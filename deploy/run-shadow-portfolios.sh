#!/usr/bin/env bash
set -euo pipefail

export WINEPREFIX="${WINEPREFIX:-$HOME/.wine-mt5}"
export DISPLAY="${DISPLAY:-:99}"
export WINEDEBUG=-all
export SAL_TRADE_PATH="${SAL_TRADE_PATH:-C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe}"

wine_python="${SAL_TRADE_WINE_PYTHON:-$WINEPREFIX/drive_c/users/$(id -un)/AppData/Local/Programs/Python/Python312/python.exe}"
data_dir="${SAL_TRADE_PORTFOLIO_DATA:-$HOME/.local/share/sal-trade-shadow/portfolio_data}"
out_dir="${SAL_TRADE_PORTFOLIO_OUT:-$HOME/.local/share/sal-trade-shadow/portfolio_reports/latest}"
config_file="${SAL_TRADE_CONFIG:-$HOME/sal-trade/sal_trade/config.json}"
decisions_csv="${SAL_TRADE_DECISIONS_CSV:-$HOME/sal-trade/sal_trade/signal_decisions.csv}"
mkdir -p "$data_dir" "$out_dir"

data_win=$(winepath -w "$data_dir")
out_win=$(winepath -w "$out_dir")
cfg_win=$(winepath -w "$config_file")
extra_args=()
if [[ -f "$decisions_csv" ]]; then
  extra_args+=(--ai-decisions "$(winepath -w "$decisions_csv")")
fi
exec wine "$wine_python" -B -X utf8 -u scripts/shadow_portfolios.py \
  --fetch-and-run --days "${SAL_TRADE_PORTFOLIO_DAYS:-14}" \
  --data-dir "$data_win" \
  --config "$cfg_win" \
  --output-dir "$out_win" \
  "${extra_args[@]}" "$@"
