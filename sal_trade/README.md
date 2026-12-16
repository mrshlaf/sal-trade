# `sal_trade/` · Paket Inti Engine & Strategi Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum mengubah strategi, manajemen risiko, eksekusi order, atau konfigurasi di folder ini.

---

## Peta Modul & Fitur Detail

| Modul | Tanggung Jawab |
|---|---|
| [`engine.py`](engine.py) | Loop daemon utama (`0,5s` Telegram, `2s` manajemen posisi/exit, `30s` scan multi-pair), dedup bar tertutup, `_AIWorker` paralel (3 worker per `(simbol, waktu, arah)`), dan 13 perintah Telegram. |
| [`strategy.py`](strategy.py) & [`ft_strategy.py`](ft_strategy.py) | Indikator (`EMA`, `RSI`, `ATR` Wilder, `ADX`, `RVOL`), strategi `QuantTrendStrategy` (`15m` + `5m`/`1h` anti-lookahead), `SwingDonchianStrategy`, dan adapter `IStrategy`. |
| [`ai_filter.py`](ai_filter.py) | **Tier-1 Bull-vs-Bear Risk Manager** ke endpoint NusaGate OpenAI-compatible (`deepseek-v4.1-flash`, `thinking: disabled`, *fail-closed*), **2-tier macro cache (`macro_cache_ttl_sec`)**, *daily call cap* (`ai_call_budget.json`), pembatasan risk berdasarkan *Quality* (`A`/`B`/`C`), retry 1x timeout/429/length, dan redaksi key. |
| [`broker.py`](broker.py) & [`mt5_client.py`](mt5_client.py) | Koneksi IPC MetaTrader 5, normalisasi lot & *stops-level cushion*, validasi net RR pre-entry, *re-anchor* SL di harga fill, `partial_close_position`, BEP moneter (`find_cost_covering_stop`), dan *emergency liquidation*. |
| [`entry_journal.py`](entry_journal.py) | Jurnal order atomik (`entry_journal.json`) sebelum `order_send` + rekonsiliasi deal/order/posisi saat restart atau timeout agar kebal dari *double-entry*. |
| [`risk_guardian.py`](risk_guardian.py), [`position_sizing.py`](position_sizing.py), [`daily_baseline.py`](daily_baseline.py), [`flat_recovery.py`](flat_recovery.py), [`protections.py`](protections.py) | Batas rugi harian `60,6 USC` + *profit buffer* kontinu, reservasi risiko, dynamic lot, pembatasan per cluster, `stoploss_guard`, `symbol_performance`, dan *circuit breaker*. |
| [`trade_costs.py`](trade_costs.py), [`cost_settings.py`](cost_settings.py), [`cost_estimation.py`](cost_estimation.py) | Validasi & cadangan komisi/swap/slippage (`costs.local.json`) untuk Crypto, Komoditi (`USOILc`, `UKOILc`, `XAUUSDc`), dan Forex; memblokir entry bila biaya simbol belum terkonfigurasi. |
| [`telegram_bot.py`](telegram_bot.py) & [`tls.py`](tls.py) | Antrean teks & dokumen terpisah, pemecah pesan `> 4096` karakter, sanitasi Markdown dinamis, kartu eksekusi, dan *native system trust store* TLS. |
| [`telemetry_logger.py`](telemetry_logger.py), [`signal_features.py`](signal_features.py), [`decision_report.py`](decision_report.py), [`probation.py`](probation.py), [`error_logger.py`](error_logger.py) | Telemetri `trade_snapshots.csv` (59 kolom), `signal_decisions.csv`, 80+ fitur sinyal + *shadow outcomes*, log error terformat, dan penguncian CSV *thread-safe*. |
| [`credentials.py`](credentials.py), [`runtime.py`](runtime.py), [`replay.py`](replay.py), [`report_output.py`](report_output.py) | Loader `config.json` + `secrets.json` + `costs.local.json` + override env (`SAL_TRADE_*` / `OPENAI_API_KEY`), `atomic_json`, `single_instance` lockfile, zona WIB (`Asia/Jakarta`), dan simulator replay offline. |

## Konfigurasi & File Runtime Lokal
- **`config.json`** (terlacak Git): parameter strategi, simbol, AI Filter, dan risiko.
- **`secrets.json` & `costs.local.json`** (`chmod 600`, gitignored): token Telegram, API key NusaGate, dan cadangan biaya lokal.
- **State runtime** (gitignored): `entry_journal.json`, `ai_call_budget.json`, `risk_state.json`, `telemetry_state.json`, `trade_snapshots.csv`, `signal_decisions.csv`.
