# `sal_trade/` · Paket Inti Engine & Strategi Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum mengubah strategi, manajemen risiko, eksekusi order, atau konfigurasi di folder ini.

---

## Peta Modul & Fitur Detail

| Modul | Tanggung Jawab |
|---|---|
| [`engine.py`](engine.py) | Pemindaian setiap 30 detik (dengan wake-up ~1 detik segera setelah future AI selesai), konfirmasi AI, cluster guard (`CRYPTO`, `METALS`, `ENERGY`, `INDICES`, `JPY_CROSS`, `USD_MAJORS`), manajemen posisi dan 15 perintah Telegram. |
| [`strategy.py`](strategy.py), [`ft_strategy.py`](ft_strategy.py), [`retest.py`](retest.py) | Indikator M15 (`m15_quant_trend` dengan metrik candle M15 & gesekan spread), filter arah H4/M30, dan pemicu opsional retest M5 (`retest_enabled`). Adapter lama tetap tersedia untuk replay. |
| [`ai_filter.py`](ai_filter.py) | Konfirmasi AI melalui NusaGate (`deepseek-v4.1-flash`) dengan routing `_M15_PROMPT` (live M15) dan `_RETEST_PROMPT` (retest M5). Wajib skor ≥ 72, kualitas A/B eksplisit, dan alasan berbahasa Indonesia. Cache makro menyertakan `time` & `setup_type` agar tidak terbawa ke candle berikutnya; ambang biaya tercatat **Rp150 per hari UTC**. |
| [`broker.py`](broker.py) & [`mt5_client.py`](mt5_client.py) | Koneksi IPC MetaTrader 5, normalisasi lot & *stops-level cushion*, validasi net RR pre-entry, *re-anchor* SL di harga fill, `partial_close_position`, BEP moneter (`find_cost_covering_stop`), dan *emergency liquidation*. |
| [`entry_journal.py`](entry_journal.py) | Jurnal order atomik (`entry_journal.json`) sebelum `order_send` + rekonsiliasi deal/order/posisi saat restart atau timeout agar kebal dari *double-entry*. |
| [`risk_guardian.py`](risk_guardian.py), [`position_sizing.py`](position_sizing.py), [`daily_baseline.py`](daily_baseline.py), [`flat_recovery.py`](flat_recovery.py), [`protections.py`](protections.py) | Batas rugi harian `60,6 USC`, **Daily Profit Lock (`+60→+30` / `+90→+65 USC`)**, *profit buffer* kontinu, reservasi risiko, dynamic lot, pembatasan per cluster & arah, `stoploss_guard`, `symbol_performance`, dan pencatatan ke `daily_profit_log.csv`. |
| [`trade_costs.py`](trade_costs.py), [`cost_settings.py`](cost_settings.py), [`cost_estimation.py`](cost_estimation.py) | Validasi & cadangan komisi/swap/slippage (`costs.local.json`) untuk Crypto, Komoditi (`USOILc`, `UKOILc`, `XAUUSDc`), dan Forex; memblokir entry bila biaya simbol belum terkonfigurasi. |
| [`telegram_bot.py`](telegram_bot.py) & [`tls.py`](tls.py) | Antrean teks & dokumen terpisah, pemecah pesan `> 4096` karakter, sanitasi Markdown dinamis, kartu eksekusi, dan *native system trust store* TLS. |
| [`telemetry_logger.py`](telemetry_logger.py), [`signal_features.py`](signal_features.py), [`decision_report.py`](decision_report.py), [`probation.py`](probation.py), [`error_logger.py`](error_logger.py) | Telemetri `trade_snapshots.csv` (59 kolom), `daily_profit_log.csv`, `signal_decisions.csv`, 80+ fitur sinyal + *shadow outcomes*, log error terformat, dan penguncian CSV *thread-safe*. |
| [`credentials.py`](credentials.py), [`runtime.py`](runtime.py), [`replay.py`](replay.py), [`report_output.py`](report_output.py) | Loader `config.json` + `secrets.json` + `costs.local.json` + override env (`SAL_TRADE_*` / `OPENAI_API_KEY`), `atomic_json`, `single_instance` lockfile, zona WIB (`Asia/Jakarta`), dan simulator replay offline. |

## Konfigurasi & File Runtime Lokal
- `quant_trend.retest_enabled` bernilai `false` di profil produksi aktif (`config.json`) agar Quant Trend tetap memakai strategi M15 yang terbukti, namun tetap memakai AI baru (`_M15_PROMPT`), kewajiban `quality` A/B + `reason`, dan proteksi `hard_risk_pct_cap: false`. Mode retest M5 berjalan di shadow dan bisa diaktifkan lewat `retest_enabled: true`.
- Pada mode M15 live, `ai_context` menyertakan `setup_type="m15_quant_trend"`, `m15_candle` (`body_atr`, `directional_body_atr`, `adverse_wick_atr`, `support_wick_atr`, `extension_from_ema_fast_atr`, `ema_separation_atr`), `spread_to_atr`, dan `spread_to_base_sl`. Pada mode retest M5 (`retest_enabled: true`), pemicu memakai EMA 8/21/55 pada M5 dan tidak memakai macro cache antar-candle.
- `MIN_LOT_OVER_TARGET` berarti lot minimum melampaui risiko yang diizinkan (`max_loss_per_trade_usc` atau batas persentase bila `hard_risk_pct_cap: true`). Validasi terakhir memakai ekuitas serta harga broker terkini.
- SL dasar 2 × ATR M15 dan TP dasar 2R. AI dapat menyesuaikan SL dalam rentang 1,6–2,5 × ATR serta TP dalam rentang 1,4–2,8R. Jarak minimum broker dan spread tetap diperhitungkan.
- Baik prompt M15 maupun prompt retest meminta AI menimbang alasan lolos vs alasan batal paling kuat dan menyebut metrik penentu secara ringkas dalam bahasa Indonesia (maks 16 kata). Skor AI menilai kualitas setup dan belum dikalibrasi sebagai probabilitas menang.
- **`config.json`** (terlacak Git): parameter strategi, simbol, AI Filter, dan risiko.
- **`secrets.json` & `costs.local.json`** (`chmod 600`, gitignored): token Telegram, API key NusaGate, dan cadangan biaya lokal.
- **State runtime** (gitignored): `entry_journal.json`, `ai_call_budget.json`, `risk_state.json`, `telemetry_state.json`, `trade_snapshots.csv`, `daily_profit_log.csv`, `signal_decisions.csv`.
