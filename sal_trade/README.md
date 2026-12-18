# `sal_trade/` · Paket Inti Engine & Strategi Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum mengubah strategi, manajemen risiko, eksekusi order, atau konfigurasi di folder ini.

---

## Peta Modul & Fitur Detail

| Modul | Tanggung Jawab |
|---|---|
| [`engine.py`](engine.py) | Pemindaian setiap 30 detik, pemeriksaan retest setiap penutupan M5, konfirmasi AI, manajemen posisi dan 15 perintah Telegram. |
| [`strategy.py`](strategy.py), [`ft_strategy.py`](ft_strategy.py), [`retest.py`](retest.py) | Indikator M15, filter arah H4/M30 dan pemicu retest M5. Adapter lama tetap tersedia untuk replay. |
| [`ai_filter.py`](ai_filter.py) | Konfirmasi per retest melalui NusaGate (`deepseek-v4.1-flash`). Wajib skor ≥ 72, kualitas A/B eksplisit dan alasan. Profil kandidat memakai ambang biaya tercatat Rp80 per hari UTC. Evaluasi posisi setiap 30 menit memakai anggaran yang sama saat profil ini dipakai untuk eksekusi. |
| [`broker.py`](broker.py) & [`mt5_client.py`](mt5_client.py) | Koneksi IPC MetaTrader 5, normalisasi lot & *stops-level cushion*, validasi net RR pre-entry, *re-anchor* SL di harga fill, `partial_close_position`, BEP moneter (`find_cost_covering_stop`), dan *emergency liquidation*. |
| [`entry_journal.py`](entry_journal.py) | Jurnal order atomik (`entry_journal.json`) sebelum `order_send` + rekonsiliasi deal/order/posisi saat restart atau timeout agar kebal dari *double-entry*. |
| [`risk_guardian.py`](risk_guardian.py), [`position_sizing.py`](position_sizing.py), [`daily_baseline.py`](daily_baseline.py), [`flat_recovery.py`](flat_recovery.py), [`protections.py`](protections.py) | Batas rugi harian `60,6 USC`, **Daily Profit Lock (`+60→+30` / `+90→+65 USC`)**, *profit buffer* kontinu, reservasi risiko, dynamic lot, pembatasan per cluster & arah, `stoploss_guard`, `symbol_performance`, dan pencatatan ke `daily_profit_log.csv`. |
| [`trade_costs.py`](trade_costs.py), [`cost_settings.py`](cost_settings.py), [`cost_estimation.py`](cost_estimation.py) | Validasi & cadangan komisi/swap/slippage (`costs.local.json`) untuk Crypto, Komoditi (`USOILc`, `UKOILc`, `XAUUSDc`), dan Forex; memblokir entry bila biaya simbol belum terkonfigurasi. |
| [`telegram_bot.py`](telegram_bot.py) & [`tls.py`](tls.py) | Antrean teks & dokumen terpisah, pemecah pesan `> 4096` karakter, sanitasi Markdown dinamis, kartu eksekusi, dan *native system trust store* TLS. |
| [`telemetry_logger.py`](telemetry_logger.py), [`signal_features.py`](signal_features.py), [`decision_report.py`](decision_report.py), [`probation.py`](probation.py), [`error_logger.py`](error_logger.py) | Telemetri `trade_snapshots.csv` (59 kolom), `daily_profit_log.csv`, `signal_decisions.csv`, 80+ fitur sinyal + *shadow outcomes*, log error terformat, dan penguncian CSV *thread-safe*. |
| [`credentials.py`](credentials.py), [`runtime.py`](runtime.py), [`replay.py`](replay.py), [`report_output.py`](report_output.py) | Loader `config.json` + `secrets.json` + `costs.local.json` + override env (`SAL_TRADE_*` / `OPENAI_API_KEY`), `atomic_json`, `single_instance` lockfile, zona WIB (`Asia/Jakarta`), dan simulator replay offline. |

## Konfigurasi & File Runtime Lokal
- `quant_trend.retest_enabled` aktif di profil utama. Jika dinonaktifkan, Quant Trend memakai jalur M15 sebelumnya. Batas risiko diatur terpisah melalui `dynamic_lot_sizing.hard_risk_pct_cap`.
- Untuk BUY, EMA 8 > 21 > 55 pada M5, penutupan sebelumnya di atas EMA 8, low kembali ke rentang EMA 8–55, lalu candle naik ditutup di atas EMA 8. SELL berlaku simetris. M5 pertama yang cocok dipakai. Waktu candle adalah waktu buka UTC.
- Pada menit 5 dan 10, status `WAIT_RETEST` mengizinkan pemeriksaan berikutnya. Saat menit 15, M15 sebelumnya dan M15 terbaru harus sama-sama lolos beserta arah H4/M30. Gunakan ATR terbaru. Persetujuan hanya berlaku sampai penutupan M5 selanjutnya. Jurnal tetap mengunci satu pengiriman per M15.
- `MIN_LOT_OVER_TARGET` berarti lot minimum melampaui risiko yang diizinkan. Validasi terakhir memakai ekuitas serta harga broker terkini. Gap dan slippage saat eksekusi tetap dapat melampaui estimasi.
- SL dasar 2 × ATR M15 dan TP dasar 2R. AI dapat menyesuaikan SL dalam rentang 1,6–2,5 × ATR serta TP dalam rentang 1,4–2,8R. Jarak minimum broker dan spread tetap diperhitungkan.
- AI retest mendapat ukuran badan M5, kedalaman wick, jarak penutupan dari EMA 8, serta spread dibandingkan SL dasar. Prompt meminta alasan konkret dari data itu. Skor AI menilai setup dan belum dikalibrasi sebagai peluang menang.
- **`config.json`** (terlacak Git): parameter strategi, simbol, AI Filter, dan risiko.
- **`secrets.json` & `costs.local.json`** (`chmod 600`, gitignored): token Telegram, API key NusaGate, dan cadangan biaya lokal.
- **State runtime** (gitignored): `entry_journal.json`, `ai_call_budget.json`, `risk_state.json`, `telemetry_state.json`, `trade_snapshots.csv`, `daily_profit_log.csv`, `signal_decisions.csv`.
