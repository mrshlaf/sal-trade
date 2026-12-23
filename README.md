# Sal-Trade (`sal-trade` v1.0.0)

> **ATURAN WAJIB:** Setiap folder memiliki `README.md` tersendiri. **Baca `README.md` folder terkait terlebih dahulu** sebelum mengubah kode, konfigurasi, atau menjalankan skrip di dalamnya.

Bot MetaTrader 5 untuk akun Cent (USC). Profil produksi aktif menjalankan **Quant Trend M15 + AI Filter yang ditingkatkan** (`retest_enabled: false`), sementara pembanding **Retest M5 (H4/M30 → M15 → M5)** dan skrining multi-kandidat berjalan paralel di layanan shadow tanpa order riil maupun biaya AI. Telegram menampilkan alasan keputusan dan dashboard merangkum transaksi.

**Uji tanpa order** dengan `python scripts/shadow_retest.py --watch` pada komputer yang memiliki terminal MT5 (tambahkan `--commodity-candidate XAGUSDc US30c ...` untuk menyaring kandidat di luar `watched_symbols`). Perbandingan teknikal ini tidak memanggil AI. Hasil tersimpan terpisah di `research_reports/shadow_retest/`. Perintah biasa `python run_bot.py` dan `--scan` dapat membuka posisi riil ketika `auto_execution` aktif.

---

[Studi kasus Sal-Trade dan galeri](https://www.marshaal.cv/works/sal-trade)

![Dashboard Sal-Trade dengan data demo](https://www.marshaal.cv/img/sal-trade-dashboard.webp)

Screenshot memakai data demo.

- [Uji offline](tests/README.md) dan [tes dashboard](dashboard/README.md).
- [Runbook systemd](deploy/README.md) untuk operasi VPS, pemeriksaan rilis, dan rollback.
- Token dan data routing Telegram disimpan pada konfigurasi privat host.

## Struktur Proyek (Clean Software Engineering)

| Path | Peran | Dokumentasi Wajib Baca |
|---|---|---|
| [`sal_trade/`](sal_trade/) | Strategi multi-timeframe, konfirmasi AI, kontrol risiko, broker MT5, Telegram dan telemetri. | [`sal_trade/README.md`](sal_trade/README.md) |
| [`scripts/`](scripts/) | Skrip CLI setup kredensial/biaya, diagnostik read-only, analisa CSV, replay, dan *walk-forward*. | [`scripts/README.md`](scripts/README.md) |
| [`tests/`](tests/) | Tes regresi offline tanpa akun live MT5 atau Telegram. | [`tests/README.md`](tests/README.md) |
| [`dashboard/`](dashboard/) | Web dashboard audit kinerja berbasis Node.js (`HttpOnly` login + parser CSV di browser). | [`dashboard/README.md`](dashboard/README.md) |
| [`.github/`](.github/) | Pipeline GitHub Actions CI offline Windows + tes dashboard. | [`.github/README.md`](.github/README.md) |
| [`deploy/`](deploy/) | Unit systemd, launcher Wine, dan runbook VPS. | [`deploy/README.md`](deploy/README.md) |
| [`run_bot.py`](run_bot.py) | Entry point utama daemon 24/7 (`--check-config`, `--status`, `--scan`). | — |
| [`START_BOT.bat`](START_BOT.bat), [`TEST_BOT.bat`](TEST_BOT.bat), [`UPDATE_BOT.bat`](UPDATE_BOT.bat) | Launcher, runner tes, dan updater aman untuk Windows. | — |

---

## Fitur Utama & Arsitektur Benchmark

| Komponen | Spesifikasi & Aturan Aktif |
|---|---|
| **Multi-Pair & Komoditi (`watched_symbols`)** | **8 instrumen live:** Crypto (`BTCUSDc`, `ETHUSDc`), Komoditi Energi (`USOILc`, `UKOILc`), Logam Mulia (`XAUUSDc`), dan Forex Majors (`EURUSDc`, `GBPUSDc`, `USDJPYc`). Kandidat non-watched (`XAGUSDc`, indeks `US30c`/`US500c`/`USTECc`, FX majors/crosses) disaring di *shadow mode*. |
| **Quant Trend** | Produksi aktif memakai setup tertutup M15 (EMA 20/50, RSI 14 BUY 45–72 / SELL 28–55, ATR 14, RVOL ≥ 1, kekuatan tren ≥ 0,48) beserta konteks multi-TF (H1 & M5). Mode opsional retest M5 (`H4`/`M30` EMA 20/50 + `M5` EMA 8/21/55) tersedia lewat `retest_enabled` dan dipantau paralel di shadow. |
| **AI NusaGate** | DeepSeek V4.1 Flash menilai setup valid (`_M15_PROMPT` dengan struktur candle M15 + `spread_to_base_sl`, atau `_RETEST_PROMPT` saat mode retest). Wajib disetujui dengan skor ≥ 72, kualitas A/B eksplisit, parameter finite positif (`risk_pct`, `sl_atr_mult`, `tp_rr` tanpa fallback ke `1,5%`), dan alasan berbahasa Indonesia. Cache makro mengunci `time` candle agar keputusan antar-bar M15 tidak terbawa ulang; batas biaya tercatat **Rp150 per hari UTC** (`position_review` dibatasi **Rp30 / 100 call** di dalamnya). |
| **Eksekusi** | Sebelum mengirim order, bot memproses future AI secara non-blocking (~1 detik wake-up setelah respons AI), lalu memeriksa ulang candle, batas pergeseran harga 0,35R, risiko, serta jurnal order untuk mencegah duplikasi. SL dasar 2 × ATR dan target dasar 2R dapat disesuaikan AI. |
| **Risiko** | Batas dasar harian 60,6 USC + buffer profit dan penguncian profit harian (`daily_loss` selalu mengeskalasi `daily_profit_lock` sambil mempertahankan `manual`). `hard_risk_pct_cap: true` dengan batas ketat B maks `1,0%`, A maks `1,5%`, plafon `22 USC` per trade, dan sisa anggaran setelah reservasi (lot minimum di atas batas ditolak dengan `MIN_LOT_OVER_TARGET`). Maksimal 4 posisi, 2 searah dan 1 per kelompok (`CRYPTO`, `METALS`, `ENERGY`, `INDICES`, `JPY_CROSS`, `USD_MAJORS`). |
| **Manajemen Posisi, Log Profit & Kontrol** | Loop keluar `2` detik: **Partial TP `+1,0R`** (`50%` + BEP), **Trailing Stop `r_multiple`** (aktif `+0,80R`, jarak `0,45R`), **Review AI Berkala** asinkron (notifikasi saja, `auto_move_bep: false`, `auto_close_on_reversal: false`, bucket anggaran `Rp30` / `100` call di dalam `Rp150` / `500` call UTC), catatan harian `daily_profit_log.csv`, **15 tombol Telegram** (termasuk `🧠 Cek Posisi AI` & `💵 Daily Profit`), laporan keputusan terpadu, dan **Web Dashboard Live (`dashboard/`)** dengan kartu `Keputusan Entry (Terpadu)`. |
| **Shadow Portofolio P2/P3** | `scripts/shadow_portfolios.py` (dijadwalkan harian di VPS via `sal-trade-shadow-portfolios@ubuntu.timer`) membandingkan 7 portofolio read-only (`control_live_legacy`, `control_strict`, `h1_priority`, `audusd_conditional`, `h1_priority_audusd`, `audusd_gbpjpy_secondary`, `tier_a_110_shadow`) pada matriks stres 4 sel tanpa order riil maupun panggilan AI berbayar. Seluruh flag `experiments` live tetap nonaktif (`false`). |

---

## Mulai Cepat

```bat
pip install -r requirements-mt5.txt
python scripts/configure_mt5_telegram.py               :: simpan token Telegram
python scripts/configure_mt5_telegram.py --openai-key  :: simpan API key NusaGate
python scripts/configure_mt5_costs.py --profile observed
TEST_BOT.bat nopause
python scripts/shadow_retest.py --watch
```
