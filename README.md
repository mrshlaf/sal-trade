# Sal-Trade (`sal-trade` v1.0.0)

> **ATURAN WAJIB:** Setiap folder memiliki `README.md` tersendiri. **Baca `README.md` folder terkait terlebih dahulu** sebelum mengubah kode, konfigurasi, atau menjalankan skrip di dalamnya.

Bot trading otomatis 24/7 untuk **MetaTrader 5 (Exness akun Cent / `USC`)** yang menggabungkan **arsitektur 2-Tier AI + Bull-vs-Bear Debate** (*terinspirasi `TauricResearch/TradingAgents` & `ai-hedge-fund`*), **multi-pair scanner cepat** (*Crypto, Komoditi Oil & Gold, Forex Majors*), dan **guardrail risiko kuantitatif ketat** (*pembelajaran benchmark `nof1 / Alpha Arena`*), dikendalikan penuh lewat **Telegram** dan **Web Dashboard**.

---

## Struktur Proyek (Clean Software Engineering)

| Path | Peran | Dokumentasi Wajib Baca |
|---|---|---|
| [`sal_trade/`](sal_trade/) | Paket inti engine trading, strategi 15m, AI Filter 2-tier, Risk Guardian, broker MT5, Telegram, dan telemetri. | [`sal_trade/README.md`](sal_trade/README.md) |
| [`scripts/`](scripts/) | Skrip CLI setup kredensial/biaya, diagnostik read-only, analisa CSV, replay, dan *walk-forward*. | [`scripts/README.md`](scripts/README.md) |
| [`tests/`](tests/) | Suite regresi offline (38 modul tes tanpa menyentuh akun live MT5/Telegram). | [`tests/README.md`](tests/README.md) |
| [`dashboard/`](dashboard/) | Web dashboard audit kinerja berbasis Node.js (`HttpOnly` login + parser CSV di browser). | [`dashboard/README.md`](dashboard/README.md) |
| [`.github/`](.github/) | Pipeline GitHub Actions CI offline Windows + tes dashboard. | [`.github/README.md`](.github/README.md) |
| [`run_bot.py`](run_bot.py) | Entry point utama daemon 24/7 (`--check-config`, `--status`, `--scan`). | — |
| [`START_BOT.bat`](START_BOT.bat), [`TEST_BOT.bat`](TEST_BOT.bat), [`UPDATE_BOT.bat`](UPDATE_BOT.bat) | Launcher, runner tes, dan updater aman untuk Windows. | — |

---

## Fitur Utama & Arsitektur Benchmark

| Komponen | Spesifikasi & Aturan Aktif |
|---|---|
| **Multi-Pair & Komoditi (`watched_symbols`)** | **8 instrumen aktif:** Crypto (`BTCUSDc`, `ETHUSDc`), Komoditi Energi (`USOILc`, `UKOILc`), Logam Mulia (`XAUUSDc`), dan Forex Majors (`EURUSDc`, `GBPUSDc`, `USDJPYc`). |
| **Strategi Quant Trend (`15m`)** | Candle tertutup `15m` (`EMA20/50`, `RSI(14)` `40–78`/`22–60`, `ATR(14)`, `RVOL ≥ 0,75`, *Sideways Gate* `trend_strength ≥ 0,35`), konteks multi-timeframe `5m` & `1h` anti-lookahead. |
| **Tier-1 AI Bull-vs-Bear (`NusaGate deepseek-v4.1-flash`)** | Mengevaluasi argumen Bull vs Bear & *spread/ATR* (`thinking: disabled`, `min_confidence ≥ 62%`, `max_tokens: 350`, `max_daily_calls: 100`), **2-tier macro cache (`macro_cache_ttl_sec: 1800` detik)** per `(simbol, arah, HTF bias)`, dan *adaptive sizing* berjenjang berdasarkan *Quality* (`A` hingga `1,8%`, `B` dibatasi `default`, `C` minimal `0,8%`). |
| **Tier-2 Eksekusi & Anti-Duplikat** | `_AIWorker` konkurensi paralel (`max_workers=3`), jurnal order atomik (`entry_journal.json`) sebelum `order_send`, preflight ulang harga broker, *drift guard* `0,35R` + *re-anchor*. |
| **Risk Guardrails (`nof1` / Exness Cent)** | Batas rugi harian **60,6 USC (~Rp 10.000)** + *profit buffer* kontinu, maks rugi per trade **22,0 USC**, dynamic lot **1,5% equity** (`2–22 USC`), maks **4 posisi**, **maks 1 posisi/cluster** (`CRYPTO`, `ENERGY`, `METALS`, `USD_MAJORS`, `JPY_CROSS`), jeda SL `15` menit, serta `stoploss_guard` & `symbol_performance`. |
| **Manajemen Posisi & Kontrol** | Loop keluar `2` detik: **Partial TP `+1,0R`** (tutup 50% + geser SL ke BEP moneter berbasis biaya), **Trailing Stop `r_multiple`** (aktif `+0,80R`, jarak `0,45R`), 13 tombol Telegram, dan Dashboard Web (`dashboard/`). |

---

## Mulai Cepat

```bat
pip install -r requirements-mt5.txt
python scripts/configure_mt5_telegram.py               :: simpan token Telegram
python scripts/configure_mt5_telegram.py --openai-key  :: simpan API key NusaGate
python scripts/configure_mt5_costs.py --profile observed
TEST_BOT.bat nopause
python run_bot.py
```
