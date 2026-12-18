# Audit Aktivasi AI Baru di Live M15 & Skrining Multi-Kandidat (2026-12-18)

Laporan ini mencatat perbaikan setelah audit produksi live (`9c0ada6`) dan log keputusan tanggal `2026-12-18`, sebelum dan saat promosi rilis live M15 + AI baru ke VPS.

## 1. Temuan Root Cause di Produksi Lama (`9c0ada6`) & Log `2026-12-18`

Dari inspeksi `signal_decisions.csv` (375 baris pada tanggal UTC `2026-12-18`, hingga ~10:50 UTC) dan kode produksi:

| Keputusan | Jumlah Baris | Arti Operasional |
|---|---:|---|
| `REJECTED_TECH` | 258 | Pasar sedang sideways, kekuatan tren < 0,48, RSI di luar rentang, atau RVOL < 1,0 |
| `REJECTED_AI` | 37 | Lolos teknikal M15 tetapi ditolak DeepSeek (< 72 atau `approve=false`) |
| `EXECUTED` | 8 | Order riil terkirim & masuk MT5 |
| `CANDLE_EXPIRED` | 6 | Setup kedaluwarsa saat menunggu eksekusi / jeda scan berikutnya |
| `POSITION_OPEN` | 6 | Posisi simbol tersebut masih terbuka |
| `SKIPPED_LOSS_COOLDOWN` | 4 | Jeda pasca-rugi 15 menit aktif |
| `SKIPPED_CLUSTER` | 2 | Slot kelompok simbol sedang terisi |
| `AI_PENDING` / `SYMBOL_COOLDOWN` | 2 | Sedang menunggu thread AI / cooldown simbol |

Empat celah yang ditemukan dan diperbaiki pada rilis ini:

1. **AI Baru Sebelumnya Hanya Terpasang di Path Retest:** `aea8aea` hanya mengirim konteks metrik struktur candle & spread-to-SL dan memaksa grade kualitas eksplisit pada mode `retest_m5`, sedangkan live M15 (`retest_enabled: false`) masih memakai `_SYSTEM_PROMPT` lama tanpa struktur candle M15.
2. **Bug Stale Macro Cache (`10:15:47` vs `10:45:35` UTC):** `macro_key` pada `macro_cache_ttl_sec=1800` tidak menyertakan `time` candle, sehingga penolakan AI dari bar M15 sebelumnya dapat disajikan ulang sebagai `live_cached` pada bar M15 berikutnya (teramati menghasilkan `CANDLE_EXPIRED` / penolakan usang).
3. **Jeda Loop Engine 30 Detik:** `_AIWorker` menyelesaikan panggilan NusaGate dalam ~1–2 detik, tetapi loop daemon utama menunggu sampai siklus `scan_interval_sec = 30` berikutnya sebelum menjemput hasil future dan memicu eksekusi.
4. **Proteksi `XAUUSDc` & Batas Biaya AI:** Mengaktifkan `hard_risk_pct_cap: true` di `1,5%` pada ekuitas **845,66 USC** (`12,68 USC`) akan memblokir `XAUUSDc` (`12,80 USC` pada lot min 0,01). Karena itu profil live mempertahankan `hard_risk_pct_cap: false` dengan `max_loss_per_trade_usc: 22.0`, dan batas biaya AI harian dinaikkan menjadi **Rp150 / hari UTC**.

## 2. Perubahan yang Diterapkan

- **`sal_trade/config.json`**:
  - `quant_trend.retest_enabled: false` (strategi live tetap Quant Trend M15 yang terbukti di produksi).
  - `ai_filter.openai.max_daily_cost_idr: 150.0` (target min confidence `72.0`, `reject_quality_c: true`).
  - `dynamic_lot_sizing.hard_risk_pct_cap: false` (batas rugi per posisi memakai `max_risk_usc: 22.0` / `max_loss_per_trade_usc: 22.0`).
- **`sal_trade/strategy.py` & `sal_trade/ai_filter.py`**:
  - M15 kini mengisi `setup_type="m15_quant_trend"`, `m15_candle` (`body_atr`, `directional_body_atr`, `adverse_wick_atr`, `support_wick_atr`, `extension_from_ema_fast_atr`, `ema_separation_atr`), dan `spread_to_base_sl`.
  - Routing prompt otomatis: `_M15_PROMPT` untuk setup M15 (alasan bahasa Indonesia maks 16 kata + timbang pro/kontra), `_RETEST_PROMPT` untuk retest M5.
  - Setup M15 kini wajib menyertakan `quality` (`A`/`B`/`C`) dan `reason` non-kosong; bila AI tidak mematuhi format, sistem fail-closed.
  - `macro_key` menyertakan `(model, symbol, direction, htf_bias, time, setup_type)` agar tidak pernah menyeberang antar-candle M15.
- **`sal_trade/engine.py`**:
  - Menambah `_AIWorker.has_completed_futures()` untuk membangunkan `scan_markets_and_execute` setelah `>= 1,0` detik ketika AI selesai.
  - Menambah pemetaan cluster `INDICES` (`US30`, `US500`, `USTEC`, `NAS100`, `SPX`) dan `USD_MAJORS` (`USDCHF`, `NZDUSD`).
  - Mengamankan `res_bep.get("new_sl", sl)` dan membatasi badge AI di `/check_buy` agar hanya muncul untuk `(time, trigger_time)` yang sama.
- **`scripts/shadow_commodity.py`, `scripts/shadow_retest.py`, `deploy/sal-trade-shadow@.service`**:
  - Mendukung banyak `--commodity-candidate`, memindai sepanjang bar M15 (`now.floor("15min") == setup_time`), dan memakai cadangan biaya `OBSERVED_COST_PROFILE["default"]` bila simbol non-watched belum punya profil biaya khusus.
  - Menjadwalkan 8 kandidat di `sal-trade-shadow@ubuntu.service`: `XAGUSDc US30c US500c USTECc AUDUSDc USDCADc EURJPYc GBPJPYc`.

## 3. Inventaris Simbol Exness Cent VPS & Kelayakan Peluang

Audit langsung ke MT5 akun `159866853` (`Exness-MT5Real20`, ekuitas **845,66 USC**, tanggal `2026-12-18` ~10:56 UTC):

- Total simbol berakhiran `c`: **56 simbol**
  - `19` simbol kategori `Cent\Forex_Indicator` (non-tradeable)
  - `1` simbol disabled (`ETHBTCc`, `trade_mode=0`)
  - `1` simbol close-only (`BTCUSDTc`, `trade_mode=3`)
  - **35 simbol terbuka & bisa diperdagangkan** (`trade_mode=4`)

### Simbol Live (`watched_symbols` = 8 instrumen)

| Simbol | Cluster | Lot Min | Risk @ Lot Min (2×ATR SL) | Spread / SL | Status Live |
|---|---|---:|---:|---:|---|
| `BTCUSDc` | `CRYPTO` | 0,01 | 3,95 USC | 0,016 | Aktif |
| `ETHUSDc` | `CRYPTO` | 0,10 | 1,29 USC | 0,078 | Aktif |
| `USOILc` | `ENERGY` | 0,01 | 4,51 USC | 0,031 | Aktif |
| `UKOILc` | `ENERGY` | 0,01 | 4,79 USC | 0,035 | Aktif |
| `XAUUSDc` | `METALS` | 0,01 | 12,80 USC | 0,016 | Aktif |
| `EURUSDc` | `USD_MAJORS` | 0,01 | 1,40 USC | 0,043 | Aktif |
| `GBPUSDc` | `USD_MAJORS` | 0,01 | 1,95 USC | 0,041 | Aktif |
| `USDJPYc` | `JPY_CROSS` | 0,01 | 1,48 USC | 0,042 | Aktif |

### Kandidat Tambahan yang Dipantau di Shadow (`Rp 0` AI, 0 Order Riil)

| Simbol | Cluster | Risk @ Lot Min (2×ATR SL) | Catatan |
|---|---|---:|---|
| `XAGUSDc` | `METALS` | 13,70 USC | Satu-satunya logam Cent selain XAU; masuk batas `max_loss_per_trade_usc: 22.0`, berbagi slot `METALS` dengan `XAUUSDc` |
| `US30c` | `INDICES` | 4,84 USC | Cluster baru `INDICES`, tidak bentrok slot logam/FX |
| `US500c` | `INDICES` | 2,08 USC | Cluster baru `INDICES`, risiko lot minimum sangat kecil |
| `USTECc` | `INDICES` | 4,07 USC | Cluster baru `INDICES` |
| `AUDUSDc` | `USD_MAJORS` | 0,94 USC | Berbagi cluster `USD_MAJORS` dengan `EURUSDc`/`GBPUSDc` |
| `USDCADc` | `USD_MAJORS` | 1,11 USC | Normalisasi eksposur USD sudah aktif |
| `EURJPYc` | `JPY_CROSS` | 1,41 USC | Berbagi cluster `JPY_CROSS` dengan `USDJPYc` |
| `GBPJPYc` | `JPY_CROSS` | 1,89 USC | Berbagi cluster `JPY_CROSS` dengan `USDJPYc` |

## 4. Hasil Verifikasi Lokal Sebelum Push

- `python -B -X utf8 -m unittest discover -s tests -t . -p "test_*.py"`: **589 tes dijalankan, OK (7 tes koneksi langsung MT5/Telegram dilewati secara desain offline)**.
- `python -B -X utf8 tests/test_math_audit.py`: **Semua bagian audit matematika lulus**.
- `npm --prefix dashboard test`: **4/4 tes dashboard lulus**.
- `python -B -X utf8 run_bot.py --check-config` dan `python -B -X utf8 scripts/configure_mt5_costs.py --check`: **Exit code 0** (`8` simbol live `READY`).
