# `scripts/` · CLI Operasional, Diagnostik & Riset Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum menjalankan atau menambah skrip CLI di folder ini.

Semua skrip dapat dijalankan langsung dari root repositori (`python scripts/<nama>.py`).

## Daftar Skrip

### 1. Setup Lokal (Tidak Menghubungi MT5 / Tidak Mengirim Order)
- [`configure_mt5_telegram.py`](configure_mt5_telegram.py) — simpan token Telegram dan `--openai-key` ke `sal_trade/secrets.json` tanpa echo.
- [`configure_mt5_costs.py`](configure_mt5_costs.py) — atur cadangan biaya lokal ke `sal_trade/costs.local.json` (`--profile observed`, `--check`, `--symbol`).
- [`configure_mt5_baseline.py`](configure_mt5_baseline.py) — impor statement tengah malam (jika `strict_midnight_baseline: true`).

### 2. Diagnostik Live (100% Read-Only)
- [`diagnose_mt5_runtime.py`](diagnose_mt5_runtime.py) — cek dependensi, biaya, akun `159866853`, izin Algo Trading, dan quote live (`--offline` atau `--connect`).
- [`diagnose_mt5_telegram.py`](diagnose_mt5_telegram.py) — cek TLS store, token (`getMe`), dan chat tujuan (`getChat`) tanpa mengirim pesan.
- [`check_live_audit.py`](check_live_audit.py) — laporan posisi terbuka, deal 6 jam terakhir, dan hasil evaluasi setup di semua simbol aktif.
- [`analyze_intervals.py`](analyze_intervals.py) — jarak waktu antar-entry bot (`--hours`).

### 3. Analisa Kinerja, Replay & Walk-Forward
- [`shadow_retest.py`](shadow_retest.py) — `python scripts/shadow_retest.py` membaca satu putaran candle tertutup MT5. Tambahkan `--watch` untuk memantau terus, `--output-dir` untuk menempatkan data di luar checkout, dan `--commodity-candidate <SIMBOL...>` untuk menyaring satu atau lebih kandidat di luar `watched_symbols` pada M15. Pembanding M15 dan retest memakai dua jurnal terpisah di `research_reports/shadow_retest/` secara default. Hasil hipotetis diukur dari sentuhan SL/TP atau harga pada akhir horizon (default 240 menit) tanpa order riil maupun panggilan AI. Lihat [runbook VPS](../deploy/README.md).
- [`shadow_commodity.py`](shadow_commodity.py) — pembantu cek risiko lot minimum MT5 (selaras `compute_risk_limits()` & `size_dynamic_volume()`), net RR, dan batas cluster/kapasitas untuk kandidat non-watched di mode shadow (`allow_default_costs=True` mendukung simbol dengan cadangan biaya `default`).
- [`shadow_portfolios.py`](shadow_portfolios.py) — komparator portofolio shadow P2/P3 yang sepenuhnya *read-only* (tanpa impor `broker` maupun panggilan `order_send`/Telegram/AI berbayar). Membandingkan 7 portofolio (`control_live_legacy`, `control_strict`, `h1_priority`, `audusd_conditional`, `h1_priority_audusd`, `audusd_gbpjpy_secondary`, `tier_a_110_shadow`) pada matriks stres 4 sel (`base_10x_0m`, `cost_15x_0m`, `delay_10x_1m`, `stress_15x_1m`), metrik weekday/weekend & per sesi, *paired weekly bootstrap*, serta gerbang promosi beku. Mendukung `--ai-decisions` (JSON/`signal_decisions.csv`) dan `--fetch-and-run --days N` (ekspor M1 tertutup inkremental dengan fallback `OBSERVED_COST_PROFILE`).
- [`analyze_trades.py`](analyze_trades.py) — analisa `trade_snapshots.csv`, `signal_decisions.csv`, serta *shadow outcomes* (win rate, PF, Expectancy, R-multiple, diagnosa loss).
- [`export_mt5_candles.py`](export_mt5_candles.py) — ekspor candle Bid tertutup (maks 31 hari) + metadata replay.
- [`estimate_mt5_costs.py`](estimate_mt5_costs.py) — estimasi komisi, swap, dan slippage dari riwayat deal live.
- [`replay_mt5.py`](replay_mt5.py) — replay satu simbol tanpa AI. Retest membutuhkan sumber M1 atau M5 dan riwayat yang cukup untuk EMA 50 H4. Biaya dan spesifikasi lot berasal dari profil dan data ekspor.
- [`research_walkforward.py`](research_walkforward.py) — pipeline `fetch`, `run` (*walk-forward out-of-sample*), dan `compare-portfolio` (penerusan ke `shadow_portfolios.py` termasuk `--ai-decisions`).
