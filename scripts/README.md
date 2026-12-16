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
- [`analyze_trades.py`](analyze_trades.py) — analisa `trade_snapshots.csv`, `signal_decisions.csv`, serta *shadow outcomes* (win rate, PF, Expectancy, R-multiple, diagnosa loss).
- [`export_mt5_candles.py`](export_mt5_candles.py) — ekspor candle Bid tertutup (maks 31 hari) + metadata replay.
- [`estimate_mt5_costs.py`](estimate_mt5_costs.py) — estimasi komisi, swap, dan slippage dari riwayat deal live.
- [`replay_mt5.py`](replay_mt5.py) — simulator replay candle 1m/5m paritas penuh dengan engine live.
- [`research_walkforward.py`](research_walkforward.py) — pipeline `fetch` & `run` riset *walk-forward out-of-sample*.
