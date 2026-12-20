# Implementasi Audit Plan 20 Desember 2026 (P0–P3)

Dokumen ini merangkum implementasi lengkap dari rencana audit [`research_reports/audit_plan_20261220/`](../research_reports/audit_plan_20261220/README.md) (acuan awal `409d611`), mencakup perbaikan keselamatan **P0**, penyatuan telemetri & laporan **P1**, infrastruktur seleksi kandidat & portofolio shadow **P2**, serta hook ukuran lot selektif grade A **P3** (nonaktif di live).

## Perubahan Utama

### P0 — Keselamatan Modal, Sizing, Review AI, & Proteksi Riwayat
- **P0.1 (`sal_trade/risk_guardian.py`, `sal_trade/engine.py`)**:
  - Memisahkan `block_new_entries` dari `liquidation_required`, menambah pelacakan `initial_halt_type`, `initial_halt_reason`, `halt_escalated`, `halt_escalated_at_utc`.
  - `_escalate_daily_loss_halt()` memastikan `total_pnl <= -base_daily_loss` selalu mengeskalasi `daily_profit_lock` ke `daily_loss` + `liquidation_required=True` sambil mempertahankan `manual` halt.
  - `available_entry_budget_usc` wajib `0.0` saat `halted`, `block_new_entries`, atau data tidak valid.
  - Rumus opsional ruang floor (`daily_profit_lock.limit_entry_to_floor_room`) digerbang kebijakan (default `false` di live).
- **P0.2 (`sal_trade/ai_filter.py`, `sal_trade/position_sizing.py`, `sal_trade/risk_guardian.py`, `sal_trade/broker.py`, `sal_trade/config.json`)**:
  - Menyatukan logika batas risiko via `resolve_risk_cap_pct()` dan `compute_risk_limits()` untuk live, broker, shadow, dan replay.
  - Menolak approval M15/retest yang menghilangkan atau mengisi nilai non-finite/non-positif pada `risk_pct`, `sl_atr_mult`, atau `tp_rr` (tanpa fallback ke `1.5%`).
  - Mengaktifkan `hard_risk_pct_cap: true`, `grade_b_max_risk_pct: 1.0`, `grade_a_max_risk_pct: 1.5`.
  - Pada ekuitas ~840–846 USC, `XAUUSDc` (lot min `0,01` ~12,4–15 USC) dan `XAGUSDc` (~13,95–18,45 USC) ditahan dengan `MIN_LOT_OVER_TARGET` sampai ekuitas atau jarak SL memenuhi batas.
  - Menambah `risk_limit_breached` pasca-fill di `broker.py`: jika risiko neto aktual melewati batas, `engine.py` memanggil `halt_new_entries(..., halt_type="risk_breach")` tanpa melikuidasi paksa dan mengirim peringatan Telegram.
- **P0.3 (`sal_trade/engine.py`, `sal_trade/ai_filter.py`, `sal_trade/config.json`)**:
  - `_position_open_timestamp()` membaca `open_time_ts` (output MT5 adapter) lebih dulu, lalu fallback `open_time` dan `time_open` UTC.
  - Menambah `_PositionReviewWorker` (async bounded pool, non-blocking) dan persistensi timestamp review (`position_review_state.json`), serta re-validasi tiket/simbol/arah/umur/SL saat hasil tiba.
  - Memisahkan bucket anggaran `position_review` di `ai_call_budget.json` (`max_daily_calls: 100`, `max_daily_cost_idr: 30.0` di dalam plafon total Rp150/500 call UTC).
  - Menjaga `auto_move_bep: false` dan `auto_close_on_reversal: false` (notifikasi saja); cabang `auto_move_bep` juga kini mensyaratkan `confidence >= alert_confidence_min`.
  - Membedakan judul Telegram: `REVIEW AI MANUAL` vs `REVIEW AI BERKALA`.
- **P0.4 (`sal_trade/protections.py`, `sal_trade/engine.py`)**:
  - `closed_position_results_with_status()` membedakan `ok`, `empty_verified`, `partial`, `failed`, dan `stale`.
  - Saat proteksi aktif dan riwayat tidak andal, entry baru ditahan dan operator diberitahu; pengelolaan posisi terbuka tetap berjalan.

### P1 — Riwayat Keputusan Terpadu, AI Worker, & Sinkronisasi Dashboard
- **P1.1 (`sal_trade/decision_report.py`, `sal_trade/telemetry_logger.py`, `sal_trade/engine.py`, `sal_trade/telegram_bot.py`, `dashboard/`)**:
  - `decision_report.py` memisahkan `feed_wait` (`CANDLE_EXPIRED` preflight) dari kedaluwarsa order/retest dan mencegah status tunggu menimpa keputusan final; menormalisasi `SETUP_READY` basi pada penolakan pasca-teknikal.
  - Menambah 6 kolom opsional di akhir `SIGNAL_HEADERS` (`event_kind`, `attempt`, `data_age_sec`, `strategy_version`, `cancel_reason`, `is_final`).
  - `_AIWorker.has_completed_futures()` hanya memicu wake-up cepat **sekali** per future baru selesai, serta menambah `prune_obsolete()` agar future usang dibersihkan.
  - Menyamakan agregasi `summarizeDecisions()` di dashboard (`dashboard/public/telemetry.js`, `dashboard/local.mjs`, `dashboard/public/dashboard.js`) dan melabeli hari anggaran `UTC` vs `WIB` secara eksplisit di Telegram dan dashboard.
- **P1.2 (`sal_trade/engine.py`, `sal_trade/signal_features.py`, `scripts/analyze_trades.py`)**:
  - Menangkap kandidat Quant Trend (termasuk `REJECTED_AI` / `SKIPPED_*`) beserta metadata riset (`decision_id`, `ai_*`, `pre_ai_*`/`post_ai_*`, `cluster_snapshot`, `fill_time_utc`, `signal_age_sec`).
  - `shadow_outcome()` menambahkan `expected_bars`, `coverage_pct`, `outcome_status`, `complete`, `tie_rule`, dan `gap_hit` (`STOP_GAP`/`TARGET_GAP`).
  - `ai_filter.py` menyertakan `prompt_version`, `model`, dan `budget_day_utc`; `risk_guardian.py` menyertakan `budget_day_wib`.

### P2 & P3 — Seleksi Kandidat, Portofolio Shadow, & Hook Tier-A (Nonaktif di Live)
- Live tetap mempertahankan M15 EMA20/50 + DeepSeek V4.1 Flash (`min_confidence: 72`, `retest_enabled: false`, 8 simbol inti).
- Seluruh fitur eksperimen ditambahkan di blok `experiments` (`h1_priority_ordering: false`, `audusd_conditional_enabled: false`, `gbpjpy_secondary_enabled: false`, `revalidate_late_signals: false`, `tier_a_110_enabled: false`, `track_post_cooldown_freshness: true`).
- `scripts/shadow_commodity.py` diselaraskan ke `compute_risk_limits()` dan `size_dynamic_volume()`.
- `sal_trade/replay.py` menambahkan `replay_portfolio()` (multi-simbol kausal, batas portofolio bersama, stres biaya/jeda, eskalasi daily loss, ranking H1, `AUDUSDc` bersyarat, dan hook P3 `tier_a_110`).
- `scripts/shadow_portfolios.py` dan subcommand `scripts/research_walkforward.py compare-portfolio` menjalankan 7 portofolio pembanding terisolasi (tanpa impor `broker` maupun panggilan `order_send`).
- Hook P3 (`tier_a_110_enabled: false`): grade A dibatasi `min(ai_risk_pct, 1.10, ceiling, 1.50)` — tidak pernah menaikkan permintaan AI yang lebih rendah; grade B maks `1.00%`; grade C ditolak.

## Pembaruan Putaran 2 (Pengetatan & Otomasi Shadow VPS)
- **Rekonfirmasi aksi otomatis (`sal_trade/engine.py`)**: `_apply_periodic_review_result()` memeriksa perubahan volume posisi dan kesegaran tick (`is_market_open`) **hanya** saat aksi otomatis benar-benar diminta (`EXIT_NOW` / `MOVE_BEP`), sehingga review `HOLD` yang searah saat pasar tutup tetap senyap tanpa spam Telegram.
- **Revalidasi sinyal terlambat (`sal_trade/engine.py`)**: Flag `experiments.revalidate_late_signals` (default `false` di live) menolak sinyal berumur `> 180s` jika kuotasi tidak segar, harga menembus `ema_fast`, drift melebihi `max_entry_drift_r`, atau spread melewati `max_spread_to_sl`.
- **Fallback `risk_cap_usc` (`sal_trade/engine.py`)**: `capture_signal()` mengisi `risk_cap_usc` dari `dynamic_risk_cap()` / `available_budget_usc` meskipun `lot_sizing` belum terhitung (misal pada penolakan AI).
- **Sinkronisasi Telegram & Dashboard (`sal_trade/telegram_bot.py`, `dashboard/`)**: `send_daily_report()` menambahkan ringkasan `Keputusan Entry Terpadu` dari `read_decision_report()`; dashboard menampilkan kartu ke-4 **`Keputusan Entry (Terpadu)`** (`#live-decisions-summary`).
- **Matriks stres 4 sel & jadwal harian VPS (`sal_trade/replay.py`, `scripts/shadow_portfolios.py`, `scripts/research_walkforward.py`, `deploy/`)**:
  - `replay_portfolio()` menghitung `weekday_active_hours`, `weekend_active_hours`, `weekday_fills_per_100h`, `weekend_fills_per_100h`, dan `by_session` (`ASIAN`, `LONDON`, `LONDON_NY_OVERLAP`, `NEW_YORK`, `PACIFIC_TRANSITION`).
  - `shadow_portfolios.py` menambah `--ai-decisions` (JSON / `signal_decisions.csv`), `--fetch-and-run --days N` (ekspor M1 tertutup inkremental + fallback `OBSERVED_COST_PROFILE`), matriks stres 4 sel (`base_10x_0m`, `cost_15x_0m`, `delay_10x_1m`, `stress_15x_1m`), serta gerbang `cost_15x_ok` dan `delay_1m_ok`.
  - Unit systemd `sal-trade-shadow-portfolios@.service` (`Nice=10`, `CPUQuota=80%`) + `.timer` (`01:15:00 UTC`, harian) dan `deploy/run-shadow-portfolios.sh` mengotomatiskan pengumpulan bukti 6–8 minggu secara read-only. `replay_portfolio()` memakai pre-index dict dan cache `tf_cache`/`setup_cache` lintas 28 eksekusi (dengan log progres per sel), serta `_SharedMT5Session` menjaga satu sesi IPC MT5 read-only tunggal saat ekspor inkremental 10 simbol.

## Pengujian Lokal
- `tests/test_audit_plan_20261220.py` memverifikasi seluruh kasus penerimaan P0–P3 (termasuk persistensi restart, lintas tengah malam WIB, retry idempoten, posisi tanpa SL, status histori `partial`, perubahan volume/tick basi pada review berkala, `revalidate_late_signals`, `send_daily_report`, matriks 4 sel, dan loader CSV `--ai-decisions`) serta mereplay 1.582 `decision_id` ekstrak audit (`1.555` final, `17` data-wait, `10` pending, `44` executed, `0` `SETUP_READY`).
- `research_reports/audit_plan_20261220/probes.py` mengonfirmasi seluruh probe kegagalan sebelumnya sudah teratasi.
