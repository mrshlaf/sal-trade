# `tests/` · Suite Tes Regresi & Audit Offline Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum menambah tes, mengubah mock, atau menjalankan pengujian di folder ini.

Runner offline menemukan modul `test_*.py` secara otomatis. Perintah uji tidak memerlukan order nyata atau pesan Telegram.

## Kelompok Pengujian
- **Retest M5** — `test_mt5_retest.py` menguji arah H4/M30, waktu candle, validasi ulang M15, kedaluwarsa, AI, risiko, replay, Telegram dan pencatatan shadow.
- **Keamanan, TLS & Kredensial:** `test_mt5_tls.py`, `test_mt5_credentials.py`, `test_mt5_launch_readiness.py`
- **Biaya, Baseline & Risk Guardian:** `test_mt5_broker_costs.py`, `test_mt5_cost_setup.py`, `test_mt5_cost_estimation.py`, `test_mt5_swap_reserves.py`, `test_mt5_daily_baseline.py`, `test_mt5_daily_risk.py`, `test_mt5_risk_reporting.py`, `test_mt5_safety_recovery.py`
- **Eksekusi Order & Anti-Duplikat:** `test_mt5_entry_execution.py`, `test_mt5_advanced_execution.py`, `test_mt5_audit_fixes.py`
- **Strategi Quant Trend, 2-Tier AI & Guardrails:** `test_mt5_v500_quant_trend.py`, `test_mt5_quant_data.py`, `test_mt5_v410_freqtrade_adoption.py`, `test_mt5_v400_swing_donchian.py`, `test_mt5_v330_audit_fixes.py`, `test_mt5_v324_improvements.py`, `test_mt5_strategy_formulas.py`, `test_mt5_risk_tier_sizing.py`, `test_mt5_top_down_bounce.py`, `test_mt5_adversarial_debate.py`, `test_mt5_volume_confirmation.py`, `test_mt5_symbol_probation.py`
- **Telegram, Telemetri & Laporan:** `test_mt5_bridge.py`, `test_telegram_remote_audit.py`, `test_mt5_pilar1/2/3_telemetry.py`, `test_mt5_signal_features.py`, `test_mt5_v322_features.py`, `test_mt5_operator_reports.py`
- **Riset & Invarian Matematis:** `test_mt5_replay.py`, `test_mt5_candle_export.py`, `test_research_walkforward.py`, `test_math_audit.py`

## Cara Menjalankan
```bat
TEST_BOT.bat nopause
python -B -X utf8 -m unittest tests.test_mt5_v500_quant_trend -v
python -B -X utf8 tests/test_math_audit.py
```
