@echo off
setlocal
cd /d "%~dp0"
title Test Offline Sal-Trade MT5 Bridge
color 0B

echo =========================================================
echo       TEST SUITE REGRESI OFFLINE SAL-TRADE MT5
echo =========================================================
echo.
set "RUN_MT5_INTEGRATION="
python -B -X utf8 -m unittest tests.test_mt5_tls tests.test_mt5_credentials tests.test_mt5_entry_execution tests.test_mt5_safety_recovery tests.test_mt5_bridge tests.test_telegram_remote_audit tests.test_mt5_strategy_formulas tests.test_mt5_daily_risk tests.test_mt5_broker_costs tests.test_mt5_risk_reporting tests.test_mt5_daily_baseline tests.test_mt5_cost_setup tests.test_mt5_cost_estimation tests.test_mt5_swap_reserves tests.test_mt5_replay tests.test_mt5_candle_export tests.test_mt5_launch_readiness tests.test_mt5_advanced_execution tests.test_mt5_adversarial_debate tests.test_mt5_volume_confirmation tests.test_mt5_risk_tier_sizing tests.test_mt5_symbol_probation tests.test_mt5_top_down_bounce tests.test_mt5_pilar1_telemetry tests.test_mt5_pilar2_telemetry tests.test_mt5_pilar3_telemetry tests.test_mt5_audit_fixes tests.test_research_walkforward tests.test_mt5_v322_features tests.test_mt5_signal_features tests.test_mt5_v324_improvements tests.test_mt5_v330_audit_fixes tests.test_mt5_v400_swing_donchian tests.test_mt5_v410_freqtrade_adoption tests.test_mt5_v500_quant_trend tests.test_mt5_operator_reports tests.test_mt5_quant_data -v
set "TEST_EXIT=%ERRORLEVEL%"
echo.
echo =========================================================
echo Tes offline memeriksa logika. Verifikasi koneksi MT5 secara terpisah.
echo =========================================================
echo.
if /i not "%~1"=="nopause" pause
exit /b %TEST_EXIT%
