@echo off
setlocal
cd /d "%~dp0"
title Update Sal-Trade MT5 Bridge
color 0E

echo =========================================================
echo    UPDATE AMAN SAL-TRADE MT5 (git pull + tes + cek config)
echo =========================================================
echo Hentikan dulu START_BOT.bat (tutup jendelanya) sebelum update.
echo.

set "STAMP="
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
if not defined STAMP goto :backup_failed
set "BACKUP=backups\%STAMP%"
mkdir "%BACKUP%" >nul 2>&1
if errorlevel 1 goto :backup_failed
for %%f in (trade_snapshots.csv signal_decisions.csv signal_features.csv signal_outcomes.csv shadow_pending.json report_state.json costs.local.json config.json secrets.json daily_baselines.json risk_state.json telemetry_state.json probation_state.json entry_journal.json ai_call_budget.json) do (
    if exist "sal_trade\%%f" (
        copy /y "sal_trade\%%f" "%BACKUP%\" >nul
        if errorlevel 1 goto :backup_failed
    )
)
if exist "error.log" (
    copy /y "error.log" "%BACKUP%\" >nul
    if errorlevel 1 goto :backup_failed
)
echo [1/4] Backup data runtime ke %BACKUP%

echo [2/4] Mengambil update dari GitHub...
git pull --ff-only origin main
if errorlevel 1 (
    echo.
    echo [GAGAL] git pull tidak bisa fast-forward. Biasanya karena ada file yang diubah manual di VPS.
    echo Lihat daftar file:  git status
    echo Data kamu aman di %BACKUP%. Tidak ada file yang dihapus atau ditimpa.
    pause
    exit /b 1
)

echo [3/4] Menjalankan tes offline...
call TEST_BOT.bat nopause
if errorlevel 1 (
    echo.
    echo [GAGAL] Ada tes yang gagal. Jangan jalankan bot dulu; kirim output di atas.
    pause
    exit /b 1
)

echo [4/4] Cek konfigurasi...
python run_bot.py --check-config
if errorlevel 1 (
    echo [GAGAL] Konfigurasi belum lengkap. Lihat pesan di atas.
    pause
    exit /b 1
)

echo.
echo =========================================================
echo UPDATE SELESAI DAN AMAN. Jalankan START_BOT.bat
echo =========================================================
pause
exit /b 0

:backup_failed
echo [GAGAL] Backup konfigurasi atau data runtime gagal. Git pull dibatalkan.
pause
exit /b 1
