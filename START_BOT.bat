@echo off
cd /d "%~dp0"
title Sal-Trade MT5 Autonomous Bridge (VPS 24/7)
color 0A

:: Disable QuickEdit mode to prevent accidental terminal freezing
reg add HKCU\Console /v QuickEdit /t REG_DWORD /d 0 /f >nul 2>&1

echo =========================================================
echo    SAL-TRADE MT5 AUTONOMOUS BRIDGE - VPS RUNNER
echo =========================================================
echo Akun, strategi, mode eksekusi, dan batas risiko mengikuti konfigurasi bot.
echo Pengaturan aktif ditampilkan pada pesan pembuka Telegram.
echo =========================================================
echo.
echo Pastikan terminal MetaTrader 5 sudah login dan tombol 'Algo Trading' AKTIF (Hijau)!
echo.

echo Memulai Sal-Trade MT5 Engine...
echo.

if not exist "sal_trade\costs.local.json" (
    echo [KONFIGURASI] Menginisialisasi cadangan biaya lokal terukur Exness Cent...
    python scripts/configure_mt5_costs.py --profile observed
    if errorlevel 1 (
        echo [KONFIGURASI] Gagal menginisialisasi costs.local.json.
        pause
        exit /b 2
    )
)

python scripts/configure_mt5_telegram.py --migrate-from-git
if errorlevel 1 (
    echo [KONFIGURASI] Migrasi otomatis belum berhasil.
    echo Jalankan: python scripts/configure_mt5_telegram.py
    pause
    exit /b 2
)

python run_bot.py --check-config
if errorlevel 1 (
    echo [KONFIGURASI] Lengkapi kredensial Telegram pada mesin ini terlebih dahulu.
    echo Jalankan: python scripts/configure_mt5_telegram.py
    echo Migrasi instalasi lama: python scripts/configure_mt5_telegram.py --migrate-from-git
    pause
    exit /b 2
)

:LOOP
echo [%date% %time%] Engine aktif berjalan...
python run_bot.py
if errorlevel 2 exit /b 2
echo.
echo [PERINGATAN] Engine terhenti atau crash! Me-restart otomatis dalam 5 detik...
timeout /t 5 /nobreak >nul
goto LOOP
