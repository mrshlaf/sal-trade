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
python -B -X utf8 -m unittest discover -s tests -t . -p "test_*.py" -v
set "TEST_EXIT=%ERRORLEVEL%"
echo.
echo =========================================================
echo Tes offline memeriksa logika. Verifikasi koneksi MT5 secara terpisah.
echo =========================================================
echo.
if /i not "%~1"=="nopause" pause
exit /b %TEST_EXIT%
