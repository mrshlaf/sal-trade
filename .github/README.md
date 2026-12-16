# `.github/` · CI Offline Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum mengubah workflow CI.

[`workflows/ci.yml`](workflows/ci.yml) menjalankan verifikasi otomatis pada setiap `push` / `pull_request` ke `main` di runner `windows-latest`:
1. Instalasi dependensi `requirements-mt5.txt`.
2. Seluruh suite tes offline via `TEST_BOT.bat nopause`.
3. Tes Web Dashboard via `npm --prefix dashboard test`.
4. Validasi profil biaya Exness Cent via `scripts/configure_mt5_costs.py --profile observed` & `--check`.
