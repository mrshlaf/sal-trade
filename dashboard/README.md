# `dashboard/` · Web Dashboard Audit Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum mengubah UI, rute login, atau deployment dashboard.

Aplikasi Node.js ringan **tanpa dependensi npm eksternal** untuk memantau statistik kinerja trading dari file ekspor `trade_snapshots.csv` secara aman di browser.

## Fitur Utama
- **Autentikasi & Sesi (`api/dashboard.js`):** proteksi `DASHBOARD_PASSWORD` (*timing-safe* SHA-256) dengan cookie **`sal_trade_session`** bertanda HMAC-SHA256 (`HttpOnly; SameSite=Strict`; fail-closed `HTTP 503` bila env var belum diatur).
- **Proteksi CSRF & Proxy (`local.mjs`):** validasi ketat `Origin` + `sec-fetch-site`, penerjemahan `X-Forwarded-Proto` & `Host` di belakang Nginx, serta `Content-Security-Policy` & `Cache-Control: no-store`.
- **Analisa CSV Client-Side (`public/telemetry.js`, `public/dashboard.js`):** parse 59 kolom `trade_snapshots.csv` di browser untuk menampilkan Win Rate, Net PnL (USC & IDR), Profit Factor, Max Drawdown, Rata-rata R-multiple, grafik ekuitas SVG, serta filter simbol/arah/tanggal.

## Pengujian & Menjalankan
```bash
npm --prefix dashboard test
PORT=3000 DASHBOARD_PASSWORD=cal123 DASHBOARD_SESSION_SECRET="<min-32-chars>" node dashboard/local.mjs
```
