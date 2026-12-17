# `dashboard/` · Web Dashboard Audit Sal-Trade

> **WAJIB BACA TERLEBIH DAHULU** sebelum mengubah UI, rute login, atau deployment dashboard.

Aplikasi Node.js ringan **tanpa dependensi npm eksternal** untuk memantau statistik kinerja trading dari file ekspor `trade_snapshots.csv` secara aman di browser.

## Fitur Utama
- **Autentikasi & Sesi (`api/dashboard.js`):** proteksi `DASHBOARD_PASSWORD` (*timing-safe* SHA-256) dengan cookie **`sal_trade_session`** bertanda HMAC-SHA256 (`HttpOnly; SameSite=Strict`; fail-closed `HTTP 503` bila env var belum diatur).
- **Proteksi CSRF & Live Endpoint (`local.mjs`):** validasi ketat `Origin` + `sec-fetch-site`, penerjemahan `X-Forwarded-Proto` & `Host` di belakang Nginx, `GET /api/live-telemetry` (terautentikasi cookie) untuk membaca `trade_snapshots.csv`, `risk_state.json`, & `ai_call_budget.json` langsung di VPS, serta `Content-Security-Policy` & `Cache-Control: no-store`.
- **Analisa Live & CSV Client-Side (`public/telemetry.js`, `public/dashboard.js`):** parse 59 kolom `trade_snapshots.csv` di browser untuk menampilkan posisi aktif, Daily Profit Lock, biaya AI harian (`Rp / Rp 500`), Win Rate, Net PnL (USC & IDR), Profit Factor, Max Drawdown, Rata-rata R-multiple, grafik ekuitas Canvas, serta auto-refresh 30 detik.

## Pengujian & Menjalankan
```bash
npm --prefix dashboard test
PORT=3000 DASHBOARD_PASSWORD=cal123 DASHBOARD_SESSION_SECRET="<min-32-chars>" node dashboard/local.mjs
```
