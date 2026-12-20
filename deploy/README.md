# Operasi Sal-Trade di VPS Ubuntu

Lihat [audit entry 18 Desember 2026](audit-entry-2026-12-18.md) untuk hasil pemeriksaan VPS sebelum retest berjalan.
Lihat [uji perak dan AI retest](audit-commodity-ai-2026-12-18.md) untuk hasil uji awal perak dan AI retest.
Lihat [audit aktivasi AI baru di live M15 & skrining kandidat](audit-live-m15-ai-2026-12-18.md) untuk rilis produksi aktif M15 + AI baru serta perluasan shadow multi-simbol.
Lihat [implementasi audit plan 20 Desember 2026 (P0–P3)](audit-p0-p3-implementation-2026-12-20.md) untuk hardening keselamatan P0, penyatuan telemetri/dashboard P1, comparator portofolio shadow P2, dan hook Tier-A P3 (nonaktif di live).

## Layanan

| Unit systemd | Peran |
|---|---|
| `mt5-display.service` | Display virtual untuk terminal MT5 |
| `mt5-terminal.service` | Terminal broker di Wine |
| `sal-trade-bot.service` | Bot produksi, Telegram, dan pengelolaan posisi |
| `sal-trade-dashboard.service` | Dashboard yang membaca telemetri produksi |
| `sal-trade-shadow@ubuntu.service` | Pembanding teknikal M15 dan retest M5, plus skrining multi-kandidat non-watched (`XAGUSDc`, `US30c`, `US500c`, `USTECc`, `AUDUSDc`, `USDCADc`, `EURJPYc`, `GBPJPYc`) |
| `sal-trade-shadow-portfolios@ubuntu.timer` / `.service` | Evaluasi harian *read-only* 7 portofolio shadow P2/P3 (`01:15:00 UTC`, `Type=oneshot`) melalui [`run-shadow-portfolios.sh`](run-shadow-portfolios.sh) → `~/.local/share/sal-trade-shadow/portfolio_reports/latest/` |

Shadow membaca candle dan quote dari terminal yang sama memakai Python di Wine. Shadow memakai log dan lock sendiri. Ia tidak membuat order, mengirim pesan Telegram, atau memanggil NusaGate. Jangan salin token, kata sandi, atau state produksi ke folder shadow.

## 1. Tes sebelum deploy

Jalankan `TEST_BOT.bat nopause`, `python -B -X utf8 tests/test_math_audit.py`, dan `npm --prefix dashboard test` dari root repo. Gunakan `python run_bot.py --check-config` untuk audit konfigurasi dan `python scripts/diagnose_mt5_runtime.py --connect` melalui Wine untuk mengecek akun, biaya dan quote. Untuk Telegram, `python3 scripts/diagnose_mt5_telegram.py` dari checkout produksi memeriksa token dan chat dengan TLS.

## 2. Deploy shadow

Buat arsip dari commit yang sudah dites dengan `git archive --format=tar.gz -o sal-trade-release.tar.gz COMMIT`. Salin arsip ke home VPS dengan SCP. Di VPS, jalankan dari akun `ubuntu`.

```bash
base="$HOME/.local/share/sal-trade-shadow"
release="$base/releases/COMMIT"
install -d -m 700 "$release" "$base/data"
tar -xzf "$HOME/sal-trade-release.tar.gz" -C "$release"
(cd "$release" && bash deploy/run-shadow.sh --commodity-candidate XAGUSDc US30c US500c USTECc AUDUSDc USDCADc EURJPYc GBPJPYc)
ln -sfn "$release" "$base/current"
sudo install -m 644 "$release/deploy/sal-trade-shadow@.service" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable sal-trade-shadow@ubuntu.service
sudo systemctl restart sal-trade-shadow@ubuntu.service
systemctl status sal-trade-shadow@ubuntu.service --no-pager
journalctl -u sal-trade-shadow@ubuntu.service -n 30 --no-pager
```

Ganti `COMMIT` dengan hash rilis. Untuk VPS ini, launcher memakai `~/.wine-mt5`, display `:99` dan Python 3.12 di Wine. Jalankan smoke test ke direktori data sementara melalui `SAL_TRADE_SHADOW_DATA` ketika layanan shadow sedang berjalan agar tidak berebut lock. Simpan data runtime di `~/.local/share/sal-trade-shadow/data`. Untuk rollback, arahkan `current` ke rilis sebelumnya, pasang ulang unit dari rilis tersebut, jalankan `systemctl daemon-reload`, lalu restart instance shadow. Produksi dapat diperiksa terpisah dengan `systemctl status sal-trade-bot`.

## 2b. Deploy evaluasi harian multi-portofolio shadow (P2/P3)

Pasang unit oneshot dan timer harian dari rilis yang sama (`current`):

```bash
sudo install -m 644 "$release/deploy/sal-trade-shadow-portfolios@.service" /etc/systemd/system/
sudo install -m 644 "$release/deploy/sal-trade-shadow-portfolios@.timer" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now sal-trade-shadow-portfolios@ubuntu.timer
systemctl list-timers 'sal-trade-shadow-portfolios@*' --no-pager
```

Untuk uji satu kali segera tanpa menunggu jadwal `01:15 UTC`: `sudo systemctl start sal-trade-shadow-portfolios@ubuntu.service`. Hasil tersimpan di `~/.local/share/sal-trade-shadow/portfolio_reports/latest/{portfolio_summary.csv,portfolio_report.json}` (read-only, tanpa `order_send`, Telegram, atau panggilan AI berbayar).

## 3. Membaca hasil dan status entry

- Periksa jurnal shadow untuk `WAIT_RETEST`, `HTF_MISMATCH`, dan `RETEST_DATA`. Ketiganya menunjukkan alasan berbeda saat belum ada pemicu M5.
- Bandingkan `m15_signals.csv` dan `retest_signals.csv` setelah beberapa sesi dengan simbol dan jam yang sama. Bandingkan jumlah setup dan hasil 240 menit di berkas `*_outcomes.csv`. Spread memakai quote saat scan, dan hasil ini belum termasuk keputusan AI, batas lot/portofolio, komisi, trailing atau dampak order riil.
- Kandidat non-watched (seperti `XAGUSDc`, `US30c`, `US500c`, `USTECc`, dan FX majors/crosses) memakai aturan M15 dan dicatat terpisah di `commodity_m15_checks.csv` sepanjang bar M15 aktif (memakai `OBSERVED_COST_PROFILE["default"]` bila belum ada profil biaya khusus). Setiap setup mencatat risiko lot minimum dari kalkulator MT5, ekuitas, RR setelah cadangan biaya, dan alasan saat tertahan. Jurnal `commodity_m15_signals.csv` dan `commodity_m15_outcomes.csv` hanya menerima setup yang lolos batas risiko minimum dan kapasitas saat diamati.
- Cek `~/sal-trade/sal_trade/signal_decisions.csv` untuk penyebab entry produksi. Kelompokkan per `decision_id` dan gunakan keputusan terakhir untuk menghindari penghitungan berulang saat AI masih diproses. Gunakan baris `ENTRY` dari `trade_snapshots.csv` untuk menghitung entry riil.
- `PRICE_DRIFT` berarti harga telah bergeser di luar batas yang diizinkan dan preflight membatalkan entry sebagai `REJECTED_PREFLIGHT`, sehingga peluang yang kedaluwarsa tidak memicu jeda kegagalan broker.
- Cek `ai_call_budget.json` untuk jumlah panggilan dan biaya tercatat. Profil produksi memakai batas **Rp150 per hari UTC** (`max_daily_cost_idr: 150.0`). Cache makro menyertakan `time` dan `setup_type` agar keputusan dari candle M15 sebelumnya tidak terbawa ulang. Cocokkan pemakaian aktual di NusaGate dan perhitungkan klien lain yang memakai kunci API sama.
- `~/logs/bot.log`, `error.log`, serta `journalctl -u sal-trade-bot` memberi konteks restart layanan, jaringan, dan Telegram. Telegram hanya menerima perintah dan tombol dari chat dan pemilik yang dikonfigurasi. Konfirmasi reset penuh pada rilis kandidat berlaku dua menit dan hanya sekali.

## 4. Pergantian produksi

Untuk pergantian ke rilis baru, ambil backup kode dan config produksi. Pertahankan `secrets.json`, `costs.local.json`, jurnal order, log transaksi dan state risiko di checkout produksi. Periksa apakah ada order pending di jurnal atau posisi yang perlu dikelola. Deploy kode dan restart hanya `sal-trade-bot.service`, lalu pastikan posisi terbuka terbaca, biaya aktif untuk seluruh simbol dan Telegram merespons. Jika runtime gagal, kembalikan kode/config dari backup, restart, dan gunakan state transaksi terkini untuk rekonsiliasi.

Perubahan `auto_execution` memengaruhi kemampuan bot produksi membuka posisi riil. Tes dan shadow membaca pasar dengan entry riil tetap di bawah kendali profil produksi.
