# Audit entry VPS 18 Desember 2026

Snapshot diperiksa sekitar 17.25 WIB. Data keputusan yang tersedia bermula pada 16 Desember pukul 21.30 WIB. Checkout produksi memakai Quant Trend M15 pada commit `9c0ada6`. Retest M5 pada rilis ini diuji melalui layanan shadow.

| Temuan dalam 24 jam hingga snapshot | Jumlah |
|---|---:|
| Entry riil tercatat | 18 |
| RVOL di bawah minimum | 249 |
| Pasar sideways | 217 |
| Skor AI di bawah ambang 72 | 44 |
| AI menolak setup | 8 |
| Entry tertahan batas kelompok simbol | 12 |
| Harga bergeser melebihi batas 0,35R | 3 |

Keputusan dihitung dari baris terakhir untuk satu siklus per simbol dan candle bila ID tersedia. Baris tanpa ID dikelompokkan per simbol, jam dan alasan. Entry riil berasal dari 18 baris ENTRY pada telemetri. Dalam enam jam terakhir ada tiga entry, yaitu dua USDJPYc dan satu EURUSDc. Log tidak menunjukkan batas rugi harian aktif atau anggaran AI habis pada snapshot.

Dalam 24 jam, 48 keputusan dengan respons AI langsung yang tercatat memiliki median latensi 2,67 detik dan maksimum 10,71 detik. Sebagian keputusan lain memakai cache makro M15. Log yang lebih lama memuat timeout dan respons kosong karena batas panjang. Rilis retest mengikat konfirmasi AI ke candle pemicu dan menolak hasil tanpa kualitas A/B eksplisit. Penghitung AI mencatat 27 panggilan dengan biaya Rp29 untuk hari UTC yang sedang berjalan.

Pemeriksaan baca saja MT5 berhasil untuk delapan simbol. Akun cocok, quote segar, profil biaya tersedia, dan izin trading aktif. Pemeriksaan Telegram melalui TLS berhasil untuk identitas bot dan chat tujuan. Log sebelumnya memuat satu kegagalan pengiriman karena chat tidak ditemukan dan gangguan polling HTTP 429/502. Tes reset dan penutupan posisi memakai simulasi.

Filter retest ditambahkan untuk menunggu area entry yang diuji dalam riset. Karena filter ini menambah syarat, jumlah entry dapat berkurang. Pengamatan VPS memerlukan beberapa sesi untuk membandingkan dua profil. Lihat [runbook](README.md) untuk lokasi log dan cara membaca hasil.

## Verifikasi rilis di VPS

Rilis `f921e52` dipasang sebagai `sal-trade-shadow@ubuntu.service` sekitar pukul 17.30 WIB dan terverifikasi aktif serta otomatis mulai saat boot. Bot produksi, terminal MT5 dan dashboard tetap aktif. Jurnal shadow sudah menulis satu sinyal BTCUSDc SELL untuk masing-masing profil. Produksi menolak setup BTCUSDc pada periode yang sama karena skor AI 62. Skor tersebut berasal dari profil M15 produksi. Shadow belum menilai setup dengan AI.

Suite offline menjalankan 582 tes dengan 575 lulus dan 7 integrasi dilewati. Empat tes dashboard dan audit matematika lulus. Lima tes MT5 kemudian lulus di VPS melalui Wine. Tes langsung memeriksa koneksi dan akun, format candle, spesifikasi kontrak dan kalkulasi risiko, jam buka simbol, serta validasi parameter order melalui `order_check`. Tes tidak mengirim order. Wine mengeluarkan peringatan kompatibilitas untuk parameter Pandas `inplace`. Feed tetap mengembalikan candle yang valid saat pemeriksaan.
