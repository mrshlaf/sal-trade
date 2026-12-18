# Uji perak dan AI retest 18 Desember 2026

## Komoditas

Di terminal akun Cent, simbol komoditas yang ditemukan adalah UKOILc, USOILc, XAUUSDc dan XAGUSDc. Tiga yang pertama sudah dipantau di produksi. XAGUSDc dipilih untuk uji M15 terpisah dan memakai kelompok logam yang sama dengan emas.

Rilis `aea8aea` aktif di `sal-trade-shadow@ubuntu.service` sejak sekitar 17.45 WIB. Sinyal perak pada scan pertama tertahan oleh RVOL. Uji baca saja dengan harga saat diperiksa memberi estimasi risiko **14,95 USC** pada BUY 0,01 lot dengan SL 2 ATR, termasuk cadangan biaya. Batas uji 1,5% ekuitas saat itu **12,68 USC**, sehingga preflight mencatat `MIN_LOT_OVER_TARGET` pada probe tersebut. Risiko lot minimum dapat berubah bersama volatilitas, spread, dan ekuitas.

Produksi tetap memakai M15 pada `9c0ada6` dengan delapan simbol. Shadow terus membaca dua profil lama di delapan simbol tersebut. Uji perak memiliki log terpisah. Referensi hasil shadow memakai harga dan spread pada scan serta horizon hasil 240 menit. Walaupun keputusan lot sudah memakai cadangan biaya, hasil R dihitung dari harga. Sampel yang lolos belum cukup untuk menyimpulkan kontribusi perak terhadap laba portofolio.

## AI

Uji satu setup retest BTCUSDc SELL pada 17.30 WIB memakai candle yang sudah tertutup pada waktu itu dan spread yang tersimpan dari shadow. Dua panggilan terpisah ke DeepSeek V4.1 Flash memakai data setup yang sama. Tes memakai penghitung sementara yang terpisah dari anggaran bot.

| Prompt | Keputusan | Skor | Alasan utama | Biaya tercatat gateway |
|---|---|---:|---|---:|
| Lama | Tolak | 66 | ADX lemah dan RSI jenuh jual | Rp2 |
| Retest baru | Tolak | 38 | Wick terlalu dangkal untuk menguatkan reaksi M5 | Rp2 |

Respons baru memberi alasan yang lebih spesifik pada pemicu yang ingin diuji. Skor yang lebih rendah menggambarkan perubahan penilaian untuk satu kasus. Efek pada persetujuan dan PnL masih perlu diukur dari banyak setup. Tidak ada order uji. Shadow rutin tetap tanpa panggilan AI.

Profil kandidat memakai ambang Rp80 per hari UTC berdasarkan saldo Rp16.171,66 yang dilaporkan. Pada 183 hari dengan Rp80 per hari, perkiraan pengeluaran Rp14.640 sebelum klien lain dan kelebihan dari permintaan paralel. Tab Kemarin pada contoh Activity menunjukkan Rp39,90 untuk satu hari. Rp151,34 adalah total rentang yang ditampilkan. Ambang kandidat hanya berlaku ketika profil itu memanggil AI, dan belum diaktifkan pada bot produksi.

## Verifikasi

Suite offline menjalankan 584 tes, dengan 577 lulus dan tujuh tes integrasi dilewati. Empat tes dashboard lulus. Tes baru mencakup penolakan lot yang melebihi batas, penolakan saat kelompok logam penuh, pencatatan kandidat yang layak, dan alasan wajib untuk konfirmasi AI. Jurnal VPS mengonfirmasi bahwa proses produksi terus berjalan selama restart shadow.
