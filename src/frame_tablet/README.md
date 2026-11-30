# PANDUAN PENGGUNAAN: FRAME TABLET EDITION (ANDROID)

Aplikasi stasiun kerja kuantitatif XAU/USD M30 mandiri (*standalone*) khusus tablet Android, 100% lokal tanpa server backend, siap dikirim langsung via WhatsApp.

---

## 1. Lokasi File APK
File aplikasi yang sudah siap dikirim dan diinstall:
- **Lokasi File**: `c:\Ngoding\xau_deep_sniper\FRAME_Tablet_Edition.apk`
- **Ukuran File**: **3.17 MB** (Sangat ringan, terkirim di WhatsApp dalam 1 detik)
- **Tanda Tangan Keamanan**: Terverifikasi Signature Scheme v1, v2, dan v3 (kompatibel dari Android 8 hingga Android 14+).

---

## 2. Cara Mengirim & Memasang di Tablet Android

### Langkah 1: Kirim via WhatsApp
1. Di komputer/laptop, buka WhatsApp Web atau WhatsApp Desktop.
2. Lampirkan dokumen: pilih file `FRAME_Tablet_Edition.apk`.
3. Kirim ke nomor WhatsApp yang terpasang di tablet Anda.

### Langkah 2: Instalasi di Tablet
1. Di tablet Android Anda, buka chat WhatsApp dan ketuk file `FRAME_Tablet_Edition.apk`.
2. Jika muncul peringatan *"Demi keamanan, ponsel Anda tidak diizinkan menginstal aplikasi tidak dikenal dari sumber ini"*:
   - Ketuk **Setelan (Settings)**.
   - Aktifkan tombol **Izinkan dari sumber ini (Allow from this source)** untuk WhatsApp.
3. Ketuk **Instal (Install)**.
4. Setelah selesai, ikon aplikasi **FRAME Tablet** akan muncul di layar utama tablet Anda.

---

## 3. Fitur Utama di Tablet

### A. Stasiun 1: Chart Real-Time (Candlestick M30)
- **Visualisasi Lilin Emas**: Tampilan bertema gelap dengan lilin emas (*Gold & Dark Slate*).
- **Panduan Masuk Posisi (Sniper Entry Advisor)**:
  - Aktif otomatis saat AI memiliki keyakinan arah $\ge 60\%$.
  - **Area Masuk Terbaik (Kotak Shaded Dinamis)**: Hijau untuk Area Beli, Merah untuk Area Jual.
  - Garis harga di chart:
    - Garis Kuning Solid: **HARGA MASUK**
    - Garis Merah Putus-putus: **BATAS RUGI (SL)**
    - Garis Hijau Putus-putus: **TARGET UNTUNG (TP)**
- **Kartu Panduan Bawah (Bottom HUD)**:
  - Dirancang ergonomis untuk sentuhan ibu jari saat memegang tablet dalam posisi landscape.
  - Bahasa sangat mudah dipahami trader pemula (bahkan yang baru trading 1 minggu):
    - *"Tunggu Harga Turun ke Area Masuk ($... - $...)"*
    - *"Bisa Masuk Sekarang (Harga Sudah di Area Bagus)"*
- **Kontrol Lilin**: Tombol `< Lilin Lalu`, `Lilin Maju >`, dan `Terkini` untuk memeriksa analisa lilin sebelumnya.

### B. Stasiun 2: Simulasi Audit (Causal Backtest)
- **1-Ketukan Simulasi**:
  - Pilihan Periode Cepat: `2026 (Berjalan)`, `2025 (1 Tahun)`, `2024 (1 Tahun)`, `2023-2026 (Multi-Tahun)`.
  - Pilihan Modal Awal: `$250`, `$500`, `$1,000`, `$2,500`, `$5,000`, `$10,000`.
  - Pilihan Ukuran Lot: `Dinamis (Compounding)` atau `Tetap (0.01L)`.
- **Hasil Instan (< 30 Milidetik)**:
  - Total Transaksi, Tingkat Kemenangan (*Win Rate*), Laba Bersih (*Net Profit*), Faktor Keuntungan (*Profit Factor*), dan Penurunan Terbesar (*Max Drawdown*).
  - Grafik Kurva Pertumbuhan Modal interaktif (*Equity Growth Curve*).
  - Jurnal Transaksi Historis lengkap dengan alasan keluar posisi (*Stop Loss*, *Target Untung*, atau *Bebas Risiko Akhir Pekan*).

---

## 4. Cara Update Data di Masa Depan
Jika Anda ingin memperbarui data lilin atau model AI di masa depan:
1. Jalankan `python scripts/export_tablet_data.py` (mengekspor data terbaru).
2. Jalankan `python scripts/build_tablet_apk.py` (otomatis merakit dan menandatangani APK baru).
3. File `FRAME_Tablet_Edition.apk` akan langsung terbarui dan siap dikirim kembali via WhatsApp.

