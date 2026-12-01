<div align="center">

<img src="assets/LOGO_UTAMA.jpg" alt="FRAME — Flowdev Recurrent Algorithmic Trade Engine" width="520" />

# FRAME (FLOWDEV RECURENT ALGORITMIC TRADE ENGINE)

**Aplikasi Desktop Trading & Riset AI (Dual-Model Deep Learning) untuk Emas XAU/USD (Timeframe 30 Menit)**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MOMENT](https://img.shields.io/badge/Model%201-MOMENT--1--large%20%2B%20LoRA-0F172A?style=flat-square)
![Mamba](https://img.shields.io/badge/Model%202-Micro--BiMamba4TS-00BFA5?style=flat-square)
![UI](https://img.shields.io/badge/Desktop-PySide6%20Cockpit-41CD52?style=flat-square&logo=qt&logoColor=white)

</div>

**FRAME** adalah aplikasi desktop untuk meriset sekaligus menjalankan strategi trading otomatis **XAU/USD (Gold)** pada grafik **30 menit (M30)** dengan bantuan **dua model AI yang saling melengkapi**:

1. **Model 1 — `MOMENT-1-large + LoRA` (*Penentu Arah*):** Membaca pola tren besar dari 64 candle terakhir untuk memutuskan peluang **`BUY`**, **`SELL`**, atau diam (**`HOLD`**).
2. **Model 2 — `Micro-BiMamba4TS` (*Pencegah Jebakan*):** Memeriksa apakah dorongan harga bar terbaru hanyalah pancingan palsu (*bull/bear trap*). Jika berisiko berbalik arah, sinyal dibatalkan.

> **Singkatnya (10 Detik Paham):** Setiap candle M30 baru ditutup, input murni **15 fitur teknikal & struktur harga (*Scale-Free*)** diproses paralel oleh **`MOMENT-1-large + LoRA`** (mencari arah tren) dan **`Micro-BiMamba4TS SSM`** (mendeteksi jebakan balik arah). Jika keduanya sepakat aman, order masuk ke **MetaTrader 5** dengan pengawalan **OMS 4-Tahap**.

> [!WARNING]
> **DISCLAIMER & CATATAN PENTING**
> - **Status Masih Riset:** Proyek ini **belum lulus seluruh syarat produksi penuh** (lihat hasil audit di [Bab 6](#6-hasil-uji--3-syarat-kelulusan)).
> - **Bukan Nasihat Keuangan:** Semua sinyal AI, kode, dan hasil backtest hanya untuk riset/edukasi, bukan rekomendasi investasi.
> - **Wajib Coba di Akun Demo:** Trading emas berisiko tinggi dan hasil masa lalu tidak menjamin hasil masa depan. Selalu uji di **Akun Demo** terlebih dahulu.
> - **Keamanan Pribadi:** Segera ganti PIN/password bawaan dan simpan data rahasia (API, Telegram, Database) hanya di file `.env` lokal Anda.

---

### Navigasi Cepat
- **Gambaran & Tampilan:** [Flowchart Utama Sistem](#gambaran-utama-sistem-input--proses--output) · [Tampilan Aplikasi](#tampilan-aplikasi-desktop-cockpit)
- **Panduan Pakai:** [1. Cara Install & Syarat MT5](#1-cara-install--syarat-wajib) · [2. Cara Pakai Aplikasi](#2-cara-pakai-aplikasi-desktop-cockpit)
- **Cara Kerja AI & Hasil Uji:** [3. Pengolahan Data & Uji](#3-cara-menyiapkan-data--membagi-uji) · [4. Cara Kerja 2 Model AI](#4-cara-kerja-dua-model-ai) · [5. Cara Melatih Model](#5-cara-melatih-kedua-model) · [6. Hasil Uji & 3 Syarat Kelulusan](#6-hasil-uji--3-syarat-kelulusan) · [7. Alur Aplikasi ke Order MT5](#7-alur-aplikasi--aturan-order-ke-mt5)

---

## Gambaran Utama Sistem (Input → Proses → Output)

Flowchart pembuka ini merangkum bagaimana data pasar emas masuk ke **2 model AI berbeda tugas**, disaring keamanannya, lalu menghasilkan keputusan akhir: **Kirim Order ke MT5** atau **Tunggu (`HOLD`)**.

<div align="center">
  <img src="assets/pipeline_utama.png" alt="FRAME — Flowchart Utama Sistem (Input -> Proses -> Output)" width="940" />
</div>

---

## Tampilan Aplikasi (Desktop Cockpit)

<div align="center">
  <img src="assets/showcase.png" alt="FRAME Desktop Cockpit — Tab Live Trader & Panel Diagnosa AI" width="900" />
  <br />
  <sub><b>Tab <code>LIVE TRADER</code>:</b> Menampilkan grafik real-time MT5, pengaturan modal & batas risiko di kiri, serta panel pantauan probabilitas <code>MOMENT</code> dan skor jebakan <code>Mamba</code> di kanan.</sub>
</div>

---

# BAGIAN I — PANDUAN INSTALASI & PENGGUNAAN

## 1. Cara Install & Syarat Wajib

Untuk menyalakan aplikasi, Anda perlu menyiapkan Python di Windows. Jika ingin fitur auto-trade berjalan, aplikasi **wajib disambungkan ke MetaTrader 5**.

### 1.1 Syarat Sebelum Memulai
| Kebutuhan | Keterangan | Kenapa Wajib? |
| :--- | :--- | :--- |
| **Windows 10 / 11** | Sistem operasi utama | Launcher `.bat` dan library resmi `MetaTrader5` hanya berjalan di Windows. |
| **Python `3.11+`** | Teruji di versi `3.14.2` | Menjalankan seluruh mesin AI dan tampilan antarmuka PySide6. |
| **Disk `~3 GB` & Internet** | Untuk instalasi awal | Unduh awal model `AutonLab/MOMENT-1-large` + `google/flan-t5-large` (`~1.3 GB` cache HuggingFace, sekali unduh). |
| **MetaTrader 5 (MT5)** | **Wajib untuk Live Trading** | Harus terinstal, sudah login (**disarankan Akun Demo dulu**), simbol `XAUUSD` aktif, dan tombol **Algo Trading** menyala. Tanpa MT5 tersambung, order diblokir otomatis (*Strict MT5 Gate*) dan app hanya bisa dipakai untuk **Backtest**. |

### 1.2 Urutan Langkah Install
1. **Download proyek & buka foldernya di terminal PowerShell:**
   ```powershell
   git clone https://github.com/ALIFHAIKAL21/FRAME.git
   cd FRAME
   ```
2. **Buat ruang Python khusus bernama `.venv`:** *(Nama harus `.venv` karena [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) dan [`Install_FRAME.bat`](Install_FRAME.bat) memanggil path ini.)*
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   ```
3. **Install semua paket aplikasi:**
   ```powershell
   .venv\Scripts\pip.exe install -r requirements.txt
   ```
   > **Opsional (Pengguna VGA NVIDIA):** Agar lebih cepat di GPU CUDA, jalankan:
   > `.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126`
4. **(Opsional) Unduh model AI lebih awal agar startup pertama cepat:**
   ```powershell
   .venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('AutonLab/MOMENT-1-large'); snapshot_download('google/flan-t5-large')"
   ```
5. **(Opsional) File `.env` & Shortcut Desktop:**
   - Buat file `.env` jika ingin mengganti akun login default (`FLOWDEV_MASTER_USER`, `FLOWDEV_MASTER_PASS`, `FLOWDEV_MASTER_PIN`), koneksi database (`DATABASE_URL`), atau bot Telegram.
   - Jalankan [`Install_FRAME.bat`](Install_FRAME.bat) jika ingin membuat `FRAME.exe` dan ikon shortcut di Desktop Windows.

---

## 2. Cara Pakai Aplikasi (Desktop Cockpit)

Aplikasi memiliki gerbang login pengaman ([`auth_dialog.py`](src/frame/security/auth_dialog.py)) dan dua tab kerja utama. Alur visual penggunaannya tergambar lengkap pada [Flowchart di Bab 7](#7-alur-aplikasi--aturan-order-ke-mt5).

### 2.1 Login Aplikasi
Jalankan [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) (atau `.venv\Scripts\python.exe FRAME.py`), lalu masukkan akses berikut:

| Mode Pengguna | Quick PIN | Login Lengkap | Bisa Apa Saja? |
| :--- | :---: | :--- | :--- |
| **Kendali Penuh (`MASTER_TRADER`)** | **`789012`** | `alifhaikal` / `sniper2026!` | Membuka semua fitur: jalankan `CAUSAL BACKTEST` dan `LIVE TRADER`. |
| **Lihat Saja (`AUDITOR_VIEWER`)** | **`123456`** | — | Hanya melihat grafik & hasil; tombol simulasi & order live dikunci. |

### 2.2 Dua Mode Penggunaan di Aplikasi
- **Mode A — `LIVE TRADER` (Trading Otomatis ke MT5 lewat [`paper_broker.py`](src/frame/live/paper_broker.py)):**
  - *Jika MT5 belum terbuka:* Grafik & angka sinyal AI tetap tampil memakai feed cadangan (`Yahoo Finance GC=F` / emulator), tapi **semua order dilarang keluar**.
  - *Langkah menyalakan:*
    1. Buka **MetaTrader 5**, login (Akun Demo dulu), tampilkan `XAUUSD` / `XAUUSD.vx`, lalu nyalakan tombol **Algo Trading**.
    2. Di aplikasi FRAME, atur modal, cara ukur lot, pastikan **Model 4 (`PWF-CV 2018-2026 Fold 4 Dual-Brain`)** dipilih, lalu klik **`TEST MT5 CONNECTION`** sampai muncul **`CONNECTED`**.
    3. Klik **`STEP 1: LOCK CONFIGURATION`** untuk mengunci aturan risiko.
    4. Klik **`STEP 2: ARM LIVE AGENT (24/7)`** untuk mulai bekerja (saat baru dibuka statusnya aman di `STANDBY`).
    5. Tombol merah **`EMERGENCY CLOSE ALL POSITIONS`** bisa ditekan kapan saja untuk menutup semua posisi seketika.
- **Mode B — `CAUSAL BACKTEST` (Uji Strategi di Data Lama):**
  1. Pilih **Rentang Tahun (`2023–2026`)**, **Modal Awal**, **Sizing Mode** (`Dual-Mode Comparison`, `Dynamic Compounding`, `Flat 0.01 Lot`), serta profil strategi (`Medallion Dual-Stream` = kombinasi Anchor + LightGBM SMC Scalper, atau `Ultra-Institutional Baseline` = murni MOMENT+Mamba).
  2. Klik **`EXECUTE SIMULATION`**.
  3. Periksa hasilnya di 5 tab kanan: **`PERFORMANCE ANALYTICS`**, **`TRADINGVIEW INSPECTOR`**, **`MONTHLY BREAKDOWN`**, **`TRADE JOURNAL`** *(klik 2 kali baris transaksi untuk langsung lompat ke candle-nya)*, dan **`SYSTEM DIAGNOSTICS`**.
  4. Klik **`EXPORT REPORT (JSON / PNG)`** jika ingin menyimpan laporan hasil uji.

### 2.3 Solusi Masalah Umum
| Masalah | Penyebab & Cara Mengatasi |
| :--- | :--- |
| Aplikasi langsung tertutup saat dibuka | Cek catatan error lengkap di file `logs/frame_crash.log` atau `logs/faulthandler.log`. |
| Sinyal AI kosong beberapa detik pertama | Model besar `MOMENT-1-large` sedang dimuat di belakang layar agar aplikasi tidak macet; tunggu sebentar hingga status siap. |
| Muncul info *"FRAME Sedang Berjalan (24/7 Active)"* | Jika tombol X ditekan, aplikasi bersembunyi ke **System Tray Windows** (ikon kecil dekat jam) agar robot tidak mati mendadak. |
| Tombol `EXECUTE SIMULATION` tidak bisa diklik | Anda masuk pakai PIN Lihat Saja (`123456`). Masuk ulang pakai PIN Kendali Penuh **`789012`**. |
| Order ditolak (`MT5 dispatcher is not connected`) | Buka MT5 di Windows, pastikan sudah login broker, nyalakan **Algo Trading**, lalu klik ulang **`TEST MT5 CONNECTION`**. |

---
