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

> **Singkatnya (10 Detik Paham):** Setiap ada candle baru, **MOMENT** mencari arah peluang dan **Mamba** mengecek ada jebakan atau tidak. Jika keduanya aman dan lolos aturan jam/berita, barulah order dikirim ke **MetaTrader 5** lengkap dengan batas rugi (Stop Loss) otomatis.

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

# BAGIAN II — CARA KERJA AI, PELATIHAN & HASIL UJI

---

## 3. Cara Menyiapkan Data & Membagi Uji

Pada tahun 2018 harga emas berada di kisaran `$1,160`, sedangkan pada 2026 menembus `$5,598`. Jika angka harga dolar mentah langsung diberikan ke AI, model akan bingung dan mengira harga tahun 2026 "terlalu mahal terus".

**Solusinya sangat sederhana:**
1. **Data dibersihkan dulu:** Candle hari libur akhir pekan, jam spread melebar (`21:00–22:00 UTC`), jam berita besar, dan 4 data lonjakan rusak dirapikan tanpa memutus urutan waktu.
2. **Harga diubah menjadi angka perbandingan relatif:** Setiap candle tidak dibaca dari harga dolarnya, melainkan **seberapa jauh posisinya terhadap rata-rata & lebar gerak pasar saat itu**. Dengan cara ini, pola emas tahun 2018 dan 2026 menjadi setara.
3. **Dibuat dua kunci jawaban berbeda:** Model 1 dilatih menjawab arah jangka menengah (`16 candle`), sedangkan Model 2 dilatih menandai jebakan cepat (`2 candle`).
4. **Diberi jeda waktu saat membagi Latih vs Uji:** Model selalu dilatih di tahun lama dan diuji pada tahun baru yang belum pernah dilihat, dengan **jeda buang 64 candle (32 jam)** di antaranya agar model tidak bisa "mengintip" masa depan.

<div align="center">
  <img src="assets/pipeline_data_labeling.png" alt="FRAME — Persiapan Data, 15 Fitur Relatif, Label & Pembagian Uji" width="940" />
</div>

<details>
<summary><b>Klik untuk melihat Rincian Angka Teknis Bab 3 (Sumber File, 15 Channel Fitur, Persentase Label, & Tabel Fold 1–4)</b></summary>

- **Data Mentah:** [`data/raw/xauusd_m30_raw.csv`](data/raw/xauusd_m30_raw.csv) (**99,000 bar**, `2018-05-07` s.d. `2026-10-02` UTC = 8.41 tahun) + [`data/raw/high_impact_calendar.csv`](data/raw/high_impact_calendar.csv) (**273 event**). Cleaning dijalankan di [`src/pipeline/clean.py`](src/pipeline/clean.py). Setelah buang 127 bar pemanasan, tersisa **98,873 bar** (`64 bar × 15 channel`) di [`data/processed/xauusd_m30_labeled_15ch_98k.parquet`](data/processed/xauusd_m30_labeled_15ch_98k.parquet).

| Channel | Nama Fitur | Rumus / Aturan Kausal (Zero Lookahead) |
| :---: | :--- | :--- |
| **Ch 1–4** | OHLC Relatif | `(Harga - EMA_64(Close)) / ATR_64` |
| **Ch 5** | Volume Relatif | `volume_zscore` (rolling 128 bar, dibatasi `[-5, 5]`) |
| **Ch 6–9** | Indikator Teknikal | `SMA 9×21 spread / ATR`, nilai `SMI`, histogram SMI, zona reversal |
| **Ch 10–12** | Struktur Harga (SMC) | `Order Block`, `Liquidity Sweep`, `Valuation Regime` (fraktal 5-bar kausal) |
| **Ch 13–15** | Tren Besar H4 | `trend velocity`, `market structure`, `expansion persistence` pakai `.shift(1)` ketat |

- **Aturan Label & Augmentasi:**
  - **Model 1 MOMENT ([`src/labeling/triple_barrier.py`](src/labeling/triple_barrier.py)):** Simulasi maks `16 bar` (`8 jam`), SL struktural `1.0–3.5 × ATR`, TP `1R`/`2R`, dikurangi `spread 0.75 pip + komisi $0.035/oz`. Jika kena TP & SL di bar sama = `HOLD` (*worst-case rule*). Komposisi: `0: HOLD` (**39.82%**), `1: BUY_1R` (**15.78%**), `2: BUY_2R` (**13.58%**), `3: SELL_1R` (**15.88%**), `4: SELL_2R` (**14.95%**). Saat training di `PatchEmbedding` ([`moment_model.py`](src/models/moment_model.py), [`train_moment_15ch_pretrained.py`](scripts/train_moment_15ch_pretrained.py)), diberi **Gaussian Jittering** (`std = 0.01`) & **Temporal Patch Masking** (`10%–12.5%`).
  - **Model 2 Mamba:** Horizon `2 bar` (`t+1, t+2`). `Bull Trap = 1` bila bar naik tetapi dalam 2 bar turun `>= 1.4 × ATR(14)` dan lanjut naik `< 0.6 × ATR(14)` (`Bear Trap` simetris). Diberi bobot `clip(ATR14 / 15.0, 0.5, 2.5)`. Tanpa augmentasi input (pakai Dropout `0.15`).
- **Pembagian PWF-CV (`Purge 16 bar + Embargo 48 bar = 64 bar / 32 jam`):**
  - **Fold 1:** Train `2018–2022` → Buffer `64 bar` → OOS `2023`
  - **Fold 2:** Train `2018–2023` → Buffer `64 bar` → OOS `2024`
  - **Fold 3:** Train `2018–2024` → Buffer `64 bar` → OOS `2025`
  - **Fold 4 (Dipakai Cockpit):** Train `2018–2025` (`90,208` bar) → Buffer `64 bar` → OOS `2026` (`8,665` bar / `8,602` window)
  - *Catatan Transparansi Evaluasi:* Subset OOS tiap fold sekaligus dipakai sebagai `val_loader` untuk *early stopping* dan memilih checkpoint terbaik (belum dipisah menjadi 3 split murni *Train / Val / Sealed Test*).

</details>

---

## 4. Cara Kerja Dua Model AI

Bayangkan menganalisis grafik sebagai kerja sama antara **ahli strategi** dan **pengawas jebakan** yang membaca `64 candle` terakhir secara bersamaan:

- **Model 1 (`MOMENT`) — Ahli Strategi Peta Besar:** Memotong `64 candle` menjadi `8 blok waktu` (per 4 jam). Dengan begitu, noise acak per candle berkurang dan model mudah melihat arah tren besarnya untuk memilih `BUY`, `SELL`, atau diam (`HOLD`).
- **Model 2 (`Mamba`) — Pengawas Jebakan Cepat:** Tidak memotong blok, melainkan membaca semua `64 candle` **satu per satu secara berurutan (maju dan mundur)**. Tujuannya mengecek apakah kenaikan/penurunan di candle terakhir mulai kelelahan atau hanya pancingan palsu 1–2 bar ke depan.

<div align="center">
  <img src="assets/pipeline_arsitektur_model.png" alt="FRAME — Cara Kerja Dua Model AI (MOMENT vs Mamba)" width="940" />
</div>

<details>
<summary><b>Klik untuk melihat Rincian Arsitektur & Rumus Matematis Model (Transformer LoRA & Selective SSM)</b></summary>

| Komponen | Model 1 — `MOMENT-1-large + LoRA` | Model 2 — `Micro-BiMamba4TS` ([`mamba_model.py`](src/models/mamba_model.py)) |
| :--- | :--- | :--- |
| **Input** | Tensor `(B, 15, 64)` | Tensor `(B, 15, 64)` |
| **Tahap Awal** | Patchify `8×8` (`8 token × 120d`) → Proyeksi `1024-d` + PosEmb | Linear Proj + LayerNorm → `(B, 64, 128)` |
| **Inti Otak** | `24× T5EncoderModel` (`google/flan-t5-large`, `d_model=1024`, `16 head`) | Dual Scan paralel: `2 layer Forward` + `Flip Waktu → 2 layer Backward` (`FastSelectiveSSM`: causal depthwise `Conv1d k=4` + `SiLU` + gate $z$) |
| **Parameter** | `344.5M` total (`341.23M` beku + adapter `LoRA r=16` di `q,k,v,o` = `3.28M`) | `310,210` parameter ringan (pure PyTorch tanpa Self-Attention) |
| **Rumus Inti** | $h = W_0 x + \frac{\alpha}{r}(B A x), \quad r = 16$ | $h_t = \exp(A \Delta_t) \cdot h_{t-1} + (\Delta_t B_t) \cdot u_t, \quad y_t = C_t h_t + D u_t$ *(parameter selektif $\Delta_t, B_t, C_t$ + matriks peluruhan log-spaced HiPPO $A$)* |
| **Head Output** | *Mean Pooling* (`1024-d`) → `LayerNorm + Dropout + Linear` → Softmax 5 kelas (`HOLD`, `BUY 1R/2R`, `SELL 1R/2R`) | Concat state akhir Fwd (`128-d`) + Bwd (`128-d`) = `256-d` → `MLP Head (GELU)` → Sigmoid (`[p_bull_trap, p_bear_trap]`) |

</details>

---

## 5. Cara Melatih Kedua Model

Kedua model **dilatih terpisah** agar proses belajar deteksi jebakan jangka pendek tidak merusak otak besar `MOMENT`:
- **Model 1 (`MOMENT`):** `99%` bobot bawaannya **dikunci mati**. Yang dilatih hanya bagian input baru & adapter kecil **LoRA (`0.954%` parameter)** agar paham pola emas dengan kecepatan belajar sangat halus (*warm-start* berlanjut dari fold sebelumnya).
- **Model 2 (`Mamba`):** Karena ukurannya ringan, **100% bobotnya dilatih ulang dari nol** per periode agar sangat tajam mendeteksi jebakan saat pasar bergejolak tinggi.

<div align="center">
  <img src="assets/pipeline_training.png" alt="FRAME — Cara Melatih Kedua Model Secara Terpisah" width="940" />
</div>

<details>
<summary><b>Klik untuk melihat Rincian Hyperparameter Training (Loss Function, Optimizer & Scheduler)</b></summary>

| Parameter Training | Model 1 — `MOMENT-1-large + LoRA` ([`trainer.py`](src/models/trainer.py)) | Model 2 — `Micro-BiMamba4TS` |
| :--- | :--- | :--- |
| **Parameter Dilatih** | **3.28M (`0.954%`):** `PatchEmbedding15ch` + `LoRA (r=16, alpha=32, dropout=0.05)` + `ClassificationHead`. Backbone `341.23M` dibekukan 100%. | **310,210 (`100%`):** Dilatih dari nol di setiap fold. |
| **Loss Function** | **`DirectionalFocalLoss`** ([`loss.py`](src/models/loss.py)): Focal Loss $\gamma=2.0$, `alpha=[0.30, 1.10, 1.20, 1.10, 1.20]` + Auxiliary Directional BCE $\lambda_{\text{dir}}=0.5$. | **`MambaDirectionalFocalLoss`**: Binary Focal Loss ($\gamma=2.0, \alpha=0.6$) × bobot volatilitas ATR `[0.5, 2.5]`. |
| **Optimizer & Batch** | `AdamW` (`lr=5e-5`, `wd=0.01`), `FP16 AMP`, grad accum `2` (eff batch `128`), `Cosine Warmup LR`, grad clip `1.0`. | `AdamW` (`lr=1e-3`, `wd=1e-4`), `CosineAnnealingLR` (`10 epoch`, `batch=128`), grad clip `1.0`. |
| **Kriteria Simpan** | *Early stopping* berbasis **Composite Score** (`0.4×SignalPrec + 0.4×DirAcc + 0.2×MacroF1`). Fold 2–4 *warm-start* dari fold sebelumnya. | Simpan bobot dengan **`val_loss` terendah**. |

</details>

---

## 6. Hasil Uji & 3 Syarat Kelulusan

Untuk mengukur kualitas secara jujur, model diuji di data baru yang **belum pernah dilihat saat latihan** (`Tahun 2025` dan `Tahun 2026`), lalu diperiksa dengan **3 syarat ketat standar riset (*Scientific Gates*)**:

- **Hasil Simulasi Trading:** Modal simulasi **`$250`** menghasilkan keuntungan bersih **`+$720.95`** dari **`187` transaksi** (`Menang 57.75%`, `Profit Factor 1.56`) setelah dipotong spread, komisi, dan slippage.
- **Status Kelulusan 3 Syarat:** **2 Lulus, 1 Belum Lulus** (`all_gates_passed = false`):
  - **Profit Factor (`1.56` >= `1.35`):** **LULUS**
  - **Uji Risiko Acak Monte Carlo (`P95 -16.01%` <= `18%`):** **LULUS\*** *(waspada risiko ekstrem terburuk `P5` bisa menyentuh `-54.59%`)*
  - **Konsistensi Sharpe (`1.30` < `1.40`):** **BELUM LULUS** *(performa tahun 2026 sangat kuat `3.09`, tapi tahun 2025 masih tipis `0.64`)*

Karena syarat Sharpe belum tembus, status aplikasi saat ini adalah **tahap riset** dan **wajib diuji di Akun Demo MT5** terlebih dahulu.

<div align="center">
  <img src="assets/pipeline_evaluasi_gates.png" alt="FRAME — Hasil Uji Data Baru & 3 Syarat Kelulusan Scientific Gates" width="940" />
</div>

<details>
<summary><b>Klik untuk melihat Tabel Lengkap Metrik Checkpoint, Rincian Per Tahun (2025 vs 2026), & Monte Carlo</b></summary>

Sumber resmi: [`checkpoints/pwf_cv_2018/moment_fold4.pt`](checkpoints/pwf_cv_2018/moment_fold4.pt), [`checkpoints/pwf_cv_2018/mamba_fold4.pt`](checkpoints/pwf_cv_2018/mamba_fold4.pt), dan [`reports/pwf_cv_dual_brain_2018_report.json`](reports/pwf_cv_dual_brain_2018_report.json).

**6.1 Metrik Klasifikasi Mentah (OOS 2026 — 8,602 Window):**

| Model & File | Epoch | Train Metrics | OOS Test Loss | Score & Metrik Klasifikasi |
| :--- | :---: | :--- | :---: | :--- |
| **`MOMENT` (`moment_fold4.pt`)** | `7` | *Tidak tersimpan di `.pt`* | `1.1179` | **Composite: `0.3097`** · Raw Acc: `27.18%` · Macro F1: `0.2573` · Non-HOLD Prec: `23.37%` · Dir Acc: `41.20%` |
| **`Mamba` (`mamba_fold4.pt`)** | `4` | *Tidak tersimpan di `.pt`* | `0.02475` *(Focal)* | *Binary Acc/AUC tidak disimpan di `.pt`* |

> *Kenapa akurasi mentah `27.18%`?* Hampir 40% candle M30 memang bergerak datar (`HOLD`). Sinyal baru akurat setelah disaring keyakinan ($\tau \ge 0.32$), veto trap Mamba, serta rasio untung/rugi `1:1.8` hingga `1:2.7`.

**6.2 Simulasi Dual-Brain OOS (Modal `$250.00`, Next-Open, Biaya Realistis, Monte Carlo 1,000×):**

| Periode Uji | Total Trade | Win Rate | Net PnL | Profit Factor | Sharpe Ratio | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 3 (OOS 2025)** | 52 | 50.00% | `+$84.83` | 1.23 | 0.64 | 33.23% |
| **Fold 4 (OOS 2026)** | 135 | 60.74% | `+$636.12` | 1.70 | 3.09 | 17.20% |
| **Gabungan (2025–2026)** | **187** | **57.75%** | **`+$720.95`** | **1.56** | **1.30** | **33.23%** |

- **Detail Monte Carlo 1,000 iterasi:** P95 Drawdown `-16.01%`, tetapi P5 *tail-risk* mencapai `-54.59%` dengan probabilitas menyentuh *circuit breaker* `99.2%`.

</details>

---

## 7. Alur Aplikasi & Aturan Order ke MT5

Dari awal membuka aplikasi sampai order masuk ke **MetaTrader 5** (atau disimpan sebagai hasil Backtest), mesin di [`src/frame/live/agent.py`](src/frame/live/agent.py) dan [`src/frame/gui/worker.py`](src/frame/gui/worker.py) selalu menerapkan 3 saringan aman dan 4 tahap pengawalan posisi berikut:

| Langkah Pengamanan | Aturan Pasti (Otomatis Dijalankan Sistem) |
| :--- | :--- |
| **Filter 1 — Keyakinan MOMENT** | Keyakinan arah minimal **`32%`** (`>= 0.32`) dan unggul minimal **`1%`** (`>= 0.01`) atas `HOLD`. Jika kurang, sistem diam (`HOLD`). |
| **Filter 2 — Rem Jebakan Mamba** | Sinyal dibatalkan jika skor bahaya jebakan mencapai **`>= 35%`** (`Live`) atau **`>= 42%`** (`PWF-CV`). |
| **Filter 3 — Jam & Tren Aman** | Tidak boleh transaksi di jam **News Blackout** (`±30 menit` berita besar), di luar jam sesi likuid, atau melawan tren besar **EMA200**. |
| **Kawal Posisi (OMS 4-Tahap)** | **Tahap 1:** Buka order + SL/TP struktural → **Tahap 2 (`+0.75R`):** Geser SL ke modal (**BEP aman**) → **Tahap 3 (`+1.2R`):** Kunci profit bertahap (*Ratchet*) → **Tahap 4 (`+1.5R`):** Trailing ikuti harga + **tutup semua posisi Jumat `20:00 UTC`**. |

*(Catatan repositori: selain arsitektur utama MOMENT + Mamba di atas, repositori juga memuat eksperimen pendamping `Dual LightGBM SMC` di [`scripts/train_smc_lightgbm_expert.py`](scripts/train_smc_lightgbm_expert.py) serta modul workstation/cloud/tablet di `src/frame/` dan `src/frame_tablet/`.)*

<div align="center">
  <img src="assets/pipeline_eksekusi_mt5.png" alt="FRAME — Alur Cara Pakai Aplikasi, 3 Filter Wajib & Eksekusi Order ke MT5" width="940" />
</div>
