<div align="center">

<img src="assets/LOGO_UTAMA.jpg" alt="FRAME — Flowdev Recurrent Algorithmic Trade Engine" width="520" />

# FRAME (FLOWDEV RECURENT ALGORITMIC TRADE ENGINE)

**Dual-Brain Time-Series Deep Learning & Quantitative Trading Cockpit for XAU/USD (M30)**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MOMENT](https://img.shields.io/badge/Backbone-MOMENT--1--large%20%2B%20LoRA-0F172A?style=flat-square)
![Mamba](https://img.shields.io/badge/Gate-Micro--BiMamba4TS%20SSM-00BFA5?style=flat-square)
![UI](https://img.shields.io/badge/Desktop-PySide6%20Cockpit-41CD52?style=flat-square&logo=qt&logoColor=white)

</div>

Aplikasi desktop trading kuantitatif dan riset **Deep Learning Time-Series** untuk instrumen **XAU/USD (Gold)** timeframe **30 menit (M30)**.

Sistem ini memadukan dua model Machine Learning dengan peran saling melengkapi (**Orthogonal Dual-Brain Architecture**):
1. **`MOMENT-1-large + LoRA` (*Direction Sniper*)** — Foundation Transformer (`344.5M` parameter) untuk membaca struktur tren makro 64 bar dan memprediksi aksi (`HOLD`, `BUY 1R/2R`, `SELL 1R/2R`).
2. **`Micro-BiMamba4TS` (*Trap Gate Spotter*)** — Bidirectional Selective State Space Model (`310,210` parameter) untuk mendeteksi jebakan pembalikan cepat (*bull/bear trap*) 1–2 bar ke depan dan mem-veto entry berisiko.

> **Ringkasan 30 Detik:** Input `64 bar × 15 fitur stasioner` diproses paralel oleh **MOMENT** (arah) dan **Mamba** (anti-trap). Sinyal hanya diteruskan jika keyakinan MOMENT kuat **dan** Mamba menyatakan aman dari trap, lalu dikawal oleh gerbang risiko & OMS deterministik menuju MetaTrader 5.

> [!WARNING]
> **DISCLAIMER & CATATAN PENTING**
> - **Status Riset & Pengembangan:** Proyek ini merupakan sistem riset *Machine Learning* yang **masih dalam tahap pengembangan** (belum lulus seluruh *Scientific Gates* produksi; lihat [Bab 6](#6-hasil-evaluasi--audit-3-scientific-gates)).
> - **Bukan Nasihat Investasi:** Seluruh kode, sinyal AI, maupun hasil simulasi/backtest **bukan** ajakan, rekomendasi, atau nasihat keuangan/investasi.
> - **Risiko Sepenuhnya pada Trader:** Trading XAU/USD (*Gold*) berisiko tinggi dan hasil historis tidak menjamin performa masa depan. Seluruh keputusan serta risiko keuntungan/kerugian ditanggung sepenuhnya oleh pengguna—wajib uji di **Akun Demo / Paper Trading** terlebih dahulu.
> - **Keamanan Akses:** Segera ubah PIN/password default dan simpan kredensial pribadi (API, Telegram, Database) hanya di file `.env` lokal sebelum penggunaan serius.

---

### Navigasi Cepat
- **Gambaran & Visual:** [Arsitektur Utama Pipeline](#arsitektur-utama-pipeline-ml-input--proses--output) · [Showcase Aplikasi](#showcase-aplikasi-desktop-cockpit)
- **Bagian I — Panduan Pengguna:** [1. Instalasi & Setup](#1-instalasi--setup) · [2. Panduan Desktop Cockpit](#2-panduan-pengguna-desktop-cockpit)
- **Bagian II — Metodologi ML & Integrasi MT5:** [3. Dataset, Labeling & Splitting](#3-dataset-preprocessing-labeling--splitting) · [4. Algoritma Machine Learning](#4-algoritma-machine-learning) · [5. Metode Training](#5-metode-training-per-model) · [6. Hasil Evaluasi & 3 Scientific Gates](#6-hasil-evaluasi--audit-3-scientific-gates) · [7. Alur Operasional & Eksekusi MT5](#7-alur-operasional-end-to-end--eksekusi-mt5)

---

## Arsitektur Utama Pipeline ML (Input → Proses → Output)

> **Intinya:** Satu gambar pembuka ini merangkum bagaimana data pasar XAU/USD (M30) diubah menjadi fitur terpisah untuk **MOMENT** dan **Mamba**, disaring oleh gerbang validasi, lalu menjadi keputusan **Eksekusi MT5** atau **HOLD**.

<div align="center">
  <img src="assets/pipeline_utama.png" alt="FRAME — Arsitektur Utama Pipeline Machine Learning (Input -> Proses -> Output)" width="940" />
</div>

---

## Showcase Aplikasi (Desktop Cockpit)

<div align="center">
  <img src="assets/showcase.png" alt="FRAME Desktop Cockpit — Live Trader & Dual-Brain Neural Diagnostic" width="900" />
  <br />
  <sub><b>Tampilan Utama Desktop Cockpit (Tab <code>LIVE TRADER</code>):</b> Integrasi Feed MT5 Native real-time, kontrol konfigurasi risiko & OMS 4-tahap, serta panel <i>System Diagnostic // Neural Brain</i> (probabilitas arah <code>MOMENT-1-large</code>, skor risiko trap <code>Micro-BiMamba4TS</code>, dan fitur SMC/teknikal).</sub>
</div>

---

# BAGIAN I — INSTALASI & PANDUAN PENGGUNA

## 1. Instalasi & Setup

> **Intinya:** Siapkan environment Windows `.venv`, install dependencies, lalu siapkan terminal **MetaTrader 5** jika ingin mengaktifkan eksekusi transaksi pada tab `LIVE TRADER`.

### 1.1 Prasyarat Sistem
| Komponen | Spesifikasi Wajib | Keterangan Penting |
| :--- | :--- | :--- |
| **Sistem Operasi** | Windows 10 / 11 | Wajib untuk launcher `.bat` dan API native `MetaTrader5`. |
| **Python** | `3.11+` *(teruji di `3.14.2`)* | Environment wajib bernama `.venv` karena dipanggil langsung oleh script launcher. |
| **Ruang Disk & Internet** | `~3 GB` ruang kosong | Koneksi internet saat startup awal untuk unduh backbone `AutonLab/MOMENT-1-large` + `google/flan-t5-large` (`~1.3 GB` cache HuggingFace, sekali unduh). |
| **MetaTrader 5 (MT5)** | **Wajib untuk Live Trading** | Harus terinstal, login (**disarankan Akun Demo dulu**), simbol `XAUUSD` aktif, dan **Algo Trading ON**. Tanpa MT5 terhubung, eksekusi live diblokir otomatis (*Strict MT5 Execution Gate*) dan aplikasi hanya bisa menjalankan `CAUSAL BACKTEST` + preview pasif. |

### 1.2 Langkah Instalasi (Step-by-Step)
1. **Clone repository & masuk ke folder proyek:**
   ```powershell
   git clone https://github.com/ALIFHAIKAL21/FRAME.git
   cd FRAME
   ```
2. **Buat virtual environment bernama `.venv`:** *(Wajib bernama `.venv` karena [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) dan [`Install_FRAME.bat`](Install_FRAME.bat) memanggil `.venv\Scripts\python.exe`.)*
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   ```
3. **Install dependencies Desktop Cockpit:**
   ```powershell
   .venv\Scripts\pip.exe install -r requirements.txt
   ```
   > **GPU NVIDIA (Opsional):** Untuk inferensi CUDA lebih cepat, install PyTorch CUDA:
   > `.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126`
4. **(Opsional) Pre-download cache backbone MOMENT:**
   ```powershell
   .venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('AutonLab/MOMENT-1-large'); snapshot_download('google/flan-t5-large')"
   ```
5. **(Opsional) Konfigurasi `.env` & shortcut Desktop:**
   - Buat file `.env` di root untuk menimpa kredensial default (`FLOWDEV_MASTER_USER`, `FLOWDEV_MASTER_PASS`, `FLOWDEV_MASTER_PIN`), koneksi database (`DATABASE_URL`), atau notifikasi Telegram.
   - Jalankan [`Install_FRAME.bat`](Install_FRAME.bat) bila ingin membuat executable `FRAME.exe` dan shortcut Desktop Windows.

---

## 2. Panduan Pengguna Desktop Cockpit

> **Intinya:** Jalankan Cockpit, masuk sesuai level akses, lalu gunakan **Tab `LIVE TRADER`** (wajib MT5) atau **Tab `CAUSAL BACKTEST`** (simulasi lokal). Diagram lengkap alur pengguna hingga eksekusi ada di [Bab 7](#7-alur-operasional-end-to-end--eksekusi-mt5).

### 2.1 Meluncurkan Aplikasi & Login Gatekeeper
Jalankan [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) (atau `.venv\Scripts\python.exe FRAME.py`), lalu autentikasi melalui dialog [`auth_dialog.py`](src/frame/security/auth_dialog.py):

| Mode Akses | Quick PIN | Full Login | Hak Akses |
| :--- | :---: | :--- | :--- |
| **`MASTER_TRADER`** *(Full Control)* | **`789012`** | `alifhaikal` / `sniper2026!` | Membuka seluruh kontrol `LIVE TRADER` dan tombol `EXECUTE SIMULATION`. |
| **`AUDITOR_VIEWER`** *(Read-Only)* | **`123456`** | — | Hanya melihat tampilan & metrik; eksekusi live dan simulasi dikunci. |

### 2.2 Operasional Tab Utama (`LIVE TRADER` vs `CAUSAL BACKTEST`)
- **Tab 0 — `LIVE TRADER` (Wajib MT5 di [`paper_broker.py`](src/frame/live/paper_broker.py)):**
  - *Fallback tampilan:* Jika MT5 belum tersambung, grafik & telemetri AI tetap tampil via `Yahoo Finance (GC=F)` / `Market Emulator`, namun seluruh order transaksi diblokir.
  - *Urutan aman menyalakan bot:*
    1. Buka **MetaTrader 5**, login (disarankan **Akun Demo** dulu), tampilkan `XAUUSD` / `XAUUSD.vx` di *Market Watch*, dan aktifkan tombol **Algo Trading**.
    2. Di Cockpit, atur modal, *sizing mode*, pilih **Model 4 (`PWF-CV 2018-2026 Fold 4 Dual-Brain`)**, lalu klik **`TEST MT5 CONNECTION`** hingga status **`CONNECTED`**.
    3. Klik **`STEP 1: LOCK CONFIGURATION`** untuk mengunci parameter risiko.
    4. Klik **`STEP 2: ARM LIVE AGENT (24/7)`** (default awal selalu `STANDBY`).
    5. Gunakan **`EMERGENCY CLOSE ALL POSITIONS`** kapan saja untuk menutup seluruh posisi seketika.
- **Tab 1 — `CAUSAL BACKTEST`:**
  1. Pilih **Period Scope** (`2023–2026` atau rentang bulan), **Initial Capital**, **Position Sizing Mode** (`Dual-Mode Comparison`, `Dynamic Compounding`, `Flat 0.01 Lot`), dan **Opportunity Strategy Profile**:
     - `Medallion Dual-Stream` *(Default — kombinasi Anchor MOMENT+Mamba + LightGBM SMC Scalper)*.
     - `Ultra-Institutional Baseline` *(Mode murni Dual-Brain MOMENT+Mamba)*.
  2. Klik **`EXECUTE SIMULATION`**, lalu tinjau 5 tab kanan: **`PERFORMANCE ANALYTICS`** (ekuitas), **`TRADINGVIEW INSPECTOR`** (plot entry/SL/TP), **`MONTHLY BREAKDOWN`**, **`TRADE JOURNAL`** *(double-click baris untuk lompat ke candle-nya)*, dan **`SYSTEM DIAGNOSTICS`**.
  3. Klik **`EXPORT REPORT (JSON / PNG)`** untuk menyimpan laporan simulasi.

### 2.3 Troubleshooting Cepat
| Masalah | Penyebab & Solusi |
| :--- | :--- |
| Aplikasi gagal terbuka / langsung tertutup | Periksa traceback pada `logs/frame_crash.log` atau `logs/faulthandler.log`. |
| Sinyal AI belum muncul di detik-detik awal | `MOMENT-1-large` sedang dimuat di *background thread* agar UI responsif; tunggu badge status selesai inisialisasi. |
| Pesan *"FRAME Sedang Berjalan (24/7 Active)"* | Menutup jendela meminimalkan app ke **System Tray Windows** (dekat jam taskbar); klik ikon tray untuk membuka lagi. |
| Tombol `EXECUTE SIMULATION` nonaktif | Anda login dengan PIN Auditor (`123456`). Login ulang dengan PIN `MASTER_TRADER` (**`789012`**). |
| Order ditolak / `MT5 dispatcher is not connected` | Pastikan MT5 terbuka, login broker aktif, tombol **Algo Trading** menyala, lalu klik **`TEST MT5 CONNECTION`**. |

---

# BAGIAN II — DOKUMENTASI METODE MACHINE LEARNING

Alur teknis disusun berurutan: **Dataset & Splitting → Algoritma Model → Metode Training → Hasil Evaluasi → Integrasi MT5**.

---

## 3. Dataset, Preprocessing, Labeling & Splitting

> **Intinya:** Agar model kebal terhadap kenaikan harga Gold dari `$1,160` ke `$5,598` serta bebas kebocoran data masa depan, seluruh candle dibersihkan, diubah ke **15 fitur scale-free**, dilabeli sesuai tugas masing-masing model, dan diuji secara kronologis dengan jeda buang `64 bar`.

### 3.1 Dataset Raw, Cleaning & 15 Fitur Scale-Free
- **Sumber Mentah:** Data MT5 XAU/USD M30 ([`data/raw/xauusd_m30_raw.csv`](data/raw/xauusd_m30_raw.csv)) sebanyak **99,000 bar** (`2018-05-07` s.d. `2026-10-02` UTC / 8.41 tahun) + kalender berita High-Impact USD ([`data/raw/high_impact_calendar.csv`](data/raw/high_impact_calendar.csv), 273 event).
- **Data Cleaning ([`src/pipeline/clean.py`](src/pipeline/clean.py)):** Filter bar akhir pekan, penandaan rollover spread lebar (`21:00–22:00 UTC`), penandaan *news blackout*, dan *clamping* 4 *bad tick* tanpa membuang baris.
- **Hasil Akhir Dataset:** Setelah trim 127 bar *warmup*, tersisa **98,873 bar** valid (`64 bar` window × `15 channel`) di [`data/processed/xauusd_m30_labeled_15ch_98k.parquet`](data/processed/xauusd_m30_labeled_15ch_98k.parquet):

| Channel | Kelompok Fitur | Definisi Stasioner & Aturan Kausalitas |
| :---: | :--- | :--- |
| **Ch 1–4** | OHLC Ternormalisasi | `(Harga - EMA_64(Close)) / ATR_64` — menghilangkan skala harga nominal emas. |
| **Ch 5** | Aktivitas Volume | `volume_zscore` berbasis rolling 128 bar, dibatasi (*clipped*) pada rentang `[-5, 5]`. |
| **Ch 6–9** | Indikator Teknikal Kausal | `SMA 9×21 spread / ATR`, nilai `SMI`, histogram SMI, dan zona reversal. |
| **Ch 10–12** | Struktur Pasar (SMC) | `Order Block`, `Liquidity Sweep`, dan `Valuation Regime` berbasis fraktal 5-bar kausal. |
| **Ch 13–15** | Konteks Makro H4 | `trend velocity`, `market structure`, dan `expansion persistence` dengan `.shift(1)` ketat (*zero lookahead*). |

### 3.2 Dual Labeling & Augmentasi (Per Model)
| Aspek | Model 1 — `MOMENT` ([`triple_barrier.py`](src/labeling/triple_barrier.py)) | Model 2 — `Mamba` |
| :--- | :--- | :--- |
| **Horizon Evaluasi** | Maksimal **`16 bar`** ke depan (`8 jam`) | **`2 bar`** ke depan (`t+1, t+2`) |
| **Aturan Labeling** | Structural SL (`1.0–3.5 × ATR`), TP `1R`/`2R`, dikurangi biaya (`spread 0.75 pip + komisi $0.035/oz`). Kena SL & TP di bar sama = **SL kena duluan (`HOLD`)**. | **`Bull Trap = 1`**: bar `t` naik (`close_t > close_{t-1}`), tetapi dalam 2 bar turun `>= 1.4 × ATR(14)` & lanjut naik `< 0.6 × ATR(14)`. **`Bear Trap = 1`**: pola simetris arah turun. |
| **Distribusi / Bobot** | `0: HOLD` (**39.82%**) · `1: BUY_1R` (**15.78%**) · `2: BUY_2R` (**13.58%**) · `3: SELL_1R` (**15.88%**) · `4: SELL_2R` (**14.95%**) | Output `[bull_trap, bear_trap]` + bobot volatilitas sampel: `clip(ATR14 / 15.0, 0.5, 2.5)`. |
| **Data Augmentation** | Aktif **hanya saat training** (`if self.training`) pada `PatchEmbedding` ([`moment_model.py`](src/models/moment_model.py), [`train_moment_15ch_pretrained.py`](scripts/train_moment_15ch_pretrained.py)): **Gaussian Jittering** (`std = 0.01`) + **Temporal Patch Masking** (`10%–12.5%` patch). | **Tidak ada augmentasi input**; regularisasi murni lewat *dropout* (`0.15`). |

### 3.3 Dataset Splitting (Expanding PWF-CV Anti-Leakage)
Proyek menerapkan **Expanding Purged Walk-Forward Cross-Validation (PWF-CV)** dengan zona buang **Purge `16 bar` + Embargo `48 bar` = `64 bar` (`32 jam`)** di antara Train dan OOS Test:

| Fold | Periode Train | Zona Anti-Leakage | Periode OOS Test | Status |
| :---: | :--- | :---: | :--- | :--- |
| **Fold 1** | `2018–2022` | `64 bar` (`Purge 16 + Embargo 48`) | `2023` | Walk-Forward Historis |
| **Fold 2** | `2018–2023` | `64 bar` (`Purge 16 + Embargo 48`) | `2024` | Walk-Forward Historis |
| **Fold 3** | `2018–2024` | `64 bar` (`Purge 16 + Embargo 48`) | `2025` | Evaluasi Regime Sideways/Transisi |
| **Fold 4** | **`2018–2025`** (`90,208` bar) | `64 bar` (`Purge 16 + Embargo 48`) | **`2026`** (`8,665` bar / `8,602` window) | **Checkpoint Produksi / Cockpit** |

> **Catatan Transparansi Evaluasi:** Pada implementasi PWF-CV dan skrip training utama, data OOS tiap fold digunakan sebagai `val_loader` untuk *early stopping* dan pemilihan checkpoint terbaik (belum dipisahkan menjadi 3 split murni: *Train / Val / Sealed Test* di dalam tiap fold).

<div align="center">
  <img src="assets/pipeline_data_labeling.png" alt="FRAME — Pipeline Data, 15 Fitur Scale-Free, Dual Labeling & PWF-CV Splitting" width="940" />
</div>

---

## 4. Algoritma Machine Learning

> **Intinya:** Kedua model menerima tensor input identik `(B, 15, 64)`, namun membaca waktu dengan mekanisme berlawanan: **MOMENT** meringkas blok waktu 4-jaman lewat *Self-Attention* untuk membaca arah makro, sedangkan **Mamba** memindai tiap bar maju-mundur lewat *State-Space* untuk menangkap kejutan momentum mikro.

| Dimensi Perbandingan | Model 1 — `MOMENT-1-large + LoRA` | Model 2 — `Micro-BiMamba4TS` |
| :--- | :--- | :--- |
| **Peran Taktis** | *Direction Sniper* (penentu arah & target `1R/2R`) | *Trap Gate Spotter* (pendeteksi jebakan pembalikan) |
| **Basis Algoritma** | Transformer Encoder (`T5EncoderModel` dari `google/flan-t5-large`) | Selective State Space Model (`S6`) murni PyTorch tanpa Attention |
| **Kapasitas Parameter** | `344.5M` total (`341.23M` beku + `3.28M` trainable) | `310,210` parameter ringan |
| **Representasi Waktu** | **8 patch** × 8 bar (`15×8=120` → `1024-d`) + PosEmb | **64 langkah** bar-by-bar utuh (`128-d`) |
| **Output Akhir** | Softmax **5 kelas** (`HOLD`, `BUY 1R/2R`, `SELL 1R/2R`) | Sigmoid independen **2 skor** (`[p_bull_trap, p_bear_trap]`) |

### 4.1 Model 1: `MOMENT-1-large` + LoRA (Time-Series Transformer)
Arsitektur pretrained pada miliaran titik deret waktu ini terdiri dari **24 layer T5 Transformer** (`d_model = 1024`, `16 attention head`):
1. **Patching & Embedding:** Matriks `(B, 15, 64)` dipecah menjadi **8 patch non-overlapping** masing-masing 8 bar (`15 × 8 = 120` dimensi/patch), lalu diproyeksikan dengan *positional embedding* menjadi `(B, 8, 1024)`.
2. **24× Multi-Head Self-Attention + LoRA:** Relasi antar segmen waktu 4-jaman dimodelkan sepanjang window 32 jam. Matriks dasar $W_0$ tetap beku dan adaptasi XAU/USD dipelajari via jalur paralel rendah pada proyeksi atensi `q, k, v, o`:
   $$h = W_0 x + \frac{\alpha}{r} (B A x), \quad r = 16$$
3. **Pooling & Head:** *Mean pooling* pada 8 token menghasilkan vektor `1024-d`, melewati `LayerNorm + Dropout + Linear Head`, lalu `Softmax` 5 kelas.

### 4.2 Model 2: `Micro-BiMamba4TS` (Bidirectional Selective SSM)
Implementasi di [`src/models/mamba_model.py`](src/models/mamba_model.py) melacak evolusi sistem kontinu–diskrit bar demi bar:
1. **Proyeksi Awal:** Input `(B, 15, 64)` diproyeksikan menjadi `(B, 64, 128)`.
2. **Pemindaian Dua Arah Paralel:** Data dipindai oleh **2 layer Forward** dan **2 layer Backward** (urutan waktu dibalik) secara paralel.
3. **Blok `FastSelectiveSSM`:** Sinyal melewati *causal depthwise* `Conv1d (kernel=4)` + `SiLU` dan cabang gerbang perkalian $z$. Parameter selektif yang bergantung pada input saat itu—step waktu $\Delta_t$, proyeksi input $B_t$, dan proyeksi output $C_t$—serta matriks peluruhan log-spaced $A$ (inisialisasi HiPPO) memperbarui state rekuren tiap bar:
   $$h_t = \exp(A \Delta_t) \cdot h_{t-1} + (\Delta_t B_t) \cdot u_t, \qquad y_t = C_t h_t + D u_t$$
4. **Penggabungan & Head:** State bar terakhir arah maju (`128-d`) dan mundur (`128-d`) digabung (`256-d`), masuk ke `MLP Head (GELU)`, lalu `Sigmoid` menghasilkan `[p_bull_trap, p_bear_trap]`.

<div align="center">
  <img src="assets/pipeline_arsitektur_model.png" alt="FRAME — Perbandingan Arsitektur Internal MOMENT-1-large + LoRA vs Micro-BiMamba4TS" width="940" />
</div>

---

## 5. Metode Training (Per Model)

> **Intinya:** Kedua model dilatih **secara terpisah dan asimetris** (bukan *end-to-end* bersama) agar bobot pretrained `MOMENT` tidak rusak (*catastrophic forgetting*) oleh gradien detektor trap jangka pendek.

| Parameter Training | Model 1 — `MOMENT-1-large + LoRA` ([`trainer.py`](src/models/trainer.py)) | Model 2 — `Micro-BiMamba4TS` |
| :--- | :--- | :--- |
| **Strategi Inisialisasi** | **PEFT / LoRA + Continual PWF-CV:** Backbone `341.23M` dibekukan 100%. Hanya `PatchEmbedding15ch`, LoRA (`r=16, α=32, dropout=0.05` pada `q, k, v, o`), & Head yang dilatih (**`3.28M` = `0.954%`**). Fold 2–4 *warm-start* dari fold sebelumnya. | **Supervised From Scratch:** Seluruh **`310,210` parameter** dilatih dari nol per fold secara independen terhadap MOMENT. |
| **Loss Function** | **`DirectionalFocalLoss`** ([`loss.py`](src/models/loss.py)): Class-Balanced Focal Loss ($\gamma = 2.0$, `alpha = [0.30, 1.10, 1.20, 1.10, 1.20]`) + Auxiliary Directional BCE ($\lambda_{\text{dir}} = 0.5$) untuk cegah terbalik arah (`BUY` vs `SELL`). | **`MambaDirectionalFocalLoss`**: Binary Focal Loss ($\gamma = 2.0, \alpha = 0.6$) dikalikan bobot volatilitas ATR (`[0.5, 2.5]`). |
| **Optimizer & LR** | `AdamW` (`lr = 5e-5`, `weight_decay = 0.01`), `FP16 AMP`, *gradient accumulation* `2` (effective batch `128`), `Cosine Warmup LR`, *grad clip* `1.0`. | `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`10 epoch`, `batch = 128`), *grad clip* `1.0`. |
| **Kriteria Simpan** | *Early stopping* via **Composite Score** (`0.4×SignalPrec + 0.4×DirAcc + 0.2×MacroF1`). | Checkpoint terbaik pada **`val_loss` terendah**. |

<div align="center">
  <img src="assets/pipeline_training.png" alt="FRAME — Metode Training Terpisah & Asimetris MOMENT vs Mamba" width="940" />
</div>

---

## 6. Hasil Evaluasi & Audit 3 Scientific Gates

> **Intinya:** Checkpoint terbaik Fold 4 (**2 Gate PASS, 1 Gate FAIL → `all_gates_passed: false`**) menghasilkan Profit Factor net `1.56` dan lolos Monte Carlo P95 (`-16.01%`), tetapi Sharpe Ratio gabungan (`1.30`) belum menyentuh syarat produksi (`>= 1.40`) karena performa 2025 masih marginal.

Evaluasi bersumber langsung dari checkpoint [`checkpoints/pwf_cv_2018/moment_fold4.pt`](checkpoints/pwf_cv_2018/moment_fold4.pt), [`checkpoints/pwf_cv_2018/mamba_fold4.pt`](checkpoints/pwf_cv_2018/mamba_fold4.pt), dan laporan resmi [`reports/pwf_cv_dual_brain_2018_report.json`](reports/pwf_cv_dual_brain_2018_report.json).

### 6.1 Metrik Klasifikasi per Checkpoint Terbaik (OOS 2026)
| Model & Checkpoint | Epoch Terbaik | Train Metrics | Val / OOS Test Loss | Score / Metrik Klasifikasi OOS (2026) |
| :--- | :---: | :--- | :---: | :--- |
| **`MOMENT-1-large + LoRA`**<br>`moment_fold4.pt` | `7` | *Tidak tersimpan di `.pt`* | `1.1179` | **Composite Score: `0.3097`** · Accuracy: `27.18%` · Macro F1: `0.2573`<br>Non-HOLD Precision: `23.37%` · Directional Acc: `41.20%` |
| **`Micro-BiMamba4TS`**<br>`mamba_fold4.pt` | `4` | *Tidak tersimpan di `.pt`* | `0.02475` *(Focal)* | *Binary Acc/AUC tidak tersimpan di file `.pt`* |

> **Catatan Teknis Kritis:** Akurasi mentah 5-kelas MOMENT (`27.18%`, Dir. Acc `41.20%`) rendah karena hampir `40%` bar M30 bersifat *noisy/sideways* (`HOLD`). Keunggulan statistik baru aktif setelah sinyal mentah disaring oleh *confidence threshold* ($\tau \ge 0.32$), *Mamba trap veto*, dan rasio *Risk-Reward* (`1:1.8` s.d. `1:2.7`).

### 6.2 Simulasi Trading Dual-Brain OOS & 3 Scientific Gates
Simulasi menggunakan modal awal **`$250.00`**, biaya realistis (spread, slippage, komisi), eksekusi *next-open*, dan **Monte Carlo 1,000 iterasi**:

| Periode Uji (OOS) | Total Trade | Win Rate | Net PnL | Profit Factor | Sharpe Ratio | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 3 (OOS 2025)** | 52 | 50.00% | `+$84.83` | 1.23 | 0.64 | 33.23% |
| **Fold 4 (OOS 2026)** | 135 | 60.74% | `+$636.12` | 1.70 | 3.09 | 17.20% |
| **Gabungan OOS (2025–2026)** | **187** | **57.75%** | **`+$720.95`** | **1.56** | **1.30** | **33.23%** |

- **Status 3 Scientific Gates (`all_gates_passed: false`):**
  - **Gate 1 (Sharpe $\ge 1.40$):** **FAIL** — Sharpe gabungan `1.30` (kuat di tren 2026 `3.09`, namun masih marginal di 2025 `0.64`).
  - **Gate 2 (Monte Carlo P95 DD $\le 18\%$):** **PASS** pada P95 (`-16.01%`), dengan catatan P5 *tail-risk* mencapai `-54.59%` dan probabilitas menyentuh *circuit breaker* `99.2%`.
  - **Gate 3 (Net Profit Factor $\ge 1.35$):** **PASS** (`PF = 1.56`).

<div align="center">
  <img src="assets/pipeline_evaluasi_gates.png" alt="FRAME — Evaluasi Checkpoint Fold 4, Simulasi OOS & Audit 3 Scientific Gates" width="940" />
</div>

---

## 7. Alur Operasional End-to-End & Eksekusi MT5

> **Intinya:** Di [`src/frame/live/agent.py`](src/frame/live/agent.py) dan [`src/frame/gui/worker.py`](src/frame/gui/worker.py), baik simulasi Backtest maupun bot Live MT5 melewati gerbang inferensi, proteksi makro deterministik, dan manajemen posisi 4-tahap yang identik.

| Tahap Gerbang / Eksekusi | Aturan & Ambang Batas Deterministik |
| :--- | :--- |
| **1. Filter Confidence MOMENT** | Wajib `Conf >= 0.32` dan margin probabilitas atas kelas `HOLD >= 0.01`. Jika gagal → otomatis **`HOLD`**. |
| **2. Veto Trap Mamba** | Sinyal `BUY`/`SELL` dari MOMENT **dibatalkan** jika skor trap Mamba menyentuh `>= 0.35` *(Live)* atau `>= 0.42` *(PWF-CV)*. |
| **3. Deterministic Risk Gate** | Cek **News Blackout** (`T ± 30m` berita High-Impact), **Session Window**, dan **EMA200 Trend Filter**. |
| **4. 4-Stage OMS & Proteksi** | **Tahap 1:** Entry + Structural SL/TP → **Tahap 2 (`+0.75R`):** Geser SL ke BEP → **Tahap 3 (`+1.2R`):** Ratchet lock → **Tahap 4 (`+1.5R`):** Trailing stop, plus **Friday Close-Out** (`20:00 UTC`). |

*(Catatan repositori: selain arsitektur utama Dual-Brain MOMENT + Mamba di atas, repositori juga memuat eksperimen pendamping `Dual LightGBM SMC` di [`scripts/train_smc_lightgbm_expert.py`](scripts/train_smc_lightgbm_expert.py) serta modul workstation/cloud/tablet di `src/frame/` dan `src/frame_tablet/`.)*

<div align="center">
  <img src="assets/pipeline_eksekusi_mt5.png" alt="FRAME — Alur Operasional User, Gerbang Inferensi Dual-Brain & OMS Eksekusi MT5" width="940" />
</div>
