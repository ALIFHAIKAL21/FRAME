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

Aplikasi desktop trading kuantitatif dan riset **Deep Learning Time-Series** untuk pasangan **XAU/USD (Gold)** timeframe **30 menit (M30)**.

Sistem ini memadukan dua model Machine Learning dengan peran saling melengkapi (**Orthogonal Dual-Brain Architecture**):
1. **`MOMENT-1-large + LoRA` (*Direction Sniper*)** — Foundation Transformer (344.5M parameter) untuk membaca struktur tren makro 64 bar dan memprediksi aksi (`HOLD`, `BUY 1R/2R`, `SELL 1R/2R`).
2. **`Micro-BiMamba4TS` (*Trap Gate Spotter*)** — Bidirectional Selective State Space Model (310,210 parameter) untuk mendeteksi jebakan pembalikan cepat (*bull/bear trap*) 1–2 bar ke depan dan mem-veto entry berisiko.

> **Ringkasan 30 Detik:** Input `64 bar × 15 fitur stasioner` diproses paralel oleh **MOMENT** (arah) dan **Mamba** (anti-trap). Sinyal hanya diteruskan jika MOMENT percaya diri **dan** Mamba menyatakan aman dari trap, lalu dikawal oleh manajemen risiko & OMS deterministik.

> [!WARNING]
> **DISCLAIMER & CATATAN PENTING**
> - **Status Riset & Pengembangan:** Proyek ini merupakan sistem riset *Machine Learning* yang **masih dalam tahap pengembangan** (belum lulus seluruh *Scientific Gates* produksi; lihat [Bab 6](#6-hasil-evaluasi--score-akhir-checkpoint-terbaik)).
> - **Bukan Nasihat Investasi:** Seluruh kode, sinyal AI, maupun hasil simulasi/backtest **bukan** ajakan, rekomendasi, atau nasihat keuangan/investasi.
> - **Risiko Sepenuhnya pada Trader:** Trading XAU/USD (*Gold*) berisiko tinggi dan hasil historis tidak menjamin performa masa depan. Seluruh keputusan serta risiko keuntungan/kerugian ditanggung sepenuhnya oleh pengguna—wajib uji di **Akun Demo / Paper Trading** terlebih dahulu.
> - **Keamanan Akses:** Segera ubah PIN/password default dan simpan kredensial pribadi (API, Telegram, Database) hanya di file `.env` lokal sebelum penggunaan serius.

---

### Navigasi Cepat
- **Gambaran & Visual:** [Arsitektur Utama Pipeline](#arsitektur-utama-pipeline-ml-input--proses--output) · [Showcase Aplikasi](#showcase-aplikasi-desktop-cockpit)
- **Bagian I — Panduan Pengguna:** [1. Instalasi & Setup](#1-instalasi--setup) · [2. Panduan Pengguna Desktop Cockpit](#2-panduan-pengguna-desktop-cockpit)
- **Bagian II — Metodologi Machine Learning:** [3. Dataset, Labeling & Splitting](#3-dataset-preprocessing-labeling--splitting) · [4. Algoritma Machine Learning](#4-algoritma-machine-learning-dibahas-satu-per-satu) · [5. Metode Training](#5-metode-training-per-model) · [6. Hasil Evaluasi & Score Akhir](#6-hasil-evaluasi--score-akhir-checkpoint-terbaik) · [7. Penyatuan Sistem End-to-End](#7-gambaran-keseluruhan-pipeline-end-to-end-integration)

---

## Arsitektur Utama Pipeline ML (Input → Proses → Output)

Diagram utama di bawah ini merangkum bagaimana data pasar XAU/USD (M30) diproses oleh **dua model secara paralel** (`MOMENT` untuk arah tren & struktur pasar, `Mamba` untuk deteksi jebakan momentum) lalu disatukan oleh gerbang validasi dan manajemen risiko menjadi **satu keputusan transaksi akhir**:

<div align="center">
  <img src="assets/pipeline_utama.png" alt="FRAME — Arsitektur Utama Pipeline Machine Learning (Input -> Proses -> Output)" width="960" />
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

### 1.1 Prasyarat Sistem
- **Sistem Operasi:** Windows 10 / 11 (wajib untuk launcher `.bat` dan API native terminal `MetaTrader5`).
- **Python:** Python `3.11+` (diverifikasi berjalan normal pada `Python 3.14.2`).
- **Ruang Disk & Internet:** ~3 GB ruang kosong dan koneksi internet saat startup pertama untuk mengunduh backbone `AutonLab/MOMENT-1-large` + `google/flan-t5-large` (~1.3 GB cache HuggingFace sekali unduh).
- **MetaTrader 5 (WAJIB untuk Eksekusi Live Trading):** Terminal **MetaTrader 5 (MT5)** wajib terinstal, login ke broker (**disarankan Akun Demo terlebih dahulu**), simbol `XAUUSD` aktif, dan tombol **Algo Trading** di MT5 menyala. Tanpa MT5 tersambung, eksekusi order pada `LIVE TRADER` diblokir otomatis (*Strict MT5 Execution Gate*) — aplikasi hanya dapat digunakan untuk **Tab `CAUSAL BACKTEST`** dan preview grafik/telemetri pasif.

### 1.2 Langkah Instalasi (Step-by-Step)
1. **Clone repository & masuk ke folder proyek:**
   ```powershell
   git clone https://github.com/ALIFHAIKAL21/FRAME.git
   cd FRAME
   ```
2. **Buat virtual environment bernama `.venv`:**
   *(Wajib bernama `.venv` karena [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) dan [`Install_FRAME.bat`](Install_FRAME.bat) memanggil `.venv\Scripts\python.exe`.)*
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   ```
3. **Install seluruh dependencies Desktop Cockpit:**
   ```powershell
   .venv\Scripts\pip.exe install -r requirements.txt
   ```
   > **Pengguna GPU NVIDIA (Opsional):** Jika ingin inferensi CUDA lebih cepat, install PyTorch CUDA:
   > `.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126`
4. **(Opsional) Pre-download Cache Backbone MOMENT:**
   Agar startup aplikasi pertama lebih cepat, unduh cache HuggingFace lebih dulu lewat terminal:
   ```powershell
   .venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('AutonLab/MOMENT-1-large'); snapshot_download('google/flan-t5-large')"
   ```
5. **(Opsional) Konfigurasi `.env` & Shortcut Desktop:**
   - Buat file `.env` di root proyek jika ingin menimpa kredensial login default (`FLOWDEV_MASTER_USER`, `FLOWDEV_MASTER_PASS`, `FLOWDEV_MASTER_PIN`), koneksi database (`DATABASE_URL`), atau notifikasi Telegram.
   - Jalankan [`Install_FRAME.bat`](Install_FRAME.bat) jika ingin membuat executable `FRAME.exe` dan shortcut Desktop Windows.

---

## 2. Panduan Pengguna Desktop Cockpit

### 2.1 Meluncurkan Aplikasi & Login Gatekeeper
1. Jalankan [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) (atau ketik `.venv\Scripts\python.exe FRAME.py`).
2. Saat dialog **Operator Authentication** ([`auth_dialog.py`](src/frame/security/auth_dialog.py)) muncul, pilih mode akses:
   - **Full Control (`MASTER_TRADER`):** Masukkan Quick PIN **`789012`** *(atau tab Full Login: `alifhaikal` / `sniper2026!`)*.
   - **Read-Only (`AUDITOR_VIEWER`):** Masukkan Quick PIN **`123456`** *(catatan: tombol `EXECUTE SIMULATION` dan kontrol trading live dinonaktifkan pada mode Auditor)*.

### 2.2 Tab 0 — `LIVE TRADER`
- **Syarat Wajib MT5:** Untuk mengeksekusi transaksi (baik Akun **Demo** maupun **Real**), aplikasi **wajib tersambung ke terminal MetaTrader 5** yang sedang aktif & mengaktifkan *Algo Trading* ([`paper_broker.py`](src/frame/live/paper_broker.py)). Jika MT5 belum terhubung, grafik/telemetri AI tetap tampil lewat fallback `Yahoo Finance (GC=F)` / `Market Emulator`, namun seluruh eksekusi order diblokir otomatis.
- **Urutan Operasional Aman:**
  1. Buka aplikasi **MetaTrader 5**, login (**disarankan Akun Demo terlebih dahulu**), pastikan simbol Gold (`XAUUSD` / `XAUUSD.vx`) tampil di *Market Watch*, dan aktifkan tombol **Algo Trading** di MT5.
  2. Di Cockpit, atur modal, *sizing mode*, dan pastikan **Model 4 (`PWF-CV 2018-2026 Fold 4 Dual-Brain`)** terpilih, lalu klik **`TEST MT5 CONNECTION`** hingga status menjadi **`CONNECTED`**.
  3. Klik **`STEP 1: LOCK CONFIGURATION`** untuk mengunci parameter risiko.
  4. Klik **`STEP 2: ARM LIVE AGENT (24/7)`** untuk mengaktifkan pemindaian sinyal & eksekusi otomatis (secara default aplikasi mulai dalam status aman `STANDBY`).
  5. Gunakan **`EMERGENCY CLOSE ALL POSITIONS`** kapan saja untuk menutup seluruh posisi aktif seketika.

### 2.3 Tab 1 — `CAUSAL BACKTEST`
1. Pilih **Period Scope** (tahun `2023–2026` atau rentang bulan), **Initial Capital**, **Position Sizing Mode** (`Dual-Mode Comparison`, `Dynamic Compounding`, atau `Flat 0.01 Lot`), serta **Opportunity Strategy Profile**:
   - `Medallion Dual-Stream` *(Default — kombinasi Anchor MOMENT+Mamba dengan LightGBM SMC Scalper)*.
   - `Ultra-Institutional Baseline` *(Mode murni Dual-Brain MOMENT+Mamba)*.
2. Klik **`EXECUTE SIMULATION`**.
3. Tinjau hasil di 5 tab kanan: **`PERFORMANCE ANALYTICS`** (kurva ekuitas), **`TRADINGVIEW INSPECTOR`** (plot entry/SL/TP per candle), **`MONTHLY BREAKDOWN`**, **`TRADE JOURNAL`** *(double-click baris trade untuk langsung lompat ke candle-nya)*, dan **`SYSTEM DIAGNOSTICS`**.
4. Klik **`EXPORT REPORT (JSON / PNG)`** jika ingin menyimpan laporan hasil simulasi.

### 2.4 Troubleshooting Singkat
- **Aplikasi gagal terbuka / langsung tertutup:** Periksa detail stack trace di `logs/frame_crash.log` atau `logs/faulthandler.log`.
- **Sinyal AI belum muncul di beberapa detik awal:** Model `MOMENT-1-large` sedang dimuat/diunduh di *background thread* agar UI tidak macet; tunggu hingga log/badge status selesai inisialisasi.
- **Muncul pesan *"FRAME Sedang Berjalan (24/7 Active)"*:** Menutup jendela utama akan meminimalkan aplikasi ke **System Tray Windows** (ikon dekat jam taskbar) untuk menjaga sesi background; klik ikon tray untuk membukanya lagi.
- **Tombol `EXECUTE SIMULATION` tidak bisa diklik:** Pastikan Anda login menggunakan PIN **`789012`** (`MASTER_TRADER`), bukan PIN Auditor (`123456`).
- **Order live ditolak / `MT5 dispatcher is not connected`:** Pastikan aplikasi MetaTrader 5 terbuka di Windows, sudah login ke server broker, tombol **Algo Trading** di MT5 aktif, dan sudah klik **`TEST MT5 CONNECTION`**.

```mermaid
flowchart LR
    S1["1. Clone Repo & Buat .venv"] --> S2["2. pip install -r requirements.txt"]
    S2 --> S3["3. Jalankan START_DESKTOP_COCKPIT.bat"]
    S3 --> S4["4. Login Gatekeeper (PIN 789012 = Full Control)"]
    S4 --> T0["Tab 0: LIVE TRADER -> Lock Config -> Arm Agent"]
    S4 --> T1["Tab 1: CAUSAL BACKTEST -> Pilih Periode/Profil -> EXECUTE SIMULATION"]
```

---

# BAGIAN II — DOKUMENTASI METODE MACHINE LEARNING

Alur dokumentasi teknis berikut disusun sesuai urutan rekayasa Machine Learning: **Dataset & Splitting → Algoritma Model → Metode Training → Hasil Evaluasi → Integrasi End-to-End**.

---

## 3. Dataset, Preprocessing, Labeling & Splitting

### 3.1 Dataset Raw & Fitur Scale-Free
- **Sumber Raw:** Data historis MetaTrader 5 (MT5) XAU/USD M30 ([`data/raw/xauusd_m30_raw.csv`](data/raw/xauusd_m30_raw.csv)) sebanyak **99,000 bar** (`2018-05-07` s.d. `2026-10-02` UTC / 8.41 tahun) serta kalender berita High-Impact USD ([`data/raw/high_impact_calendar.csv`](data/raw/high_impact_calendar.csv), 273 event).
- **Data Cleaning ([`src/pipeline/clean.py`](src/pipeline/clean.py)):** Menghapus bar akhir pekan, menandai zona rollover spread lebar (`21:00–22:00 UTC`), menandai *news blackout*, dan melakukan *clamping* pada 4 *bad tick* tanpa menghapus bar agar kontinuitas deret waktu terjaga.
- **Scale-Free Features (15 Channel × 64 Bar):** Harga nominal emas (`$1,160–$5,598`) **tidak** dimasukkan mentah ke model agar model tahan terhadap pergeseran level harga antar tahun. Setelah memotong 127 bar *warmup*, tersisa **98,873 bar** valid ([`data/processed/xauusd_m30_labeled_15ch_98k.parquet`](data/processed/xauusd_m30_labeled_15ch_98k.parquet)):
  - **Ch 1–4:** OHLC ternormalisasi `(Harga - EMA_64(Close)) / ATR_64`.
  - **Ch 5:** `volume_zscore` (rolling 128 bar, *clipped* `[-5, 5]`).
  - **Ch 6–9:** Indikator teknikal kausal (`SMA 9×21 spread / ATR`, `SMI`, histogram SMI, zona reversal).
  - **Ch 10–12:** Fitur struktur pasar (`Order Block`, `Liquidity Sweep`, `Valuation Regime` berbasis fraktal 5-bar kausal).
  - **Ch 13–15:** Fitur makro timeframe H4 (`trend velocity`, `market structure`, `expansion persistence`) dengan `.shift(1)` ketat (*zero lookahead*).

```mermaid
flowchart LR
    R1["MT5 XAU/USD M30 (99,000 Bar)"] --> CL["Cleaning: Weekend, Rollover, Bad Tick"]
    R2["High-Impact News CSV (273 Event)"] --> CL
    CL --> FE["Transformasi 15 Channel Scale-Free + H4 Causal Shift"]
    FE --> TRM["Trim 127 Bar Warmup -> 98,873 Bar Siap Pakai"]
```

---

### 3.2 Labeling Dataset (Per Model)
Karena kedua model memiliki tugas berbeda, target label dibuat terpisah untuk masing-masing model.

#### 3.2.1 Labeling Model 1 — MOMENT (5-Class Triple Barrier)
Setiap bar disimulasikan ke depan maksimal `16 bar` (8 jam) ([`src/labeling/triple_barrier.py`](src/labeling/triple_barrier.py)) dengan Stop Loss struktural (`1.0–3.5 × ATR`) dan potongan biaya (`spread 0.75 pip + komisi $0.035/oz`). Jika TP dan SL tersentuh di bar yang sama, SL dianggap kena lebih dulu (*worst-case rule*):
- `0: HOLD` (39.82%) — tidak ada keunggulan bersih.
- `1: BUY_1R` (15.78%) & `2: BUY_2R` (13.58%) — target `+1R` / `+2R` tercapai.
- `3: SELL_1R` (15.88%) & `4: SELL_2R` (14.95%) — target `+1R` / `+2R` tercapai.

```mermaid
flowchart TD
    L1["Bar t: Hitung Structural SL (1.0-3.5x ATR) & TP 1R/2R (+ Biaya)"] --> L2["Simulasi 16 Bar Ke Depan (t+1 s.d. t+16)"]
    L2 --> L3{"TP atau SL Tersentuh?"}
    L3 -->|"Keduanya di Bar Sama / SL Kena"| C0["Label 0: HOLD"]
    L3 -->|"Tidak Kena (Time Barrier)"| C0
    L3 -->|"TP BUY Kena Dulu"| CB["Label 1 (BUY_1R) / Label 2 (BUY_2R)"]
    L3 -->|"TP SELL Kena Dulu"| CS["Label 3 (SELL_1R) / Label 4 (SELL_2R)"]
```

#### 3.2.2 Labeling Model 2 — Mamba (2-Class Directional Trap)
Mendeteksi jebakan likuiditas cepat dalam **2 bar ke depan (`t+1, t+2`)**:
- `Bull Trap = 1`: Bar `t` tutup naik (`close_t > close_{t-1}`), tetapi dalam 2 bar harga turun `>= 1.4 × ATR(14)` dan kenaikan lanjutan `< 0.6 × ATR(14)`.
- `Bear Trap = 1`: Bar `t` tutup turun (`close_t < close_{t-1}`), tetapi dalam 2 bar harga naik `>= 1.4 × ATR(14)` dan penurunan lanjutan `< 0.6 × ATR(14)`.
- Sampel diberi bobot volatilitas: `clip(ATR14 / 15.0, 0.5, 2.5)`.

```mermaid
flowchart TD
    M1["Ambil Bar t & Horizon 2 Bar (t+1, t+2) + ATR(14)"] --> M2{"Arah Candle Bar t?"}
    M2 -->|"Candle Naik"| M3{"Turun >= 1.4x ATR & Naik < 0.6x ATR?"}
    M2 -->|"Candle Turun"| M4{"Naik >= 1.4x ATR & Turun < 0.6x ATR?"}
    M3 -->|"Ya"| BT["bull_trap = 1"]
    M3 -->|"Tidak"| B0["bull_trap = 0"]
    M4 -->|"Ya"| ST["bear_trap = 1"]
    M4 -->|"Tidak"| S0["bear_trap = 0"]
    BT --> W["Output Label [2] + Bobot ATR"]
    B0 --> W
    ST --> W
    S0 --> W
```

---

### 3.3 Data Augmentation
- **MOMENT:** Diterapkan **hanya saat training** (`if self.training`) pada layer `PatchEmbedding` ([`src/models/moment_model.py`](src/models/moment_model.py), [`scripts/train_moment_15ch_pretrained.py`](scripts/train_moment_15ch_pretrained.py)) berupa **Gaussian Jittering** (`std = 0.01`) dan **Temporal Patch Masking** (menutup acak `10%–12.5%` patch agar model tidak menghafal pola lokal).
- **Mamba:** Tidak memakai augmentasi input; regularisasi dilakukan lewat *dropout* (`0.15`).

```mermaid
flowchart LR
    X["Window Input (B, 15, 64)"] --> CHK{"Mode Training & Model MOMENT?"}
    CHK -->|"Ya (MOMENT Train)"| J["Tambah Gaussian Jitter (std = 0.01)"]
    J --> PM["Temporal Patch Masking (Drop 10%-12.5% Patch)"]
    PM --> OUT1["Masuk ke Transformer Encoder"]
    CHK -->|"Tidak (Eval / Model Mamba)"| OUT2["Bypass Tanpa Augmentasi Input"]
```

---

### 3.4 Dataset Splitting (Train / Validation / Test)
Untuk mencegah kebocoran autokorelasi (*time-series leakage*), proyek menerapkan **Expanding Purged Walk-Forward Cross-Validation (PWF-CV)** dengan jeda **Purge 16 bar + Embargo 48 bar** (total zona buang **64 bar = 32 jam** di antara Train dan OOS Test):
- **Fold 1:** Train `2018–2022` → Buffer 64 bar → OOS Test `2023`
- **Fold 2:** Train `2018–2023` → Buffer 64 bar → OOS Test `2024`
- **Fold 3:** Train `2018–2024` → Buffer 64 bar → OOS Test `2025`
- **Fold 4 (Checkpoint Terbaik/Produksi):** Train `2018–2025` (`90,208` bar) → Buffer 64 bar → OOS Test `2026` (`8,665` bar / `8,602` window)

> **Catatan Transparansi Evaluasi:** Pada implementasi PWF-CV dan skrip training utama, data OOS tiap fold digunakan sebagai `val_loader` untuk *early stopping* dan pemilihan checkpoint terbaik (belum dipisahkan menjadi 3 split murni: *Train / Val / Sealed Test* di dalam tiap fold).

```mermaid
flowchart LR
    ALL["Dataset Berurut Waktu (98,873 Bar: 2018-2026)"] --> F1["Fold 1: Train 2018-2022 | Gap 64 | Test 2023"]
    ALL --> F2["Fold 2: Train 2018-2023 | Gap 64 | Test 2024"]
    ALL --> F3["Fold 3: Train 2018-2024 | Gap 64 | Test 2025"]
    ALL --> F4["Fold 4: Train 2018-2025 (90,208) | Purge 16 + Embargo 48 | OOS 2026 (8,665)"]
```

---

## 4. Algoritma Machine Learning (Dibahas Satu per Satu)

### 4.1 Model 1: `MOMENT-1-large` + LoRA (Time-Series Transformer)
- **Algoritma Dasar:** Arsitektur **Transformer Encoder** berbasis `T5EncoderModel` (`google/flan-t5-large`, 24 layer, `d_model = 1024`, 16 attention head) yang telah melalui *self-supervised pretraining* pada miliaran titik deret waktu.
- **Mekanisme Kerja:**
  1. Matriks input `(B, 15, 64)` dipecah menjadi **8 patch non-overlapping** masing-masing 8 bar (`15 × 8 = 120` dimensi/patch).
  2. Proyeksi linear + *positional embedding* mengubah 8 patch menjadi token laten `(B, 8, 1024)`.
  3. 24 blok *Multi-Head Self-Attention* memodelkan relasi makro antar segmen waktu 4-jaman sepanjang window 32 jam.
  4. **LoRA (Low-Rank Adaptation):** Matriks atensi asli $W_0$ tetap beku, dan adaptasi pola XAU/USD dipelajari lewat jalur paralel berperingkat rendah pada `q, k, v, o`:
     $$h = W_0 x + \frac{\alpha}{r} (B A x), \quad r = 16$$
  5. *Mean pooling* pada 8 token menghasilkan vektor `1024-d` yang dipetakan ke 5 probabilitas kelas aksi.

```mermaid
flowchart LR
    I["Input Tensor (B, 15, 64)"] --> P["Patchify 8x8 -> (B, 8, 120)"]
    P --> E["Linear Projection + PosEmb -> (B, 8, 1024)"]
    E --> T["24x T5 Transformer Encoder (Frozen + LoRA q,k,v,o)"]
    T --> MP["Mean Pooling -> (B, 1024)"]
    MP --> H["LayerNorm + Dropout + Linear Head"]
    H --> O["Softmax 5 Kelas (HOLD, BUY 1R/2R, SELL 1R/2R)"]
```

### 4.2 Model 2: `Micro-BiMamba4TS` (Bidirectional Selective State Space Model)
- **Algoritma Dasar ([`src/models/mamba_model.py`](src/models/mamba_model.py)):** **Selective State Space Model (S6)** murni PyTorch tanpa *Self-Attention*. Jika Transformer merata-ratakan konteks melalui bobot atensi, SSM melacak dinamika sistem kontinu–diskrit bar demi bar.
- **Mekanisme Kerja:**
  1. Input `(B, 15, 64)` diproyeksikan ke ruang laten `(B, 64, 128)`.
  2. Data dipindai oleh **2 layer Forward** dan **2 layer Backward** (urutan waktu dibalik) secara paralel.
  3. Di dalam setiap blok `FastSelectiveSSM`:
     - Sinyal melewati *causal depthwise* `Conv1d (kernel=4)` + aktivasi `SiLU` dan cabang gerbang perkalian $z$.
     - Model menghitung parameter selektif yang **bergantung pada input saat itu**: step waktu $\Delta_t$, proyeksi input $B_t$, dan proyeksi output $C_t$, serta matriks peluruhan log-spaced $A$ (inisialisasi HiPPO).
     - State rekuren $h_t$ diperbarui setiap bar:
       $$h_t = \exp(A \Delta_t) \cdot h_{t-1} + (\Delta_t B_t) \cdot u_t, \qquad y_t = C_t h_t + D u_t$$
  4. State bar terakhir dari arah maju (`128-d`) dan mundur (`128-d`) digabung (`256-d`), masuk ke MLP Head, lalu `Sigmoid` menghasilkan `[p_bull_trap, p_bear_trap]`.

```mermaid
flowchart LR
    X["Input Tensor (B, 15, 64)"] --> PR["Linear Proj + LayerNorm -> (B, 64, 128)"]
    PR --> FWD["2x Forward Selective SSM (Conv1d + S6 Recurrence)"]
    PR --> BWD["Flip Time -> 2x Backward Selective SSM"]
    FWD --> SF["Final State Forward (B, 128)"]
    BWD --> SB["Final State Backward (B, 128)"]
    SF --> CAT["Concat (B, 256) -> MLP Head (GELU)"]
    SB --> CAT
    CAT --> SIG["Sigmoid -> p_bull_trap, p_bear_trap"]
```

---

## 5. Metode Training (Per Model)

Kedua model dilatih **secara terpisah dan asimetris** (bukan *end-to-end* bersama) agar representasi pretrained MOMENT tidak rusak (*catastrophic forgetting*).

### 5.1 Metode Training Model 1 — MOMENT-1-large (PEFT / LoRA + Continual PWF-CV)
- **Transfer Learning:** Bobot dasar `AutonLab/MOMENT-1-large` (**341.23M parameter**) **dibekukan 100%**. Hanya `PatchEmbedding15ch`, adapter **LoRA** (`r=16, alpha=32, dropout=0.05` pada `q, k, v, o`), dan `ClassificationHead` yang dilatih (**3.28M parameter = 0.954%**).
- **Loss Function ([`src/models/loss.py`](src/models/loss.py)):** `DirectionalFocalLoss` — *Class-Balanced Focal Loss* ($\gamma = 2.0$, `alpha = [0.30, 1.10, 1.20, 1.10, 1.20]`) ditambah *Directional Auxiliary BCE Loss* ($\lambda_{\text{dir}} = 0.5$) untuk mencegah prediksi terbalik arah (`BUY` vs `SELL`).
- **Optimasi & Continual Learning ([`src/models/trainer.py`](src/models/trainer.py)):** `AdamW` (`lr = 5e-5`, `weight_decay = 0.01`), `FP16 AMP`, *gradient accumulation* `2` (effective batch `128`), `Cosine Warmup LR`, dan *early stopping* berbasis *Composite Score* (`0.4 × SignalPrec + 0.4 × DirAcc + 0.2 × MacroF1`). Fold 2–4 melakukan *warm-start* dari checkpoint fold sebelumnya.

```mermaid
flowchart LR
    WS["Warm-Start Checkpoint Fold Sebelumnya (Fold 1 dari Pretrained)"] --> FZ["Freeze Backbone 341.2M + Aktifkan LoRA r=16 (3.28M)"]
    FZ --> FW["Forward Batch (64 x 2 Accum, FP16 AMP)"]
    FW --> LS["Hitung DirectionalFocalLoss (Gamma 2.0 + Aux Dir 0.5)"]
    LS --> OP["Update AdamW (lr 5e-5) + Cosine Warmup + Grad Clip 1.0"]
    OP --> EV{"Composite Score Membaik?"}
    EV -->|"Ya"| SV["Simpan moment_fold4.pt"]
    EV -->|"Tidak (Patience Habis)"| STOP["Early Stopping"]
```

### 5.2 Metode Training Model 2 — Micro-BiMamba4TS (Supervised From Scratch)
- **Strategi:** Seluruh **310,210 parameter** dilatih dari nol per fold secara independen terhadap MOMENT.
- **Loss Function:** `MambaDirectionalFocalLoss` (Binary Focal Loss $\gamma = 2.0$, $\alpha = 0.6$) dikalikan bobot volatilitas ATR.
- **Optimasi & Schedule:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`10 epoch`, `batch = 128`, *gradient clipping* `1.0`), menyimpan checkpoint terbaik berdasarkan `val_loss` terendah.

```mermaid
flowchart LR
    INIT["Init MicroBiMamba4TS From Scratch (310,210 Params)"] --> MB["Forward Batch (128 Window x 15ch x 64 Bar)"]
    MB --> MLS["MambaDirectionalFocalLoss (Gamma 2.0, Alpha 0.6) x ATR Weight"]
    MLS --> MOP["AdamW (lr 1e-3) + CosineAnnealingLR (10 Epoch) + Clip 1.0"]
    MOP --> MEV{"Val Loss Terendah?"}
    MEV -->|"Ya"| MSV["Simpan mamba_fold4.pt"]
    MEV -->|"Tidak"| NEXT["Lanjut Epoch Berikutnya"]
```

---

## 6. Hasil Evaluasi & Score Akhir (Checkpoint Terbaik)

Evaluasi di bawah ini diambil langsung dari metadata checkpoint terbaik (**Fold 4**: [`checkpoints/pwf_cv_2018/moment_fold4.pt`](checkpoints/pwf_cv_2018/moment_fold4.pt) dan [`checkpoints/pwf_cv_2018/mamba_fold4.pt`](checkpoints/pwf_cv_2018/mamba_fold4.pt)) serta laporan resmi [`reports/pwf_cv_dual_brain_2018_report.json`](reports/pwf_cv_dual_brain_2018_report.json).

### 6.1 Metrik Klasifikasi per Model Terbaik
| Model & Checkpoint | Epoch Terbaik | Train Metrics | Val / OOS Test Loss | Score / Metrik Klasifikasi OOS (2026) |
| :--- | :---: | :--- | :---: | :--- |
| **MOMENT-1-large + LoRA**<br>`moment_fold4.pt` | `7` | *Tidak tersimpan di file `.pt`* | `1.1179` | **Composite Score: `0.3097`**<br>Accuracy: `27.18%` · Macro F1: `0.2573`<br>Non-HOLD Precision: `23.37%` · Dir. Acc: `41.20%` |
| **Micro-BiMamba4TS**<br>`mamba_fold4.pt` | `4` | *Tidak tersimpan di file `.pt`* | `0.02475` *(Focal)* | *Binary Acc/AUC tidak tersimpan di file `.pt`* |

> **Insight Jujur untuk Interview:** Akurasi klasifikasi mentah 5-kelas MOMENT terlihat rendah (`27.18%`, Dir. Acc `41.20%`) karena mayoritas bar M30 bersifat *noisy* (`HOLD` 39.8%) dan sinyal mentah baru menjadi efektif setelah disaring oleh *confidence threshold* ($\tau \ge 0.32$), *Mamba trap veto*, serta manajemen rasio *Risk-Reward* (`1:1.8` hingga `1:2.7`).

```mermaid
flowchart LR
    E1["moment_fold4.pt (Epoch 7)"] --> S1["OOS 2026 (8,602 Window): Loss 1.1179, Composite 0.3097"]
    E2["mamba_fold4.pt (Epoch 4)"] --> S2["OOS Focal Val Loss: 0.02475"]
    S1 --> S3["Sinyal Mentah Perlu Gating Confidence + Mamba Veto"]
    S2 --> S3
```

### 6.2 Hasil Simulasi Trading Dual-Brain OOS & 3 Scientific Gates
Simulasi dijalankan dengan modal awal **`$250.00`**, biaya transaksi realistis (spread, slippage, komisi), eksekusi *next-open*, dan **Monte Carlo 1,000 iterasi**:

| Periode Uji (OOS) | Total Trade | Win Rate | Net PnL | Profit Factor | Sharpe Ratio | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 3 (OOS 2025)** | 52 | 50.00% | `+$84.83` | 1.23 | 0.64 | 33.23% |
| **Fold 4 (OOS 2026)** | 135 | 60.74% | `+$636.12` | 1.70 | 3.09 | 17.20% |
| **Gabungan OOS (2025–2026)** | **187** | **57.75%** | **`+$720.95`** | **1.56** | **1.30** | **33.23%** |

- **Status 3 Scientific Gates (`all_gates_passed: false`):**
  - **Gate 1 (Sharpe $\ge 1.40$):** **FAIL** (Sharpe gabungan `1.30`; performa kuat masih terkonsentrasi di tren 2026, sedangkan 2025 masih marginal).
  - **Gate 2 (Monte Carlo P95 DD $\le 18\%$):** **PASS** pada P95 (`-16.01%`), namun P5 *tail-risk* mencapai `-54.59%` dengan probabilitas menyentuh *circuit breaker* `99.2%`.
  - **Gate 3 (Net Profit Factor $\ge 1.35$):** **PASS** (`PF = 1.56`).

```mermaid
flowchart TD
    C1["moment_fold4.pt + mamba_fold4.pt"] --> BT["Simulasi OOS PWF-CV (2025 & 2026, Modal $250)"]
    BT --> M["187 Trade | WR 57.75% | Net +$720.95"]
    M --> G1["Gate 1: Sharpe 1.30 < 1.40 (FAIL)"]
    M --> G2["Gate 2: MC P95 DD -16.01% (PASS, P5 -54.59%)"]
    M --> G3["Gate 3: Net PF 1.56 >= 1.35 (PASS)"]
    G1 --> V["Verdict: all_gates_passed = false (Perlu Penguatan Generalisasi 2025)"]
    G2 --> V
    G3 --> V
```

---

## 7. Gambaran Keseluruhan Pipeline (End-to-End Integration)

Secara menyeluruh, seluruh bagian di atas menyatu dalam alur produksi yang kausal di [`src/frame/live/agent.py`](src/frame/live/agent.py) dan [`src/frame/gui/worker.py`](src/frame/gui/worker.py):

1. **Data & Fitur (Bab 3):** Data M30 mentah diubah menjadi tensor `15 channel × 64 bar` yang invarian terhadap level harga nominal.
2. **Model & Training (Bab 4–5):** **MOMENT** (Transformer arah) dan **Mamba** (SSM anti-trap) dilatih terpisah dengan *Purge + Embargo* hingga menghasilkan checkpoint terbaik Fold 4.
3. **Inferensi & Eksekusi (Bab 6 → Live/Backtest):**
   - **MOMENT** menghasilkan probabilitas 5 kelas. Jika keyakinan `< 0.32` atau margin atas `HOLD < 0.01`, keputusan otomatis `HOLD`.
   - Jika MOMENT memberi sinyal `BUY`/`SELL`, **Mamba** memeriksa probabilitas trap pada arah tersebut. Bila risiko trap `>= 0.35` (live) atau `>= 0.42` (PWF-CV), transaksi **dibatalkan (Veto)**.
   - Sinyal yang lolos masuk ke **Deterministic Risk & OMS Layer** (News Blackout, Session Window, EMA200 Trend Filter, Structural SL/TP, Breakeven `+0.75R`, Ratchet `+1.2R`, Trailing `+1.5R`, Friday Close-Out).

*(Catatan repositori: selain arsitektur utama Dual-Brain MOMENT + Mamba di atas, repositori juga memuat eksperimen pendamping `Dual LightGBM SMC` di [`scripts/train_smc_lightgbm_expert.py`](scripts/train_smc_lightgbm_expert.py) serta modul workstation/cloud/tablet di `src/frame/` dan `src/frame_tablet/`.)*

```mermaid
flowchart TD
    R["1. Raw Data: MT5 XAU/USD M30 + News Calendar"] --> P["2. Cleaning & 15-Channel Scale-Free Tensor (15 x 64)"]
    P --> TR["3. PWF-CV Training (Purge 16 + Embargo 48 Bar)"]
    TR --> B1["Brain 1: MOMENT-1-large + LoRA (moment_fold4.pt)"]
    TR --> B2["Brain 2: Micro-BiMamba4TS SSM (mamba_fold4.pt)"]
    B1 --> G1{"Conf >= 0.32 & Margin >= 0.01?"}
    G1 -->|"Tidak"| HOLD["HOLD / Standby"]
    G1 -->|"Ya (BUY / SELL)"| G2{"Mamba Trap >= Cutoff?"}
    B2 --> G2
    G2 -->|"Ya (Trap Terdeteksi)"| HOLD
    G2 -->|"Tidak (Aman)"| OMS["4. Deterministic Risk Gate & 4-Stage OMS"]
    OMS --> OUT["5. Output Eksekusi + Audit PWF-CV / Monte Carlo"]
```
