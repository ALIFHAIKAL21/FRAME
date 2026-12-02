<div align="center">

<img src="assets/LOGO_UTAMA.jpg" alt="FRAME — Flowdev Recurrent Algorithmic Trade Engine" width="520" />

# FLOWDEV RECURRENT ALGORITHMIC TRADE ENGINE

**PROYEK EXPERIMENTAL PENERAPAN ALGORITMA MACHINE LEARNING UNTUK AGENT TRADING PADA INSTRUMEN XAU/USD**

<sub>Aplikasi Desktop Trading & Riset AI (Dual-Model Deep Learning) untuk Emas XAU/USD (Timeframe 30 Menit)</sub>

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MOMENT](https://img.shields.io/badge/Model%201-MOMENT--1--large%20%2B%20LoRA-0F172A?style=flat-square)
![Mamba](https://img.shields.io/badge/Model%202-Micro--BiMamba4TS-00BFA5?style=flat-square)
![UI](https://img.shields.io/badge/Desktop-PySide6%20Cockpit-41CD52?style=flat-square&logo=qt&logoColor=white)

</div>

**FRAME** (*Flowdev Recurrent Algorithmic Trade Engine*) adalah **proyek riset kuantitatif eksperimental** berbasis aplikasi desktop untuk merancang, menguji, dan mengamati **agen trading algoritmik berbasis Machine Learning** pada instrumen emas **XAU/USD** *timeframe* **30 menit (M30)**.

Secara arsitektural, proyek ini menerapkan paradigma **Supervised Time-Series Deep Learning** (*bukan bot grid/martingale dan bukan LLM wrapper*) dengan menggabungkan **dua model jaringan saraf berbeda mekanisme (*Dual-Brain*)** serta **gerbang manajemen risiko deterministik**:

1. **Representasi Input *Scale-Free* `(15 × 64)`:** Alih-alih menyuapkan harga nominal dolar yang rentan bergeser antar rezim pasar (*Covariate Shift*), setiap candle M30 yang ditutup diubah secara kausal (*zero lookahead*) menjadi **15 fitur teknikal & struktur pasar ternormalisasi** terhadap `EMA-64` dan `ATR-64` pada jendela historis **`64` bar (`32` jam)**.
2. **Model 1 — `AutonLab/MOMENT-1-large + LoRA` (*Macro Direction Classifier*):** Memanfaatkan *Time-Series Transformer Foundation Model* (`344.5M` parameter; `341.23M` bobot dasar dibekukan, hanya **`3.28M` / `0.954%`** bobot adapter **LoRA `r=16`** + *head* yang dilatih). Model dilatih dengan **Directional Focal Loss** terhadap target **5-kelas Triple Barrier** (`HOLD`, `BUY_1R`, `BUY_2R`, `SELL_1R`, `SELL_2R`) net-of-cost.
3. **Model 2 — `Micro-BiMamba4TS SSM` (*Micro Sequential Trap Inspector*):** *Bidirectional Selective State Space Model (`S6`)* ringan (`310K` parameter, kompleksitas linear $O(L)$) yang memindai urutan 64 bar secara **maju dan mundur** untuk menghitung probabilitas anomali **Bull Trap / Bear Trap**, guna menyaring sinyal *breakout* palsu.
4. **Dual-Brain Fusion Gate & Validasi Kronologis (`PWF-CV`):** Sinyal dari `MOMENT` wajib lolos ambang keyakinan dan gerbang veto `Micro-BiMamba4TS` sebelum masuk ke aturan risiko & **4-Stage OMS**. Seluruh dataset historis (`2018–2026`, `98,873` bar valid) divalidasi secara kronologis via **Purged Walk-Forward Cross-Validation (`PWF-CV`)** dengan zona buang `64` bar (`Purge + Embargo`) anti-leakage.

> [!IMPORTANT]
> **STATUS PROYEK: EKSPERIMENTAL & MASIH DALAM TAHAP PENGEMBANGAN AKTIF**
>
> **FRAME bukan sistem trading siap pakai (*production-ready*).** Proyek ini merupakan **eksperimen riset Machine Learning yang masih membutuhkan waktu, kalibrasi lanjutan, pengujian lintas rezim jangka panjang, serta pengembangan teknis lebih jauh** untuk mencapai performa dan stabilitas yang konsisten di pasar nyata.

---

### Pratinjau Fitur Utama & Status Kesiapan

1. **`LIVE SIGNAL` — Prediksi Sinyal Real-Time Dua Model AI (`M30 XAU/USD`)**

   > Membaca data candle M30 secara langsung untuk menampilkan probabilitas arah **`MOMENT-1-large`** (`BUY / SELL / HOLD`), skor bahaya jebakan **`Micro-BiMamba4TS`**, zona pantau masuk, batas `SL`, dan target `TP` pada grafik *real-time* (`Stage 0 • Standby`).
   >
   > **Status: `TAHAP PENGEMBANGAN AKTIF` — Belum Sepenuhnya Optimal.** Kalibrasi probabilitas pada kondisi pasar yang cepat berubah (*choppy / high-volatility*) masih terus disempurnakan dan akurasi sinyal di pasar riil masih dalam fase observasi.

2. **`CAUSAL BACKTEST` — Simulator Audit Historis & Analitik**

   > Menguji perilaku model dan aturan *exit* **`4-Stage OMS`** secara kausal *bar-by-bar* (`t` tutup → masuk di *Open* `t+1`) dengan memperhitungkan *spread*, *slippage*, dan biaya transaksi, lengkap dengan grafik saldo/*drawdown*, rincian bulanan, jurnal trade, serta **TradingView Inspector**.
   >
   > **Status: `FUNGSI RISET & EVALUASI` — Terus Disempurnakan.** Sensitivitas hasil terhadap perbedaan rezim tahun (`2023–2025` vs `2026`) serta penyetelan parameter *exit* masih terus diaudit dan disempurnakan secara bertahap.

3. **`LIVE TRADING 24/7 AUTONOMOUS` — Eksekusi Otomatis MetaTrader 5 *(Eksperimental)***

   > Menghubungkan gerbang keputusan *Dual-Brain AI* langsung ke pengiriman order otonom MetaTrader 5 lengkap dengan pengunci konfigurasi, proteksi harian/mingguan, *news/rollover gate*, dan *Weekend Shield*.
   >
   > **Status: `TAHAP AWAL PENGEMBANGAN` — Sangat Eksperimental.** Fitur otonom ini **masih membutuhkan banyak pengembangan lebih lanjut, optimalisasi kestabilan inferensi, serta uji coba *forward test* jangka panjang** sebelum layak berjalan otonom. **Dilarang dijalankan tanpa pengawasan pada akun dana riil.**

> [!WARNING]
> **CATATAN KETIDAKOPTIMALAN, BUG & DISCLAIMER RISIKO**
> - **Wajar Selama Tahap Riset & Uji Coba:** Karena proyek masih aktif dikembangkan, **performa model yang belum optimal, inkonsistensi hasil antar periode pasar, perubahan perilaku setelah pembaruan kode, serta kemunculan bug pada aplikasi maupun pipeline model adalah hal yang wajar** dan terus diperbaiki secara bertahap.
> - **Belum Lulus Syarat Produksi:** Audit ilmiah internal masih berstatus belum memenuhi seluruh gerbang kelayakan produksi penuh *(lihat [`reports/pwf_cv_dual_brain_2018_report.json`](reports/pwf_cv_dual_brain_2018_report.json))*.
> - **Wajib Akun Demo & Bukan Nasihat Keuangan:** Semua fitur, sinyal AI, dan simulasi bersifat riset/edukasi, bukan rekomendasi investasi. Uji selalu di **Akun Demo MT5** dan simpan kredensial/PIN pribadi hanya di file `.env` lokal Anda.

---

### Navigasi Cepat
*(Seluruh bagian utama disusun berurutan ke dalam **3 dropdown (`▶`)** agar mudah dibaca bertahap — klik judul dropdown di bawah untuk membuka isi lengkapnya.)*

1. **[1. Showcase Software dan Fitur](#1-showcase-software-dan-fitur)** — [Antarmuka Cockpit](#1-showcase-software-dan-fitur) · [A. Hasil Simulasi Backtest ($250)](#a-hasil-simulasi-backtest-modal-250-usd) · [B. Uji Sinyal Live Murni Model ML](#b-pengujian-sinyal-live-murni-model-ml)
2. **[2. Pengembangan dan Pelatihan Model Machine Learning](#2-pengembangan-dan-pelatihan-model-machine-learning)** — [Gambaran Utama](#gambaran-utama-sistem-input--proses--output) · [1. Dataset & PWF-CV](#1-dataset) · [2. Arsitektur Dual-Brain](#2-arsitektur-dan-algoritma-ai) · [3. Pelatihan Model](#3-pelatihan-model-ai) · [4. Pengujian & Evaluasi](#4-pengujian--evaluasi-sistem)
3. **[3. Panduan Penggunaan Software](#3-panduan-penggunaan-software)** — [1. Syarat & Cara Install (.venv / MT5)](#1-cara-install--syarat-wajib) · [2. Cara Pakai Desktop Cockpit](#2-cara-pakai-aplikasi-desktop-cockpit) · [Solusi Masalah Umum](#23-solusi-masalah-umum)

---

## 1. Showcase Software dan Fitur

<details>
<summary><b>Klik untuk membuka Showcase Software &amp; Fitur</b> — <i>Antarmuka Utama Cockpit, Hasil Simulasi Backtest ($250), &amp; Pengujian Sinyal Live Murni Model ML</i></summary>

Aplikasi desktop **FRAME** menyatukan dua ruang kerja utama dalam satu jendela: **`LIVE TRADER`** untuk eksekusi MetaTrader 5 secara *real-time* dan **`CAUSAL BACKTEST`** untuk audit performa model pada data historis.

<div align="center">
  <img src="assets/showcase.png" alt="FRAME Desktop Cockpit — Tab Live Trader & Panel Diagnosa AI" width="900" />
  <br />
  <sub><b>Antarmuka Utama (<code>LIVE TRADER</code>):</b> Panel kiri mengatur koneksi MT5, modal (<code>$250</code>), sizing lot, &amp; aturan <i>4-Stage OMS</i> terkunci; bagian tengah menampilkan grafik MT5 (<code>XAUUSD.vx</code>); panel kanan menampilkan probabilitas <code>MOMENT</code> (<code>HOLD 43.9% | BUY 19.2% | SELL 36.9%</code>) serta skor bahaya jebakan <code>Mamba</code> secara langsung.</sub>
</div>

---

### A. Hasil Simulasi Backtest (Modal 250 USD)

Ringkasan uji *backtest* langsung di dalam aplikasi (**`Dual-Mode Comparison`**, modal awal **`$250.00`**, strategi **`Medallion Dual-Stream`**, periode *out-of-sample* `Jan–Okt 2026`):

| Ringkasan Performa Backtest (`2026`) | Nilai Aktual di Cockpit | Makna Singkat |
| :--- | :--- | :--- |
| **Total Transaksi & Akurasi** | **`127` Trade** (`71` Menang / `56` Kalah · **Win Rate `55.91%`**) | Lebih dari separuh eksekusi berakhir positif dengan rasio untung/rugi (**Profit Factor `2.22`**). |
| **Flat `0.01` Lot vs Dynamic Compound** | **Flat:** **`$1,129.55`** (`+351.8%`, Max DD `13.7%`)<br>**Dynamic (Cap `0.04L`):** **`$2,809.08`** (`+$2,559.08` / `+1,023.6%`) | Dengan lot tetap tanpa bunga-berbunga, saldo tetap naik ~`4.5×`; dengan *compounding* terukur tumbuh menjadi **`$2,809.08`**. |
| **Kontrol Risiko & Konsistensi** | **Max Drawdown `16.87%`** · **Lowest Dip `$240.64`** · **`10/10` bulan positif** | Penurunan saldo terendah terjaga tipis (`-$9.36` di bawah modal awal `$250`) dan tiap bulan mencatat profit bersih. |

*(Catatan: Tangkapan ini memakai profil gabungan `Dual-Stream` + `Dynamic Compounding`; hasil murni model utama tanpa compounding (`$250 flat` → `$1,050.44`) dan batasan risetnya dibahas transparan di [Bab 4.1](#41-simulasi-backtest-causal-modal-250-usd).)*

#### 1. Performance Analytics (`Kurva Saldo & Drawdown`)
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165741.png" alt="Performance Analytics — Kurva Saldo Flat vs Dynamic & Drawdown 2026" width="900" />
  <br />
  <sub>Perbandingan pertumbuhan ekuitas <code>Flat 0.01L</code> (<code>$1,129.55</code> / <code>+351.8%</code>) vs <code>Dynamic Compounding</code> (<code>$2,809.08</code> / <code>+1,023.6%</code>) beserta area drawdown maksimal <code>16.87%</code>.</sub>
</div>

#### 2. Monthly Breakdown (`Jan–Okt 2026`)
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165732.png" alt="Monthly Breakdown — Performa Bulan ke Bulan Jan-Okt 2026" width="900" />
  <br />
  <sub>Seluruh <code>10/10</code> bulan menghasilkan profit bersih (mulai <code>+$23.85</code> pada April hingga <code>+$1,035.72</code> pada Februari), menumbuhkan modal awal <code>$250</code> ke <code>$2,809.08</code>.</sub>
</div>

#### 3. Audit Candle per Transaksi (`TradingView Inspector`)

- **Contoh 1 — Menang (`Max TP`, `+$69.28`):** `2026-10-01 16:00` · `SELL 0.04L` (`$4,178.12 → $4,160.63`), target ekspansi tersentuh penuh.
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165620.png" alt="TradingView Inspector — Menang Max TP SELL 0.04L +$69.28" width="900" />
</div>

- **Contoh 2 — Menang (`Target TP`, `+$16.92`):** `2026-10-02 14:00` · `BUY 0.01L` (`$4,182.90 → $4,199.89`), sinyal *scalp* tepat menangkap lonjakan naik.
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165608.png" alt="TradingView Inspector — Menang Target TP BUY 0.01L +$16.92" width="900" />
</div>

- **Contoh 3 — Proteksi OMS (`Stale Decay Stop`, `-$38.64`):** `2026-10-01 19:30` · `SELL 0.04L` (`$4,166.76 → $4,176.25`), rugi dipotong lebih awal sebelum menyentuh SL penuh (terlihat harga langsung berbalik naik tinggi sesudahnya).
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165558.png" alt="TradingView Inspector — Stale Decay Stop SELL 0.04L -$38.64" width="900" />
</div>

- **Contoh 4 — Kalah Terukur (`Stop Loss`, `-$9.36`):** `2026-01-08 07:30` · `BUY 0.01L` (`$4,426.58 → $4,417.29`), kerugian langsung dibatasi ketat di batas `SL` awal tanpa eskalasi lot.
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165642.png" alt="TradingView Inspector — Stop Loss BUY 0.01L -$9.36" width="900" />
</div>

---

### B. Pengujian Sinyal Live Murni Model ML

Pada tangkapan **`MT5 LIVE CHART`** ini (**status `Stage 0 • Standby`, tanpa membuka order live**), model membaca *feed* harga riil MetaTrader 5 (**`ValetaxIntl-Live2 // XAUUSD.vx`**) untuk mengeluarkan **prediksi sinyal murni AI** secara *real-time* agar akurasinya dapat dievaluasi langsung terhadap gerak harga berikutnya.

| Aspek Evaluasi Sinyal Live | Rincian Prediksi Murni Model AI vs Realisasi Harga |
| :--- | :--- |
| **Tangkapan Sinyal Murni Model** | Saat harga berada di `Bid $3,621.67 / Ask $3,622.00` (Spread `$0.33`, `ATR $10.97`), panel **`ML/DL PREDICTION (RAW BRAIN)`** mengeluarkan sinyal **`SELL (-2.7R)`** dengan keyakinan **`71.7%`** (`HOLD 14.9% | BUY 13.4%`) serta skor jebakan aman dari `Mamba` (`Bull Trap 12.5% | Bear Trap 34.4%`). |
| **Acuan Level Prediksi (`Advisor`)** | Memetakan area pantau masuk **`$3,622.97 – $3,625.49`**, batas invalidasi **`SL $3,641.39`**, dan target harga **`TP $3,588.74`** pada kondisi `SMI +75.6 [Overbought]` di `Supply Zone [Premium]`. |
| **Hasil Realisasi (`Prediksi vs Hasil`)** | **⏳ Menunggu Hasil (*Pemantauan Berjalan*)** — tangkapan lanjutan (*Hit TP* atau *Hit SL*) akan ditambahkan tepat di bawah bukti sinyal ini setelah pergerakan harga menyentuh zona target. |

#### 1. Prediksi Sinyal Murni Model AI Real-Time (`Standby / Feed MT5`)
<div align="center">
  <img src="assets/frame%20cockpit/Screenshot%202026-12-02%20165801.png" alt="Live Signal Murni Model AI — Prediksi SELL 71.7% Real-Time" width="900" />
  <br />
  <sub>Tangkapan langsung <b>prediksi sinyal murni model AI (<code>Stage 0 • Standby</code>, tanpa eksekusi order)</b>: sinyal <code>SELL 71.7%</code> lengkap dengan acuan zona masuk (<code>$3,622.97–$3,625.49</code>), <code>SL $3,641.39</code>, dan <code>TP $3,588.74</code>.</sub>
</div>

#### 2. Hasil Prediksi di Pasar Riil (`Prediksi vs Hasil`)
> ⏳ **Status: Sedang Berjalan (*Menunggu Hasil*)** — Bagian ini disediakan khusus untuk screenshot pergerakan harga akhir di pasar riil (*menyentuh TP atau SL*) guna membandingkan langsung ketepatan **prediksi sinyal murni model** terhadap pergerakan pasar sebenarnya.

</details>

---

## 2. Pengembangan dan Pelatihan Model Machine Learning

<details>
<summary><b>Klik untuk membuka Dokumentasi ML &amp; Pelatihan Model</b> — <i>Gambaran Utama Sistem, Dataset &amp; PWF-CV (1.1–1.4), Arsitektur Dual-Brain (2.1–2.4), Pelatihan Model (3.1–3.2), &amp; Pengujian Sistem (4.1–4.2)</i></summary>

### Gambaran Utama Sistem (Input → Proses → Output)

Flowchart pembuka ini merangkum bagaimana data pasar emas masuk ke **2 model AI berbeda tugas**, disaring keamanannya, lalu menghasilkan keputusan akhir: **Kirim Order ke MT5** atau **Tunggu (`HOLD`)**.

<div align="center">
  <img src="assets/pipeline_utama.png" alt="FRAME — Flowchart Utama Sistem (Input -> Proses -> Output)" width="940" />
</div>

---

Seluruh data bersih, fitur, label target, diagram alur data, dan empat grafik empiris pada bagian ini direproduksi dari data mentah proyek melalui satu skrip terpadu: [`scripts/build_dataset_and_research_audit.py`](scripts/build_dataset_and_research_audit.py).

### 1. DATASET

> **Inti Cepat:** Model belajar dari **8.41 tahun** data harga emas (**XAU/USD M30**, `99,000` baris → `98,873` sampel siap latih) yang dibersihkan **tanpa memutus urutan waktu**, dinormalisasi menjadi **15 fitur teknikal *scale-free***, dilabeli untuk **2 model**, lalu dipecah secara kronologis dengan **`PWF-CV`** agar uji bebas kebocoran masa depan.

Diagram berikut merangkum alur dataset dari Subbab **1.1** hingga **1.4** tepat sebelum masuk ke tahap *training* kedua model *(detail arsitektur & training di Bab 2)*:
1. **1.1 → 1.2 (Data & Preprocessing Bersama):** `99,000` bar M30 dibersihkan *in-place* lalu dinormalisasi ke tensor `(N, 15, 64)` *scale-free*.
2. **1.3 → 1.4 (Dual Labeling & Split PWF-CV):** Data bercabang ke label **Triple Barrier (5 kelas)** untuk **`MOMENT-1-large + LoRA`** dan **Directional Trap (2 kelas)** untuk **`Micro-BiMamba4TS SSM`**, lalu dipecah kronologis (`PWF-CV`, buffer `64` bar) menuju *training*.

<div align="center">
  <img src="assets/dataset_flowchart_1_4.png" alt="FRAME Dataset Flow (1.1 -> 1.2 -> 1.3 -> 1.4 -> Dual Model Training)" width="780" />
</div>

---

#### 1.1 Dataset & Distribusi Data

- **Sumber & Skala:** Data historis per 30 menit (M30) dari MetaTrader 5 ([`data/raw/xauusd_m30_raw.csv`](data/raw/xauusd_m30_raw.csv)): **99,000 candle** (`2018-05-07` s.d. `2026-10-02 UTC`, `2,172` hari aktif, median `46` bar/hari).
- **Masalah Utama Data (*Covariate / Distribution Shift*):**
  - *Sisi Machine Learning:* Distribusi input harga mentah bergeser ekstrem antar waktu (*non-stationary*).
  - *Sisi Umum / Trading:* Harga emas naik hampir **5× lipat** (`$1,160.07` pada 2018 → puncak `$5,598.03` pada 2026), dengan sebaran gerak candle condong ke kanan (*right-skewed*: median range **`$2.92`**, rata-rata **`$4.89`**). Jika angka dolar mentah disuapkan ke model, pola tahun 2026 tidak akan dikenali karena skalanya belum pernah ada di tahun-tahun latih awal.
- **Format Sekuens Model:** Setiap sampel input ke AI berdimensi **`(15 Channel × 64 Bar)`** (melihat jendela historis kausal `32 jam` terakhir).

<div align="center">
  <img src="assets/dataset_distribution.png" alt="FRAME Dataset Overview — Price Trajectory, Annual Counts & Bar Range Distribution" width="920" />
</div>

---

#### 1.2 Data Preprocessing, Cleaning & Normalisasi

Data mentah melewati **3 tahap kausal (*zero lookahead* — hanya melihat data masa lalu & saat ini)**:

| Tahap | Penjelasan Sederhana / Trading | Tujuan Machine Learning | Hasil Terukur di Proyek |
| :--- | :--- | :--- | :--- |
| **1. Cleaning** ([`clean.py`](src/pipeline/clean.py)) | Saring hari libur akhir pekan (`0` bar), tandai jam spread lebar *Rollover* (`21:00–22:00 UTC`), cek candle datar (`0` bar), & **perhalus lonjakan rusak** (`> 5×ATR14` + volume di bawah median) ke persentil `[0.5%, 99.5%]` ±50 bar sekitar. | **Zero-Deletion Continuity:** Outlier (*bad tick*) di-*clamp in-place* **tanpa menghapus baris** agar urutan indeks waktu Transformer & SSM tetap utuh. | **4 *bad tick* (`0.004%`)** di-*clamp*; **4,213 bar (`4.26%`)** rollover ditandai; **0 bar hilang**. |
| **2. Normalisasi *Scale-Free*** ([`features_core.py`](src/pipeline/features_core.py)) | Harga OHLC dikurangi rata-rata bergerak (`EMA-64`) lalu dibagi volatilitas (`ATR-64`); volume diubah jadi Z-score 128-bar (`[-5, +5]`). | **Covariate Shift Removal:** Menyatukan distribusi tahun 2018–2026 di sekitar nol (`0 NaN, 0 Inf`). **127 bar** awal (*warmup*) dipangkas. | **`98,873` baris valid**; `ohlc_norm_close` **`99.59%`** dalam $\pm 3\sigma$ ($\mu \approx +0.28, \sigma \approx 2.66$). |
| **3. 15 Fitur Murni Teknikal** ([`feature_pipeline.py`](src/pipeline/feature_pipeline.py)) | Menggabungkan posisi harga/volume (`Ch1–5`), momentum *SMA Cross & SMI* (`Ch6–9`), zona *Order Block, Liquidity Sweep & Valuasi* (`Ch10–12`), dan 3 fitur tren `H4` pakai `.shift(1)` (`Ch13–15`). | **Pure Numeric Matrix `(N, 15, 64)`:** Seluruh input murni fitur teknikal & struktur pasar (**tanpa fitur teks/berita**) dengan jaminan zero lookahead. | **15/15 channel lolos `PASS`** pada validasi statistik & batas rentang. |

$$\tilde{P}_t = \frac{P_t - \text{EMA}_{64}(\text{Close}_t)}{\text{ATR}_{64}(t)}, \qquad \tilde{V}_t = \text{clip}\!\left(\frac{V_t - \mu_{128}(V)}{\sigma_{128}(V)},\ -5,\ +5\right)$$

> **Tentang Data Augmentation:** Dataset di disk disimpan murni **tanpa duplikasi sintetis** ([`dataset.py`](src/models/dataset.py)). Augmentasi (*Gaussian Jitter `0.01`* + *Temporal Patch Masking `10%–12.5%`*) hanya berjalan *on-the-fly* di layer input selama *training* Model 1 (`MOMENT`) sebagai regularisasi, sedangkan Model 2 (`BiMamba`) tidak memakai augmentasi input.

<div align="center">
  <img src="assets/preprocessing_stationarity.png" alt="Preprocessing Audit — Raw vs Scale-Free KDE, Retention Audit & 15-Channel Dispersion" width="920" />
</div>

---

#### 1.3 Dataset Labeling

Karena dua model menjalankan tugas berbeda, target label dibuat terpisah di dataset yang sama:

| Komponen | Model 1 (`MOMENT`) — **5-Class Triple Barrier** ([`triple_barrier.py`](src/labeling/triple_barrier.py)) | Model 2 (`Micro-BiMamba4TS`) — **2-Class Directional Trap** |
| :--- | :--- | :--- |
| **Tujuan Sederhana** | *"Dalam 8 jam ke depan, harga lebih dulu kena target profit (`+1R / +2R`) atau batas rugi (`SL`), setelah dipotong biaya?"* | *"Apakah dorongan candle barusan hanyalah pancingan palsu yang langsung berbalik arah dalam 1 jam?"* |
| **Aturan & Horizon** | Horizon `K = 16 bar` (`8 jam`), batas rugi struktural (`1.0–3.5×ATR`), biaya nyata **`spread 0.75 pip + komisi $0.035/oz`**. Bila TP & SL kena di bar yang sama → dianggap kena **SL (`HOLD`)**. | Horizon `2 bar` (`t+1, t+2`): `1` bila bar naik/turun langsung berbalik **`>= 1.4×ATR(14)`** & lanjutan searah **`< 0.6×ATR(14)`**. Bobot sampel: `clip(ATR14 / 15.0, 0.5, 2.5)`. |
| **Distribusi Aktual** | • **`0: HOLD`** — **`39,647`** (**`40.10%`**)<br>• **`1: BUY_1R`** — **`15,547`** (**`15.73%`**)<br>• **`2: BUY_2R`** — **`13,343`** (**`13.50%`**)<br>• **`3: SELL_1R`** — **`15,642`** (**`15.82%`**)<br>• **`4: SELL_2R`** — **`14,678`** (**`14.85%`**)<br>*(Evaluasi `N = 98,857` bar sebelum ekor `K=16`)* | • **`Normal (0,0)`** — **`87,902`** (**`88.90%`**)<br>• **`Bull Trap = 1`** — **`5,522`** (**`5.58%`**)<br>• **`Bear Trap = 1`** — **`5,449`** (**`5.51%`**)<br>*(Evaluasi `N = 98,873` bar)* |
| **Dampak ke ML** | Kelas netral (`HOLD ~40%`) stabil di tiap rezim tahun (`36.9%–43.1%`) karena barrier berskala ATR → memicu penggunaan *Focal Loss* & *Confidence Thresholding*. | *Rare-event imbalance* (~`5.5%` per jenis trap) → akurasi mentah menipu; dievaluasi lewat **Binary Focal Loss berbobot ATR** & **`ROC-AUC`**. |

<div align="center">
  <img src="assets/dataset_labeling_distribution.png" alt="Target Labeling Distributions — Triple Barrier 5-Class vs Trap Labels & Yearly Stability" width="920" />
</div>

---

#### 1.4 Data Splitting: Train, Validation, dan Test (PWF-CV)

Data harga emas **dilarang diacak (*random split*)**. Mengacak bar waktu membocorkan pola masa depan ke data latih. Kedua model (`MOMENT-1-large + LoRA` dan `Micro-BiMamba4TS SSM`) memakai skema pembagian waktu yang sama persis: **Purged Walk-Forward Cross-Validation (`PWF-CV`)** pada `98,873` bar valid:

1. **Train (*Masa Lalu — Expanding*):** Model belajar dari tahun-tahun sebelumnya secara bertahap (`2018–2022` hingga `2018–2025`).
2. **Zona Buang `64 Bar` (`32 Jam` Anti-Leakage):** Tepat di perbatasan *Train* dan *Val/Test*, `64` bar dihapus dari training (`Purge 16 bar` penutup label Triple Barrier + `Embargo 48 bar` pemutus ekor fitur/volatilitas EMA-64 & ATR-64).
3. **Validation & Test (*Masa Depan — Out-of-Sample*):** Model diuji pada **1 tahun penuh masa depan yang belum pernah dilihat** (`2023 → 2024 → 2025 → 2026`).

> **Catatan *Train / Val / Test* (Transparansi Riset):** Dalam tiap *fold* `PWF-CV`, blok tahun masa depan yang tidak terlihat (*out-of-sample*) sekaligus berfungsi sebagai `val_loader` untuk *early stopping* & pemilihan *checkpoint* terbaik (`Fold 1–4`), sementara konsistensi lintas rezim diuji bertahap sepanjang `2023–2026`. Pemisahan ketat 3-arah (*Train / Val / Sealed Holdout*) di dalam tiap *fold* menjadi penyempurnaan tahap lanjutan sebelum *live deployment*.

<div align="center">
  <img src="assets/pwf_cv_splitting.png" alt="PWF-CV Chronological Data Splitting — Expanding Train, 64-Bar Buffer, OOS Val/Test" width="900" />
</div>

| Fold (`PWF-CV`) | Data Latih (`Train`, Expanding) | Zona Buang (`Purge + Embargo`) | Validasi / Uji Masa Depan (`Val / OOS Test`) |
| :--- | :--- | :--- | :--- |
| **Fold 1** | **`54,756`** bar (`2018–2022`) | **`64`** bar (`16 + 48`, `32 jam`) | **`11,733`** bar (`2023`) |
| **Fold 2** | **`66,537`** bar (`2018–2023`) | **`64`** bar (`16 + 48`, `32 jam`) | **`11,823`** bar (`2024`) |
| **Fold 3** | **`78,408`** bar (`2018–2024`) | **`64`** bar (`16 + 48`, `32 jam`) | **`11,736`** bar (`2025`) |
| **Fold 4 *(Final)*** | **`90,192`** bar (`2018–2025`) | **`64`** bar (`16 + 48`, `32 jam`) | **`8,617`** bar (`2026` s/d Okt) |

---

### 2. ARSITEKTUR DAN ALGORITMA AI

> **Inti Cepat:** Sistem memakai **arsitektur *Dual-Brain*** — **dua model AI berbeda cara kerja** membaca data yang sama (**`15` fitur × `64` candle M30**). **`MOMENT-1-large`** bertindak sebagai **analis tren besar** (`BUY / SELL / HOLD`), **`Micro-BiMamba4TS`** bertindak sebagai **detektor jebakan arah** (*Bull/Bear Trap*), lalu keduanya disaring **Gerbang Konsensus** sebelum menjadi sinyal akhir. *(Proses training & skor checkpoint kedua model dibahas di Bab 3; evaluasi backtest trading di bab selanjutnya.)*

Diagram arsitektur di bawah direproduksi langsung oleh [`scripts/generate_architecture_diagram.py`](scripts/generate_architecture_diagram.py):

<div align="center">
  <img src="assets/dual_brain_architecture_v2.png" alt="Dual-Brain AI Architecture — MOMENT-1-large + LoRA and Micro-BiMamba4TS SSM" width="880" />
</div>

| Komponen | Model 1: `MOMENT-1-large + LoRA` | Model 2: `Micro-BiMamba4TS SSM` |
| :--- | :--- | :--- |
| **Peran Utama** | Penentu arah tren & target (`HOLD`, `BUY/SELL 1R–2R`) | Pendeteksi jebakan pembalikan mendadak (*Bull/Bear Trap*) |
| **Jenis Arsitektur** | *Transformer Foundation Model* (`T5-Large`, `24` layer) | *Bidirectional Selective State Space Model* (`S6`, `2` layer) |
| **Cara Membaca Waktu** | **Global per Blok:** `64` bar dipotong jadi `8` patch (`4` jam/blok) | **Sekuensial Dua Arah:** scan `64` bar maju & mundur tiap candle |
| **Jumlah Parameter** | **`344,516,101`** (`341.23M` beku + **`3,284,997` dilatih / `0.954%`**) | **`310,210`** (`100%` dilatih, checkpoint `~1.26 MB`) |
| **Output & Aktivasi** | `5` probabilitas kelas via **Softmax** | `2` probabilitas independen via **Sigmoid** (`p_bull`, `p_bear`) |

---

#### 2.1 Model 1: MOMENT-1-large dan LoRA (Penentu Arah)

Jika diibaratkan manusia, **`MOMENT-1-large`** adalah **analis tren makro**: ia meringkas konteks `32` jam ke belakang menjadi **`8` blok waktu** (`4` jam/blok) agar tidak mudah terkecoh riak candle kecil ([`train_moment_15ch_pretrained.py`](scripts/train_moment_15ch_pretrained.py), [`moment_model.py`](src/models/moment_model.py)).

1. **Patch Embedding (`15ch`):** Input `(B, 15, 64)` dipotong menjadi `8` patch *non-overlapping* (`patch_len = 8`, `stride = 8`), diproyeksikan `Linear(120 → 1024)` + *learnable positional encoding*. Khusus saat *training*, ditambah regulasi *Gaussian jitter* (`0.01`) dan *temporal patch masking* (`10%`).
2. **Backbone Beku + Adapter LoRA (`PEFT`):** Menggunakan bobot *pretrained* `AutonLab/MOMENT-1-large` (basis encoder `google/flan-t5-large`, `d_model = 1024`, `16` *heads*, `d_ff = 2816`). Sebanyak **`341.23M`** bobot dasar **dibekukan** agar pengetahuan umum *time-series* tidak rusak dan model tidak *overfit* pada data pasar ber-*noise*; hanya matriks rendah **LoRA (`r = 16`, `α = 32`, `dropout = 0.05`)** yang dilatih pada proyeksi atensi `q, k, v, o`.
3. **Pooling & Head:** Keluaran `8` patch dirata-rata (`(B, 8, 1024) → (B, 1024)`), lalu masuk ke `LayerNorm → Dropout(0.2) → Linear(1024 → 5)` menjadi 5 probabilitas kelas (`HOLD`, `BUY_1R`, `BUY_2R`, `SELL_1R`, `SELL_2R`).

---

#### 2.2 Model 2: Micro-BiMamba4TS SSM (Pendeteksi Jebakan)

Jika `MOMENT` memantau gambar besar per 4 jam, **`Micro-BiMamba4TS`** adalah **inspektur mikro**: model *Bidirectional Selective State Space Model (`S6`)* ringan dalam *pure PyTorch* (tanpa kompilasi C++) yang memantau urutan candle demi candle dengan kompleksitas waktu linear $O(L)$ ([`mamba_model.py`](src/models/mamba_model.py)).

1. **Resolusi Penuh 64 Candle:** Input diputar `(B, 15, 64) → (B, 64, 15)` lalu diproyeksikan ke `Linear(15 → 128) + LayerNorm` tanpa *patching* dan tanpa *jitter/masking*, sehingga rincian candle terakhir tetap utuh.
2. **Dual-Scan Selective SSM (`2` Layer, `d_model = 128`, `d_state = 16`):** Sinyal dipindai serentak dari **arah maju (`1 → 64`)** dan **arah mundur (`64 → 1`, `torch.flip`)**. Tiap blok `FastSelectiveSSM` memecah fitur menjadi jalur sinyal & gerbang `[u, z]`, menyaring pola lokal lewat `Causal Conv1D(kernel = 4) + SiLU`, memproses dinamika state kontinu $h'(t) = A h(t) + B x(t)$ dengan parameter $\Delta, B, C$ yang adaptif terhadap input, lalu mengalikannya dengan gerbang `y × SiLU(z)`.
3. **Head Dua Arah:** State akhir scan maju dan mundur digabung (`(B, 128) + (B, 128) → (B, 256)`), diproses lewat `Linear(256 → 64) → GELU → Dropout → Linear(64 → 2) + Sigmoid` menjadi dua probabilitas bebas: **`[P(Bull Trap), P(Bear Trap)]`**.

---

#### 2.3 Fungsi Loss dan Algoritma Training

Karena pasar emas sering *sideways* (`HOLD ~40.1%`), *Cross-Entropy* biasa mudah membuat model malas menebak `HOLD` terus atau tertukar arah `BUY` vs `SELL` (*Directional Inversion*). Algoritma training di [`loss.py`](src/models/loss.py) dan [`trainer.py`](src/models/trainer.py) merancang objektif khusus:

- **Objektif Model 1 (`DirectionalFocalLoss`):** Gabungan **Class-Balanced Focal Loss** untuk menekan gradien sampel `HOLD` yang dominan dan mudah + **Directional Auxiliary Loss** guna menghukum salah tebak kubu `BUY {1,2}` vs `SELL {3,4}` pada sampel aktif:

$$\mathcal{L}_{\text{total}} = \underbrace{-\alpha_t (1 - p_t)^{\gamma} \log(p_t)}_{\text{Focal Loss } (\gamma=2.0)} + \lambda_{\text{dir}} \cdot \underbrace{\mathrm{BCE}\!\left(q_{\text{BUY}},\, d\right)}_{\text{Directional Aux } (\lambda_{\text{dir}}=0.5)}$$

  dengan bobot kelas $\alpha = [0.30,\, 1.10,\, 1.20,\, 1.10,\, 1.20]$ (di [`train_moment_15ch_pretrained.py`](scripts/train_moment_15ch_pretrained.py)) dan probabilitas arah relatif $q_{\text{BUY}} = P_{\text{BUY}} / (P_{\text{BUY}} + P_{\text{SELL}} + \epsilon)$.
- **Target Model 2 (`Trap Spotter`):** Diprediksi sebagai dua kelas biner terpisah (*Sigmoid*) dengan bobot sampel mengikuti volatilitas ATR: $\text{clip}(\text{ATR}_{14} / 15.0,\, 0.5,\, 2.5)$.
- **Optimasi & *Early Stopping* Anti-Curang (`MOMENTTrainer`):** Optimizer **`AdamW`** (`lr = 5e-5`, `weight_decay = 0.01`, `grad_clip = 1.0`), presisi campuran **`AMP FP16`**, *gradient accumulation* (`64 × 2 = 128`), serta **`Warmup + Cosine Annealing`**. Penentuan checkpoint terbaik **tidak memakai akurasi mentah**, melainkan **`Composite Score`** *(syarat minimal `≥ 500` sinyal aktif non-HOLD)*:

$$\text{Composite Score} = 0.4 \cdot \text{Signal Precision} + 0.4 \cdot \text{Directional Accuracy} + 0.2 \cdot \text{Macro F1}$$

---

#### 2.4 Algoritma Konsensus Dual-Brain (Fusion Gate)

Pada tahap inferensi ([`_infer_signal`](src/frame/live/agent.py#L977-L1016) & [`constants.py`](src/frame/constants.py)), sinyal akhir tidak ditentukan satu model saja, melainkan melewati **dua saringan berurutan**:

| Tahap | Aturan Logika pada Kode | Keputusan |
| :--- | :--- | :--- |
| **1. Saringan Keyakinan `MOMENT`** | Hitung keyakinan kelas aktif tertinggi `conf = max(P(BUY_1R..SELL_2R))` dan margin `conf − P(HOLD)`. Wajib lolos **`conf ≥ 0.32`** (`TAU_BASE`) dan **`margin ≥ 0.01`**. | Jika gagal → **`HOLD`** *(keyakinan belum cukup jauh dari netral)* |
| **2. Gerbang Veto `Micro-BiMamba4TS`** | Jika `MOMENT` memilih **`BUY`**, cek `P(Bull Trap) ≥ 0.35` *(atau `0.42` di profil fold sebelumnya)*.<br>Jika `MOMENT` memilih **`SELL`**, cek `P(Bear Trap) ≥ 0.35`. | Jika melewati ambang bahaya → **DIBLOKIR (`HOLD: BULL/BEAR TRAP`)** |
| **3. Sinyal Konsensus Bersih** | Lolos keyakinan `MOMENT` **dan** aman dari veto jebakan `Mamba`. | Keluarkan **`BUY`** atau **`SELL`** *(dilatih di Bab 3; diuji di Manajemen Risiko & Evaluasi)* |

---

### 3. PELATIHAN MODEL AI

> **Inti Cepat:** Kedua model dilatih secara kronologis pada **`90,192` bar (`2018–2025`, Fold 4 `PWF-CV`)** dengan pemisahan zona buang `64` bar, lalu dievaluasi pada data **`2026`** yang belum pernah dilihat. **`MOMENT`** mencapai skor terbaik di **Epoch `7`** (`Composite Score 0.3097`), sedangkan **`Micro-BiMamba4TS`** konvergen cepat di **Epoch `4`** (`Val Loss 0.02475`, **`AUC > 0.80`** mendeteksi jebakan) dan dipaketkan menjadi checkpoint ringan total **`13.80 MB`**.

#### 3.1 Proses Training Kedua Model

| Tahap Training | Model 1 (`MOMENT-1-large + LoRA`) | Model 2 (`Micro-BiMamba4TS SSM`) |
| :--- | :--- | :--- |
| **Skema Data (`Fold 4`)** | Train `2018–2025` (`90,192` bar) → Gap `64` bar → Validasi `2026` (`8,602` *window* terpakai). | Train `2018–2025` → Gap `64` bar → Evaluasi `2026` (`8,663` bar valid dengan label trap `H=2`). |
| **Setup Optimasi** | `AdamW` (`lr = 5e-5`, `weight_decay = 0.01`, *grad clip* `1.0`), **`AMP FP16`**, *effective batch* `128` (`64 × 2`), `Warmup + Cosine Annealing` (maks `50` epoch, *patience* `7`, [`trainer.py`](src/models/trainer.py)). | Dilatih terpisah pada 15 fitur yang sama (`d_model=128`, `d_state=16`, `2` layer) untuk target biner independen `[Bull Trap, Bear Trap]` dengan bobot sampel `clip(ATR14/15, 0.5, 2.5)`. |
| **Kriteria Pemilihan Checkpoint** | **`Composite Score`** = `0.4·Signal Prec + 0.4·DirAcc + 0.2·Macro F1` *(syarat `≥ 500` sinyal aktif agar tidak pasif menebak `HOLD`)*. | **`Validation Loss`** terendah *(konvergen di **Epoch `4`**)*. |
| **Packing Produksi ([`pack_vps_light.py`](scripts/pack_vps_light.py))** | Backup penuh **`1,339.73 MB`** diringkas menjadi **`12.60 MB`** ([`moment_fold4.pt`](checkpoints/pwf_cv_2018/moment_fold4.pt), `199` tensor LoRA+Head saja — hemat **`99.06%`**). | Tersimpan utuh hanya **`1.20 MB`** ([`mamba_fold4.pt`](checkpoints/pwf_cv_2018/mamba_fold4.pt), `310,210` parameter) — siap jalan di CPU VPS maupun lokal. |

*(Catatan transparansi: skrip training terpisah untuk Mamba tidak ikut diarsipkan di folder `scripts/`, sedangkan konfigurasi arsitektur, epoch terbaik, nilai loss, dan seluruh bobot finalnya terekam lengkap di [`mamba_fold4.pt`](checkpoints/pwf_cv_2018/mamba_fold4.pt).)*

---

#### 3.2 Hasil Training dan Skor Checkpoint

Grafik perbandingan evolusi checkpoint dan skor validasi kedua model di bawah direproduksi langsung dari file checkpoint, laporan JSON, serta prediksi aktual `2026` oleh [`scripts/generate_training_results_chart.py`](scripts/generate_training_results_chart.py):

<div align="center">
  <img src="assets/training_checkpoint_scores.png" alt="Training Results and Checkpoint Scores — MOMENT Fold 4 and Micro-BiMamba4TS OOS 2026" width="920" />
</div>

| Checkpoint Produksi | Epoch & Loss | Skor Utama Model | Makna Praktis (Tanpa Optimisme Semu) |
| :--- | :--- | :--- | :--- |
| **[`moment_fold4.pt`](checkpoints/pwf_cv_2018/moment_fold4.pt)** (`MOMENT`) | **Epoch `7`** · Val Loss **`1.1179`** | • **Composite Score:** **`0.30974`** *(naik dari `0.2845` versi standalone & `0.2928` 15ch sebelumnya)*<br>• **Macro F1 / Acc / DirAcc:** **`0.2573`** / `27.18%` / `41.20%`<br>• **Per-Class F1:** `SELL_2R` **`0.354`**, `BUY_2R` **`0.308`**, `HOLD` `0.278`, `SELL_1R` `0.188`, `BUY_1R` `0.160` | Skor akurasi mentah `5` kelas (~`27%`) memang ketat di pasar emas ber-*noise*, tetapi *recall* tertinggi muncul pada target ekspansi **`BUY_2R` (`52.2%`)** & **`SELL_2R` (`51.2%`)** — karena itu wajib disaring `Confidence Gate` & veto `Mamba`. |
| **[`mamba_fold4.pt`](checkpoints/pwf_cv_2018/mamba_fold4.pt)** (`BiMamba4TS`) | **Epoch `4`** · Val Loss **`0.02475`** | • **ROC-AUC `2026` OOS:** **`0.8064`** (*Bull Trap*) & **`0.8207`** (*Bear Trap*)<br>• **Skor Rata-Rata Trap vs Normal:** **`0.353`** vs `0.182` (*Bull*) · **`0.345`** vs `0.177` (*Bear*) | Dengan hanya `310K` parameter, model memisahkan candle pancingan hampir **`~1.95×`** lebih tinggi daripada bar normal, tepat berada di sekitar ambang veto **`0.35`**. |

---

### 4. PENGUJIAN & EVALUASI SISTEM

> **Inti Cepat:** Pada simulasi *backtest* historis satu skenario (**modal `$250`, `0.01` lot flat, Januari–Oktober `2026` OOS**) menggunakan mesin *Causal Bar-by-Bar*, sistem mencetak **`87` transaksi** (`53` menang / `34` kalah, *Win Rate* **`60.92%`**, *Profit Factor* **`2.72`**, Net **`+$800.44`**, *Max Drawdown* **`8.82%`**). Namun hasil ini **belum mewakili seluruh rezim tahun sebelumnya** (`2023–2025` lebih berat) dan **pengujian pada pasar riil (*live*) masih dalam tahap uji coba awal**.

#### 4.1 Simulasi Backtest Causal (Modal 250 USD)

Pengujian historis dijalankan menggunakan mesin simulasi [`BacktestWorker`](src/frame/gui/worker.py) dengan metode **`Causal Bar-by-Bar Event-Driven Simulation`** pada data *out-of-sample* `2026` (`8,665` bar M30, model AI dilatih hanya hingga akhir `2025`):

| Aspek Pengujian | Aturan & Parameter Skenario di Kode |
| :--- | :--- |
| **Metode Eksekusi (*Zero Lookahead*)** | Sinyal dievaluasi saat bar `t` tutup, order masuk di **harga Open bar `t+1`**. Jika dalam 1 bar harga menyentuh batas SL dan TP sekaligus, diselesaikan berdasar jarak terdekat ke harga *Open* (`dist_tp < dist_sl`), serta batas *Margin Call Stop-Out* `50%` (leverage `1:100`) dicek memakai harga ekstrem *High/Low* bar. |
| **Modal, Lot & Biaya Nyata** | Modal awal **`$250.00`**, ukuran tetap **`0.01` lot flat** *(tanpa martingale/compounding)*. Harga isi order digeser **spread `3.5` pips + slippage `1.0` pip**, lalu tiap trade tetap dipotong friksi **`$0.17`** per `0.01` lot ([`constants.py`](src/frame/constants.py)). |
| **Filter Risiko & `4-Stage OMS`** | Maksimal **`1` posisi aktif**, batas `2` trade/hari & `2` rugi/hari (*daily circuit breaker*), larangan re-entry arah rugi di hari sama, selaras tren `EMA200` + batas `EMA50`, *blackout* berita/rollover/pra-London (`07:00–08:30 UTC`), **Weekend Shield** (Jumat tutup `20:00 UTC`), SL awal `clip(1.5×ATR, $8, $25)`, TP adaptif (`1.0R / 1.8R / 2.7R`), *Risk Reducer* (`+0.75R → -0.15R`), *Smart Ratchet* (`+1.2R → +0.5R`), *Trailing* (`+1.5R`), *Stale Decay* (`-0.45R`), & batas waktu `6` jam (`12` bar). |

Grafik kurva saldo, konsistensi bulanan, serta rincian hasil keluar (`TP` vs `OMS` vs `SL`) direproduksi langsung dari simulasi proyek oleh [`scripts/generate_backtest_chart.py`](scripts/generate_backtest_chart.py):

<div align="center">
  <img src="assets/backtest_250_scenario.png" alt="Causal Backtest Simulation — $250 Capital 0.01 Lot Flat (2026 OOS)" width="920" />
</div>

| Metrik Simulasi (`Jan–Okt 2026`) | Nilai Aktual | Rincian Tebakan Keluar (`87` Trade: `34 BUY` · `53 SELL`) |
| :--- | :--- | :--- |
| **Saldo Awal → Akhir** | **`$250.00` → `$1,050.44`** *(Net **`+$800.44`**, Return `+320.2%`)* | • **Hit Take Profit Penuh (`36` Trade):** `28` di `+1.0R`, `5` di `+1.8R`, `3` di `+2.7R` (`100%` menang) |
| **Menang / Kalah (*Win Rate*)** | **`53` Menang / `34` Kalah** (**`60.92%`**) · `10/10` bulan hijau | • **Protected Stop (`18` Trade):** `9` untung (*Ratchet/Trailing*), `9` rugi tipis (`-0.15R`) |
| **Rata-Rata Menang / Rugi** | **`+$23.89`** vs **`-$13.70`** | • **Time Barrier `6` Jam (`8` Trade):** `8` ditutup untung |
| **Profit Factor & Max DD** | **PF `2.72`** · **Max Drawdown `8.82%`** *(titik terendah `$250.00`)* | • **Stale Decay (`9` Trade) & SL Penuh (`16` Trade):** `9` rugi dipangkas (`-0.45R`), `16` rugi penuh (`-1.0R`) |

> **Catatan Transparansi & Batasan Evaluasi (*Tanpa Overclaim*):**
> 1. **Sensitif Rezim Pasar (`Multi-Year` Lebih Berat):** Saat skenario persis sama (`$250`, `0.01` lot flat) diuji penuh pada **`2023–2026` (`167` trade)**, performa turun lebih moderat (*Win Rate* `53.89%`, PF `2.04`, Net `+$914.05`) dengan **Max Drawdown `30.67%`** — saldo sempat menyentuh **`$195.72`** di `2025` sebelum pulih oleh tren kuat `2026`.
> 2. **Pengaruh Penyetelan Aturan Exit (`F3/F4/F5`):** Meski bobot model AI Fold 4 bersih *out-of-sample* (`train 2018–2025`), parameter aturan *exit* OMS di `BacktestWorker` disetel terhadap perilaku tahun `2026`. Pada laporan audit terpisah ([`pwf_cv_dual_brain_2018_report.json`](reports/pwf_cv_dual_brain_2018_report.json) & [`pwf_cv_dual_brain_report.json`](reports/pwf_cv_dual_brain_report.json)), sistem masih berstatus **belum lulus seluruh syarat ilmiah produksi (`all_gates_passed: false`)**.

---

#### 4.2 Pengujian Pasar Riil (Status Masa Uji Coba)

| Aspek Evaluasi *Real-Time* | Status Saat Ini |
| :--- | :--- |
| **Status Sistem di Pasar Riil** | **Dalam Masa Pengujian & Uji Coba (*Forward Test / MT5 Demo*)** — belum tersedia catatan performa statistik *live trading* jangka panjang. |
| **Data Eksekusi Tercatat** | Tabel `live_trades` pada database audit lokal (`data/flowdev_trade_audit.db`) masih berisi **`0` transaksi tertutup**, sehingga rasio benar/salah (`TP/SL`) di pasar *real-time* **belum dapat diklaim**. |
| **Kesiapan Infrastruktur *Logging*** | Mesin *live* ([`agent.py`](src/frame/live/agent.py), [`paper_broker.py`](src/frame/live/paper_broker.py), [`mt5_dispatcher.py`](src/frame/live/mt5_dispatcher.py), [`db_audit.py`](src/frame/live/db_audit.py)) sudah siap mencatat setiap sinyal, *slippage* nyata, dan hasil `TP/SL` otomatis saat dijalankan pada **Akun Demo / Live MetaTrader 5**. |

</details>

---

## 3. Panduan Penggunaan Software

<details>
<summary><b>Klik untuk membuka Panduan Penggunaan Software</b> — <i>Syarat Sistem, Langkah Install (.venv &amp; MT5), Login Cockpit, Dua Mode Kerja, &amp; Solusi Masalah Umum</i></summary>

### 1. Cara Install & Syarat Wajib

Untuk menyalakan aplikasi, Anda perlu menyiapkan Python di Windows. Jika ingin fitur auto-trade berjalan, aplikasi **wajib disambungkan ke MetaTrader 5**.

#### 1.1 Syarat Sebelum Memulai
| Kebutuhan | Keterangan | Kenapa Wajib? |
| :--- | :--- | :--- |
| **Windows 10 / 11** | Sistem operasi utama | Launcher `.bat` dan library resmi `MetaTrader5` hanya berjalan di Windows. |
| **Python `3.11+`** | Teruji di versi `3.14.2` | Menjalankan seluruh mesin AI dan tampilan antarmuka PySide6. |
| **Disk `~3 GB` & Internet** | Untuk instalasi awal | Unduh awal model `AutonLab/MOMENT-1-large` + `google/flan-t5-large` (`~1.3 GB` cache HuggingFace, sekali unduh). |
| **MetaTrader 5 (MT5)** | **Wajib untuk Live Trading** | Harus terinstal, sudah login (**disarankan Akun Demo dulu**), simbol `XAUUSD` aktif, dan tombol **Algo Trading** menyala. Tanpa MT5 tersambung, order diblokir otomatis (*Strict MT5 Gate*) dan app hanya bisa dipakai untuk **Backtest**. |

#### 1.2 Urutan Langkah Install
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

### 2. Cara Pakai Aplikasi (Desktop Cockpit)

Aplikasi memiliki gerbang login pengaman ([`auth_dialog.py`](src/frame/security/auth_dialog.py)) dan dua tab kerja utama. Alur visual penggunaannya dapat dilihat pada [Flowchart Eksekusi MT5](assets/pipeline_eksekusi_mt5.png).

#### 2.1 Login Aplikasi
Jalankan [`START_DESKTOP_COCKPIT.bat`](START_DESKTOP_COCKPIT.bat) (atau `.venv\Scripts\python.exe FRAME.py`), lalu masukkan akses berikut:

| Mode Pengguna | Quick PIN | Login Lengkap | Bisa Apa Saja? |
| :--- | :---: | :--- | :--- |
| **Kendali Penuh (`MASTER_TRADER`)** | **`789012`** | `alifhaikal` / `sniper2026!` | Membuka semua fitur: jalankan `CAUSAL BACKTEST` dan `LIVE TRADER`. |
| **Lihat Saja (`AUDITOR_VIEWER`)** | **`123456`** | — | Hanya melihat grafik & hasil; tombol simulasi & order live dikunci. |

#### 2.2 Dua Mode Penggunaan di Aplikasi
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

#### 2.3 Solusi Masalah Umum
| Masalah | Penyebab & Cara Mengatasi |
| :--- | :--- |
| Aplikasi langsung tertutup saat dibuka | Cek catatan error lengkap di file `logs/frame_crash.log` atau `logs/faulthandler.log`. |
| Sinyal AI kosong beberapa detik pertama | Model besar `MOMENT-1-large` sedang dimuat di belakang layar agar aplikasi tidak macet; tunggu sebentar hingga status siap. |
| Muncul info *"FRAME Sedang Berjalan (24/7 Active)"* | Jika tombol X ditekan, aplikasi bersembunyi ke **System Tray Windows** (ikon kecil dekat jam) agar robot tidak mati mendadak. |
| Tombol `EXECUTE SIMULATION` tidak bisa diklik | Anda masuk pakai PIN Lihat Saja (`123456`). Masuk ulang pakai PIN Kendali Penuh **`789012`**. |
| Order ditolak (`MT5 dispatcher is not connected`) | Buka MT5 di Windows, pastikan sudah login broker, nyalakan **Algo Trading**, lalu klik ulang **`TEST MT5 CONNECTION`**. |

</details>
