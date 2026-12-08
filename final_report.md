# Residual CNN for Engine Signal Fault Detection

## 1. Ringkasan Eksekutif & Model Terpilih

Proyek ini mengklasifikasikan kondisi mesin otomotif dari sekuens deret numerik univariat sepanjang **500 titik pengukuran** (`FordA`) tanpa konversi ke audio, gambar, maupun spektrogram. Model **Residual CNN 1D** tiga blok dilatih langsung pada tensor `(batch, 1, 500)` menggunakan `CrossEntropyLoss`, `AdamW`, penjadwalan `CosineAnnealingLR`, dan *early stopping* berbasis **Macro-F1 validasi**.

Berdasarkan protokol seleksi yang **hanya mengakses partisi validasi internal** (`n = 541`), keluarga model terbaik adalah **Residual CNN 1D + Train Jitter ($\sigma=0.05$)** dengan rata-rata Macro-F1 validasi **$0.9451 \pm 0.0021$** lintas tiga *seed* (`42, 101, 2026`), mengungguli **Plain CNN 1D (Ablation tanpa skip connection)** ($0.9427 \pm 0.0018$), **Residual CNN 1D tanpa augmentasi** ($0.9426 \pm 0.0018$), **Logistic Regression fitur statistik+spektral** ($0.8558$), dan **Majority Baseline** ($0.3386$). *Checkpoint* representatif terpilih adalah **Residual CNN 1D + Train Jitter ($\sigma=0.05$, Seed 101)** (`Val Macro-F1 = 0.9464`) yang tersimpan pada [artifacts/models/best_model.pt](artifacts/models/best_model.pt).

Pada **locked test split** (`n = 1.320`):
- **Residual CNN 1D (tanpa augmentasi, 3 seed):** Macro-F1 **$0.9370 \pm 0.0035$**, Balanced Accuracy **$0.9369 \pm 0.0038$**, AP (Class 1) **$0.9822 \pm 0.0006$**.
- **Plain CNN 1D (Ablation tanpa skip connection, 3 seed):** Macro-F1 **$0.9384 \pm 0.0034$**, Balanced Accuracy **$0.9388 \pm 0.0034$**, AP (Class 1) **$0.9823 \pm 0.0024$** (konvergensi lebih lambat: epoch terbaik 17–37 vs 8–13 pada Residual CNN 1D tanpa augmentasi).
- **Residual CNN 1D + Train Jitter ($\sigma=0.05$, 3 seed):** Macro-F1 **$0.9361 \pm 0.0039$**, Balanced Accuracy **$0.9367 \pm 0.0037$**, AP (Class 1) **$0.9816 \pm 0.0004$** (*checkpoint* terpilih Seed 101: Macro-F1 **$0.9318$**, Balanced Accuracy **$0.9329$**, AP **$0.9815$**).
- **Logistic Regression (Stats+Spectral, 38 fitur):** Macro-F1 **$0.8523$**, Balanced Accuracy **$0.8528$**, AP **$0.9317$**.
- **Majority Baseline:** Macro-F1 **$0.3403$**, Balanced Accuracy **$0.5000$**, AP **$0.4841$**.

Pada *stress test* gangguan jitter sintetis terpisah, seluruh model CNN 1D jauh lebih tangguh dibanding Logistic Regression berbasis fitur buatan tangan (yang runtuh dari Macro-F1 `0.8523` ke `0.5033` pada $\sigma=0.05$), dan augmentasi jitter saat pelatihan konsisten meningkatkan ketahanan pada $\sigma \in \{0.05, 0.1, 0.2, 0.3\}$.

---

## 2. Dataset, Verifikasi Integritas, EDA & Protokol Split

### Sumber dan Lisensi
- **Dataset:** FordA (IEEE World Congress on Computational Intelligence 2008 / TSML Archive).
- **Tautan Arsip:** [FordA di arsip TSML (Zenodo)](https://zenodo.org/records/11191164), DOI `10.5281/zenodo.11191164`.
- **Lisensi & Kredit:** **CC BY 4.0** — Kredit diberikan kepada **TSML Archive Maintainers** dan donatur **A. Bagnall**. File [FordA_TRAIN.ts.txt](dataset/FordA_TRAIN.ts.txt) dan [FordA_TEST.ts.txt](dataset/FordA_TEST.ts.txt) dipertahankan utuh *byte-for-byte* sebagai sumber *read-only*.

### Verifikasi SHA-256

| File di `dataset/` | Ukuran (byte) | SHA-256 Terverifikasi | Status |
|---|---|---|---|
| [FordA_TRAIN.ts.txt](dataset/FordA_TRAIN.ts.txt) | 20.093.553 | `f7693d8982d4088613d053e9205121867cb380ad2d0684100c06fad9b6459f5c` | Terverifikasi |
| [FordA_TEST.ts.txt](dataset/FordA_TEST.ts.txt) | 7.364.869 | `7b63a092ed190cb9a056941377d315cc7c806aad585426a0c04dacec01ecfc71` | Terverifikasi |

Detail verifikasi tersimpan di [artifacts/processed/sha256_verification.json](artifacts/processed/sha256_verification.json).

### Unit Observasi, Target, Pemetaan Label, dan Batasan
- **Unit observasi:** Satu sekuens pengukuran kebisingan mesin berisi tepat **500 nilai numerik berurutan** (`@seriesLength 500`, `@univariate true`, `@equalLength true`, `@missing false`).
- **Sasaran & Pemetaan Label:** Klasifikasi biner keberadaan gejala gangguan mesin (*automotive subsystem symptom*). Konvensi sumber: `-1` → `class_id = 0` (**No Symptom / Normal**), `1` → `class_id = 1` (**Symptom Detected / Fault**). Skema lengkap tersimpan di [artifacts/processed/label_mapping.json](artifacts/processed/label_mapping.json).
- **Metrik utama:** **Macro-F1** (didampingi *balanced accuracy*, *precision/recall* per kelas, *Average Precision* untuk kelas `1`, dan *confusion matrix*).
- **Batasan penggunaan:** Indeks `0–499` adalah urutan pengukuran diskret dan **tidak diasumsikan sebagai detik** karena metadata *sampling rate* tidak tersedia. Tidak ada konversi ke audio, gambar, atau spektrogram.

### Audit Data, EDA, dan Pencegahan Leakage

| Tahap / Split | Jumlah Sekuens | Class -1 (`0`) | Class 1 (`1`) | Duplikat Eksak / Konflik | Overlap Lintas Split |
|---|---|---|---|---|---|
| Raw Train (`FordA_TRAIN.ts.txt`) | 3.601 | 1.846 | 1.755 | 0 duplikat / 0 konflik | 0 overlap dengan Test |
| Train setelah hapus overlap Test | 3.601 | 1.846 | 1.755 | 0 dihapus | 0 |
| **Train Final (~85%)** | **3.060** | **1.569** | **1.491** | 0 duplikat | 0 overlap dengan Val/Test |
| **Validation Internal (~15%)** | **541** | **277** | **264** | 0 duplikat | 0 overlap dengan Train/Test |
| **Test Resmi (Locked)** | **1.320** | **681** | **639** | 0 duplikat / 0 konflik | 0 overlap dengan Train/Val |

Hasil EDA dari [artifacts/processed/eda_summary.json](artifacts/processed/eda_summary.json) dan [artifacts/processed/data_audit.json](artifacts/processed/data_audit.json):
- **Nilai kosong / tidak hingga:** `0` pada semua *split* (`non_finite_count = 0`).
- **Normalisasi bawaan deret:** Setiap sekuens di `FordA` telah berpusat di nol (`per_series_mean` $\approx 0$, rentang $[-1.34\times 10^{-8}, +8.58\times 10^{-9}]$) dan berskala deviasi standar seragam (`per_series_std` $\approx 0.9990$, varians $0.9980 = 499/500$).
- **Ekstrem & rentang amplitudo:** Pada Train, rentang amplitudo $[-4.6177, +5.0592]$ (`q01 = -2.2846`, `q99 = +2.2991`), persentase titik dengan $|x|>3$ sebesar `0.2075%`, dan rata-rata *abs peak* per sekuens `2.8488` (median `2.8106`, maks `5.0592`). Pada Test, rentang $[-4.5565, +4.3151]$, rata-rata *abs peak* `2.8440`.
- **Diagnostik *cross-split mismatch* & kemiripan:** Uji Kolmogorov–Smirnov dua sampel antara Train dan Test menunjukkan konsistensi distribusi tinggi (`abs_peak`: $D=0.0221, p=0.7501$; `mean`: $D=0.0235, p=0.6783$; `std`: $D=0.0029, p=1.0000$). *Max cosine similarity* antara sekuens Test terhadap seluruh Train memiliki median `0.6167` dan maksimum `0.9043` (tidak ada duplikat dekat yang membocorkan *test*).
- **Protokol split:** Validasi internal diambil `15.02%` (`541 / 3.601`) secara *stratified* per kelas dan dikelompokkan berdasarkan *SHA-256 hash* deret numerik (`StratifiedGroupKFold`, `split_seed = 42`). Manifest lengkap tersimpan di [artifacts/processed/manifest.csv](artifacts/processed/manifest.csv).

---

## 3. Arsitektur Model, Baseline, dan Konfigurasi Pelatihan

### Baseline
1. **Majority Baseline** (`DummyClassifier(strategy="most_frequent")`, 1 parameter): memprediksi kelas mayoritas Train (`-1`).
2. **Logistic Regression (Stats+Spectral)** (`39` parameter: 38 bobot + 1 bias): mengekstrak 38 fitur numerik domain waktu dan spektral rFFT (mean, std, var, min, max, median, q25, q75, IQR, ptp, RMS, mean abs, abs peak, crest factor, skewness, kurtosis, energy, ZCR, statistik turunan ke-1 & ke-2, autokorelasi lag 1/2/5, rasio puncak lokal, total power, magnitudo maks, frekuensi ternormalisasi dominan, spectral centroid, spread, entropy, flatness, serta rasio energi 5 pita frekuensi ternormalisasi) pada [src/features.py](src/features.py). `StandardScaler` di-*fit* **hanya pada partisi Train**; parameter regularisasi `C` dipilih lewat Macro-F1 validasi dari $\{0.01, 0.1, 1.0, 10.0\}$ dengan hasil terbaik `C = 0.1`.

### Model Neural 1D & Ablasi
Diimplementasikan pada [src/models.py](src/models.py) dengan input tensor `(batch, 1, 500)`:
- **Residual CNN 1D (`residual_cnn`, 268.802 parameter):** Tiga blok residual (`Conv1d -> BatchNorm1d -> ReLU -> Dropout(0.15) -> Conv1d -> BatchNorm1d + Skip -> ReLU`) dengan kanal `(64, 128, 128)` dan ukuran kernel `(9, 5, 3)`, proyeksi skip $1\times 1$ saat dimensi kanal berubah (`1->64`, `64->128`), diikuti `AdaptiveAvgPool1d(1)` dan layer linear 2 kelas.
- **Plain CNN 1D Ablation (`plain_cnn`, 260.162 parameter):** Arsitektur identik 3 blok tanpa *skip connection* (selisih 8.640 parameter berasal dari absennya proyeksi $1\times 1$ + BN pada jalur pintas) dengan anggaran pelatihan dan hiperparameter yang sama.
- **Residual CNN 1D + Train Jitter (`residual_cnn_jitter`, 268.802 parameter):** Arsitektur identik dengan penambahan *Gaussian jitter* ($\sigma = 0.05$) **hanya pada batch pelatihan** untuk membandingkan efek regularisasi terhadap model tanpa augmentasi.

### Lingkungan, Seed, Budget, dan Aturan Seleksi
- **Perangkat & Versi Paket:** `NVIDIA GeForce RTX 3060 Laptop GPU` (CUDA `12.6`), Python `3.12.10`, PyTorch `2.14.1+cu126`, scikit-learn `1.9.1`, NumPy `2.5.5`, Pandas `3.1.2`, SciPy `1.18.1`, Matplotlib `3.11.2`, Streamlit `1.68.0`, Plotly `7.2.0` (tersimpan di [requirements.txt](requirements.txt) dan [artifacts/models/model_registry.json](artifacts/models/model_registry.json)).
- **Hiperparameter Neural:** `CrossEntropyLoss`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=50, eta_min=1e-5)`, `batch_size=64`, `max_epochs=50`, *early stopping* `patience=12` berbasis Macro-F1 validasi, statistik normalisasi global dihitung dari Train (`train_mean = 0.0`, `train_std = 0.9990`).
- **Seed & Durasi:** Eksperimen penuh dijalankan pada tiga *seed* tetap `[42, 101, 2026]` pada split yang identik:
  - `Residual CNN 1D`: epoch terbaik `8, 10, 13` (durasi `19.3s, 20.6s, 23.4s`).
  - `Plain CNN 1D`: epoch terbaik `17, 20, 37` (durasi `23.8s, 26.2s, 40.2s`).
  - `Residual CNN 1D + Train Jitter`: epoch terbaik `19, 7, 12` (durasi `29.5s, 17.9s, 22.6s`).
- **Metode Seleksi:** Keluarga model diurutkan berdasarkan rata-rata Macro-F1 validasi lintas *seed*, lalu *checkpoint* terbaik pada keluarga pemenang dipilih sebagai `best_model.pt` (`Residual CNN 1D + Train Jitter`, Seed `101`, `Val Macro-F1 = 0.9464`).

---

## 4. Hasil Evaluasi Kuantitatif, Stress Test, dan Audit Kegagalan

### Tabel Perbandingan Model (Locked Test Split `n = 1.320` & Validation `n = 541`)

Semua angka di bawah bersumber langsung dari [artifacts/metrics/metrics_summary.csv](artifacts/metrics/metrics_summary.csv) dan [artifacts/metrics/metrics_by_seed.csv](artifacts/metrics/metrics_by_seed.csv).

| Model | Split | Seeds | Params | Macro-F1 | Balanced Acc | AP (Class 1) | ROC-AUC | Prec (`-1` / `1`) | Rec (`-1` / `1`) | Support |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority Baseline | val | 1 | 1 | 0.3386 | 0.5000 | 0.4880 | 0.5000 | 0.512 / 0.000 | 1.000 / 0.000 | 541 |
| Logistic Regression (Stats+Spectral) | val | 1 | 39 | 0.8558 | 0.8560 | 0.9398 | 0.9391 | 0.867 / 0.844 | 0.848 / 0.864 | 541 |
| Residual CNN 1D | val | 3 | 268.802 | 0.9426 ± 0.0018 | 0.9424 ± 0.0017 | 0.9831 ± 0.0009 | 0.9841 ± 0.0007 | 0.934 / 0.952 | 0.955 / 0.929 | 541 |
| Plain CNN 1D (No Skip Ablation) | val | 3 | 260.162 | 0.9427 ± 0.0018 | 0.9428 ± 0.0017 | 0.9818 ± 0.0008 | 0.9830 ± 0.0009 | 0.949 / 0.936 | 0.939 / 0.947 | 541 |
| **Residual CNN 1D + Train Jitter ($\sigma=0.05$)** | **val** | **3** | **268.802** | **0.9451 ± 0.0021** | **0.9454 ± 0.0021** | **0.9813 ± 0.0017** | **0.9823 ± 0.0016** | **0.957 / 0.934** | **0.935 / 0.956** | **541** |
| Majority Baseline | test | 1 | 1 | 0.3403 | 0.5000 | 0.4841 | 0.5000 | 0.516 / 0.000 | 1.000 / 0.000 | 1.320 |
| Logistic Regression (Stats+Spectral) | test | 1 | 39 | 0.8523 | 0.8528 | 0.9317 | 0.9361 | 0.873 / 0.832 | 0.836 / 0.870 | 1.320 |
| Residual CNN 1D | test | 3 | 268.802 | 0.9370 ± 0.0035 | 0.9369 ± 0.0038 | 0.9822 ± 0.0006 | 0.9839 ± 0.0004 | 0.934 / 0.940 | 0.945 / 0.929 | 1.320 |
| Plain CNN 1D (No Skip Ablation) | test | 3 | 260.162 | 0.9384 ± 0.0034 | 0.9388 ± 0.0034 | 0.9823 ± 0.0024 | 0.9840 ± 0.0018 | 0.952 / 0.924 | 0.927 / 0.950 | 1.320 |
| Residual CNN 1D + Train Jitter ($\sigma=0.05$) | test | 3 | 268.802 | 0.9361 ± 0.0039 | 0.9367 ± 0.0037 | 0.9816 ± 0.0004 | 0.9833 ± 0.0005 | 0.958 / 0.915 | 0.917 / 0.957 | 1.320 |

**Interpretasi Perbandingan:**
1. Pembelajaran fitur langsung oleh CNN 1D memberi lonjakan **+0.084 hingga +0.086 Macro-F1** dibandingkan fitur statistik/spektral buatan tangan (`0.9361–0.9384` vs `0.8523`).
2. Pada kedalaman 3 blok (6 lapisan konvolusi), *skip connection* mempercepat konvergensi secara nyata (`best_epoch` rata-rata `10.3` untuk Residual CNN vs `24.7` untuk Plain CNN), namun akurasi akhir pada Test bersih berada dalam selisih statistik kecil (`0.9370` vs `0.9384`, $< 0.5$ deviasi standar lintas *seed*).
3. *Checkpoint* terpilih (`Residual CNN 1D + Train Jitter`, Seed `101`) menghasilkan matriks konfusi pada Test: **`TN = 613`, `FP = 68`, `FN = 22`, `TP = 617`** (Recall Class `1` = `96.56%`, Recall Class `-1` = `90.01%`), dengan prediksi penuh tersimpan di [artifacts/metrics/test_predictions.csv](artifacts/metrics/test_predictions.csv).

### Stress Test Jitter Terkontrol (Terpisah dari Evaluasi Test Standar)

Dijalankan pada seluruh `1.320` sampel Test dengan seed noise tetap (`2026`) pada tingkat gangguan $\sigma \times \text{std}(\text{Test})$ ([artifacts/metrics/jitter_stress_test.csv](artifacts/metrics/jitter_stress_test.csv)):

| Model | $\sigma = 0.0$ | $\sigma = 0.05$ | $\sigma = 0.1$ | $\sigma = 0.2$ | $\sigma = 0.3$ | $\sigma = 0.5$ |
|---|---|---|---|---|---|---|
| Majority Baseline | 0.3403 | 0.3403 | 0.3403 | 0.3403 | 0.3403 | 0.3403 |
| Logistic Regression (Stats+Spectral) | 0.8523 | 0.5033 | 0.4798 | 0.4006 | 0.3523 | 0.3403 |
| Residual CNN 1D (No Aug) | 0.9370 | 0.9298 | 0.9046 | 0.8069 | 0.6232 | 0.3455 |
| Plain CNN 1D (No Skip Ablation) | 0.9384 | 0.9353 | 0.9149 | 0.8251 | 0.6691 | 0.3677 |
| **Residual CNN 1D + Train Jitter ($\sigma=0.05$)** | 0.9361 | **0.9350** | **0.9234** | **0.8369** | **0.6816** | 0.3551 |

Augmentasi jitter saat *training* menjaga performa paling baik pada gangguan ringan-menengah ($\sigma = 0.1$–$0.3$), sementara Logistic Regression anjlok drastis sejak $\sigma = 0.05$ karena fitur turunan numerik (`diff1`, `diff2`, `zcr`, `spec_flatness`) sangat rentan terhadap *white noise* berfrekuensi tinggi.

### Audit Confidence & Kasus Kegagalan

Dari [artifacts/metrics/confidence_audit.json](artifacts/metrics/confidence_audit.json) pada *checkpoint* terpilih (`n = 1.320`):
- **Prediksi Benar (`n = 1.230`):** rentang *confidence* `0.5078–1.0000`, rata-rata **`0.9350`**, median **`0.9879`** (`Class -1`: rata-rata `0.9244`, `n=613`; `Class 1`: rata-rata `0.9455`, `n=617`).
- **Prediksi Salah (`n = 90`):** rentang *confidence* `0.5110–0.9996`, rata-rata **`0.7107`**, median **`0.6729`** (`False Positive / Class -1`: `68` kasus, rata-rata `0.7226`; `False Negative / Class 1`: `22` kasus, rata-rata `0.6740`).
- **Contoh kegagalan ber-confidence tinggi:** `test_index = 312` (True `-1`, Pred `1`, confidence `0.9996`), `test_index = 1048` (True `1`, Pred `-1`, confidence `0.9985`), `test_index = 1056` (True `-1`, Pred `1`, confidence `0.9953`), dan `test_index = 326` (True `1`, Pred `-1`, confidence `0.9941`).
- **Contoh benar ber-confidence rendah (ambang batas):** `test_index = 482` (True `1`, Pred `1`, `0.5078`) dan `test_index = 373` (True `-1`, Pred `-1`, `0.5149`).
- **Saliency & Keterbatasan:** Profil *gradient saliency* ($|\partial \text{logit}/\partial x|$) di [artifacts/metrics/saliency_samples.npz](artifacts/metrics/saliency_samples.npz) dan halaman *Demo* / *Galeri Kesalahan* menunjukkan area amplitudo yang paling memengaruhi skor model, namun harus diperlakukan **hanya sebagai asosiasi lokal model** dan bukan bukti kausalitas mekanis. Selain itu, karena seluruh sekuens sudah ter-normalisasi per deret ($\sigma \approx 1$), skala magnitudo absolut awal mesin tidak tersedia.

---

## 5. Grafik Analitis PNG & Tangkapan Layar Aplikasi Streamlit

### Grafik Analitis (`figures/`)

| Grafik | Deskripsi | Dimensi & Metode | Tautan Relatif |
|---|---|---|---|
| Jumlah per Kelas | Distribusi `Class -1` vs `Class 1` di Train, Validation, dan Test | `1648×1041 px` (200 dpi, Matplotlib) | [jumlah-per-kelas.png](figures/jumlah-per-kelas.png) |
| Contoh Gelombang | Sekuens representatif `Class -1` & `Class 1` pada indeks `0–499` | `2126×1307 px` (200 dpi, Matplotlib) | [contoh-gelombang.png](figures/contoh-gelombang.png) |
| Kurva Training | Loss & Validation Macro-F1 (model terpilih vs Plain CNN ablation) | `2320×1061 px` (200 dpi, Matplotlib) | [kurva-training.png](figures/kurva-training.png) |
| Confusion Matrix | Matriks konfusi Test terkunci untuk model terpilih (`Seed 101`) | `2040×1289 px` (200 dpi, Matplotlib) | [confusion-matrix.png](figures/confusion-matrix.png) |
| Ketahanan Jitter | Kurva Macro-F1 terhadap level gangguan Gaussian jitter ($\sigma = 0..0.5$) | `1811×1102 px` (200 dpi, Matplotlib) | [ketahanan-jitter.png](figures/ketahanan-jitter.png) |

### Tangkapan Layar Full-Page & 16:9 (`streamlit/screenshots/`)

Seluruh rute diaudit dengan **Playwright Chromium** dalam dua format: `streamlit/screenshots/full page/` (`1440×1000 CSS px` awal, skala `2×`, ekspansi tinggi `stMain`) dan `streamlit/screenshots/16 9/` (`1920×1080 CSS px`, skala `2×` = `3840×2160 px`, metadata tersimpan di [streamlit/screenshots/screenshot_qa.json](streamlit/screenshots/screenshot_qa.json)):

| Halaman / Rute | State UI Terverifikasi | Dimensi Full Page | Dimensi 16:9 | Overflow / Page Errors | Status QA | Tautan |
|---|---|---|---|---|---|---|
| Ikhtisar (`/`) | Metric cards, tabel & bar chart split, sampel sinyal `train[1]` | `2880×2792 px` | `3840×2160 px` | `False` / `0` exceptions | **PASS** | [Full Page](<streamlit/screenshots/full page/01-ikhtisar-full-page.png>) · [16:9](<streamlit/screenshots/16 9/01-ikhtisar-16-9.png>) |
| Evaluasi (`/evaluasi`) | Tabel multi-seed, metrik, CM heatmap, kurva training, stress test jitter | `2880×3444 px` | `3840×2160 px` | `False` / `0` exceptions | **PASS** | [Full Page](<streamlit/screenshots/full page/02-evaluasi-full-page.png>) · [16:9](<streamlit/screenshots/16 9/02-evaluasi-16-9.png>) |
| Demo (`/demo`) | Contoh aman `test_idx=0` terisi, inferensi dijalankan (`99.99%`), plot + saliency | `2880×2414 px` | `3840×2160 px` | `False` / `0` exceptions | **PASS** | [Full Page](<streamlit/screenshots/full page/03-demo-full-page.png>) · [16:9](<streamlit/screenshots/16 9/03-demo-16-9.png>) |
| Galeri Kesalahan (`/galeri-kesalahan`) | Filter kesalahan (`90` kasus), tabel terpaginasi, tombol unduh CSV, plot `test[312]` | `2880×3102 px` | `3840×2160 px` | `False` / `0` exceptions | **PASS** | [Full Page](<streamlit/screenshots/full page/04-galeri-kesalahan-full-page.png>) · [16:9](<streamlit/screenshots/16 9/04-galeri-kesalahan-16-9.png>) |

*(Catatan teknis kecil: navigasi langsung ke sub-rute MPA Streamlit seperti `/evaluasi` memicu 2 request polling internal `/evaluasi/_stcore/health` & `host-config` berstatus 404 pada log network sebelum router SPA fallback ke `/_stcore/...`, tanpa error aplikasi, tanpa error JS halaman, dan seluruh widget terender sempurna.)*

---

## 6. Cara Reproduksi End-to-End & Verifikasi Akhir

### Setup Environment
Menggunakan Python `3.12.10` dari root proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Catatan: [requirements.txt](requirements.txt) mencakup `torch==2.14.1+cu126`; apabila memasang dari environment tanpa indeks CUDA PyTorch, tambahkan `--extra-index-url https://download.pytorch.org/whl/cu126` atau sesuaikan versi CPU/CUDA.)*

### Urutan Perintah Reproduksi (Teruji dari Root Proyek)

```powershell
# 1. Smoke run terpisah (dataset mini, determinisme split, validator input, paritas inferensi)
.\.venv\Scripts\python.exe -m scripts.smoke_test

# 2. Persiapan dataset penuh, verifikasi SHA-256, audit duplikat/leakage, dan EDA
.\.venv\Scripts\python.exe -m src.data_prep

# 3. Pelatihan baseline dan model neural 3-seed (GPU CUDA / CPU fallback)
.\.venv\Scripts\python.exe -m src.train

# 4. Evaluasi lengkap pada locked test, audit confidence, saliency, dan jitter stress test
.\.venv\Scripts\python.exe -m src.evaluate

# 5. Ekspor 5 grafik analitis PNG ke figures/
.\.venv\Scripts\python.exe -m scripts.export_charts

# 6. Jalankan aplikasi Streamlit (tema gelap dari .streamlit/config.toml)
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py

# 7. Tangkap ulang screenshot full-page & audit DOM via Playwright
.\.venv\Scripts\python.exe -m scripts.capture_screenshots

# 8. Verifikasi integritas akhir (kelengkapan artefak, resolusi PNG, paritas demo vs evaluasi, penolakan input invalid)
.\.venv\Scripts\python.exe -m scripts.verify_all
```

### Ringkasan Pemeriksaan Akhir
- `scripts/smoke_test.py`: **LULUS** (determinisme split terbukti identik saat diulang, penolakan input invalid bekerja, paritas *checkpoint smoke* cocok).
- `scripts/verify_all.py`: **LULUS** (29 artefak wajib lengkap, seluruh grafik $\ge 1600\text{ px}$ dan seluruh screenshot `2880 px` lebar, paritas inferensi `app.py` vs `test_predictions.csv` cocok pada 5 sampel Test termasuk kasus salah `312` dan `1048`, 9 kasus input ilegal ditolak, dan konsistensi filter Galeri `90` kesalahan terkonfirmasi).
- Jalur *checkpoint* final untuk Demo: [artifacts/models/best_model.pt](artifacts/models/best_model.pt) dengan skema keluaran [artifacts/models/output_schema.json](artifacts/models/output_schema.json).
