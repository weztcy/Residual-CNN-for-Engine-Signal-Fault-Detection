# Residual CNN for Engine Signal Fault Detection

**Kategori proyek** · Deep Learning

Klasifikasikan kondisi mesin dari sekuens 500 pengukuran numerik. Residual CNN 1D belajar mengenali pola sinyal secara langsung dan dapat dibandingkan dengan fitur statistik buatan tangan.

## 1. Ruang lingkup dan persiapan

Jalankan proyek ini sampai model terlatih, evaluasi terukur, aplikasi Streamlit berfungsi, seluruh PNG diverifikasi, dan `final_report.md` berisi hasil aktual. Kerjakan dari folder tempat `TASK.md` berada. Gunakan judul bahasa Inggris di atas untuk aplikasi dan laporan, serta Bahasa Indonesia untuk penjelasan pengguna.

- Periksa ruang disk, Python yang kompatibel dengan pustaka, RAM dan ketersediaan GPU. Buat virtual environment dan bekukan versi dependensi yang berhasil dipakai dalam `requirements.txt`. Simpan seed, parameter, perangkat dan versi paket. Pakai profil CPU ringan bila perlu dan laporkan kapasitas pelatihan yang benar-benar digunakan.
- Sediakan jalur Python yang bisa dijalankan ulang dari root untuk persiapan, training/evaluasi, ekspor grafik dan tangkapan layar. Buat smoke run dengan input kecil yang sengaja dipisahkan dari eksperimen penuh. Tangani encoding UTF-8, path Windows dan Linux, seed, kegagalan baca dan format yang tidak valid.
- Perlakukan file dalam `dataset/` sebagai sumber. Verifikasi SHA-256 dalam tabel lalu simpan data olahan, ID/split, catatan duplikat dan mapping label di `artifacts/`. Simpan jumlah data sebelum dan setelah setiap perubahan. Definisikan unit observasi, target atau sasaran generasi, batasan penggunaan serta metrik utama.
- Jalankan EDA sebelum training. Simpan ringkasan ukuran, isi kosong, duplikat, distribusi panjang dan label atau atribut, serta potensi kebocoran dan mismatch lintas split. Gunakan diagnosis test untuk pelaporan setelah protokol dibekukan. Fit preprocessing yang dipelajari hanya pada partisi train yang diizinkan.
- Setelah pelatihan, simpan checkpoint/model, tokenizer atau vectorizer, skema output, log training, tabel metrik dan prediksi evaluasi. Catat konfigurasi final serta cara pemilihan model. Masukkan model terpilih dan preprocessing yang sama ke aplikasi. Jika kandidat utama kalah dari baseline, laporkan hasil keduanya dan jelaskan model yang didemokan.

**Syarat selesai untuk Deep Learning.** Implementasikan dan latih Residual CNN 1D pada dataset lokal. Simpan checkpoint dan bukti kurva pelatihan, evaluasi model neural pada split test yang terkunci, lalu panggil checkpoint tersebut lewat halaman Demo. Tampilkan hasil baseline berdampingan pada halaman Evaluasi.

## 2. Dataset lokal dan sumber

**FordA** · TXT berisi sampel sinyal numerik · 3.601 sekuens train dan 1.320 test, 500 nilai per sekuens

| File di `dataset/` | Isi terverifikasi | SHA-256 |
|---|---|---|
| [FordA_TRAIN.ts.txt](dataset/FordA_TRAIN.ts.txt) | 3.601 sekuens · 500 nilai per sekuens | `f7693d8982d4088613d053e9205121867cb380ad2d0684100c06fad9b6459f5c` |
| [FordA_TEST.ts.txt](dataset/FordA_TEST.ts.txt) | 1.320 sekuens · 500 nilai per sekuens | `7b63a092ed190cb9a056941377d315cc7c806aad585426a0c04dacec01ecfc71` |

- [FordA di arsip TSML](https://zenodo.org/records/11191164), DOI 10.5281/zenodo.11191164, lisensi CC BY 4.0. File `FordA_TRAIN.ts.txt` dan `FordA_TEST.ts.txt` mempertahankan byte dari file sumber `.ts` dengan tambahan ekstensi `.txt`. Kreditkan TSML Archive Maintainers dan donatur A. Bagnall.

Pemeriksaan awal mengonfirmasi 500 nilai hingga per kasus. Train memuat 1.846 label -1 dan 1.755 label 1, sedangkan test memuat 681 dan 639.

## 3. Protokol proyek dan halaman aplikasi

### Data, fitur, dan eksperimen

1. Parse format TSML: baca metadata sebelum `@data`, lalu ambil daftar amplitudo yang dipisahkan koma dan label kelas setelah pemisah titik dua terakhir. Cek setiap baris berisi 500 nilai hingga, tanpa konversi ke audio, gambar atau spektrogram. Petakan `-1` dan `1` ke ID classifier dan dokumentasikan penamaan kelas bersama konvensi sumber.
2. Pertahankan test resmi. Ambil validation internal sekitar 15% dari train, stratified menurut kelas, dan kelompokkan waveform identik berdasarkan hash deret numerik. Laporkan exact duplikat dan label konflik; hilangkan overlap test dari train jika ada. Profilkan distribusi mean, varians, peak, jumlah kelas, kemiripan sinyal, dan nilai ekstrem. Jangan menganggap indeks sampel sebagai detik tanpa informasi sampling rate.
3. Bandingkan majority dan logistic regression dari fitur statistik serta spektral numerik yang dihitung dari input. Implementasikan dan latih **Residual CNN 1D** dengan tiga blok residual, Conv1d, normalisasi, aktivasi, dan global average pooling. Gunakan tensor batch × channel × 500, cross-entropy dan early stopping berdasarkan macro-F1 validation. Tambahkan CNN tanpa skip connection sebagai ablation yang mencatat jumlah parameter dan budget. Jika menerapkan augmentasi seperti jitter, batasi pada train dan laporkan pembanding tanpa augmentasi.
4. Laporkan macro-F1 utama, balanced accuracy, precision/recall per kelas, AP untuk kelas target dan confusion matrix. Gunakan minimal tiga seed bila perangkat memungkinkan, dengan split yang sama untuk perbandingan arsitektur. Audit rentang confidence dan contoh salah untuk kedua kelas. Tambahkan stress test jitter terkontrol sebagai hasil terpisah dari test standar, dengan level gangguan dan seed tetap. Pelajari kegagalan melalui plot sinyal; landmark saliency opsional harus diperlakukan sebagai asosiasi model.
5. App menjalankan checkpoint pada data bentuk numerik yang sama. Tolak input dengan panjang keliru, nilai tidak hingga atau header yang tidak valid, lalu pastikan probabilitas dan kelas cocok dengan pipeline evaluasi.

### Grafik PNG wajib

- `jumlah-per-kelas.png` untuk train, validation dan test.
- `contoh-gelombang.png` untuk sekuens representatif per kelas pada indeks sampel.
- `kurva-training.png` untuk loss dan macro-F1 validation.
- `confusion-matrix.png` untuk model utama.
- `ketahanan-jitter.png` untuk macro-F1 menurut level gangguan sintetis.

### Konten tiap halaman Streamlit

- **Ikhtisar** menampilkan split, jumlah kelas, dan contoh sinyal.
- **Evaluasi** menyediakan pemilih model dan seed, serta confusion matrix dan metrik.
- **Demo** menyediakan pilihan sinyal contoh atau upload CSV/TXT berisi 500 angka, plot gelombang, serta prediksi dan confidence.
- **Galeri Kesalahan** menampilkan sinyal benar/salah, dengan kelas, confidence, dan filter kasus keliru.

## 4. Struktur hasil dan cara menjalankan

Gunakan struktur berikut dari root proyek. Tambahkan modul seperlunya dan dokumentasikan perintah yang benar-benar telah diuji di `final_report.md`.

```text
TASK.md
dataset/                           file sumber yang sudah tersedia
src/                               persiapan, training, evaluasi dan inferensi bersama
scripts/                           utilitas ekspor grafik dan tangkapan layar
artifacts/
  processed/                       data kerja dan manifest split
  models/                          checkpoint serta tokenizer atau pipeline
  metrics/                         tabel hasil, log eksperimen dan prediksi
visualizations/                    grafik analitis PNG
.streamlit/config.toml             konfigurasi tema
app.py                             entry point aplikasi multipage
screenshots/                       tangkapan layar aplikasi PNG
requirements.txt                   versi dependensi yang dapat dipasang ulang
final_report.md                    laporan hasil akhir proyek
```

- Sediakan urutan perintah instalasi, persiapan data, training, evaluasi, ekspor chart, jalankan aplikasi, dan tangkap layar. Jalankan aplikasi dari root dengan `python -m streamlit run app.py`. Beri pesan yang dapat ditindaklanjuti saat model atau tabel metrik hilang.
- Gunakan metrik yang sudah disimpan untuk halaman evaluasi dan muat checkpoint lokal untuk demo interaktif. Gunakan caching untuk model atau data besar. Validasi input kosong, terlalu panjang dan format salah. Tetapkan batas yang eksplisit, pertahankan status form secara wajar, dan tampilkan label serta satuan metrik. Uji bahwa filter dan unduhan menghasilkan data yang sesuai.
- Tetapkan `[theme]` dengan `base = "dark"` pada `.streamlit/config.toml`. Terapkan tema gelap pula pada chart, legenda, tabel dan input. Gunakan navigasi jelas, kontras teks yang terbaca, layout tanpa overflow horizontal, dan halaman demonstrasi yang langsung dapat digunakan. Uji seluruh rute dari sesi baru serta navigasi antarhalaman. Gunakan empat halaman yang ditetapkan pada bagian 3.

## 5. Ekspor PNG dan tangkapan layar full page

1. Ekspor **semua grafik wajib** ke `visualizations/` sebagai PNG asli dari skrip grafik, misalnya dengan Matplotlib atau Plotly + Kaleido. Simpan ukuran dan metode ekspor. Gunakan resolusi minimal 1.600 px lebar atau sekitar 200 dpi untuk grafik berukuran wajar. Periksa judul, label sumbu, tick, legenda, anotasi, margin dan kontras pada file akhir.
2. Jalankan Streamlit lokal, buka navigasi, dan inventarisasi semua rute yang bisa diakses. Gunakan Playwright Chromium atau alat browser yang mendukung full-page dengan viewport desktop awal **1.440 × 1.000 CSS px** dan scale **2×**. Gunakan keadaan visual yang bisa direproduksi. Buka panel yang mengandung konten utama. Untuk Demo, isi contoh aman, jalankan inferensi dan tunggu hasil muncul.
3. Untuk setiap rute, catat URL, judul, konten akhir halaman dan widget yang harus terlihat. Tunggu heading/rute, font, grafik dan data siap, lalu periksa spinner, error dan console. Scroll kontainer halaman sampai bawah bila diperlukan untuk memicu konten lazy-load, kemudian kembalikan posisi scroll ke atas sebelum menangkap.
4. Simpan satu full-page PNG per halaman, misalnya `screenshots/01-ikhtisar-full-page.png`, `02-evaluasi-full-page.png`, `03-demo-full-page.png`, dan `04-galeri-kesalahan-full-page.png`. Tangkap juga tiap rute tambahan bila dibuat. Gunakan `full_page=True` jika seluruh dokumen benar-benar bisa ditangkap. Periksa scroll container Streamlit dengan membandingkan `scrollHeight` dan `clientHeight`; bila konten berada pada scroller internal, sesuaikan tinggi viewport ke tinggi konten pada lebar tetap atau perluas scroller saat capture tanpa mengubah susunan UI. Untuk halaman yang melebihi batas browser, gunakan penjahitan tile yang tervalidasi sebagai PNG utuh, dengan top/bottom dan sidebar konsisten.
5. Verifikasi setiap gambar baik dalam tampilan keseluruhan maupun zoom 100%. Pastikan judul, navigasi, konten pertama dan terakhir, chart, legenda, serta bagian bawah halaman terlihat. Periksa tidak ada label, kartu, tabel atau panel yang terpotong, tile berulang, scroll horizontal, area kosong akibat salah ukuran, atau overlap. Gunakan wrapping/paginasi yang jelas untuk tabel dalam UI dan pastikan area preview utuh. Betulkan layout atau capture lalu tangkap ulang bila perlu. Catat dimensi piksel, rute, state, metode, dan status QA setiap PNG dalam laporan.

[Rujukan tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming) · [Rujukan screenshot Playwright](https://playwright.dev/docs/screenshots).

## 6. Laporan dan verifikasi akhir

Isi `final_report.md` dengan hasil yang dapat diperiksa:

1. Judul, tujuan, ringkasan hasil dan model terpilih berdasarkan metrik aktual.
2. Sumber dan lisensi, ukuran data asli dan hasil audit, skema, distribusi, aturan cleaning, protokol split dan pencegahan leakage.
3. Baseline, arsitektur, fitur/tokenizer, parameter, seed, perangkat, durasi, dan metode pemilihan. Untuk SSL, tambahkan anggaran label, aturan karantina label, penerimaan pseudo-label dan ablasinya.
4. Tabel metrik dengan split, support atau denominator, variasi yang relevan, serta interpretasi perbandingan. Tautkan prediksi tersimpan, contoh sukses dan gagal, keterbatasan dan anggapan. Gunakan angka yang bersumber dari file metrik.
5. Tautan relatif ke masing-masing grafik PNG dan semua screenshot halaman. Sertakan tabel QA tangkapan layar, langkah menjalankan demo, setup environment, perintah reproduksi end-to-end, dan jalur checkpoint.
6. Uji eksekusi dari environment bersih sejauh layak. Jalankan smoke test loader dan inferensi, pastikan pemisahan data bertahan saat diulang, cocokkan output demo dengan pipeline inferensi untuk contoh yang sama, lalu buka tiap rute dan PNG. Periksa tautan relatif dan isi laporan sebelum menandai selesai. Jika ada kegagalan, perbaiki dan ulangi pemeriksaannya. Catat batasan teknis yang masih tersisa dengan langkah yang sudah dicoba.
