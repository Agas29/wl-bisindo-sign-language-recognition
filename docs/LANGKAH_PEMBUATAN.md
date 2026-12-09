# Blueprint File & Langkah Eksekusi Project

**Judul:** *Studi Komparatif Arsitektur Sekuensial Berbasis Keypoint (LSTM, Bi-LSTM, dan Transformer) untuk Pengenalan Bahasa Isyarat Indonesia Dinamis pada Dataset WL-BISINDO*

Dokumen ini berisi **daftar pasti file yang kamu butuhkan** dan **urutan eksekusinya** di Google Colab Pro.

---

## 1. Daftar Pasti File yang Kamu Butuhkan

Total kode utama yang perlu kamu buat hanya **9 file** (**5 file Python** di `src/` + **4 notebook Colab** di `notebooks/`), ditambah file hasil & paper.

### A. Kode Modular di `src/` (5 File Python)
File ini ditulis rapi agar notebook Colab tidak panjang dan berantakan:

| No | Nama File | Fungsi Utama |
| :-: | :--- | :--- |
| 1 | `src/config.py` | Menyimpan semua konstanta: path Google Drive, `SEED = 42`, `NUM_CLASSES = 32`, `SEQ_LEN = 30`, `BATCH_SIZE`, `LR`, `EPOCHS`. |
| 2 | `src/extract.py` | Fungsi baca video $\to$ ambil `T` frame merata $\to$ ekstrak keypoint MediaPipe Holistic (`258` fitur) $\to$ normalisasi relatif bahu $\to$ simpan `.npy`. |
| 3 | `src/dataset.py` | PyTorch `Dataset` & `DataLoader` untuk membaca file `.npy` berdasarkan `manifest.csv`. |
| 4 | `src/models.py` | Definisi 3 class model: `LSTMClassifier`, `BiLSTMClassifier`, dan `TransformerClassifier`. |
| 5 | `src/engine.py` | Loop `train_one_epoch()`, `evaluate()`, hitung Accuracy & Macro F1-Score, hitung waktu inferensi, dan simpan checkpoint/log CSV. |

### B. Notebook Eksekusi di Google Colab `notebooks/` (4 File `.ipynb`)
Dijalankan berurutan dari `01` sampai `04` di Google Colab Pro:

| No | Nama File | Runtime Colab | Input | Output yang Dihasilkan |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `notebooks/01_eda_and_split.ipynb` | **CPU** | Kaggle API Key | Dataset ter-unzip di `/content/data`, `manifest.csv` di Drive, `class_distribution.png` |
| 2 | `notebooks/02_extract_keypoints.ipynb` | **CPU (High-RAM)** | `manifest.csv` + video `.mp4` | 1.600 file `.npy` ukuran `(30, 258)` tersimpan permanen di Google Drive |
| 3 | `notebooks/03_train_models.ipynb` | **GPU (T4/L4)** | File `.npy` + `manifest.csv` | 3 file model terbaik (`lstm_best.pt`, `bilstm_best.pt`, `transformer_best.pt`) + `train_log_*.csv` |
| 4 | `notebooks/04_evaluate_and_plots.ipynb` | **GPU / CPU** | 3 checkpoint `.pt` + data `test` | `comparison_results.csv`, grafik kurva loss/acc, dan `confusion_matrix_*.png` |

### C. Dokumentasi di `docs/` (Sudah Tersedia)
- `docs/01_DOKUMENTASI_DATASET.md` — Spesifikasi WL-BISINDO & skema split anti-*data leakage*.
- `docs/02_DOKUMENTASI_MODEL.md` — Alasan pemilihan MediaPipe + LSTM, Bi-LSTM, dan Transformer.
- `docs/03_DOKUMENTASI_PREPROCESSING.md` — Detail ekstraksi 258 fitur, normalisasi bahu, dan *uniform sampling*.

### D. Output Hasil di `results/` & Paper di `paper/`
- `results/metrics/comparison_results.csv` — Tabel angka akhir untuk dimasukkan ke paper.
- `results/logs/train_log_*.csv` — Log loss & akurasi per epoch.
- `results/plots/*.png` — Gambar grafik & confusion matrix siap tempel ke paper.
- `paper/` — Draft artikel ilmiah akhir sesuai template kampus.

---

## 2. Urutan Eksekusi Langkah-demi-Langkah

### Langkah 1 — Persetujuan Tema *(Di Luar Colab)*
- [ ] Ajukan judul dan *Research Question* ke dosen/instruktur sesuai aturan panduan agar tema tidak bentrok dengan kelompok lain.

### Langkah 2 — Siapkan Google Drive & GitHub *(Sekali Saja)*
- [ ] Buat folder di Google Drive akun Colab Pro: `MyDrive/WL_BISINDO_Workspace/` dengan subfolder `keypoints_npy/`, `checkpoints/`, dan `results/`.
- [ ] Push folder lokal `04_Project_ComVis` ini ke GitHub (private/public), supaya di Colab tinggal `!git clone <url-repo>` dan semua file di `src/` langsung terbaca.
- [ ] Siapkan **Kaggle Username + API Key** kamu di **Colab Secrets** (ikon kunci 🔑 di sidebar kiri Colab) dengan nama `KAGGLE_USERNAME` dan `KAGGLE_KEY` (tidak perlu download file `kaggle.json`).

### Langkah 3 — Jalankan `01_eda_and_split.ipynb` *(Colab Runtime: CPU)*
- [ ] Mount Google Drive.
- [ ] Ambil `KAGGLE_USERNAME` & `KAGGLE_KEY` dari Colab Secrets, download dataset **WL-BISINDO** ke `/content/data`.
- [ ] Cek jumlah video (harus 1.600) dan 32 folder kelas.
- [ ] Generate `manifest.csv` berisi kolom `[video_path, label, signer_id, split_si, split_sd]` lalu simpan ke Google Drive.
- [ ] Simpan grafik `class_distribution.png` ke Drive & `results/plots/`.

### Langkah 4 — Jalankan `02_extract_keypoints.ipynb` *(Colab Runtime: CPU High-RAM)*
- [ ] Install `mediapipe` dan `opencv-python`.
- [ ] Jalankan fungsi dari `src/extract.py` untuk mengubah seluruh 1.600 video menjadi file `.npy` di `MyDrive/WL_BISINDO_Workspace/keypoints_npy/`.
- [ ] Verifikasi jumlah file `.npy` sudah lengkap (1.600 file) dan tidak ada yang korup/kosong.

### Langkah 5 — Jalankan `03_train_models.ipynb` *(Colab Runtime: GPU)*
- [ ] Copy folder `keypoints_npy/` dari Drive ke disk lokal Colab `/content/keypoints_npy/` di awal sesi agar training cepat.
- [ ] Latih **Model 1 (`LSTMClassifier`)** $\to$ simpan `lstm_best.pt` & `train_log_lstm.csv`.
- [ ] Latih **Model 2 (`BiLSTMClassifier`)** $\to$ simpan `bilstm_best.pt` & `train_log_bilstm.csv`.
- [ ] Latih **Model 3 (`TransformerClassifier`)** $\to$ simpan `transformer_best.pt` & `train_log_transformer.csv`.
- [ ] *(Opsional nilai plus)* Ulangi dengan 3 seed berbeda (`42, 123, 2026`) atau uji skenario *Signer-Independent* vs *Signer-Dependent*.

### Langkah 6 — Jalankan `04_evaluate_and_plots.ipynb` *(Colab Runtime: GPU/CPU)*
- [ ] Uji ketiga model pada data `test` yang belum pernah dilihat.
- [ ] Export tabel perbandingan (**Accuracy, Macro F1-Score, Top-5 Acc, Parameter, Waktu Training, Waktu Inferensi**) ke `comparison_results.csv`.
- [ ] Generate grafik kurva training dan **Confusion Matrix** tiap model ke format `.png` (300 DPI).

### Langkah 7 — Backup & Penulisan Paper *(Sebelum Colab Pro 1 Bulan Habis)*
- [ ] Download semua file dari `MyDrive/WL_BISINDO_Workspace/results/` ke folder lokal `results/` lalu `git push`.
- [ ] Tulis artikel ilmiah di folder `paper/` menggunakan tabel dari `results/metrics/`, gambar dari `results/plots/`, dan bahan teori dari `docs/`.
