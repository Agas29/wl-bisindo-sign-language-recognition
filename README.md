# WL-BISINDO Dynamic Sign Language Recognition — Panduan Menjalankan (How to Run)

Repositori proyek Computer Vision untuk studi komparatif arsitektur sekuensial (**LSTM**, **Bi-LSTM**, dan **Transformer**) berbasis keypoint **MediaPipe Holistic** pada dataset **WL-BISINDO** (32 kelas kata).

> **Dokumentasi Riset & Outline Paper:** Lihat [docs/README.md](./docs/README.md) dan [docs/LANGKAH_PEMBUATAN.md](./docs/LANGKAH_PEMBUATAN.md).

---

## 1. Cara Run Pengujian Lokal (Webcam & Video File)

Script [src/demo_webcam.py](./src/demo_webcam.py) mendukung semua model yang sudah dilatih (**LSTM**, **LSTM-Improved**, **Bi-LSTM**, dan **Transformer**) untuk protokol `split_sd` maupun `split_si`.

### A. Persiapan Environment & Dependencies
Pastikan sudah terinstall **Python 3.10+** (disarankan memakai virtual environment):
```bash
# 1. Buat & aktifkan virtual environment (opsional tapi disarankan)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install seluruh library yang dibutuhkan
pip install -r requirements.txt
```

### B. Pastikan File Model Tersedia
Pastikan pasangan file checkpoint (`.pt`) dan scaler (`scaler*.npz`) berada di dalam salah satu folder berikut:
- `results/Transformer/`
- `results/Bi-LSTM/`
- `results/LSTM/`
- `results/LSTM_Improved/`
- atau `checkpoints/`

*(File `holistic_landmarker.task` akan otomatis ter-download ke `checkpoints/` saat pertama kali dijalankan jika belum ada.)*

### C. Menjalankan Program
```powershell
python src/demo_webcam.py
```

Setelah dijalankan, ikuti menu interaktif di terminal:
1. **Pilih Model & Protokol** (ketik nomor model yang ingin diuji, misalnya `Transformer (split_sd)` atau `Transformer (split_si)`).
2. **Pilih Mode Pengujian:**
   - **`[1]` Real-time Webcam (Kamera Langsung):**
     - `R` : Reset buffer 30 frame
     - `M` : Toggle mirror tampilan kamera (ON/OFF)
     - `Q` / `Esc` : Keluar
   - **`[2]` Uji File Video dari Folder `testing/`:**
     - Masukkan file video (`.mp4`, `.avi`, `.mov`, `.mkv`) ke dalam folder `testing/`.
     - Pilih nomor video di terminal, program akan mengekstrak 30 frame secara merata, mencetak **Top-5 prediksi** di terminal, lalu memutar videonya dengan overlay hasil prediksi.

### D. Opsi Command-Line Langsung (Tanpa Menu Model)
```powershell
python src/demo_webcam.py --checkpoint results/Transformer/transformer_split_sd_best.pt --scaler results/Transformer/scaler_transformer_split_sd.npz
```
Tambahkan `--camera 1` jika ingin memakai webcam eksternal selain kamera default (`0`).

---

## 2. Cara Run Training di Google Colab

Untuk melatih ulang atau mengevaluasi di **Google Colab**:
1. **Ekstraksi Dataset & Keypoint (Runtime: CPU / High-RAM):**  
   Upload dan jalankan `src/Recognition_BISINDO_Kel2.ipynb` untuk mengunduh WL-BISINDO via Kaggle dan mengekstrak keypoint MediaPipe Holistic `(30, 258)` ke Google Drive (`MyDrive/WL_BISINDO_Workspace/keypoints_npy/`).
2. **Training Model LSTM Baseline (Runtime: GPU):**  
   Upload dan jalankan `notebooks/03_train_lstm_baseline.ipynb` untuk melatih & mengevaluasi model pada protokol `split_sd` dan `split_si`.
3. **Training Model LSTM Improved (Runtime: GPU, Opsional):**  
   Upload dan jalankan `notebooks/03b_train_lstm_improved.ipynb` (menggunakan fitur *velocity* 516 dimensi, augmentasi keypoint, dan *label smoothing*).

---

## 3. Ringkasan Performa Model (`results/`)

| Model | Params | `split_sd` Acc / F1 | `split_si` Acc / F1 |
| :--- | :---: | :---: | :---: |
| **Transformer** | 302.496 | **99,69%** / **99,69%** | **54,06%** / **51,53%** |
| **Bi-LSTM** | 863.396 | 97,81% / 97,80% | 37,81% / 33,96% |
| **LSTM Baseline** | 335.136 | 94,69% / 94,56% | 35,94% / 32,16% |
| **LSTM Improved** | 339.360 | 94,06% / 94,03% | 35,62% / 30,70% |
