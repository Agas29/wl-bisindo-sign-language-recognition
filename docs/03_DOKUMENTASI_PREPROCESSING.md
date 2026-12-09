# Dokumentasi Preprocessing & Ekstraksi Keypoint (MediaPipe Holistic)

Dokumen ini menjelaskan tahapan mengubah video RGB mentah dari dataset **WL-BISINDO** menjadi tensor sekuens koordinat 3D siap latih `(T, F)` untuk model **LSTM**, **Bi-LSTM**, dan **Transformer**.

---

## 1. Alur Pipeline Preprocessing

```text
Video RGB (.mp4)
   │
   ▼  [1. Uniform Temporal Sampling / Resampling ke T frame]
T Frame RGB
   │
   ▼  [2. MediaPipe Holistic Landmark Extraction]
Koordinat Mentah (Pose + Left Hand + Right Hand [+ opsional Face])
   │
   ▼  [3. Handling Missing Detection (Zero-Padding)]
Vektor Frame Lengkap
   │
   ▼  [4. Spatial Normalization (Relatif terhadap Bahu & Skala Tubuh)]
Tensor Sekuens Ternormalisasi (T, F) -> Simpan sebagai .npy di Google Drive
```

---

## 2. Pemilihan Fitur *Landmark* (*Feature Engineering*)

**MediaPipe Holistic** dapat mendeteksi hingga 543 titik (*33 Pose + 21 Left Hand + 21 Right Hand + 468 Face*). Pada dataset berukuran 1.600 video seperti WL-BISINDO, memasukkan seluruh 468 titik wajah berisiko menambah *noise* dan memicu *overfitting*.

Oleh karena itu, konfigurasi fitur yang direkomendasikan:
- **Konfigurasi Utama (Ringan & Fokus Gerak):**
  - **Pose (33 titik $\times$ 4 nilai: `x, y, z, visibility`):** `132` fitur
  - **Left Hand (21 titik $\times$ 3 nilai: `x, y, z`):** `63` fitur
  - **Right Hand (21 titik $\times$ 3 nilai: `x, y, z`):** `63` fitur
  - **Total Fitur per Frame ($F$):** `258` fitur
- **Opsi Eksperimen Tambahan (*Ablation Study*):**
  - **Hanya Tangan (`Left + Right Hand`):** `126` fitur — untuk menguji seberapa penting konteks posisi bahu/lengan (*Pose*) dalam membedakan kata isyarat.

*Penanganan Frame Kosong:* Jika pada frame tertentu salah satu tangan tidak terdeteksi (keluar frame atau *motion blur*), nilai koordinatnya diisi `0.0` (*zero-padding*) agar dimensi vektor tiap frame tetap konsisten.

---

## 3. Normalisasi Spasial (*Translation & Scale Invariance*)

Koordinat mentah MediaPipe berada pada rentang `[0, 1]` relatif terhadap ukuran gambar. Masalahnya, satu *signer* bisa berdiri agak ke kiri/kanan atau lebih dekat/jauh dari kamera dibanding *signer* lain.

Solusi sebelum data masuk ke model:
1. **Centering (Invarian Posisi):** Geser seluruh titik koordinat terhadap titik tengah bahu (*midpoint* antara bahu kiri dan bahu kanan dari landmark Pose).
2. **Scaling (Invarian Jarak Kamera):** Bagi koordinat yang sudah digeser dengan jarak antara bahu kiri dan bahu kanan (*shoulder width*).
3. **Anti Data Leakage:** Jika ditambah *standardization* (*mean/std scaling* per fitur), parameter `mean` dan `std` **wajib dihitung hanya dari split `train`**, lalu diterapkan ke `val` dan `test`.

---

## 4. Penyeragaman Panjang Sekuens (*Temporal Alignment*)

Durasi video tiap kata dan kecepatan tiap *signer* berbeda-beda. Agar bisa diproses dalam *mini-batch* oleh LSTM, Bi-LSTM, dan Transformer:
- Gunakan **Uniform Temporal Sampling** untuk mengambil tepat **$T$ frame** secara merata dari awal hingga akhir video (misal **$T = 30$** atau **$T = 45$ frame**).
- Keunggulan *uniform sampling* dibanding memotong di awal (*truncation*): gerakan di bagian akhir kata tidak terpotong meskipun durasi video lebih panjang.
- Output akhir per video adalah array NumPy berukuran **`(T, F)`**, misalnya `(30, 258)`, dengan ukuran file hanya beberapa puluh KB per video.
