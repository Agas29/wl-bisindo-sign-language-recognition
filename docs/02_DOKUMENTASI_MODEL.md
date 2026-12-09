# Dokumentasi Pemilihan Model & Arsitektur

Dokumen ini menjelaskan alasan pemilihan paradigma **Keypoint-Based Sequence Modeling** serta rasionalisasi ilmiah pemilihan tiga arsitektur pembanding (**LSTM**, **Bi-LSTM**, dan **Transformer Encoder**) untuk studi komparatif pada dataset **WL-BISINDO**.

---

## 1. Pemilihan Paradigma Input: *Keypoint-Based* vs *End-to-End Video (3D-CNN)*

Dalam Computer Vision untuk pengenalan bahasa isyarat dinamis, terdapat dua paradigma utama: memproses piksel video mentah (*End-to-End 3D-CNN / Video Transformer*) atau mengekstrak koordinat sendi (*Keypoint-Based*). Penelitian ini memilih **Keypoint-Based menggunakan MediaPipe Holistic** dengan alasan teknis berikut:

1. **Invariansi terhadap Latar Belakang & Penampilan *Signer*:**
   Model berbasis piksel rawan menghafal warna baju, pencahayaan, atau latar belakang *signer* (terutama pada dataset dengan 5 *signer* seperti WL-BISINDO). Ekstraksi *landmark* mereduksi citra RGB menjadi koordinat kinematik murni sehingga menekan risiko *overfitting* pada skenario *Signer-Independent*.
2. **Representasi Lengkap Isyarat Manual & Non-Manual:**
   **MediaPipe Holistic** mengekstrak secara bersamaan:
   - **Pose (Tubuh):** 33 *landmarks* (penting untuk posisi lengan, bahu, dan lintasan gerak tangan relatif terhadap tubuh).
   - **Left & Right Hand:** masing-masing 21 *landmarks* (menangkap konfigurasi jari yang presisi).
   - **Face:** 468 *landmarks* (atau subset area kunci seperti alis, mata, dan mulut untuk ekspresi non-manual bahasa isyarat).
3. **Efisiensi Komputasi di Google Colab Pro:**
   Mengubah 1.600 video menjadi array vektor keypoint `.npy` membuat proses training dan *tuning* ketiga model berjalan dalam hitungan menit di GPU Colab Pro, sehingga eksperimen multi-seed dan *ablation study* sangat realistis dilakukan.

---

## 2. Rasionalisasi Pemilihan 3 Arsitektur Sekuensial

Ketiga arsitektur dipilih untuk merepresentasikan evolusi mekanisme pemodelan temporal secara progresif dan adil:

| Aspek | Model 1: **LSTM** *(Baseline)* | Model 2: **Bi-LSTM** | Model 3: **Transformer Encoder** |
| :--- | :--- | :--- | :--- |
| **Paradigma Temporal** | Rekurensi satu arah ($t = 1 \to T$) | Rekurensi dua arah ($1 \to T$ dan $T \to 1$) | *Global Self-Attention* (paralel antar semua frame) |
| **Peran di Riset** | *Baseline* standar sekuens skeleton | Menguji efek konteks masa depan (*future context*) | Menguji efektivitas *attention* & relasi *long-range* |
| **Kelebihan Utama** | Ringan, stabil pada dataset ukuran kecil–menengah | Mampu membedakan isyarat yang awalnya mirip namun akhirnya berbeda | Mampu memberi bobot tinggi pada *keyframe* inti gerakan & mengabaikan frame transisi/diam |
| **Potensi Kelemahan** | Informasi frame awal bisa memudar pada sekuens panjang; tidak melihat akhir gerakan | Waktu inferensi sedikit lebih lambat dari LSTM standar karena 2 arah | Cenderung butuh data lebih besar (*low inductive bias*); rentan *overfitting* jika tanpa regularisasi tepat |

### Penjelasan Detail Tiap Model

1. **LSTM (*Long Short-Term Memory*) — Baseline:**
   - Memproses vektor fitur frame demi frame secara kausal menggunakan mekanisme *input, forget,* dan *output gate*.
   - Menjadi acuan dasar (*baseline*) untuk membuktikan seberapa jauh pemodelan sekuensial satu arah mampu mengenali 32 kata WL-BISINDO.

2. **Bi-LSTM (*Bidirectional LSTM*):**
   - Karena klasifikasi pada WL-BISINDO bersifat *isolated word-level* (seluruh klip video satu kata tersedia utuh sebelum diprediksi), model tidak dibatasi hanya membaca dari awal ke akhir.
   - Bi-LSTM menggabungkan *hidden state* maju dan mundur, sehingga representasi di setiap frame memiliki konteks gerakan sebelum dan sesudahnya. Sangat relevan untuk membedakan pasangan kata yang memiliki posisi tangan awal serupa namun arah lintasan akhir berbeda.

3. **Transformer Encoder:**
   - Mengganti rekurensi dengan **Linear Projection + Positional Encoding + Multi-Head Self-Attention**, diikuti *Global Average Pooling* dan *Classification Head*.
   - Alih-alih memaksa informasi mengalir berurutan antar-frame, *Self-Attention* memungkinkan setiap frame berinteraksi langsung dengan seluruh frame lain.
   - **Nilai Ilmiah Komparasi:** Menguji hipotesis apakah *Self-Attention* pada Transformer mampu mengungguli *inductive bias* sekuensial milik Bi-LSTM pada dataset berjumlah 1.600 video, atau justru membutuhkan regularisasi (*dropout*, *weight decay*, *label smoothing*) yang lebih ketat.

---

## 3. Aturan *Fair Comparison* (Konsistensi Eksperimen)

Agar perbandingan ketiga model sah secara ilmiah (**Bagian 9 Panduan**):
- **Input Identik:** Ketiga model menerima tensor berdimensi sama `(Batch, T, F)` hasil ekstraksi MediaPipe Holistic dan normalisasi yang sama.
- **Split & Seed Identik:** Menggunakan file split (`train/val/test`) dan daftar *random seed* yang persis sama.
- **Anggaran Training Setara:** Menggunakan optimizer yang sama (`AdamW`), *loss function* yang sama (`CrossEntropyLoss`), *learning rate scheduler*, serta batas epoch & *early stopping* yang konsisten.
- **Metrik Komprehensif:** Tidak hanya membandingkan **Accuracy** dan **Macro F1-Score**, tetapi juga **jumlah parameter**, **waktu training**, dan **waktu inferensi (ms/video)** untuk melihat *trade-off* akurasi vs efisiensi.
