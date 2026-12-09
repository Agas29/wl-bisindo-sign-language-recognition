# Dokumentasi Dataset: WL-BISINDO (Word-Level BISINDO)

Dokumen ini merangkum spesifikasi teknis dataset yang digunakan pada penelitian **"Studi Komparatif Arsitektur Sekuensial Berbasis Keypoint (LSTM, Bi-LSTM, dan Transformer) untuk Pengenalan Bahasa Isyarat Indonesia Dinamis pada Dataset WL-BISINDO"**, disesuaikan dengan ketentuan **Bagian 8 (Ketentuan Dataset)** pada panduan proyek.

---

## 1. Identitas & Sumber Dataset
- **Nama Dataset:** WL-BISINDO (*Word-Level Bahasa Isyarat Indonesia*)
- **Varian Bahasa Isyarat:** BISINDO varian regional Banten
- **Sumber Publik:**
  - **Kaggle:** Dataset video WL-BISINDO (~2,16 GB)
  - **GitHub:** `AceKinnn/WL-BISINDO` (kode baseline & protokol evaluasi)
- **Publikasi Acuan:** *"Word-Level BISINDO: A Novel Video Indonesian Sign Language Dataset and Baseline Methods"*

---

## 2. Karakteristik & Statistik Data
- **Modalitas:** Video RGB (sekuens citra bergerak / dinamis, *isolated word-level*).
- **Total Sampel:** **1.600 video**
- **Jumlah Kelas (Gloss):** **32 kelas kata**
- **Jumlah Subjek (*Signer*):** **5 orang (*signer*)**
- **Struktur Data:** $32 \text{ kata} \times 10 \text{ repetisi} \times 5 \text{ signer} = 1.600 \text{ video}$.
- **Distribusi Kelas:** **Seimbang (*Balanced*)** — setiap kelas memiliki tepat **50 sampel video** (10 sampel dari masing-masing *signer*).

### Daftar 32 Kelas Kata (*Gloss*)
1. `Air`
2. `Belajar`
3. `Cari`
4. `Hari`
5. `Ingat`
6. `Lagi`
7. `Maaf`
8. `Makan`
9. `Motor`
10. `Saya`
11. `Terima kasih`
12. `Tuli`
13. `Apa`
14. `Siapa`
15. `Kapan`
16. `Di mana`
17. `Mengapa`
18. `Bagaimana`
19. `Merah`
20. `Kuning`
21. `Hijau`
22. `Hitam`
23. `Dengar`
24. `Berangkat`
25. `Datang`
26. `Teman`
27. `Keluarga`
28. `Rumah`
29. `Pagi`
30. `Siang`
31. `Sore`
32. `Malam`

---

## 3. Alasan Pemilihan dari Sisi Computer Vision
1. **Murni Masalah Spatio-Temporal:** Kata dalam bahasa isyarat dinamis tidak bisa dikenali hanya dari 1 gambar statis (*frame*), melainkan membutuhkan pemahaman bentuk tangan/postur (*spatial*) sekaligus lintasan gerak dari awal hingga akhir kata (*temporal*).
2. **Ukuran Ideal untuk Google Colab Pro (~2,16 GB):** Cukup besar dan variatif (multi-signer) untuk studi riset yang valid, namun tetap realistis ditarik langsung via Kaggle API dan diekstrak keypoint-nya di Colab Pro dalam batas waktu 1 bulan.
3. **Mendukung Uji *Signer-Independent* (Anti Data Leakage):** Karena setiap video memiliki identitas *signer* yang jelas (5 subjek), kita bisa menguji model secara ketat pada *signer* yang belum pernah dilihat saat training.

---

## 4. Protokol Pembagian Data (*Data Splitting*) & Pencegahan *Data Leakage*
Sesuai ketentuan **Bagian 8 & 9 Panduan**, pembagian *training*, *validation*, dan *testing* **tidak boleh dilakukan secara acak per frame**. Dataset WL-BISINDO menyediakan dua protokol evaluasi standar:

1. **Signer-Dependent (SD):**
   - Data *train* dan *test* berasal dari *signer* yang sama (misal rasio 70% train / 30% test per kelas, dengan tetap memisahkan **level video** agar frame dari video yang sama tidak bocor antara train dan test).
   - Mengukur kapasitas model mempelajari variasi repetisi dari pengguna yang dikenal.
2. **Signer-Independent (SI) *(Fokus Utama Generalisasi)*:**
   - Pemisahan dilakukan berdasarkan **identitas *signer*** (misalnya: 4 *signer* untuk *train/val* dan 1 *signer* yang benar-benar belum pernah dilihat untuk *test*, atau skema *Leave-One-Signer-Out Cross-Validation* / LOSO-CV).
   - Menjamin **0% *subject leakage*** dan menguji apakah model benar-benar mengenali pola gerakan bahasa isyarat, bukan sekadar menghafal postur tubuh atau pakaian *signer* tertentu.

---

## 5. Catatan Lisensi & Etika Penelitian
- Dataset digunakan semata-mata untuk keperluan penelitian akademik (*Research-Based Learning*).
- Sumber dataset (Kaggle/GitHub) dan paper acuan *"Word-Level BISINDO: A Novel Video Indonesian Sign Language Dataset and Baseline Methods"* wajib disitasi pada laporan akhir/artikel ilmiah.
