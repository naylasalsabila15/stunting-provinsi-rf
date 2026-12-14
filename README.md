# Klasifikasi Status Prevalensi Stunting Tingkat Provinsi di Indonesia Menggunakan Random Forest Berdasarkan Indikator Makro Multisektoral

Repositori ini memuat dataset, kode pemodelan, dan hasil evaluasi klasifikasi status prevalensi stunting tingkat provinsi (38 provinsi di Indonesia) menggunakan algoritma *Random Forest* dengan validasi *Nested Leave-One-Out Cross-Validation* (LOOCV) serta interpretasi *SHAP Value*.

**Kelompok 1 — Kelas R (Program Studi Sains Data, ITERA)**
- Nayla Salsabila Fathianisa (123450082)
- Malika Azzahra Salsabila (123450090)

## Struktur Repositori

    stunting-provinsi-rf/
    ├── README.md                  # Dokumentasi proyek dan panduan eksekusi
    ├── requirements.txt           # Daftar pustaka Python (dependencies)
    ├── Data Stunting.csv          # Dataset makro 38 provinsi (10 indikator + target)
    ├── Code Program.ipynb         # Notebook utama evaluasi model dan visualisasi SHAP
    ├── tools/
    │   └── nested_model_evaluation.py  # Modul evaluasi nested LOOCV
    └── analysis_outputs/          # Hasil metrik, prediksi, feature importance, dan nilai SHAP

## Asal-Usul Data (*Data Provenance*)
Seluruh data merupakan data sekunder publik tingkat agregat provinsi tahun 2024 yang bersumber dari:
1. **Kementerian Kesehatan RI (SSGI 2024):** Prevalensi stunting balita (variabel target: Kronis >= 20%, Tidak Kronis < 20%).
2. **Badan Pusat Statistik (BPS 2024):** Indikator kesehatan ibu (ANC K4, ibu hamil <21 tahun, TTD >= 90 tablet), akses air minum layak, sanitasi layak, kemiskinan, pengeluaran per kapita, bantuan beras, dan rata-rata lama sekolah.
3. **Badan Pangan Nasional / Bapanas (Buku Statistik Ketahanan Pangan 2024, diolah dari Susenas BPS):** Prevalensi Ketidakcukupan Konsumsi Pangan (PoU).

Data diunduh dari portal publik resmi masing-masing instansi pada September–Oktober 2026 dan dapat dibagikan kembali untuk keperluan akademik dengan mencantumkan sitasi sumber resmi.

## Cara Menjalankan (*Reproducibility*)
1. Pastikan Python 3.10+ terpasang (atau jalankan melalui Google Colab).
2. Instal pustaka yang diperlukan dengan perintah:

       pip install -r requirements.txt

3. Buka `Code Program.ipynb` dan jalankan seluruh sel secara berurutan.
   - Secara *default*, `REGENERATE = False` untuk langsung menampilkan hasil terverifikasi dari folder `analysis_outputs/`.
   - Ubah menjadi `REGENERATE = True` apabila ingin menjalankan ulang proses *nested grid search* secara penuh.

## Ringkasan Alur Analisis (*Analysis Plan*)
1. **Prapemrosesan:** Penggabungan 10 indikator makro untuk 38 provinsi, pelabelan target biner, dan imputasi nilai kosong di dalam *training fold* untuk mencegah kebocoran data (*data leakage*).
2. **Pemodelan & Validasi:** Evaluasi *Nested CV* dengan *outer* LOOCV dan *inner* 5-*fold* untuk membandingkan *Random Forest*, *Logistic Regression*, *Decision Tree*, dan *Dummy Classifier*.
3. **Interpretasi:** Ekstraksi *Feature Importance* dan nilai SHAP kelas kronis dari model *Random Forest* final.
